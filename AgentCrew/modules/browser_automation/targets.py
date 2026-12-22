"""Session state and ownership filtering for AgentCrew browser targets."""

from __future__ import annotations

import urllib.parse
from dataclasses import dataclass, field
from typing import Any

from .document_contexts import DocumentContexts
from .element_identity import ElementReferences

MAX_CREATED_PAGES = 8
MAX_OWNERSHIP_DEPTH = 4


@dataclass
class BrowserPageSession:
    """One AgentCrew page target and the clients bound only to that page."""

    target_id: str
    tab: dict[str, Any]
    websocket_url: str
    created_by_agentcrew: bool
    opener_id: str | None = None
    chrome_interface: Any | None = None
    console_listener: Any | None = None
    uuid_to_xpath_mapping: dict[str, str] = field(default_factory=dict)
    xpath_to_uuid_mapping: dict[str, str] = field(default_factory=dict)
    last_page_content: str = ""
    title: str = ""
    url: str = ""
    connected: bool = False
    adopted: bool = False
    discovered_descendant: bool = False
    document_id: int | None = None
    element_references: ElementReferences = field(default_factory=ElementReferences)
    document_contexts: DocumentContexts = field(default_factory=DocumentContexts)
    isolated_downloads: bool = False
    staged_uploads: list[dict[str, Any]] = field(default_factory=list, repr=False)

    @property
    def owned(self) -> bool:
        return self.created_by_agentcrew or self.adopted


@dataclass(frozen=True)
class DiscoveredTarget:
    """Page metadata from discovery. URLs stay in memory until ownership filtering."""

    target_id: str
    type: str
    title: str
    url: str
    opener_id: str | None
    parent_id: str | None


@dataclass
class TargetRegistry:
    """Tracked pages AgentCrew created, adopted, or already proved as descendants."""

    sessions: dict[str, BrowserPageSession] = field(default_factory=dict)

    def add(self, session: BrowserPageSession) -> None:
        self.sessions[session.target_id] = session

    def get(self, target_id: str) -> BrowserPageSession | None:
        return self.sessions.get(target_id)

    def remove(self, target_id: str) -> BrowserPageSession | None:
        return self.sessions.pop(target_id, None)

    def clear(self) -> None:
        self.sessions.clear()

    def owned_ids(self) -> set[str]:
        return {
            target_id for target_id, session in self.sessions.items() if session.owned
        }

    def created_count(self) -> int:
        return sum(
            1 for session in self.sessions.values() if session.created_by_agentcrew
        )

    def tracked_close_ids(self) -> list[str]:
        return [
            session.target_id
            for session in self.sessions.values()
            if session.created_by_agentcrew
            or session.adopted
            or session.discovered_descendant
        ]


def parse_discovered_target(info: dict[str, Any]) -> DiscoveredTarget | None:
    target_id = info.get("targetId") or info.get("id")
    if not isinstance(target_id, str) or not target_id:
        return None
    opener = info.get("openerId") or info.get("opener_id")
    parent = info.get("parentId") or info.get("parent_id")
    title = info.get("title")
    url = info.get("url")
    return DiscoveredTarget(
        target_id=target_id,
        type=str(info.get("type") or ""),
        title=title if isinstance(title, str) else "",
        url=url if isinstance(url, str) else "",
        opener_id=opener if isinstance(opener, str) and opener else None,
        parent_id=parent if isinstance(parent, str) and parent else None,
    )


def connectable_target_ids(
    owned_ids: set[str],
    targets: list[DiscoveredTarget],
    max_depth: int = MAX_OWNERSHIP_DEPTH,
) -> set[str]:
    """Return page ids created/adopted by AgentCrew or proved via opener/parent chain."""

    by_id = {target.target_id: target for target in targets}
    pages = {
        target_id: target
        for target_id, target in by_id.items()
        if target.type == "page"
    }

    def reaches(target_id: str, depth: int, seen: set[str]) -> bool:
        if target_id in owned_ids:
            return True
        if depth <= 0 or target_id in seen:
            return False
        target = by_id.get(target_id)
        if target is None:
            return False
        seen.add(target_id)
        for parent_id in (target.opener_id, target.parent_id):
            if parent_id and reaches(parent_id, depth - 1, seen):
                return True
        return False

    connectable = set(owned_ids)
    for target_id in pages:
        if target_id not in connectable and reaches(target_id, max_depth, set()):
            connectable.add(target_id)
    return connectable


def rewrite_websocket(websocket_url: str, origin: str) -> str:
    """Move an advertised DevTools WebSocket onto the configured HTTP(S) origin."""

    endpoint = urllib.parse.urlsplit(origin)
    parsed = urllib.parse.urlsplit(websocket_url)
    if parsed.scheme not in {"ws", "wss"} or not parsed.path or not endpoint.hostname:
        raise ValueError("CDP websocket origin does not match the configured origin")
    expected_scheme = "wss" if endpoint.scheme == "https" else "ws"
    rewritten = urllib.parse.urlunsplit(
        (expected_scheme, endpoint.netloc, parsed.path, parsed.query, "")
    )
    check = urllib.parse.urlsplit(rewritten)
    if (
        check.scheme != expected_scheme
        or check.hostname != endpoint.hostname
        or check.port != endpoint.port
    ):
        raise ValueError("CDP websocket origin does not match the configured origin")
    return rewritten


def assert_local_websocket(websocket_url: str, port: int) -> str:
    parsed = urllib.parse.urlsplit(websocket_url)
    if (
        parsed.scheme != "ws"
        or not parsed.path
        or parsed.hostname not in {"localhost", "127.0.0.1", "::1"}
        or parsed.port != port
    ):
        raise ValueError("CDP websocket origin does not match the local browser")
    return websocket_url
