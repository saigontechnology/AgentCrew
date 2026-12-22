"""
Browser automation service for controlling Chrome browser.

This service provides functionality to navigate web pages, click elements,
scroll content, and extract page information using Chrome DevTools Protocol.
"""

import base64
import math
import os
import socket
import time
import urllib.parse
import uuid
from contextlib import contextmanager
from typing import Any

import PyChromeDevTools
import requests
from html_to_markdown import ConversionOptions, PreprocessingOptions, convert
from loguru import logger

from AgentCrew.modules.utils.file_handler import optimize_image_data_uri

from . import element_extractor
from .advanced_service import AdvancedBrowserService
from .chrome_manager import ChromeManager
from .console_listener import ConsoleListener, connect_remote_tab
from .document_contexts import DocumentContexts
from .element_extractor import (
    clean_markdown_images,
    extract_clickable_elements,
    extract_elements_by_text,
    extract_input_elements,
    extract_scrollable_elements,
    filter_hidden_elements,
    remove_duplicate_lines,
)
from .element_identity import (
    CheckedFileInput,
    ElementReference,
    ElementReferences,
    reference_from_row,
)
from .file_transfers import CapturedProjectRoot
from .js_loader import JavaScriptExecutor, js_loader
from .targets import (
    MAX_CREATED_PAGES,
    BrowserPageSession,
    DiscoveredTarget,
    TargetRegistry,
    assert_local_websocket,
    connectable_target_ids,
    parse_discovered_target,
    rewrite_websocket,
)
from .visual import (
    VisualCoordinateError,
    VisualFrame,
    annotate_grid,
    assert_inside_frame,
    clamp_to_viewport,
    draw_crosshair,
    image_size,
    norm_to_css,
    resolve_optional_point,
    validate_visual_action,
    validate_zoom,
    visual_image_part,
    zoom_clip,
)

REMOTE_CONNECTION_ERROR = (
    "Could not connect to the external CDP browser. Check --browser-cdp-url "
    "(an HTTP(S) discovery origin), network access, and Chromium CDP support. "
    "No local browser was launched."
)
UNKNOWN_TARGET_ERROR = "Browser target is unknown or not owned by AgentCrew."
_ACTION_TEXT_LIMIT = 50
_NO_INPUT_DESCRIPTION = "_no description_"


def _collapsed(text: str) -> str:
    return " ".join(text.split())


def _visible_action_text(text: str) -> str:
    collapsed = _collapsed(text)
    if _is_extractor_truncation(collapsed):
        collapsed = collapsed[:-3].rstrip()
    return collapsed.casefold()


def _is_extractor_truncation(collapsed: str) -> bool:
    return collapsed.endswith("...") and len(collapsed) - 3 == _ACTION_TEXT_LIMIT


def _action_labels(kind: str, element: dict[str, Any]) -> list[str]:
    if kind == "clickable":
        text = element.get("text")
        return [text] if isinstance(text, str) and text.strip() else []
    labels: list[str] = []
    description = element.get("description")
    name = element.get("name")
    if (
        isinstance(description, str)
        and description.strip()
        and description != _NO_INPUT_DESCRIPTION
    ):
        labels.append(description)
    if isinstance(name, str) and name.strip():
        labels.append(name)
    return labels


def _label_matches(query: str, label: str, *, exact: bool) -> bool:
    query_text = _visible_action_text(query)
    label_text = _visible_action_text(label)
    if not query_text or not label_text:
        return False
    if exact:
        return query_text == label_text
    if query_text in label_text:
        return True
    collapsed = _collapsed(label)
    return _is_extractor_truncation(collapsed) and query_text.startswith(label_text)


def _select_action_target(
    kind: str, text: str, elements: list[dict[str, Any]]
) -> dict[str, Any]:
    exact: list[tuple[dict[str, Any], str]] = []
    partial: list[tuple[dict[str, Any], str]] = []
    for element in elements:
        if not isinstance(element, dict):
            continue
        xpath = element.get("xpath")
        if not isinstance(xpath, str) or not xpath:
            continue
        labels = _action_labels(kind, element)
        exact_label = next(
            (label for label in labels if _label_matches(text, label, exact=True)),
            None,
        )
        if exact_label is not None:
            exact.append((element, exact_label))
            continue
        partial_label = next(
            (label for label in labels if _label_matches(text, label, exact=False)),
            None,
        )
        if partial_label is not None:
            partial.append((element, partial_label))
    chosen = exact or partial
    if len(chosen) == 1:
        element, label = chosen[0]
        return {"success": True, "element": element, "text": label}
    if not chosen:
        return {
            "success": False,
            "error": f"No visible {kind} element matches {text!r}.",
        }
    candidates = [label for _, label in chosen[:5]]
    joined = "; ".join(candidates)
    return {
        "success": False,
        "error": (
            f"Multiple {kind} elements match {text!r}. Do not guess. "
            f"Candidates: {joined}"
        ),
        "candidates": candidates,
    }


def _cdp_payload(raw: Any) -> dict[str, Any]:
    """Prefer PyChromeDevTools' matched response, never an incidental event."""
    if isinstance(raw, tuple):
        matched = raw[0] if raw else None
        if isinstance(matched, dict):
            raw = matched
        else:
            raw = raw[1] if len(raw) > 1 and isinstance(raw[1], dict) else None
    if isinstance(raw, list):
        raw = next(
            (
                item
                for item in reversed(raw)
                if isinstance(item, dict)
                and "method" not in item
                and ("result" in item or "error" in item)
            ),
            None,
        )
    if not isinstance(raw, dict) or "method" in raw:
        raise RuntimeError("CDP command returned no matched response")
    if "error" in raw:
        raise RuntimeError("CDP command failed; inspect the selected target connection")
    result = raw.get("result", raw)
    return result if isinstance(result, dict) else {}


def _runtime_evaluate_value(result: Any) -> Any:
    payload = _cdp_payload(result)
    if payload.get("exceptionDetails"):
        return None
    remote = payload.get("result", payload)
    return remote.get("value") if isinstance(remote, dict) else None


class BrowserAutomationService:
    """Service for browser automation using Chrome DevTools Protocol."""

    def __init__(
        self,
        debug_port: int = 9222,
        cdp_url: str | None = None,
        project_root: str | os.PathLike | CapturedProjectRoot | None = None,
    ):
        """
        Initialize browser automation service.

        Args:
            debug_port: Port for locally launched Chrome DevTools Protocol
            cdp_url: External HTTP(S) CDP discovery origin; overrides the environment
        """

        self.debug_port = debug_port
        self._cdp_url = (
            cdp_url
            if cdp_url is not None
            else os.getenv("AGENTCREW_BROWSER_CDP_URL") or None
        )
        self._remote_target_id: str | None = None
        self._remote_base_url: str | None = None
        self.chrome_manager = (
            None if self._cdp_url is not None else ChromeManager(debug_port=debug_port)
        )
        self._registry = TargetRegistry()
        self._active_session: BrowserPageSession | None = None
        self._operation_session: BrowserPageSession | None = None
        self._discovery_cache: dict[str, DiscoveredTarget] = {}
        self._primary_listener_used = False
        self._chrome_interface: PyChromeDevTools.ChromeInterface | None = None
        self._uuid_to_xpath_mapping: dict[str, str] = {}
        self._xpath_to_uuid_mapping: dict[str, str] = {}
        self._is_initialized = False
        self._last_page_content: str = ""
        self._visual_frames: dict[str, VisualFrame] = {}
        self._element_references = ElementReferences()
        self._document_contexts = DocumentContexts()
        self._document_id: int | None = None
        self._console_listener_impl = ConsoleListener(debug_port=debug_port)
        self._advanced = AdvancedBrowserService(self, project_root)

    @property
    def active_target_id(self) -> str | None:
        """The active page id without changing target routing."""
        return self._active_session.target_id if self._active_session else None

    @property
    def chrome_interface(self) -> PyChromeDevTools.ChromeInterface | None:
        session = getattr(self, "_operation_session", None) or getattr(
            self, "_active_session", None
        )
        if session is not None:
            return session.chrome_interface
        return getattr(self, "_chrome_interface", None)

    @chrome_interface.setter
    def chrome_interface(self, value: PyChromeDevTools.ChromeInterface | None) -> None:
        session = getattr(self, "_operation_session", None)
        if session is not None:
            session.chrome_interface = value
            if session is self._active_session:
                self._chrome_interface = value
            return
        self._chrome_interface = value
        active = getattr(self, "_active_session", None)
        if active is not None:
            active.chrome_interface = value

    @property
    def uuid_to_xpath_mapping(self) -> dict[str, str]:
        session = getattr(self, "_operation_session", None) or getattr(
            self, "_active_session", None
        )
        if session is not None:
            return session.uuid_to_xpath_mapping
        return getattr(self, "_uuid_to_xpath_mapping", {})

    @uuid_to_xpath_mapping.setter
    def uuid_to_xpath_mapping(self, value: dict[str, str]) -> None:
        session = getattr(self, "_operation_session", None)
        if session is not None:
            session.uuid_to_xpath_mapping = value
            if session is self._active_session:
                self._uuid_to_xpath_mapping = value
            return
        self._uuid_to_xpath_mapping = value
        active = getattr(self, "_active_session", None)
        if active is not None:
            active.uuid_to_xpath_mapping = value

    @property
    def xpath_to_uuid_mapping(self) -> dict[str, str]:
        session = getattr(self, "_operation_session", None) or getattr(
            self, "_active_session", None
        )
        if session is not None:
            return session.xpath_to_uuid_mapping
        return getattr(self, "_xpath_to_uuid_mapping", {})

    @xpath_to_uuid_mapping.setter
    def xpath_to_uuid_mapping(self, value: dict[str, str]) -> None:
        session = getattr(self, "_operation_session", None)
        if session is not None:
            session.xpath_to_uuid_mapping = value
            if session is self._active_session:
                self._xpath_to_uuid_mapping = value
            return
        self._xpath_to_uuid_mapping = value
        active = getattr(self, "_active_session", None)
        if active is not None:
            active.xpath_to_uuid_mapping = value

    @property
    def _console_listener(self) -> ConsoleListener:
        session = getattr(self, "_operation_session", None)
        if session is not None and session.console_listener is not None:
            return session.console_listener
        return self._console_listener_impl

    @_console_listener.setter
    def _console_listener(self, value: ConsoleListener) -> None:
        self._console_listener_impl = value

    def _reset_browser_state(self, cleanup_chrome: bool = True):
        advanced = getattr(self, "_advanced", None)
        disposed_targets: set[str] = set()
        if advanced is not None:
            try:
                disposed_targets = advanced.cleanup()
            except Exception:
                logger.warning("Could not finish advanced browser cleanup")
        self._operation_session = None
        sessions = list(self._registry.sessions.values())
        listeners = [self._console_listener_impl]
        listeners.extend(
            session.console_listener
            for session in sessions
            if session.console_listener is not None
        )
        try:
            for listener in listeners:
                try:
                    listener.stop()
                except Exception:
                    logger.debug("Failed to stop browser console listener")
        finally:
            interfaces = []
            if self._chrome_interface is not None:
                interfaces.append(self._chrome_interface)
            interfaces.extend(
                session.chrome_interface
                for session in sessions
                if session.chrome_interface is not None
            )
            seen: set[int] = set()
            for interface in interfaces:
                identity = id(interface)
                if identity in seen:
                    continue
                seen.add(identity)
                try:
                    interface.close()
                except Exception:
                    logger.debug("Failed to disconnect browser CDP socket")
            self._close_tracked_pages(disposed_targets)
            self._registry.clear()
            self._discovery_cache.clear()
            self._active_session = None
            self._chrome_interface = None
            self._uuid_to_xpath_mapping = {}
            self._xpath_to_uuid_mapping = {}
            self._last_page_content = ""
            self._visual_frames = {}
            self._element_references.clear()
            self._document_contexts.clear()
            self._document_id = None
            self._remote_target_id = None
            self._is_initialized = False
            if cleanup_chrome and self.chrome_manager:
                self.chrome_manager.cleanup()

    def _close_tracked_pages(self, disposed_targets: set[str] | None = None) -> None:
        target_ids = self._registry.tracked_close_ids()
        base_url = self._http_base_url()
        self._remote_target_id = None
        if base_url is None:
            return
        for target_id in target_ids:
            if target_id not in (disposed_targets or set()):
                self._request_close(base_url, target_id)

    def _request_close(self, base_url: str, target_id: str) -> None:
        try:
            response = requests.get(
                f"{base_url}/json/close/{urllib.parse.quote(target_id, safe='')}",
                headers={"Host": "localhost"},
                timeout=5,
                allow_redirects=False,
            )
            response.raise_for_status()
        except Exception:
            logger.warning("Could not close the AgentCrew-owned remote browser page")

    def _http_base_url(self) -> str | None:
        if self._cdp_url is not None:
            return self._remote_base_url
        return f"http://localhost:{self.debug_port}"

    def _validate_remote_endpoint(self) -> None:
        endpoint = urllib.parse.urlsplit((self._cdp_url or "").strip())
        if (
            endpoint.scheme not in {"http", "https"}
            or not endpoint.hostname
            or endpoint.port == 0
            or endpoint.path not in {"", "/"}
            or endpoint.query
            or endpoint.fragment
        ):
            raise ValueError("Expected an HTTP(S) CDP discovery origin")
        self._remote_base_url = urllib.parse.urlunsplit(
            (endpoint.scheme, endpoint.netloc, "", "", "")
        )

    def _public_browser_error(
        self, operation: str = "target operation", phase: str = "target connection"
    ) -> str:
        if self._cdp_url is not None:
            return REMOTE_CONNECTION_ERROR
        return (
            f"Browser {operation} failed during {phase}. "
            "Check that the selected page is open and its CDP connection is available; "
            "refresh page context before retrying."
        )

    def _initialize_remote_chrome(self) -> None:
        """Create one owned page without discarding any existing sessions on failure."""
        created_id = None
        try:
            self._validate_remote_endpoint()
            tab = self._put_new_page("about:blank", encode=False)
            created_id = tab.get("id")
            self._attach_created_page(tab, activate=True)
        except Exception:
            if isinstance(created_id, str):
                self._discard_unconnected(created_id)
            raise RuntimeError(REMOTE_CONNECTION_ERROR) from None

    def _enable_chrome_domains(self, interface: Any | None = None) -> None:
        target = interface if interface is not None else self.chrome_interface
        target.Network.enable()
        target.Page.enable()
        target.Runtime.enable()
        target.Emulation.enable()
        target.DOM.enable()

    def _generate_element_uuid(self) -> str:
        while True:
            element_uuid = str(uuid.uuid4())[:8]
            if element_uuid in self.uuid_to_xpath_mapping:
                continue
            if self._foreign_uuid_target(element_uuid) is None:
                return element_uuid

    def _foreign_uuid_target(self, element_uuid: str) -> str | None:
        registry = getattr(self, "_registry", None)
        if registry is None:
            return None
        current = getattr(self, "_operation_session", None) or getattr(
            self, "_active_session", None
        )
        for session in registry.sessions.values():
            if session is current:
                continue
            if element_uuid in session.uuid_to_xpath_mapping:
                return session.target_id
        return None

    def _missing_uuid_error(self, element_uuid: str) -> dict[str, Any]:
        owner = self._foreign_uuid_target(element_uuid)
        if owner:
            return {
                "success": False,
                "error": (
                    f"Element UUID '{element_uuid}' belongs to target_id '{owner}'. "
                    "Pass that target_id explicitly. It was not used."
                ),
                "uuid": element_uuid,
                "target_id": owner,
            }
        return {
            "success": False,
            "error": (
                f"Element UUID '{element_uuid}' not found or is no longer valid. "
                "Refresh the current page state and inspect current element mappings."
            ),
            "uuid": element_uuid,
        }

    def _get_or_create_uuid_for_xpath(self, xpath: str) -> str:
        element_uuid = self.xpath_to_uuid_mapping.get(xpath)
        if element_uuid:
            self.uuid_to_xpath_mapping[element_uuid] = xpath
            return element_uuid

        element_uuid = self._generate_element_uuid()
        self.uuid_to_xpath_mapping[element_uuid] = xpath
        self.xpath_to_uuid_mapping[xpath] = element_uuid
        return element_uuid

    def _clear_uuid_mappings(self) -> None:
        self.uuid_to_xpath_mapping.clear()
        self.xpath_to_uuid_mapping.clear()
        references, contexts = self._dom_state()
        references.clear()
        contexts.clear()

    def _dom_state(self) -> tuple[ElementReferences, DocumentContexts]:
        session = self._operation_session or self._active_session
        if session is not None:
            return session.element_references, session.document_contexts
        return self._element_references, self._document_contexts

    def _remember_semantic_row(
        self, row: dict[str, Any]
    ) -> tuple[str, ElementReference]:
        references, contexts = self._dom_state()
        reference = reference_from_row(
            row, contexts.execution_context_id, contexts.document_id
        )
        element_uuid = references.by_token.get(reference.token)
        if element_uuid is None:
            element_uuid = self._generate_element_uuid()
        previous = references.by_uuid.get(element_uuid)
        if (
            previous
            and previous.mapping_path != reference.mapping_path
            and self.xpath_to_uuid_mapping.get(previous.mapping_path) == element_uuid
        ):
            self.xpath_to_uuid_mapping.pop(previous.mapping_path, None)
        references.remember(element_uuid, reference)
        self.uuid_to_xpath_mapping[element_uuid] = reference.mapping_path
        self.xpath_to_uuid_mapping[reference.mapping_path] = element_uuid
        return element_uuid, reference

    def _semantic_rows(
        self,
        document_frame_id: str | None = None,
        text: str | None = None,
        *,
        document_id: int | None = None,
    ) -> dict[str, Any]:
        if document_id is None:
            document_id = self._sync_document_identity(required=True)
        references, contexts = self._dom_state()
        contexts.ensure(self.chrome_interface, document_id)
        result = contexts.discover(self.chrome_interface, document_frame_id, text)
        if not result["success"]:
            return result
        if self._sync_document_identity(required=True) != document_id:
            return {
                "success": False,
                "error": "Page document changed during discovery; refresh context.",
            }
        if result.get("document_changed"):
            references.clear()
            self.uuid_to_xpath_mapping.clear()
            self.xpath_to_uuid_mapping.clear()
        rows = []
        fields = (
            "xpath",
            "document_frame_id",
            "shadow",
            "tagName",
            "type",
            "role",
            "name",
            "label",
            "placeholder",
            "text",
            "context",
            "kinds",
            "disabled",
            "focused",
            "required",
            "checked",
            "expanded",
            "bounds",
        )
        for raw in result["rows"]:
            if not isinstance(raw, dict):
                raise TypeError("Invalid semantic DOM row")
            element_uuid, reference = self._remember_semantic_row(raw)
            row = {key: raw[key] for key in fields if key in raw}
            row["uuid"] = element_uuid
            row["mapping_path"] = reference.mapping_path
            row["contexts"] = []
            for context in raw.get("contexts", [])[:6]:
                context_uuid, _ = self._remember_semantic_row(context)
                row["contexts"].append(
                    {key: context.get(key, "") for key in ("role", "text", "name")}
                    | {"uuid": context_uuid}
                )
            rows.append(row)
        for element_uuid in list(self.uuid_to_xpath_mapping):
            if element_uuid not in references.by_uuid:
                path = self.uuid_to_xpath_mapping.pop(element_uuid)
                if self.xpath_to_uuid_mapping.get(path) == element_uuid:
                    self.xpath_to_uuid_mapping.pop(path, None)
        return {**result, "rows": rows}

    def _retain_observed_references(
        self, rows: list[dict[str, Any]], frame_id: str | None = None
    ) -> None:
        references, _ = self._dom_state()
        observed = {row["uuid"] for row in rows}
        observed.update(
            context["uuid"] for row in rows for context in row.get("contexts", [])
        )
        for element_uuid, reference in list(references.by_uuid.items()):
            if reference.document_frame_id != frame_id or element_uuid in observed:
                continue
            references.discard(element_uuid)
            path = self.uuid_to_xpath_mapping.pop(element_uuid, None)
            if self.xpath_to_uuid_mapping.get(path) == element_uuid:
                self.xpath_to_uuid_mapping.pop(path, None)

    def _checked_reference(
        self, element_uuid: str
    ) -> ElementReference | dict[str, Any]:
        document_id = self._sync_document_identity(required=True)
        references, contexts = self._dom_state()
        reference = references.by_uuid.get(element_uuid)
        if reference is None or element_uuid not in self.uuid_to_xpath_mapping:
            return self._missing_uuid_error(element_uuid)
        if reference.document_id != document_id:
            return self._missing_uuid_error(element_uuid)
        try:
            result = contexts.evaluate(
                self.chrome_interface,
                js_loader.get_semantic_reference_js(reference.token),
            )
            if isinstance(result, dict) and result.get("success") is True:
                return reference
        except Exception:
            result = None
        references.discard(element_uuid)
        old_path = self.uuid_to_xpath_mapping.pop(element_uuid, None)
        if self.xpath_to_uuid_mapping.get(old_path) == element_uuid:
            self.xpath_to_uuid_mapping.pop(old_path, None)
        failure = {
            "success": False,
            "uuid": element_uuid,
            "code": "target_changed",
            "error": "Element identity or contextual record changed. The old UUID was not used; inspect a fresh candidate or refresh context.",
        }
        try:
            discovered = self._semantic_rows(reference.document_frame_id)
            candidates = [
                row
                for row in discovered.get("rows", [])
                if row.get("xpath") == reference.xpath
            ]
            if candidates:
                failure["candidates"] = candidates[:5]
        except Exception:
            logger.debug("Fresh semantic candidates unavailable after identity refusal")
        return failure

    def _finish_dom_result(
        self, result: dict[str, Any], element_uuid: str
    ) -> dict[str, Any]:
        if result.get("code") == "target_changed":
            stale = self._checked_reference(element_uuid)
            if isinstance(stale, dict):
                result = {**stale, **result}
        return {**result, "uuid": element_uuid}

    @staticmethod
    def _frame_inventory_text(frames: list[dict[str, Any]]) -> str:
        if not frames:
            return ""
        lines = [
            "\n\n## Document Frames",
            "Use document_frame_id for frame-scoped interactive observations and selectors.",
        ]
        for frame in frames:
            lines.append(
                "document_frame_id="
                + str(frame.get("document_frame_id", ""))
                + " name="
                + str(frame.get("name", ""))
                + " supported="
                + str(bool(frame.get("supported"))).lower()
                + " reason="
                + str(frame.get("reason", ""))
            )
        return "\n".join(lines)

    def _set_active_content_xpaths(self, active_xpaths: set[str]) -> None:
        active_uuid_to_xpath: dict[str, str] = {}
        active_xpath_to_uuid: dict[str, str] = {}

        for xpath in active_xpaths:
            element_uuid = self._get_or_create_uuid_for_xpath(xpath)
            active_uuid_to_xpath[element_uuid] = xpath
            active_xpath_to_uuid[xpath] = element_uuid

        self.uuid_to_xpath_mapping = active_uuid_to_xpath
        self.xpath_to_uuid_mapping = active_xpath_to_uuid

    def _ensure_chrome_running(self, profile: str = "Default"):
        """Ensure only the selected AgentCrew page is connected."""
        session = self._operation_session or self._active_session
        if session is not None:
            self._ensure_session_connected(session)
        elif not self._is_initialized:
            self._initialize_chrome(profile)

    def _invalidate_target_state(
        self, *, document: bool = False, target_id: str | None = None
    ) -> None:
        """Discard only this page's visual frame and, when needed, DOM UUIDs."""
        self._visual_frames.pop(self._visual_target_key(target_id), None)
        if document:
            session = self._operation_session or self._active_session
            advanced = getattr(self, "_advanced", None)
            if session is not None and advanced is not None:
                advanced.release_uploads(session)
            self._clear_uuid_mappings()
            session = self._operation_session or self._active_session
            if session is not None:
                session.last_page_content = ""
            if session is self._active_session:
                self._last_page_content = ""

    def _read_document_identity(self) -> int:
        root = self._cdp_result(self.chrome_interface.DOM.getDocument(depth=0)).get(
            "root", {}
        )
        identity = root.get("backendNodeId") if isinstance(root, dict) else None
        if isinstance(identity, bool) or not isinstance(identity, int) or identity <= 0:
            raise RuntimeError("Could not verify page document identity")
        return identity

    def _sync_document_identity(self, *, required: bool = False) -> int | None:
        try:
            identity = self._read_document_identity()
        except Exception:
            if required:
                raise
            return None
        session = self._operation_session or self._active_session
        previous = session.document_id if session else self._document_id
        if previous is not None and identity != previous:
            self._invalidate_target_state(document=True)
        if session:
            session.document_id = identity
            advanced = getattr(self, "_advanced", None)
            if advanced is not None and session.staged_uploads:
                advanced.reap_uploads(session)
        else:
            self._document_id = identity
        return identity

    def _initialize_chrome(self, profile: str = "Default"):
        """Initialize Chrome browser and DevTools connection."""
        if self._cdp_url is not None:
            self._initialize_remote_chrome()
            return
        if os.getenv("AGENTCREW_DOCKER") == "true":
            raise RuntimeError(
                "Docker browser tools require --browser-cdp-url or "
                "AGENTCREW_BROWSER_CDP_URL; this image does not bundle Chromium."
            )
        interface = None
        tab = {}
        try:
            if not self.chrome_manager.is_chrome_running():
                self.chrome_manager.start_chrome_thread(profile)

                if not self.chrome_manager.is_chrome_running():
                    raise RuntimeError("Failed to start Chrome browser")

            time.sleep(2)
            interface = PyChromeDevTools.ChromeInterface(
                host="localhost",
                port=self.debug_port,
                auto_connect=False,
                suppress_origin=True,
            )
            interface.get_tabs()
            tab = self._first_local_page(interface.tabs)
            self._attach_page(
                tab,
                created=False,
                adopted=True,
                activate=True,
                interface=interface,
            )
        except Exception:
            logger.error("Failed to initialize local Chrome during page attachment")
            session = self._registry.get(tab.get("id"))
            if session is not None and not session.connected:
                self._disconnect_session(session)
            elif interface is not None:
                try:
                    interface.close()
                except Exception:
                    logger.debug("Failed to disconnect partial browser attachment")
            raise RuntimeError(
                self._public_browser_error("initialization", "page attachment")
            ) from None

    def _first_local_page(self, tabs: Any) -> dict[str, Any]:
        if isinstance(tabs, list):
            for tab in tabs:
                if isinstance(tab, dict) and tab.get("type") == "page":
                    return tab
        raise RuntimeError("Chrome did not expose an initial page")

    def _begin_operation(self, target_id: str | None = None) -> None:
        if not hasattr(self, "_registry") or not target_id:
            return
        if self._operation_session is not None:
            raise RuntimeError("Nested browser target operation is not supported")
        self._operation_session = self._session_for_call(target_id)

    def _end_operation(self) -> None:
        if hasattr(self, "_operation_session"):
            self._operation_session = None

    def _session_for_call(self, target_id: str) -> BrowserPageSession:
        session = self._registry.get(target_id)
        if session is None:
            if not self._is_connectable_untracked(target_id):
                raise RuntimeError(UNKNOWN_TARGET_ERROR)
            session = self._connect_descendant(target_id)
        else:
            self._ensure_session_connected(session)
        return session

    def _put_new_page(self, url: str, *, encode: bool) -> dict[str, Any]:
        base_url = self._http_base_url()
        if base_url is None:
            raise RuntimeError(self._public_browser_error())
        query = urllib.parse.quote(url, safe="") if encode else url
        response = requests.put(
            f"{base_url}/json/new?{query}",
            headers={
                "Host": "localhost"
                if self._cdp_url is not None
                else f"localhost:{self.debug_port}"
            },
            timeout=5,
            allow_redirects=False,
        )
        response.raise_for_status()
        tab = response.json()
        if not isinstance(tab, dict):
            raise TypeError("CDP did not return a target ID")
        return tab

    def _normalize_websocket(self, websocket_url: str) -> str:
        if self._remote_base_url:
            return rewrite_websocket(websocket_url, self._remote_base_url)
        return assert_local_websocket(websocket_url, self.debug_port)

    def _page_websocket_for(self, target_id: str) -> str:
        path = f"/devtools/page/{urllib.parse.quote(target_id, safe='')}"
        if self._remote_base_url:
            endpoint = urllib.parse.urlsplit(self._remote_base_url)
            scheme = "wss" if endpoint.scheme == "https" else "ws"
            return urllib.parse.urlunsplit((scheme, endpoint.netloc, path, "", ""))
        return f"ws://localhost:{self.debug_port}{path}"

    def _new_interface(self) -> Any:
        if self._cdp_url is not None:
            return PyChromeDevTools.ChromeInterface(
                auto_connect=False, suppress_origin=True, timeout=5
            )
        return PyChromeDevTools.ChromeInterface(
            host="localhost",
            port=self.debug_port,
            auto_connect=False,
            suppress_origin=True,
        )

    def _make_listener(self) -> ConsoleListener:
        if not self._primary_listener_used:
            self._primary_listener_used = True
            return self._console_listener_impl
        return ConsoleListener(debug_port=self.debug_port)

    def _remember_created_id(self, tab: dict[str, Any]) -> str:
        target_id = tab.get("id")
        if not isinstance(target_id, str) or not target_id:
            raise ValueError("CDP did not return a target ID")
        if self._registry.get(target_id) is None:
            self._registry.add(
                BrowserPageSession(
                    target_id=target_id,
                    tab=tab,
                    websocket_url="",
                    created_by_agentcrew=True,
                    title=tab.get("title") if isinstance(tab.get("title"), str) else "",
                    url=tab.get("url") if isinstance(tab.get("url"), str) else "",
                )
            )
        return target_id

    def _attach_created_page(
        self, tab: dict[str, Any], *, activate: bool
    ) -> BrowserPageSession:
        self._remember_created_id(tab)
        return self._attach_page(tab, created=True, adopted=False, activate=activate)

    def _attach_page(
        self,
        tab: dict[str, Any],
        *,
        created: bool,
        adopted: bool,
        activate: bool,
        interface: Any | None = None,
        discovered: bool = False,
        opener_id: str | None = None,
    ) -> BrowserPageSession:
        target_id = self._remember_created_id(tab) if created else tab.get("id")
        if not isinstance(target_id, str) or not target_id:
            raise ValueError("CDP did not return a target ID")
        raw_websocket = tab.get("webSocketDebuggerUrl")
        if tab.get("type") not in {None, "page"} or not isinstance(raw_websocket, str):
            raise ValueError("CDP did not return a page WebSocket")
        websocket_url = self._normalize_websocket(raw_websocket)
        page_tab = dict(tab)
        page_tab["id"] = target_id
        page_tab["type"] = "page"
        page_tab["webSocketDebuggerUrl"] = websocket_url
        if interface is None:
            interface = self._new_interface()
        listener = self._make_listener()
        session = self._registry.get(target_id) or BrowserPageSession(
            target_id=target_id,
            tab=page_tab,
            websocket_url=websocket_url,
            created_by_agentcrew=created,
        )
        session.tab = page_tab
        session.websocket_url = websocket_url
        session.created_by_agentcrew = created or session.created_by_agentcrew
        session.adopted = adopted or session.adopted
        session.discovered_descendant = discovered or session.discovered_descendant
        session.opener_id = opener_id or session.opener_id
        session.chrome_interface = interface
        session.console_listener = listener
        session.title = (
            page_tab.get("title")
            if isinstance(page_tab.get("title"), str)
            else session.title
        )
        session.url = (
            page_tab.get("url") if isinstance(page_tab.get("url"), str) else session.url
        )
        self._registry.add(session)
        connect_remote_tab(interface, page_tab)
        self._enable_chrome_domains(interface)
        listener.start(remote_tab=page_tab)
        session.connected = True
        if activate:
            self._activate(session)
        return session

    def _activate(self, session: BrowserPageSession | None) -> None:
        self._operation_session = None
        self._active_session = session
        if session is None:
            self._chrome_interface = None
            self._uuid_to_xpath_mapping = {}
            self._xpath_to_uuid_mapping = {}
            self._last_page_content = ""
            self._remote_target_id = None
            self._is_initialized = False
            return
        self._chrome_interface = session.chrome_interface
        self._uuid_to_xpath_mapping = session.uuid_to_xpath_mapping
        self._xpath_to_uuid_mapping = session.xpath_to_uuid_mapping
        if session.console_listener is not None:
            self._console_listener_impl = session.console_listener
        self._last_page_content = session.last_page_content
        self._remote_target_id = (
            session.target_id if self._cdp_url is not None else None
        )
        self._is_initialized = session.connected

    def _ensure_session_connected(self, session: BrowserPageSession) -> None:
        if session.connected and session.chrome_interface is not None:
            return
        websocket_url = session.websocket_url or self._page_websocket_for(
            session.target_id
        )
        websocket_url = self._normalize_websocket(websocket_url)
        tab = dict(session.tab)
        tab["id"] = session.target_id
        tab["type"] = "page"
        tab["webSocketDebuggerUrl"] = websocket_url
        interface = session.chrome_interface or self._new_interface()
        listener = session.console_listener or self._make_listener()
        session.chrome_interface = interface
        session.console_listener = listener
        connect_remote_tab(interface, tab)
        self._enable_chrome_domains(interface)
        listener.start(remote_tab=tab)
        session.websocket_url = websocket_url
        session.tab = tab
        session.connected = True
        if session is self._active_session:
            self._chrome_interface = interface
            self._is_initialized = True

    def _disconnect_session(self, session: BrowserPageSession) -> None:
        if session.console_listener is not None:
            try:
                session.console_listener.stop()
            except Exception:
                logger.debug("Failed to stop browser console listener")
        if session.chrome_interface is not None:
            try:
                session.chrome_interface.close()
            except Exception:
                logger.debug("Failed to disconnect browser CDP socket")
        session.connected = False
        session.chrome_interface = None

    def _discover_target_infos(self) -> list[dict[str, Any]] | None:
        if not self._registry.sessions:
            return None
        base_url = self._http_base_url()
        if base_url is None:
            return None
        interface = None
        try:
            response = requests.get(
                f"{base_url}/json/version",
                headers={
                    "Host": "localhost"
                    if self._cdp_url is not None
                    else f"localhost:{self.debug_port}"
                },
                timeout=5,
                allow_redirects=False,
            )
            response.raise_for_status()
            payload = response.json()
            websocket_url = (
                payload.get("webSocketDebuggerUrl")
                if isinstance(payload, dict)
                else None
            )
            if not isinstance(websocket_url, str) or not websocket_url:
                return None
            websocket_url = self._normalize_websocket(websocket_url)
            interface = self._new_interface()
            connect_remote_tab(
                interface,
                {
                    "id": "browser",
                    "type": "browser",
                    "webSocketDebuggerUrl": websocket_url,
                },
            )
            raw = interface.Target.getTargets()
            return self._target_infos_from_cdp(raw)
        except Exception:
            logger.warning("Popup discovery unavailable")
            return None
        finally:
            if interface is not None:
                try:
                    interface.close()
                except Exception:
                    logger.debug("Failed to disconnect browser CDP socket")

    def _target_infos_from_cdp(self, raw: Any) -> list[dict[str, Any]]:
        infos = self._cdp_result(raw).get("targetInfos", [])
        if not isinstance(infos, list):
            return []
        return [info for info in infos if isinstance(info, dict)]

    def _parsed_discovery(self) -> tuple[list[DiscoveredTarget], str]:
        raw = self._discover_target_infos()
        if raw is None:
            self._discovery_cache = {}
            return [], "unavailable"
        parsed = []
        cache: dict[str, DiscoveredTarget] = {}
        for info in raw:
            item = parse_discovered_target(info)
            if item is None:
                continue
            parsed.append(item)
            cache[item.target_id] = item
        self._discovery_cache = cache
        return parsed, "available"

    def _is_connectable_untracked(self, target_id: str) -> bool:
        parsed, _status = self._parsed_discovery()
        if not parsed:
            return False
        allowed = connectable_target_ids(self._registry.owned_ids(), parsed)
        item = self._discovery_cache.get(target_id)
        return item is not None and item.type == "page" and target_id in allowed

    def _connect_descendant(self, target_id: str) -> BrowserPageSession:
        item = self._discovery_cache.get(target_id)
        tab = {
            "id": target_id,
            "type": "page",
            "title": item.title if item else "",
            "url": item.url if item else "",
            "webSocketDebuggerUrl": self._page_websocket_for(target_id),
        }
        return self._attach_page(
            tab,
            created=False,
            adopted=False,
            activate=False,
            discovered=True,
            opener_id=(item.opener_id or item.parent_id) if item else None,
        )

    def _record_discovered_descendants(
        self, parsed: list[DiscoveredTarget], allowed: set[str]
    ) -> None:
        owned = self._registry.owned_ids()
        for target_id in allowed:
            if target_id in self._registry.sessions or target_id in owned:
                continue
            item = self._discovery_cache.get(target_id)
            if item is None or item.type != "page":
                continue
            self._registry.add(
                BrowserPageSession(
                    target_id=target_id,
                    tab={"id": target_id, "type": "page"},
                    websocket_url="",
                    created_by_agentcrew=False,
                    opener_id=item.opener_id or item.parent_id,
                    title=item.title,
                    url=item.url,
                    discovered_descendant=True,
                    connected=False,
                )
            )

    def list_targets(self) -> dict[str, Any]:
        """List connectable pages without launching Chrome or creating a page."""
        if not self._registry.sessions:
            return {
                "success": True,
                "targets": [],
                "popup_discovery": "unavailable",
            }
        parsed, popup_discovery = self._parsed_discovery()
        allowed = set(self._registry.owned_ids())
        if parsed:
            allowed |= connectable_target_ids(self._registry.owned_ids(), parsed)
        self._record_discovered_descendants(parsed, allowed)
        rows = []
        for target_id in sorted(allowed):
            session = self._registry.get(target_id)
            item = self._discovery_cache.get(target_id)
            if session is None and (item is None or item.type != "page"):
                continue
            if item is not None and item.type != "page" and session is None:
                continue
            opener_id = None
            if session is not None and session.opener_id:
                opener_id = session.opener_id
            elif item is not None:
                opener_id = item.opener_id
            rows.append(
                {
                    "target_id": target_id,
                    "title": session.title
                    if session and session.title
                    else (item.title if item else ""),
                    "url": session.url
                    if session and session.url
                    else (item.url if item else ""),
                    "active": session is not None and session is self._active_session,
                    "connected": bool(session and session.connected),
                    "opener_id": opener_id,
                }
            )
        return {
            "success": True,
            "targets": rows,
            "popup_discovery": popup_discovery,
        }

    def open_target(
        self,
        url: str | None = None,
        activate: bool = True,
        isolated_downloads: bool = False,
    ) -> dict[str, Any]:
        """Create an AgentCrew-owned page. profile is intentionally unsupported."""
        page_url = url or "about:blank"
        previous_active = self._active_session
        created_id = None
        phase = "browser initialization"
        try:
            if self._registry.created_count() >= MAX_CREATED_PAGES:
                return {
                    "success": False,
                    "error": (
                        f"AgentCrew can open at most {MAX_CREATED_PAGES} pages. "
                        "Close a target before opening another."
                    ),
                }
            if type(isolated_downloads) is not bool:
                return {
                    "success": False,
                    "error": "isolated_downloads must be a boolean",
                }
            if isolated_downloads:
                if self._cdp_url is None:
                    self._ensure_browser_for_isolated_open()
                return self._advanced.open_isolated(page_url, activate)
            self._ensure_browser_for_open()
            phase = "page creation"
            tab = self._put_new_page(page_url, encode=True)
            created_id = tab.get("id") if isinstance(tab, dict) else None
            phase = "page attachment"
            session = self._attach_created_page(tab, activate=activate)
            return {
                "success": True,
                "target_id": session.target_id,
                "url": page_url,
                "active": session is self._active_session,
            }
        except Exception:
            logger.error("Browser target open failed")
            if isinstance(created_id, str):
                self._discard_unconnected(created_id)
            if self._active_session is not previous_active:
                self._activate(previous_active)
            if self._cdp_url is None and os.getenv("AGENTCREW_DOCKER") == "true":
                return {
                    "success": False,
                    "error": "Docker browser tools require --browser-cdp-url or AGENTCREW_BROWSER_CDP_URL.",
                }
            return {
                "success": False,
                "error": self._public_browser_error("target open", phase),
            }

    def _ensure_browser_for_open(self) -> None:
        if self._cdp_url is not None:
            self._validate_remote_endpoint()
            return
        if not self._is_initialized:
            self._initialize_chrome("Default")

    def _ensure_browser_for_isolated_open(self) -> None:
        """Launch only an unclaimed local browser, without adopting a default page."""
        if self._cdp_url is not None or os.getenv("AGENTCREW_DOCKER") == "true":
            raise RuntimeError("Download isolation requires an owned local browser")
        manager = self.chrome_manager
        if manager is None:
            raise RuntimeError("Download isolation requires an owned local browser")
        if manager.chrome_process is None:
            thread = manager.chrome_thread
            if (
                self._registry.sessions
                or self._is_initialized
                or self._chrome_interface is not None
                or self._operation_session is not None
                or (thread is not None and thread.is_alive())
            ):
                raise RuntimeError("Local browser ownership could not be established")
            if type(self.debug_port) is not int or not 1 <= self.debug_port <= 65535:
                raise RuntimeError("A local browser port is required")
            for directory in (
                manager._user_data_dir,
                os.path.join(manager._user_data_dir, "Default"),
            ):
                if any(
                    os.path.lexists(os.path.join(directory, name))
                    for name in ("SingletonLock", "SingletonCookie", "SingletonSocket")
                ):
                    raise RuntimeError("Local browser profile is already in use")
            addresses = [(socket.AF_INET, "127.0.0.1")]
            if socket.has_ipv6:
                addresses.append((socket.AF_INET6, "::1"))
            for family, address in addresses:
                with socket.socket(family, socket.SOCK_STREAM) as probe:
                    probe.bind((address, self.debug_port))
            manager.start_chrome_thread("Default")
        self._require_owned_local_browser(manager.chrome_process)

    def _require_owned_local_browser(self, process: Any) -> None:
        """Require a live host process; its transfer connection verifies the PID."""
        if (
            process is None
            or process.poll() is not None
            or type(getattr(process, "pid", None)) is not int
            or process.pid <= 0
            or self.chrome_manager is None
            or self.chrome_manager.chrome_process is not process
        ):
            raise RuntimeError("Local browser ownership could not be established")

    def _discard_unconnected(self, target_id: str) -> None:
        session = self._registry.get(target_id)
        if session is not None and session.connected:
            return
        if session is not None:
            self._disconnect_session(session)
            self._registry.remove(target_id)
        base_url = self._http_base_url()
        if base_url is not None:
            self._request_close(base_url, target_id)
        if self._remote_target_id == target_id:
            self._remote_target_id = (
                self._active_session.target_id
                if self._active_session is not None and self._cdp_url is not None
                else None
            )

    def connect_target(self, target_id: str) -> dict[str, Any]:
        """Make an owned or proved page the active target. Does not navigate."""
        if not isinstance(target_id, str) or not target_id:
            return {"success": False, "error": UNKNOWN_TARGET_ERROR}
        try:
            session = self._registry.get(target_id)
            if session is None:
                if not self._is_connectable_untracked(target_id):
                    return {"success": False, "error": UNKNOWN_TARGET_ERROR}
                session = self._connect_descendant(target_id)
            else:
                self._ensure_session_connected(session)
            self._activate(session)
            return {"success": True, "target_id": session.target_id, "active": True}
        except Exception:
            logger.error("Browser target connect failed")
            return {
                "success": False,
                "error": self._public_browser_error(
                    "target connect", "page attachment"
                ),
            }

    def close_target(self, target_id: str) -> dict[str, Any]:
        """Close one connectable target. Refuses unrelated ids."""
        if not isinstance(target_id, str) or not target_id:
            return {"success": False, "error": UNKNOWN_TARGET_ERROR}
        session = self._registry.get(target_id)
        if session is None:
            if not self._is_connectable_untracked(target_id):
                return {"success": False, "error": UNKNOWN_TARGET_ERROR}
            base_url = self._http_base_url()
            if base_url is None:
                return {"success": False, "error": UNKNOWN_TARGET_ERROR}
            self._visual_frames.pop(target_id, None)
            self._request_close(base_url, target_id)
            return {"success": True, "target_id": target_id}
        context_disposed = False
        try:
            context_disposed = self._advanced.close_target(session) is True
        except Exception:
            logger.warning("Could not finish advanced target cleanup")
        self._visual_frames.pop(target_id, None)
        session.uuid_to_xpath_mapping.clear()
        session.xpath_to_uuid_mapping.clear()
        session.element_references.clear()
        session.document_contexts.clear()
        was_active = session is self._active_session
        self._disconnect_session(session)
        self._registry.remove(target_id)
        base_url = self._http_base_url()
        if base_url is not None and not context_disposed:
            self._request_close(base_url, target_id)
        if was_active:
            replacement = next(reversed(self._registry.sessions.values()), None)
            if replacement is None:
                self._activate(None)
            else:
                try:
                    self._ensure_session_connected(replacement)
                except Exception:
                    logger.warning("Could not activate a remaining browser target")
                self._activate(replacement if replacement.connected else None)
        elif self._remote_target_id == target_id:
            self._remote_target_id = (
                self._active_session.target_id
                if self._active_session is not None
                else None
            )
        return {"success": True, "target_id": target_id}

    def lookup_element_xpath(
        self, element_uuid: str, target_id: str | None = None
    ) -> dict[str, Any]:
        try:
            self._begin_operation(target_id)
            self._ensure_chrome_running()
            reference = self._checked_reference(element_uuid)
            if isinstance(reference, dict):
                return reference
            return {
                "success": True,
                "xpath": reference.xpath,
                "uuid": element_uuid,
                "document_frame_id": reference.document_frame_id,
                "shadow": reference.shadow,
            }
        except Exception:
            return {
                "success": False,
                "error": self._public_browser_error(
                    "element lookup", "document validation"
                ),
            }
        finally:
            self._end_operation()

    def remember_page_content(self, content: str, target_id: str | None = None) -> None:
        registry = getattr(self, "_registry", None)
        active = getattr(self, "_active_session", None)
        if target_id:
            session = registry.get(target_id) if registry is not None else None
            if session is None:
                return
            if session is not active:
                session.last_page_content = content
                return
        self._last_page_content = content
        if active is not None:
            active.last_page_content = content

    def navigate(
        self, url: str, profile: str = "Default", target_id: str | None = None
    ) -> dict[str, Any]:
        """Navigate the selected page without tearing down any browser sessions."""
        phase = "target selection"
        try:
            self._begin_operation(target_id)
            self._invalidate_target_state(document=True)
            phase = "page connection"
            self._ensure_chrome_running(profile)
            self.clear_console_logs()
            phase = "Page.navigate"
            payload = self._cdp_result(
                self.chrome_interface.Page.navigate(url=urllib.parse.unquote(url))
            )
            if payload.get("errorText"):
                return {
                    "success": False,
                    "error": self._public_browser_error("navigation", phase),
                    "profile": profile,
                }
            phase = "current URL lookup"
            current_url = JavaScriptExecutor.get_current_url(self.chrome_interface)
            self._sync_document_identity()
            return {
                "success": True,
                "message": f"Successfully navigated to {url}",
                "current_url": current_url,
                "url": url,
                "profile": profile,
            }
        except Exception:
            logger.error(f"Browser navigation failed during {phase}")
            return {
                "success": False,
                "error": self._public_browser_error("navigation", phase),
                "profile": profile,
            }
        finally:
            self._end_operation()

    def refresh(self, target_id: str | None = None) -> dict[str, Any]:
        """Reload only the selected page, invalidating its coordinate and DOM state."""
        phase = "target selection"
        try:
            self._begin_operation(target_id)
            self._invalidate_target_state(document=True)
            phase = "page connection"
            self._ensure_chrome_running()
            self.clear_console_logs()
            phase = "Page.reload"
            self._cdp_result(self.chrome_interface.Page.reload())
            time.sleep(0.5)
            current_url = JavaScriptExecutor.get_current_url(self.chrome_interface)
            self._sync_document_identity()
            return {
                "success": True,
                "message": "Successfully refreshed the page",
                "current_url": current_url,
            }
        except Exception:
            logger.error(f"Browser refresh failed during {phase}")
            return {
                "success": False,
                "error": self._public_browser_error("refresh", phase),
            }
        finally:
            self._end_operation()

    def click_element(
        self, element_uuid: str, target_id: str | None = None
    ) -> dict[str, Any]:
        """
        Click an element using UUID via Chrome DevTools Protocol.

        This method uses CDP's Input.dispatchMouseEvent to simulate real mouse clicks
        by calculating element coordinates and triggering mousePressed/mouseReleased events.

        Args:
            element_uuid: UUID of the element to click (from browser_get_content)

        Returns:
            dict containing click result
        """
        try:
            self._begin_operation(target_id)
            self._ensure_chrome_running()
            reference = self._checked_reference(element_uuid)
            if isinstance(reference, dict):
                return reference
            return self._click_element_resolved(element_uuid, reference)
        except Exception:
            logger.error("Browser click failed during DOM action")
            return {
                "success": False,
                "error": self._public_browser_error("click", "DOM action"),
                "uuid": element_uuid,
            }
        finally:
            self._end_operation()

    def _click_element_resolved(
        self, element_uuid: str, xpath: ElementReference
    ) -> dict[str, Any]:
        from . import dom_actions

        self._invalidate_target_state()
        result = self._finish_dom_result(
            dom_actions.click(self.chrome_interface, xpath), element_uuid
        )
        return {**result, "xpath": xpath.xpath}

    def scroll_to_element(
        self, element_uuid: str, target_id: str | None = None
    ) -> dict[str, Any]:
        """
        Scroll to bring a specific element into view.

        Args:
            element_uuid: UUID of the element to scroll to

        Returns:
            dict containing scroll result
        """
        try:
            self._begin_operation(target_id)
            self._ensure_chrome_running()
            reference = self._checked_reference(element_uuid)
            if isinstance(reference, dict):
                return reference
            from . import dom_actions

            self._invalidate_target_state()
            return self._finish_dom_result(
                dom_actions.scroll_into_view(self.chrome_interface, reference),
                element_uuid,
            )

        except Exception:
            logger.error("Browser scroll-to-element failed during DOM action")
            return {
                "success": False,
                "error": self._public_browser_error("scroll-to-element", "DOM action"),
                "uuid": element_uuid,
            }
        finally:
            self._end_operation()

    def get_page_content(
        self,
        target_id: str | None = None,
        mode: str = "full",
        *,
        since: str | None = None,
        document_frame_id: str | None = None,
    ) -> dict[str, Any]:
        """Extract full Markdown, interactive controls, or sanitized rendered text."""
        if not isinstance(mode, str) or mode not in {
            "full",
            "interactive",
            "text",
            "changes",
            "accessibility",
        }:
            return {
                "success": False,
                "error": "mode must be full, text, interactive, changes, or accessibility.",
            }
        if (since is not None and (not isinstance(since, str) or not since)) or (
            document_frame_id is not None
            and (not isinstance(document_frame_id, str) or not document_frame_id)
        ):
            return {
                "success": False,
                "error": "since and document_frame_id must be non-empty strings when supplied.",
            }
        if document_frame_id is not None and mode not in {"interactive", "changes"}:
            return {
                "success": False,
                "error": "document_frame_id requires interactive or changes mode.",
            }
        if since is not None and mode not in {"interactive", "changes"}:
            return {
                "success": False,
                "error": "since requires interactive or changes mode.",
            }
        try:
            self._begin_operation(target_id)
            self._ensure_chrome_running()
            document_id = self._sync_document_identity(required=True)
            current_url = JavaScriptExecutor.get_current_url(self.chrome_interface)
            if mode == "accessibility":
                from .accessibility import read_accessibility

                return {
                    "success": True,
                    "content": read_accessibility(self.chrome_interface),
                    "url": current_url,
                }
            if mode in {"interactive", "changes"}:
                from .observations import render_observation

                discovered = self._semantic_rows(
                    document_frame_id, document_id=document_id
                )
                if not discovered["success"]:
                    return discovered
                _, contexts = self._dom_state()
                previous = contexts.snapshots.get(document_frame_id)
                baseline = since
                if (
                    mode == "changes"
                    and baseline is None
                    and isinstance(previous, dict)
                ):
                    baseline = previous.get("snapshot_id")
                observation_rows = discovered["rows"] + (
                    [{"truncated": True}] if discovered.get("truncated") else []
                )
                rendered, snapshot = render_observation(
                    observation_rows,
                    previous,
                    since=baseline,
                    changes=mode == "changes",
                )
                contexts.snapshots[document_frame_id] = snapshot
                self._retain_observed_references(discovered["rows"], document_frame_id)
                content = (
                    rendered
                    + self._frame_inventory_text(discovered["frames"])
                    + self._painted_surface_hint()
                )
                if discovered.get("truncated"):
                    content += (
                        "\nDOM observation truncated at bounded discovery limits."
                    )
                snapshot_id = (
                    snapshot.get("snapshot_id")
                    if isinstance(snapshot, dict)
                    else getattr(snapshot, "snapshot_id", None)
                )
                return {
                    "success": True,
                    "content": content,
                    "url": current_url,
                    "rows": discovered["rows"],
                    "snapshot_id": snapshot_id,
                    "document_frame_id": document_frame_id,
                    "frames": discovered["frames"],
                }
            if mode == "text":
                rendered = element_extractor.extract_visible_text(self.chrome_interface)
                if isinstance(rendered, dict):
                    if not rendered.get("success"):
                        return {
                            "success": False,
                            "error": "Could not extract sanitized visible text.",
                        }
                    rendered = rendered.get("content", "")
                if not isinstance(rendered, str):
                    return {
                        "success": False,
                        "error": "Could not extract sanitized visible text.",
                    }
                return {"success": True, "content": rendered, "url": current_url}
            content = ""
            html_available = False
            if mode == "full":
                filtered = JavaScriptExecutor.filter_hidden_elements(
                    self.chrome_interface
                )
                if isinstance(filtered, dict) and filtered.get("success"):
                    html = filtered.get("html", "")
                else:
                    document = self._cdp_result(
                        self.chrome_interface.DOM.getDocument(depth=1)
                    )
                    root = document.get("root", {})
                    html_node = next(
                        (
                            node
                            for node in root.get("children", [])
                            if node.get("nodeName") == "HTML"
                        ),
                        root,
                    )
                    outer = self._cdp_result(
                        self.chrome_interface.DOM.getOuterHTML(
                            nodeId=html_node["nodeId"]
                        )
                    )
                    html = outer.get("outerHTML", "")
                html_available = bool(html)
                html = filter_hidden_elements(html)
                converted = (
                    convert(
                        html,
                        ConversionOptions(
                            strip_newlines=True,
                            extract_metadata=False,
                            preprocessing=PreprocessingOptions(
                                remove_navigation=False,
                                remove_forms=False,
                                preset="minimal",
                            ),
                        ),
                    ).content
                    if html
                    else ""
                )
                content = remove_duplicate_lines(clean_markdown_images(converted))
            discovered = self._semantic_rows(document_id=document_id)
            if not discovered["success"]:
                return discovered
            rows = discovered["rows"]
            clickable_md, clickable_xpaths = extract_clickable_elements(
                self.chrome_interface,
                self._get_or_create_uuid_for_xpath,
                rows=element_extractor.legacy_semantic_rows(rows, "clickable"),
            )
            input_md, input_xpaths = extract_input_elements(
                self.chrome_interface,
                self._get_or_create_uuid_for_xpath,
                rows=element_extractor.legacy_semantic_rows(rows, "input"),
            )
            scrollable_md, scrollable_xpaths = extract_scrollable_elements(
                self.chrome_interface,
                self._get_or_create_uuid_for_xpath,
                rows=element_extractor.legacy_semantic_rows(rows, "scrollable"),
            )
            self._retain_observed_references(rows)
            surfaces = self._painted_surfaces()
            if (
                mode == "full"
                and not content.strip()
                and not (clickable_xpaths | input_xpaths | scrollable_xpaths)
                and not surfaces
                and not discovered["frames"]
            ):
                return {
                    "success": False,
                    "error": (
                        "Could not convert HTML to markdown"
                        if html_available
                        else "Could not extract HTML content"
                    ),
                }
            content += (
                clickable_md
                + input_md
                + scrollable_md
                + self._painted_surface_hint(surfaces)
                + self._frame_inventory_text(discovered["frames"])
            )
            return {
                "success": True,
                "content": content.encode("utf-8", "ignore").decode("utf-8", "ignore"),
                "url": current_url,
            }
        except Exception:
            logger.error("Browser content extraction failed")
            return {
                "success": False,
                "error": self._public_browser_error(
                    "content extraction", "page extraction"
                ),
            }
        finally:
            self._end_operation()

    def execute_script(
        self,
        script: str,
        await_promise: bool = True,
        target_id: str | None = None,
    ) -> dict[str, Any]:
        try:
            self._begin_operation(target_id)
            self._ensure_chrome_running()
            if self.chrome_interface is None:
                raise RuntimeError("Chrome interface is not initialized")

            self._invalidate_target_state()
            wrapper = f"""(async () => {{
  try {{
    const __value = await (async () => {{
      {script}
    }})();
    const serialize = (value) => {{
      try {{ return JSON.parse(JSON.stringify(value)); }}
      catch {{ return String(value); }}
    }};
    return {{
      success: true,
      result: serialize(__value),
      resultType: Object.prototype.toString.call(__value)
    }};
  }} catch (e) {{
    return {{
      success: false,
      error: String(e),
      stack: e && e.stack ? String(e.stack) : null
    }};
  }}
}})()"""

            result = self.chrome_interface.Runtime.evaluate(
                expression=wrapper,
                returnByValue=True,
                awaitPromise=await_promise,
                timeout=60000,
            )
            value = _runtime_evaluate_value(result)
            if value is None:
                return {"success": False, "error": "No response from script execution"}
            self._sync_document_identity()

            return (
                value if isinstance(value, dict) else {"success": True, "result": value}
            )

        except Exception:
            logger.error("Browser script execution failed")
            return {
                "success": False,
                "error": self._public_browser_error(
                    "script execution", "Runtime.evaluate"
                ),
            }
        finally:
            self._end_operation()

    def get_console_logs(
        self,
        limit: int = 50,
        levels: list[str] | None = None,
        since_last_read: bool = True,
        target_id: str | None = None,
    ) -> dict[str, Any]:
        try:
            self._begin_operation(target_id)
            return self._console_listener.get_logs(
                limit=limit, levels=levels, since_last_read=since_last_read
            )
        except Exception:
            return {
                "success": False,
                "error": self._public_browser_error(
                    "console logs", "target connection"
                ),
            }
        finally:
            self._end_operation()

    def view_browser_network_log(
        self,
        limit=50,
        resource_types=None,
        status_min=None,
        since_last_read=True,
        target_id=None,
    ):
        return self._advanced.network(
            limit, resource_types, status_min, since_last_read, target_id
        )

    def prepare_browser_upload(self, element_uuid, files, target_id=None):
        return self._advanced.prepare_upload(element_uuid, files, target_id)

    def discard_browser_upload(self, operation):
        self._advanced.discard_upload(operation)

    def upload_browser_file(self, operation):
        """Dispatch a host-prepared operation only after handler-owned approval."""
        return self._advanced.upload(operation)

    def inspect_browser_dialog(self, target_id=None):
        return self._advanced.inspect_dialog(target_id)

    def prepare_browser_dialog(
        self, action, dialog_id, prompt_text=None, target_id=None
    ):
        return self._advanced.prepare_dialog(action, dialog_id, prompt_text, target_id)

    def handle_browser_dialog(self, operation):
        """Respond through the listener, never through the blocked page connection."""
        return self._advanced.respond_dialog(operation)

    def manage_browser_downloads(
        self,
        action="list",
        download_id=None,
        timeout_ms=10000,
        target_id=None,
    ):
        return self._advanced.downloads(action, download_id, timeout_ms, target_id)

    def clear_console_logs(self) -> dict[str, Any]:
        return self._console_listener.clear_logs()

    def cleanup(self):
        """Clean up browser resources."""
        try:
            self._reset_browser_state()
        except Exception:
            logger.error("Browser cleanup failed")

    def input_data(
        self,
        element_uuid: str,
        value: str,
        target_id: str | None = None,
        method: str = "fill",
    ) -> dict[str, Any]:
        """Fill or type a field without returning its supplied value."""
        return self._run_dom_action(
            "input_text", element_uuid, target_id, value=value, method=method
        )

    def select_option(
        self, element_uuid: str, value: str, target_id: str | None = None
    ) -> dict[str, Any]:
        """Select an option in the selected page's native control."""
        return self._run_dom_action(
            "select_option", element_uuid, target_id, value=value
        )

    def set_checked(
        self, element_uuid: str, checked: bool, target_id: str | None = None
    ) -> dict[str, Any]:
        """Idempotently set a native checkbox state."""
        return self._run_dom_action(
            "set_checked", element_uuid, target_id, checked=checked
        )

    def scroll(
        self,
        direction: str,
        amount: int = 500,
        element_uuid: str | None = None,
        target_id: str | None = None,
    ) -> dict[str, Any]:
        """Scroll the page or one mapped scrollable element."""
        return self._run_dom_action(
            "scroll", element_uuid, target_id, direction=direction, amount=amount
        )

    def wait_for(
        self,
        condition: str,
        text: str | None = None,
        element_uuid: str | None = None,
        timeout_ms: int = 5000,
        target_id: str | None = None,
    ) -> dict[str, Any]:
        """Wait for a text, URL, or mapped-element condition in one page."""
        if not isinstance(condition, str):
            return {
                "success": False,
                "error": "A supported wait condition is required.",
            }
        text_condition = condition in {"text_visible", "text_hidden", "url_contains"}
        element_condition = condition in {"element_visible", "element_enabled"}
        if (
            not (text_condition or element_condition)
            or (
                text_condition
                and (not isinstance(text, str) or not text or element_uuid is not None)
            )
            or (element_condition and (not element_uuid or text is not None))
        ):
            return {
                "success": False,
                "error": "Use text for text_visible, text_hidden, or url_contains; use element_uuid for element_visible or element_enabled.",
            }
        return self._run_dom_action(
            "wait_for",
            element_uuid,
            target_id,
            condition=condition,
            text=text,
            timeout_ms=timeout_ms,
        )

    def _run_dom_action(
        self, action: str, element_uuid: str | None, target_id: str | None, **kwargs
    ) -> dict[str, Any]:
        """Route a shared DOM operation without changing the active-page aliases."""
        phase = "target selection"
        try:
            self._begin_operation(target_id)
            phase = "page connection"
            self._ensure_chrome_running()
            xpath = None
            if element_uuid is not None:
                xpath = self._checked_reference(element_uuid)
                if isinstance(xpath, dict):
                    return xpath
            if action != "wait_for":
                self._invalidate_target_state()
            phase = "DOM action"
            from . import dom_actions

            if action == "wait_for":
                result = dom_actions.wait_for(
                    self.chrome_interface,
                    kwargs["condition"],
                    kwargs["text"],
                    xpath,
                    kwargs["timeout_ms"],
                )
            else:
                result = getattr(dom_actions, action)(
                    self.chrome_interface, xpath, **kwargs
                )
            if element_uuid is not None:
                result = self._finish_dom_result(result, element_uuid)
            return result
        except Exception:
            logger.error(f"Browser DOM operation failed during {phase}")
            return {
                "success": False,
                "error": self._public_browser_error(action, phase),
            }
        finally:
            self._end_operation()

    def dispatch_key_event(
        self,
        key: str,
        modifiers: list[str] | None = None,
        target_id: str | None = None,
    ) -> dict[str, Any]:
        """
        Dispatch key events using CDP input.dispatchKeyEvent.

        Args:
            key: Key to dispatch (e.g., 'Enter', 'Up', 'Down', 'F1', 'PageUp')
            modifiers: Optional modifiers like 'ctrl', 'alt', 'shift'

        Returns:
            dict containing dispatch result
        """
        if modifiers is None:
            modifiers = []
        try:
            self._begin_operation(target_id)
            self._ensure_chrome_running()

            if self.chrome_interface is None:
                raise RuntimeError("Chrome interface is not initialized")

            self._invalidate_target_state()
            return JavaScriptExecutor.dispatch_key_event(
                self.chrome_interface, key, modifiers
            )

        except Exception:
            logger.error("Browser key dispatch failed")
            return {
                "success": False,
                "error": self._public_browser_error("key dispatch", "Input dispatch"),
            }
        finally:
            self._end_operation()

    def get_elements_by_text(
        self, text: str, target_id: str | None = None
    ) -> dict[str, Any]:
        """Find visible text without form-value reads or unproved UUID aliases."""
        if not isinstance(text, str) or not text.strip() or len(text) > 10000:
            return {
                "success": False,
                "error": "text must be a non-empty bounded string.",
            }
        try:
            self._begin_operation(target_id)
            self._ensure_chrome_running()
            if self.chrome_interface is None:
                raise RuntimeError("Chrome interface is not initialized")

            discovered = self._semantic_rows(text=text)
            if not discovered["success"]:
                return discovered
            rows = [{**row, "xpath": row["mapping_path"]} for row in discovered["rows"]]
            elements_md, elements_found = extract_elements_by_text(
                self.chrome_interface,
                self._get_or_create_uuid_for_xpath,
                text,
                rows=rows,
            )

            return {
                "success": True,
                "content": elements_md,
                "text": text,
                "elements_found": elements_found,
            }

        except Exception:
            return {
                "success": False,
                "error": self._public_browser_error("element search", "DOM extraction"),
                "text": text,
            }
        finally:
            self._end_operation()

    def resolve_action_target(
        self,
        kind: str,
        text: str | None = None,
        target_id: str | None = None,
        *,
        selector: dict[str, Any] | None = None,
        document_frame_id: str | None = None,
    ) -> dict[str, Any]:
        """Resolve a unique value-free semantic candidate; never guess or redirect."""
        from .selectors import resolve_selector, validate_selector

        if not isinstance(kind, str) or kind not in {
            "clickable",
            "input",
            "scrollable",
            "file",
        }:
            return {"success": False, "error": "Unknown resolve kind", "kind": kind}
        if (selector is None) == (text is None):
            return {
                "success": False,
                "error": "Provide exactly one of text or selector.",
            }
        if text is not None and (not isinstance(text, str) or not text.strip()):
            return {"success": False, "error": "text must be a non-empty string."}
        if document_frame_id is not None and (
            not isinstance(document_frame_id, str) or not document_frame_id
        ):
            return {
                "success": False,
                "error": "document_frame_id must be a non-empty string.",
            }
        try:
            if selector is not None:
                validate_selector(selector)
            self._begin_operation(target_id)
            self._ensure_chrome_running()
            discovered = self._semantic_rows(document_frame_id)
            if not discovered["success"]:
                return discovered
            requested_kind = "input" if kind == "file" else kind
            rows = [
                row
                for row in discovered["rows"]
                if requested_kind in row.get("kinds", [])
                and (
                    kind != "file"
                    or (row.get("tagName") == "input" and row.get("type") == "file")
                )
            ]
            if selector is not None:
                selected = resolve_selector(selector, rows)
            else:
                exact = [
                    row
                    for row in rows
                    if any(
                        _label_matches(text, str(row.get(key, "")), exact=True)
                        for key in ("name", "label", "placeholder", "text")
                    )
                ]
                partial = [
                    row
                    for row in rows
                    if any(
                        _label_matches(text, str(row.get(key, "")), exact=False)
                        for key in ("name", "label", "placeholder", "text")
                    )
                ]
                candidates = exact or partial
                selected = (
                    {"success": True, "element": candidates[0]}
                    if len(candidates) == 1
                    else {
                        "success": False,
                        "error": "No unique visible element matches. Use a contextual selector; do not guess.",
                        "candidates": candidates[:5],
                    }
                )
            if not selected.get("success"):
                return {**selected, "kind": kind}
            row = selected["element"]
            reference = self._checked_reference(row["uuid"])
            if isinstance(reference, dict):
                return reference
            return {
                "success": True,
                "uuid": row["uuid"],
                "kind": kind,
                "document_frame_id": row.get("document_frame_id"),
                "text": row.get("name") or row.get("text", ""),
            }
        except ValueError as exc:
            return {"success": False, "error": str(exc), "kind": kind}
        except Exception:
            return {
                "success": False,
                "error": self._public_browser_error(
                    "element resolution", "DOM extraction"
                ),
                "kind": kind,
            }
        finally:
            self._end_operation()

    def resolve_file_input(
        self, element_uuid: str, target_id: str | None = None
    ) -> dict[str, Any]:
        """Checked native backend-node resolution only; file transfer is external."""
        return self._run_dom_action("resolve_file_input", element_uuid, target_id)

    @contextmanager
    def checked_file_input(self, element_uuid: str, target_id: str | None = None):
        """Pin target and native node after approval, only for synchronous dispatch.

        Do not await approval or retain the yielded reference beyond this context.
        File policy, approval consumption, and DOM.setFileInputFiles remain the
        integrator's responsibility. Identity failures raise a safe ValueError.
        """
        from . import dom_actions

        begun = False
        try:
            self._begin_operation(target_id)
            begun = True
            self._ensure_chrome_running()
            reference = self._checked_reference(element_uuid)
            error = reference.get("error") if isinstance(reference, dict) else None
            if error:
                raise ValueError(error)
            self._invalidate_target_state()
            with dom_actions.checked_file_input(
                self.chrome_interface, reference
            ) as node:
                yield CheckedFileInput(
                    interface=self.chrome_interface,
                    target_id=self._visual_target_key(target_id),
                    document_id=reference.document_id,
                    backend_node_id=node["backend_node_id"],
                    multiple=node["multiple"],
                    accept=node["accept"],
                    uuid=element_uuid,
                    document_frame_id=reference.document_frame_id,
                )
        except dom_actions._Refusal as exc:
            raise ValueError(dom_actions._ERRORS[exc.code]) from None
        finally:
            if begun:
                self._end_operation()

    def wait_until_ready(
        self,
        target_id: str | None = None,
        timeout_seconds: int = 5,
    ) -> dict[str, Any]:
        """Poll document.readyState until complete or timeout. Timeout is not a failure."""
        try:
            self._begin_operation(target_id)
            self._ensure_chrome_running()
            if self.chrome_interface is None:
                return {"success": True, "ready": "timeout"}
            deadline = time.monotonic() + timeout_seconds
            while True:
                state = None
                try:
                    evaluated = self.chrome_interface.Runtime.evaluate(
                        expression="document.readyState",
                        returnByValue=True,
                    )
                    state = _runtime_evaluate_value(evaluated)
                except Exception:
                    logger.warning("Browser ready-state poll failed")
                if state == "complete":
                    return {"success": True, "ready": "complete"}
                if time.monotonic() >= deadline:
                    return {"success": True, "ready": "timeout"}
                time.sleep(0.2)
        except Exception:
            logger.warning("Browser ready-state wait failed")
            return {"success": True, "ready": "timeout"}
        finally:
            self._end_operation()

    def get_visual_context(
        self,
        target_id: str | None = None,
        x: float | None = None,
        y: float | None = None,
        width: float | None = None,
        height: float | None = None,
    ) -> dict[str, Any]:
        """Capture a clean annotated screenshot and store its coordinate frame.

        Normalized coordinates in the returned image map to this frame, not to
        raw screenshot pixels. DOM element boxes are not drawn.
        """
        try:
            validate_zoom(x, y, width, height)
            self._begin_operation(target_id)
            self._invalidate_target_state(target_id=target_id)
            self._ensure_chrome_running()
            if self.chrome_interface is None:
                raise RuntimeError("Chrome interface is not initialized")

            state = self._read_frame_state()
            viewport_width, viewport_height = state[:2]
            device_pixel_ratio = self._device_pixel_ratio()
            zoom_values = (x, y, width, height)
            clip = None
            origin_x = 0.0
            origin_y = 0.0
            frame_width = viewport_width
            frame_height = viewport_height
            if all(value is not None for value in zoom_values):
                origin_x, origin_y, frame_width, frame_height, scale = zoom_clip(
                    viewport_width,
                    viewport_height,
                    x,
                    y,
                    width,
                    height,
                )
                clip = {
                    "x": origin_x + state[2],
                    "y": origin_y + state[3],
                    "width": frame_width,
                    "height": frame_height,
                    "scale": scale,
                }

            raw = self._capture_png(clip)
            annotated, image_width, image_height = annotate_grid(raw)
            data_uri = optimize_image_data_uri(
                "data:image/png;base64," + base64.b64encode(annotated).decode("ascii")
            )
            shown_width, shown_height = self._data_uri_image_size(
                data_uri, (image_width, image_height)
            )
            frame = VisualFrame(
                frame_id=uuid.uuid4().hex[:12],
                origin_x=origin_x,
                origin_y=origin_y,
                width=frame_width,
                height=frame_height,
                viewport_width=viewport_width,
                viewport_height=viewport_height,
                scroll_x=state[2],
                scroll_y=state[3],
                document_id=state[4],
                visual_viewport=state[5],
            )
            self._assert_frame_current(frame)
            self._visual_frames[self._visual_target_key(target_id)] = frame
            surfaces = self._painted_surfaces()
            return {
                "success": True,
                "frame_id": frame.frame_id,
                "text": self._visual_context_text(
                    frame,
                    shown_width,
                    shown_height,
                    device_pixel_ratio,
                    surfaces,
                ),
                "screenshot": visual_image_part(data_uri),
                "surfaces": surfaces,
            }
        except VisualCoordinateError as exc:
            return {"success": False, "error": str(exc)}
        except Exception:
            logger.error(self._public_browser_error("visual context", "frame capture"))
            return {
                "success": False,
                "error": self._public_browser_error("visual context", "frame capture"),
            }
        finally:
            self._end_operation()

    def perform_visual_action(
        self,
        action: str,
        frame_id: str | None = None,
        target_id: str | None = None,
        x: float | None = None,
        y: float | None = None,
        grid_cell: str | None = None,
        to_x: float | None = None,
        to_y: float | None = None,
        to_grid_cell: str | None = None,
        delta_x: float | None = None,
        delta_y: float | None = None,
        text: str | None = None,
    ) -> dict[str, Any]:
        """Dispatch a mouse or typing action using the latest visual frame."""
        input_started = False
        try:
            validate_visual_action(
                action,
                x=x,
                y=y,
                grid_cell=grid_cell,
                to_x=to_x,
                to_y=to_y,
                to_grid_cell=to_grid_cell,
                delta_x=delta_x,
                delta_y=delta_y,
                text=text,
            )
            self._begin_operation(target_id)
            self._ensure_chrome_running()
            if self.chrome_interface is None:
                raise RuntimeError("Chrome interface is not initialized")
            frame = self._require_visual_frame(target_id, frame_id)
            point = resolve_optional_point(x=x, y=y, grid_cell=grid_cell)
            end = resolve_optional_point(x=to_x, y=to_y, grid_cell=to_grid_cell)
            css_point = self._css_point(frame, point) if point else None
            css_end = self._css_point(frame, end) if end else None

            if action in {"scroll", "drag"}:
                self._invalidate_target_state()
            input_started = True
            if action in {"click", "double_click", "right_click", "hover", "scroll"}:
                if css_point is None:
                    raise VisualCoordinateError(
                        "This action requires x and y, or a grid_cell."
                    )
                self._dispatch_visual_point(action, css_point, delta_x, delta_y)
            elif action == "drag":
                if css_point is None or css_end is None:
                    raise VisualCoordinateError(
                        "drag requires a start point and an end point."
                    )
                self._dispatch_drag(css_point, css_end)
            elif action == "type_text":
                if text is None or text == "":
                    raise VisualCoordinateError("type_text requires text.")
                if css_point is not None:
                    self._dispatch_click(css_point)
                    self._assert_frame_current(frame)
                self._cdp_result(self.chrome_interface.Input.insertText(text=text))
            else:
                raise VisualCoordinateError(
                    "Invalid visual action. Supported actions: click, double_click, "
                    "right_click, hover, drag, scroll, type_text."
                )

            confirmation = None
            confirmation_error = None
            confirm_point = None if action == "hover" else (css_end or css_point)
            if action in {"scroll", "drag"}:
                confirmation_error = (
                    "The page may have moved. Call get_browser_visual_context again."
                )
            else:
                try:
                    self._assert_frame_current(frame)
                except Exception:
                    self._invalidate_target_state()
                    confirmation_error = (
                        "Page state changed. Call get_browser_visual_context again."
                    )
                else:
                    if confirm_point is not None:
                        try:
                            confirmation = self._confirmation_image(
                                frame, confirm_point
                            )
                        except Exception:
                            confirmation_error = "Confirmation unavailable. The action was dispatched; do not repeat it solely to obtain a crop."
                            logger.warning("Visual confirmation capture unavailable")
                        try:
                            self._assert_frame_current(frame)
                        except Exception:
                            confirmation = None
                            self._invalidate_target_state()
                            confirmation_error = "Page state changed during confirmation. Call get_browser_visual_context again."

            return {
                "success": True,
                "message": "Visual action completed",
                "frame_id": frame.frame_id,
                "text": self._visual_action_text(
                    action,
                    frame,
                    point,
                    end,
                    css_point,
                    css_end,
                    confirmation_error,
                ),
                "confirmation": confirmation,
                "confirmation_error": confirmation_error,
            }
        except VisualCoordinateError as exc:
            if input_started:
                self._invalidate_target_state()
            return {"success": False, "error": str(exc)}
        except Exception:
            if input_started:
                self._invalidate_target_state()
            logger.error(self._public_browser_error("visual action", "input dispatch"))
            return {
                "success": False,
                "error": self._public_browser_error("visual action", "input dispatch"),
            }
        finally:
            self._end_operation()

    def _visual_target_key(self, target_id: str | None) -> str:
        if target_id:
            return target_id
        active = self._operation_session or self._active_session
        active_id = getattr(active, "target_id", None)
        return active_id or "active"

    def _require_visual_frame(
        self, target_id: str | None, frame_id: str | None
    ) -> VisualFrame:
        if not frame_id:
            raise VisualCoordinateError(
                "frame_id is required. Call get_browser_visual_context and use "
                "the returned frame_id."
            )
        frame = self._visual_frames.get(self._visual_target_key(target_id))
        if frame is None or frame.frame_id != frame_id:
            raise VisualCoordinateError(
                "Visual frame is missing or stale. Call get_browser_visual_context "
                "again."
            )
        try:
            self._assert_frame_current(frame)
        except Exception:
            self._invalidate_target_state()
            raise VisualCoordinateError(
                "Visual frame is stale or unverifiable. Call get_browser_visual_context again."
            ) from None
        return frame

    def _read_frame_state(
        self,
    ) -> tuple[float, float, float, float, int, tuple[float, ...]]:
        payload = self._cdp_result(self.chrome_interface.Page.getLayoutMetrics())
        css = payload.get("cssLayoutViewport") or payload.get("layoutViewport") or {}
        visual = payload.get("cssVisualViewport") or payload.get("visualViewport") or {}
        values = tuple(
            float(css.get(key, 0))
            for key in ("clientWidth", "clientHeight", "pageX", "pageY")
        )
        visual_state = tuple(
            float(visual.get(key, default))
            for key, default in (
                ("offsetX", 0),
                ("offsetY", 0),
                ("pageX", values[2]),
                ("pageY", values[3]),
                ("clientWidth", values[0]),
                ("clientHeight", values[1]),
                ("scale", 1),
            )
        )
        if (
            values[0] <= 0
            or values[1] <= 0
            or not all(math.isfinite(value) for value in values + visual_state)
        ):
            raise RuntimeError("Could not verify CSS viewport state")
        identity = self._sync_document_identity(required=True)
        return (*values, identity, visual_state)

    def _assert_frame_current(self, frame: VisualFrame) -> None:
        state = self._read_frame_state()
        expected = (
            frame.viewport_width,
            frame.viewport_height,
            frame.scroll_x,
            frame.scroll_y,
            frame.document_id,
            frame.visual_viewport,
        )
        if state != expected:
            raise VisualCoordinateError(
                "Visual frame is stale. Call get_browser_visual_context again."
            )

    def _css_point(
        self, frame: VisualFrame, point: tuple[int, int]
    ) -> tuple[float, float]:
        css_x, css_y = norm_to_css(frame, point[0], point[1])
        assert_inside_frame(frame, css_x, css_y)
        return clamp_to_viewport(
            css_x, css_y, frame.viewport_width, frame.viewport_height
        )

    def _dispatch_visual_point(
        self,
        action: str,
        point: tuple[float, float],
        delta_x: float | None,
        delta_y: float | None,
    ) -> None:
        if action == "click":
            self._dispatch_click(point)
        elif action == "double_click":
            self._dispatch_click(point, click_count=1)
            time.sleep(0.05)
            self._dispatch_click(point, click_count=2)
        elif action == "right_click":
            self._dispatch_click(point, button="right")
        elif action == "hover":
            self._dispatch_mouse("mouseMoved", point[0], point[1])
        elif action == "scroll":
            wheel_x = 0.0 if delta_x is None else float(delta_x)
            wheel_y = -240.0 if delta_y is None else float(delta_y)
            self._dispatch_mouse(
                "mouseWheel",
                point[0],
                point[1],
                delta_x=wheel_x,
                delta_y=wheel_y,
            )
        time.sleep(0.2)

    def _dispatch_click(
        self,
        point: tuple[float, float],
        button: str = "left",
        click_count: int = 1,
    ) -> None:
        self._dispatch_mouse("mouseMoved", point[0], point[1])
        time.sleep(0.05)
        self._dispatch_mouse(
            "mousePressed",
            point[0],
            point[1],
            button=button,
            click_count=click_count,
        )
        time.sleep(0.05)
        self._dispatch_mouse(
            "mouseReleased",
            point[0],
            point[1],
            button=button,
            click_count=click_count,
        )

    def _dispatch_drag(
        self, start: tuple[float, float], end: tuple[float, float]
    ) -> None:
        self._dispatch_mouse("mouseMoved", start[0], start[1])
        time.sleep(0.05)
        self._dispatch_mouse(
            "mousePressed", start[0], start[1], button="left", click_count=1
        )
        steps = 5
        for index in range(1, steps + 1):
            moved_x = start[0] + (end[0] - start[0]) * index / steps
            moved_y = start[1] + (end[1] - start[1]) * index / steps
            time.sleep(0.02)
            self._dispatch_mouse(
                "mouseMoved", moved_x, moved_y, button="left", click_count=1
            )
        time.sleep(0.05)
        self._dispatch_mouse(
            "mouseReleased", end[0], end[1], button="left", click_count=1
        )
        time.sleep(0.2)

    def _dispatch_mouse(
        self,
        event_type: str,
        x: float,
        y: float,
        button: str = "none",
        click_count: int = 0,
        delta_x: float = 0,
        delta_y: float = 0,
    ) -> None:
        if self.chrome_interface is None:
            raise RuntimeError("Chrome interface is not initialized")
        payload: dict[str, Any] = {
            "type": event_type,
            "x": x,
            "y": y,
            "button": button,
            "clickCount": click_count,
        }
        if event_type == "mouseWheel":
            payload["deltaX"] = delta_x
            payload["deltaY"] = delta_y
        self._cdp_result(self.chrome_interface.Input.dispatchMouseEvent(**payload))

    def _read_viewport_metrics(self) -> tuple[float, float, float | None]:
        state = self._read_frame_state()
        return state[0], state[1], self._device_pixel_ratio()

    def _device_pixel_ratio(self) -> float | None:
        if self.chrome_interface is None:
            return None
        try:
            measured = JavaScriptExecutor.execute_and_parse_result(
                self.chrome_interface, "window.devicePixelRatio"
            )
        except Exception:
            return None
        if (
            isinstance(measured, (int, float))
            and not isinstance(measured, bool)
            and measured > 0
        ):
            return float(measured)
        return None

    def _capture_png(self, clip: dict[str, Any] | None = None) -> bytes:
        """Capture a clean screenshot. Does not draw DOM element boxes."""
        if self.chrome_interface is None:
            raise RuntimeError("Chrome interface is not initialized")
        params: dict[str, Any] = {
            "format": "png",
            "fromSurface": True,
            "captureBeyondViewport": False,
        }
        if clip is not None:
            params["clip"] = clip
        result = self.chrome_interface.Page.captureScreenshot(**params)
        data = self._cdp_result(result).get("data", "")
        if not isinstance(data, str) or not data:
            raise RuntimeError("No screenshot data received")
        return base64.b64decode(data)

    def _confirmation_image(
        self, frame: VisualFrame, point: tuple[float, float]
    ) -> dict[str, Any]:
        crop_width = min(160.0, frame.viewport_width)
        crop_height = min(120.0, frame.viewport_height)
        clip_x = min(
            max(point[0] - crop_width / 2, 0.0),
            max(frame.viewport_width - crop_width, 0.0),
        )
        clip_y = min(
            max(point[1] - crop_height / 2, 0.0),
            max(frame.viewport_height - crop_height, 0.0),
        )
        raw = self._capture_png(
            {
                "x": clip_x + frame.scroll_x,
                "y": clip_y + frame.scroll_y,
                "width": crop_width,
                "height": crop_height,
                "scale": 1,
            }
        )
        shown_width, shown_height = image_size(raw)
        mark_x = (point[0] - clip_x) / crop_width * shown_width
        mark_y = (point[1] - clip_y) / crop_height * shown_height
        marked = draw_crosshair(raw, mark_x, mark_y)
        data_uri = optimize_image_data_uri(
            "data:image/png;base64," + base64.b64encode(marked).decode("ascii")
        )
        return visual_image_part(data_uri)

    def _painted_surfaces(self) -> list[dict[str, Any]]:
        if self.chrome_interface is None:
            return []
        try:
            result = JavaScriptExecutor.detect_painted_surfaces(self.chrome_interface)
        except Exception:
            logger.warning("Painted surface detection skipped")
            return []
        if not isinstance(result, dict) or not result.get("success"):
            return []
        surfaces = result.get("surfaces") or []
        return [item for item in surfaces if isinstance(item, dict)]

    def _painted_surface_hint(
        self, surfaces: list[dict[str, Any]] | None = None
    ) -> str:
        if surfaces is None:
            surfaces = self._painted_surfaces()
        notable = [
            surface for surface in surfaces if surface.get("few_interactive_controls")
        ]
        if not notable:
            return ""
        lines = [
            "",
            (
                "Painted surface detected. DOM UUIDs will not reach cells or drawn "
                "widgets inside it."
            ),
            "Call get_browser_visual_context, then perform_browser_visual_action.",
            "Keep UUID tools for real controls outside that surface.",
        ]
        lines.extend(self._format_surface(surface) for surface in notable)
        return "\n".join(lines)

    def _visual_context_text(
        self,
        frame: VisualFrame,
        image_width: int,
        image_height: int,
        device_pixel_ratio: float | None,
        surfaces: list[dict[str, Any]],
    ) -> str:
        lines = [
            (
                "Visual frame ready. Coordinates are integers 0-1000 of this image, "
                "or grid cells R1C1 through R10C10."
            ),
            "(0,0) is the top-left of this frame. Do not send CSS pixels.",
            f"frame_id={frame.frame_id}",
            (
                "css_frame="
                f"origin=({frame.origin_x:.1f},{frame.origin_y:.1f}) "
                f"size={frame.width:.1f}x{frame.height:.1f}"
            ),
            (f"css_viewport={frame.viewport_width:.1f}x{frame.viewport_height:.1f}"),
            f"image_px={image_width}x{image_height}",
        ]
        if device_pixel_ratio is not None:
            lines.append(f"device_pixel_ratio={device_pixel_ratio:.2f}")
        lines.append(
            "Grid lines divide this image into 10 by 10 cells. "
            "R4C7 means row 4, column 7, counted from the top-left."
        )
        lines.append(
            "Pass this frame_id to perform_browser_visual_action. "
            "A confirmation crop is not a new coordinate frame."
        )
        if surfaces:
            lines.append("painted_surfaces:")
            lines.extend(self._format_surface(surface) for surface in surfaces)
        else:
            lines.append("painted_surfaces=none")
        return "\n".join(lines)

    def _visual_action_text(
        self,
        action: str,
        frame: VisualFrame,
        point: tuple[int, int] | None,
        end: tuple[int, int] | None,
        css_point: tuple[float, float] | None,
        css_end: tuple[float, float] | None,
        confirmation_error: str | None,
    ) -> str:
        lines = [
            f"Visual action completed. action={action}",
            f"frame_id={frame.frame_id}",
        ]
        if point is not None:
            lines.append(f"normalized=({point[0]},{point[1]})")
        if css_point is not None:
            lines.append(f"css=({css_point[0]:.1f},{css_point[1]:.1f})")
        if end is not None:
            lines.append(f"end_normalized=({end[0]},{end[1]})")
        if css_end is not None:
            lines.append(f"end_css=({css_end[0]:.1f},{css_end[1]:.1f})")
        lines.append(
            "Confirmation crop is evidence only. It is not a new coordinate frame. "
            "Reuse this frame_id only while page state is unchanged; otherwise "
            "call get_browser_visual_context again."
        )
        if confirmation_error:
            lines.append(f"confirmation_error={confirmation_error}")
        return "\n".join(lines)

    @staticmethod
    def _format_surface(surface: dict[str, Any]) -> str:
        bounds = surface.get("bounds") or {}
        return (
            "canvas "
            f"x={float(bounds.get('x') or 0):.0f} "
            f"y={float(bounds.get('y') or 0):.0f} "
            f"width={float(bounds.get('width') or 0):.0f} "
            f"height={float(bounds.get('height') or 0):.0f} "
            f"area_ratio={float(surface.get('area_ratio') or 0):.2f} "
            "interactive_centers_inside="
            f"{surface.get('interactive_centers_inside', 0)}"
        )

    @staticmethod
    def _cdp_result(result: Any) -> dict[str, Any]:
        return _cdp_payload(result)

    @staticmethod
    def _data_uri_image_size(
        data_uri: str, fallback: tuple[int, int]
    ) -> tuple[int, int]:
        try:
            _, encoded = data_uri.split(",", 1)
            return image_size(base64.b64decode(encoded))
        except Exception:
            return fallback

    def capture_screenshot(
        self,
        format: str = "png",
        quality: int | None = None,
        clip: dict[str, Any] | None = None,
        from_surface: bool = True,
        capture_beyond_viewport: bool = False,
        target_id: str | None = None,
    ) -> dict[str, Any]:
        """
        Capture a screenshot of the current page with colored boxes and UUID labels drawn over identified elements.

        Args:
            format: Image format ("png", "jpeg", or "webp"). Defaults to "png"
            quality: Compression quality from 0-100 (jpeg only). Optional
            clip: Optional region to capture. dict with x, y, width, height keys
            from_surface: Capture from surface rather than view. Defaults to True
            capture_beyond_viewport: Capture beyond viewport. Defaults to False

        Returns:
            dict containing the screenshot as base64 image data in the specified format
        """
        overlay_attempted = False
        phase = "target selection"
        try:
            self._begin_operation(target_id)
            phase = "page connection"
            self._ensure_chrome_running()

            if self.chrome_interface is None:
                raise RuntimeError("Chrome interface is not initialized")

            phase = "document identity check"
            self._sync_document_identity(required=True)
            if self.uuid_to_xpath_mapping:
                phase = "element annotation"
                overlay_attempted = True
                references, contexts = self._dom_state()
                annotation_refs = {
                    element_uuid: reference.locator
                    for element_uuid, reference in references.by_uuid.items()
                    if element_uuid in self.uuid_to_xpath_mapping
                }
                draw_result = JavaScriptExecutor.draw_element_boxes(
                    self.chrome_interface,
                    annotation_refs,
                    context_id=contexts.execution_context_id,
                )
                if draw_result.get("success"):
                    logger.info(
                        f"Drew {draw_result.get('count', 0)} element boxes for screenshot"
                    )
                else:
                    logger.warning("Could not draw screenshot element boxes")

            # Prepare parameters for screenshot capture
            screenshot_params = {
                "format": format,
                "fromSurface": from_surface,
                "captureBeyondViewport": capture_beyond_viewport,
            }

            # Add quality parameter only for jpeg format
            if format == "jpeg" and quality is not None:
                screenshot_params["quality"] = quality

            # Add clip parameter if provided
            if clip is not None:
                screenshot_params["clip"] = clip

            # Capture the screenshot
            phase = "Page.captureScreenshot"
            result = self.chrome_interface.Page.captureScreenshot(**screenshot_params)
            if result is None or (
                isinstance(result, tuple)
                and len(result) == 2
                and result[0] is None
                and isinstance(result[1], list)
            ):
                phase = "Page.captureScreenshot (no matched CDP response)"

            screenshot_data = self._cdp_result(result).get("data", "")

            if not screenshot_data:
                return {"success": False, "error": "No screenshot data received"}

            mime_type_map = {
                "png": "image/png",
                "jpeg": "image/jpeg",
                "webp": "image/webp",
            }
            mime_type = mime_type_map.get(format, "image/png")

            phase = "current URL lookup"
            current_url = JavaScriptExecutor.get_current_url(self.chrome_interface)

            phase = "image optimization"
            data_uri = optimize_image_data_uri(
                f"data:{mime_type};base64,{screenshot_data}"
            )

            return {
                "success": True,
                "message": f"Successfully captured screenshot in {format} format",
                "screenshot": {
                    "type": "image_url",
                    "image_url": {"url": data_uri},
                },
                "format": format,
                "url": current_url,
            }

        except Exception:
            logger.error(f"Browser screenshot capture failed during {phase}")
            error = f"Browser screenshot capture failed during {phase}."
            if phase == "Page.captureScreenshot (no matched CDP response)":
                error += (
                    " Page content may still be available. Hidden pages may not "
                    "produce screenshot frames within the command timeout; this "
                    "does not establish a browser connection failure. "
                    "No tab activation was requested and the capture was not retried."
                )
            return {"success": False, "error": error}
        finally:
            try:
                if overlay_attempted:
                    try:
                        remove_result = JavaScriptExecutor.remove_element_boxes(
                            self.chrome_interface
                        )
                        if not remove_result.get("success"):
                            logger.warning("Could not remove screenshot element boxes")
                    except Exception:
                        logger.warning("Could not remove screenshot element boxes")
            finally:
                self._end_operation()

    def __del__(self):
        """Cleanup when service is destroyed."""
        try:
            self.cleanup()
        except Exception:  # noqa: S110
            pass
