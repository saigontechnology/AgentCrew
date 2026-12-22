"""Opt-in local downloads in newly created, private CDP BrowserContexts.

No default/attached context, cookies, browser process or personal profile is owned
here. One dedicated browser websocket owns contexts with disposeOnDetach. Each
page gets an explicit flattened Target session for confirmed frame attribution.
Browser-global events with unknown frames/GUIDs are discarded, never exposed.
Only locally verified GUID-named completions expose a path. Completed files are
retained after close; incomplete/unknown files in our private directories are not.
"""

from __future__ import annotations

import json
import math
import os
import re
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit
from uuid import UUID

import requests
import websocket
from loguru import logger

from .file_transfers import (
    FileIdentity,
    TransferError,
    _directory_identity,
    _file_identity,
    _open_directory,
    _open_regular,
    _private_directory,
    _remove_private_directory,
    _require_local,
)

_COMMAND_TIMEOUT = 5.0
_MAX_WAIT = 30.0
_MAX_FRAMES = 256
_MAX_PENDING_SESSIONS = 8
_TERMINAL = {"completed", "canceled", "failed"}
_IDENTIFIER = re.compile(r"[A-Za-z0-9_-]{1,128}\Z")


def _identifier(value: Any) -> str:
    if not isinstance(value, str) or not _IDENTIFIER.fullmatch(value):
        raise TransferError("Download isolation could not be confirmed")
    return value


def _guid(value: Any) -> str | None:
    if not isinstance(value, str) or len(value) != 36:
        return None
    try:
        return value if str(UUID(value)) == value else None
    except ValueError:
        return None


class _LocalCDPConnection:
    """Small request/event router using the project's existing websocket client."""

    def __init__(
        self,
        port: int,
        on_event: Callable[[dict[str, Any]], None],
        on_disconnect: Callable[[], None],
    ) -> None:
        self._on_event = on_event
        self._on_disconnect = on_disconnect
        self._lock = threading.Lock()
        self._send_lock = threading.Lock()
        self._pending: dict[int, dict[str, Any]] = {}
        self._sequence = 0
        self._closed = False
        self._socket: Any = None
        self._thread: threading.Thread | None = None
        try:
            response = requests.get(
                f"http://127.0.0.1:{port}/json/version",
                timeout=_COMMAND_TIMEOUT,
                allow_redirects=False,
                proxies={"http": "", "https": ""},
            )
            if response.status_code != 200:
                raise TransferError("Local browser CDP is unavailable")
            data = response.json()
            address = (
                data.get("webSocketDebuggerUrl") if isinstance(data, dict) else None
            )
            parsed = urlsplit(address if isinstance(address, str) else "")
            if (
                parsed.scheme != "ws"
                or parsed.hostname not in {"localhost", "127.0.0.1", "::1"}
                or parsed.port != port
                or parsed.username is not None
                or parsed.password is not None
                or parsed.query
                or parsed.fragment
                or not re.fullmatch(r"/devtools/browser/[A-Za-z0-9_-]+", parsed.path)
            ):
                raise TransferError(
                    "A dedicated local browser CDP connection is required"
                )
            self._socket = websocket.create_connection(
                address,
                timeout=_COMMAND_TIMEOUT,
                suppress_origin=True,
                http_no_proxy=["*"],
            )
            self._socket.settimeout(0.2)
            self._thread = threading.Thread(
                target=self._read, name="isolated-browser-downloads", daemon=True
            )
            self._thread.start()
        except Exception:
            self.close()
            raise TransferError(
                "Local browser download isolation is unavailable"
            ) from None

    def command(
        self,
        method: str,
        params: dict[str, Any] | None = None,
        session_id: str | None = None,
    ) -> dict[str, Any]:
        with self._lock:
            if self._closed or len(self._pending) >= 16:
                raise TransferError("Download isolation connection is unavailable")
            self._sequence += 1
            sequence = self._sequence
            pending: dict[str, Any] = {"ready": threading.Event()}
            self._pending[sequence] = pending
        message: dict[str, Any] = {
            "id": sequence,
            "method": method,
            "params": params or {},
        }
        if session_id is not None:
            message["sessionId"] = session_id
        try:
            with self._send_lock:
                self._socket.send(json.dumps(message))
            if not pending["ready"].wait(_COMMAND_TIMEOUT):
                self._fail()
                raise TransferError("Download isolation command timed out")
            result = pending.get("response", {})
            if "error" in result or not isinstance(result.get("result"), dict):
                raise TransferError("Download isolation command failed")
            return result["result"]
        except TransferError:
            raise
        except Exception:
            self._fail()
            raise TransferError("Download isolation connection failed") from None
        finally:
            with self._lock:
                self._pending.pop(sequence, None)

    def _read(self) -> None:
        try:
            while True:
                with self._lock:
                    if self._closed:
                        return
                try:
                    raw = self._socket.recv()
                except (TimeoutError, websocket.WebSocketTimeoutException):
                    continue
                if not raw or len(raw) > 2 * 1024 * 1024:
                    break
                message = json.loads(raw)
                if not isinstance(message, dict):
                    break
                if "id" in message:
                    with self._lock:
                        pending = self._pending.get(message["id"])
                        if pending is not None:
                            pending["response"] = message
                            pending["ready"].set()
                else:
                    self._on_event(message)
        except Exception:
            self._fail()
        finally:
            self._fail()

    def _fail(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            for pending in self._pending.values():
                pending["ready"].set()
        try:
            if self._socket is not None:
                self._socket.close()
        except Exception:
            return
        finally:
            self._on_disconnect()

    def close(self) -> None:
        self._fail()
        if self._thread is not None and self._thread is not threading.current_thread():
            self._thread.join(timeout=1)


@dataclass
class _Page:
    target_id: str
    context_id: str
    directory: Path
    directory_fd: int
    directory_identity: tuple[int, int]
    session_id: str = ""
    frames: dict[str, str | None] = field(default_factory=dict)
    active: bool = True
    disposed: bool = False


@dataclass
class _Download:
    download_id: str
    target_id: str
    state: str = "in_progress"
    received_bytes: int = 0
    total_bytes: int = 0
    identity: FileIdentity | None = None
    error: str = ""


class IsolatedDownloadManager:
    """Lazy local isolation with target-scoped, bounded download state.

    open_target is called only for open_browser_target(isolated_downloads=true).
    Attach the returned owned target to the normal page service; never adopt an
    existing page into this manager. close_target must run before normal target
    removal. close disconnects only this manager and disposes only its contexts.
    A connection failure closes those contexts via disposeOnDetach and makes all
    active transfers terminal. A full registry/frame overflow also fails closed.
    The host pins a live process reference, not a caller-supplied PID. Every
    private-context creation verifies that PID on this manager's own connection.
    checked_target uses the same verified connection for temporary upload sessions
    without enabling downloads or changing the target's browser context.
    Historical target/download records stay bounded for this manager's lifetime;
    closing a target does not erase its verified download history or free its slot.
    """

    def __init__(
        self,
        debug_port: int = 9222,
        *,
        remote: bool = False,
        owned_process: Any = None,
        current_process: Callable[[], Any] | None = None,
        max_targets: int = 8,
        max_downloads: int = 128,
    ) -> None:
        _require_local(remote)
        if type(debug_port) is not int or not 1 <= debug_port <= 65535:
            raise TransferError("A local browser port is required")
        if any(
            type(value) is not int or value < 1
            for value in (max_targets, max_downloads)
        ):
            raise TransferError("Positive download registry limits are required")
        self.debug_port = debug_port
        self._owned_process = owned_process
        self._current_process = current_process
        self._max_targets = min(max_targets, 8)
        self._max_downloads = min(max_downloads, 128)
        self._pages: dict[str, _Page] = {}
        self._pending_pages: list[_Page] = []
        self._pending_sessions: dict[str, _LocalCDPConnection] = {}
        self._downloads: dict[str, _Download] = {}
        self._connection: _LocalCDPConnection | None = None
        self._condition = threading.Condition(threading.RLock())
        self._operations = threading.RLock()
        self._closed = False
        self._disconnected = False

    def _require_owned_process(self) -> None:
        process = self._owned_process
        if (
            process is None
            or not callable(self._current_process)
            or self._current_process() is not process
            or type(getattr(process, "pid", None)) is not int
            or process.pid <= 0
            or process.poll() is not None
        ):
            raise TransferError(
                "Transfers require an AgentCrew-owned live local browser"
            )

    def _verified_connection(self) -> _LocalCDPConnection:
        self._require_owned_process()
        with self._condition:
            if self._closed or self._disconnected:
                raise TransferError("Transfer connection is closed or unavailable")
        if self._connection is None:
            self._connection = _LocalCDPConnection(
                self.debug_port, self._on_event, self._on_disconnect
            )
        connection = self._connection
        try:
            infos = connection.command("SystemInfo.getProcessInfo").get("processInfo")
            if not isinstance(infos, list):
                raise TransferError("Local browser process information is unavailable")
            pids = [
                info.get("id")
                for info in infos
                if isinstance(info, dict) and info.get("type") == "browser"
            ]
            if (
                len(pids) != 1
                or type(pids[0]) is not int
                or pids[0] != self._owned_process.pid
            ):
                raise TransferError(
                    "Local browser process ownership could not be verified"
                )
            self._require_owned_process()
            return connection
        except Exception:
            connection.close()
            raise TransferError(
                "Local browser process ownership could not be verified"
            ) from None

    @contextmanager
    def checked_target(
        self, target_id: str
    ) -> Iterator[tuple[_LocalCDPConnection, str]]:
        """Bind transfer dispatch to a page on this verified browser connection."""
        target_id = _identifier(target_id)
        with self._operations:
            connection = self._verified_connection()
            info = connection.command(
                "Target.getTargetInfo", {"targetId": target_id}
            ).get("targetInfo", {})
            if (
                not isinstance(info, dict)
                or info.get("targetId") != target_id
                or info.get("type") != "page"
            ):
                raise TransferError(
                    "Local transfer target ownership could not be verified"
                )
            self._require_owned_process()
            self._retry_detaches()
            if len(self._pending_sessions) >= _MAX_PENDING_SESSIONS:
                raise TransferError("Pending transfer attachment cleanup limit reached")
            session_id = _identifier(
                connection.command(
                    "Target.attachToTarget", {"targetId": target_id, "flatten": True}
                ).get("sessionId")
            )
            try:
                bound = connection.command(
                    "Target.getTargetInfo", session_id=session_id
                ).get("targetInfo", {})
                if bound != info:
                    raise TransferError("Local transfer target attachment changed")
                self._require_owned_process()
                yield connection, session_id
            finally:
                try:
                    connection.command(
                        "Target.detachFromTarget", {"sessionId": session_id}
                    )
                except Exception:
                    with self._condition:
                        if not self._disconnected:
                            self._pending_sessions[session_id] = connection
                    logger.warning(
                        "Could not detach a temporary browser transfer session"
                    )

    def _retry_detaches(self) -> None:
        for session_id, connection in tuple(self._pending_sessions.items()):
            try:
                connection.command(
                    "Target.detachFromTarget", {"sessionId": session_id}
                )
            except Exception:
                logger.warning("Could not retry temporary browser transfer session cleanup")
            else:
                self._pending_sessions.pop(session_id, None)

    def open_target(
        self, url: str = "about:blank", *, isolated_downloads: bool = False
    ) -> dict[str, str]:
        """Create, verify and configure only a fresh private context and owned page."""
        if isolated_downloads is not True:
            raise TransferError("Isolated downloads require explicit local opt-in")
        try:
            parsed = urlsplit(url) if isinstance(url, str) else None
        except ValueError:
            raise TransferError("An HTTP(S) URL or about:blank is required") from None
        if url != "about:blank" and (
            parsed is None
            or parsed.scheme not in {"http", "https"}
            or not parsed.hostname
        ):
            raise TransferError("An HTTP(S) URL or about:blank is required")
        with self._operations:
            with self._condition:
                if self._closed or self._disconnected:
                    raise TransferError(
                        "Download isolation manager is closed or unavailable"
                    )
                if len(self._pages) + len(self._pending_pages) >= self._max_targets:
                    raise TransferError("Isolated download target limit reached")
            directory, descriptor = _private_directory("agentcrew-download-")
            identity = _directory_identity(descriptor)
            page = _Page("", "", directory, descriptor, identity)
            try:
                connection = self._verified_connection()
                context_id = page.context_id = _identifier(
                    connection.command(
                        "Target.createBrowserContext", {"disposeOnDetach": True}
                    ).get("browserContextId")
                )
                connection.command(
                    "Browser.setDownloadBehavior",
                    {
                        "behavior": "deny",
                        "browserContextId": context_id,
                        "eventsEnabled": True,
                    },
                )
                target_id = page.target_id = _identifier(
                    connection.command(
                        "Target.createTarget",
                        {
                            "url": "about:blank",
                            "browserContextId": context_id,
                        },
                    ).get("targetId")
                )
                info = connection.command(
                    "Target.getTargetInfo",
                    {
                        "targetId": target_id,
                    },
                ).get("targetInfo", {})
                if (
                    info.get("targetId") != target_id
                    or info.get("type") != "page"
                    or info.get("browserContextId") != context_id
                ):
                    raise TransferError(
                        "Private download target ownership could not be confirmed"
                    )
                page.session_id = _identifier(
                    connection.command(
                        "Target.attachToTarget",
                        {
                            "targetId": target_id,
                            "flatten": True,
                        },
                    ).get("sessionId")
                )
                with self._condition:
                    if target_id in self._pages:
                        raise TransferError(
                            "Private download target identity was reused"
                        )
                    self._pages[target_id] = page
                connection.command("Page.enable", session_id=page.session_id)
                tree = connection.command(
                    "Page.getFrameTree", session_id=page.session_id
                )
                frames = self._frame_tree(tree.get("frameTree"))
                with self._condition:
                    page.frames = frames
                connection.command(
                    "Browser.setDownloadBehavior",
                    {
                        "behavior": "allowAndName",
                        "browserContextId": context_id,
                        "downloadPath": str(directory),
                        "eventsEnabled": True,
                    },
                )
                if url != "about:blank":
                    navigation = connection.command(
                        "Page.navigate", {"url": url}, page.session_id
                    )
                    if navigation.get("errorText"):
                        raise TransferError("Isolated target navigation failed")
                with self._condition:
                    if self._disconnected or not page.active:
                        raise TransferError(
                            "Private download target became unavailable"
                        )
                return {
                    "target_id": target_id,
                    "browser_context_id": context_id,
                    "websocket_url": f"ws://127.0.0.1:{self.debug_port}/devtools/page/{target_id}",
                }
            except Exception:
                with self._condition:
                    if self._pages.get(page.target_id) is page:
                        self._pages.pop(page.target_id)
                try:
                    self._dispose_page(page)
                except Exception:
                    with self._condition:
                        self._pending_pages.append(page)
                raise TransferError(
                    "Local browser download isolation could not be established"
                ) from None

    @staticmethod
    def _frame_tree(tree: Any) -> dict[str, str | None]:
        frames: dict[str, str | None] = {}
        pending = [(tree, None)]
        while pending:
            node, parent = pending.pop()
            if not isinstance(node, dict) or not isinstance(node.get("frame"), dict):
                raise TransferError("Private page frames could not be confirmed")
            frame = node["frame"]
            frame_id = _identifier(frame.get("id"))
            if (
                frame_id in frames
                or len(frames) >= _MAX_FRAMES
                or (parent is not None and frame.get("parentId") != parent)
            ):
                raise TransferError("Private page frames could not be confirmed")
            frames[frame_id] = parent
            children = node.get("childFrames", [])
            if not isinstance(children, list) or len(children) > _MAX_FRAMES:
                raise TransferError("Private page frames could not be confirmed")
            pending.extend((child, frame_id) for child in children)
        return frames

    def _page(self, target_id: str) -> _Page:
        page = self._pages.get(target_id) if isinstance(target_id, str) else None
        if page is None:
            raise TransferError("Unknown isolated download target")
        return page

    def _download(self, target_id: str, download_id: str) -> _Download:
        self._page(target_id)
        download = (
            self._downloads.get(download_id) if isinstance(download_id, str) else None
        )
        if download is None or download.target_id != target_id:
            raise TransferError("Unknown download for this isolated target")
        return download

    def _on_disconnect(self) -> None:
        with self._condition:
            self._disconnected = True
            for page in self._pages.values():
                page.active = False
            for download in self._downloads.values():
                if download.state not in _TERMINAL:
                    download.state = "failed"
                    download.error = "Download isolation connection was lost"
            self._pending_sessions.clear()
            for page in (*self._pages.values(), *self._pending_pages):
                page.disposed = True
                try:
                    self._cleanup_page(page)
                except TransferError:
                    logger.warning("Could not clean a private browser download directory")
            self._condition.notify_all()

    def _remove_frame(self, page: _Page, frame_id: str) -> None:
        remove = {frame_id}
        while (
            children := {key for key, parent in page.frames.items() if parent in remove}
            - remove
        ):
            remove.update(children)
        for key in remove:
            page.frames.pop(key, None)

    def _frame_event(self, page: _Page, method: str, params: dict[str, Any]) -> None:
        if method == "Page.frameDetached":
            self._remove_frame(page, params.get("frameId", ""))
            return
        frame = params.get("frame", {}) if method == "Page.frameNavigated" else params
        if not isinstance(frame, dict):
            return
        frame_id = (
            frame.get("id") if method == "Page.frameNavigated" else frame.get("frameId")
        )
        parent = (
            frame.get("parentId")
            if method == "Page.frameNavigated"
            else frame.get("parentFrameId")
        )
        if not isinstance(frame_id, str) or not _IDENTIFIER.fullmatch(frame_id):
            return
        if parent is not None and parent not in page.frames:
            return
        if method == "Page.frameAttached" and parent is None:
            return
        if method == "Page.frameNavigated":
            if parent is None:
                page.frames.clear()
            else:
                self._remove_frame(page, frame_id)
        if len(page.frames) >= _MAX_FRAMES and frame_id not in page.frames:
            raise TransferError("Private frame registry limit reached")
        page.frames[frame_id] = parent

    def _on_event(self, message: dict[str, Any]) -> None:
        with self._condition:
            method = message.get("method")
            params = message.get("params", {})
            if not isinstance(params, dict):
                return
            if method in {
                "Page.frameAttached",
                "Page.frameDetached",
                "Page.frameNavigated",
            }:
                page = next(
                    (
                        page
                        for page in self._pages.values()
                        if (page.active and page.session_id == message.get("sessionId"))
                    ),
                    None,
                )
                if page is not None:
                    self._frame_event(page, method, params)
                return
            if method == "Target.detachedFromTarget":
                for page in self._pages.values():
                    if page.session_id == params.get("sessionId"):
                        self._end_page(page, "Private download target was detached")
                return
            if method == "Browser.downloadWillBegin":
                guid = _guid(params.get("guid"))
                if guid is None or guid in self._downloads:
                    return
                pages = [
                    page
                    for page in self._pages.values()
                    if (page.active and params.get("frameId") in page.frames)
                ]
                if len(pages) != 1:
                    return
                if len(self._downloads) >= self._max_downloads:
                    raise TransferError("Private download registry limit reached")
                self._downloads[guid] = _Download(guid, pages[0].target_id)
                self._condition.notify_all()
                return
            if method != "Browser.downloadProgress":
                return
            download = self._downloads.get(_guid(params.get("guid")))
            if download is None or download.state in _TERMINAL:
                return
            for key, attribute in (
                ("receivedBytes", "received_bytes"),
                ("totalBytes", "total_bytes"),
            ):
                value = params.get(key)
                if (
                    type(value) not in {int, float}
                    or value < 0
                    or value > 2**53
                    or not math.isfinite(value)
                    or int(value) != value
                ):
                    download.state = "failed"
                    download.error = "Download progress could not be verified"
                    self._condition.notify_all()
                    return
                setattr(download, attribute, int(value))
            state = params.get("state")
            if state == "canceled":
                download.state = "canceled"
            elif state == "completed":
                page = self._page(download.target_id)
                try:
                    identity = self._local_identity(page, download.download_id)
                    if identity.size != download.received_bytes or (
                        download.total_bytes and identity.size != download.total_bytes
                    ):
                        raise TransferError("Downloaded size could not be verified")
                    download.identity = identity
                    download.state = "completed"
                except (OSError, TransferError):
                    download.state = "failed"
                    download.error = "Download completion could not be verified locally"
            elif state != "inProgress":
                download.state = "failed"
                download.error = "Unknown download progress state"
            self._condition.notify_all()

    def _local_identity(self, page: _Page, name: str) -> FileIdentity:
        directory = _open_directory(page.directory)
        try:
            if _directory_identity(directory) != page.directory_identity:
                raise TransferError("Private download directory identity changed")
            descriptor = _open_regular(directory, (name,))
            try:
                return _file_identity(descriptor)
            finally:
                os.close(descriptor)
        finally:
            os.close(directory)

    def _snapshot(self, download: _Download) -> dict[str, Any]:
        result: dict[str, Any] = {
            "target_id": download.target_id,
            "download_id": download.download_id,
            "state": download.state,
            "received_bytes": download.received_bytes,
            "total_bytes": download.total_bytes,
        }
        if download.state == "completed":
            page = self._page(download.target_id)
            try:
                if (
                    self._local_identity(page, download.download_id)
                    != download.identity
                ):
                    raise TransferError("Downloaded file identity changed")
                result["local_path"] = str(page.directory / download.download_id)
            except (OSError, TransferError):
                download.state = "failed"
                download.error = "Completed download is no longer a verified local file"
                result["state"] = "failed"
        if download.error:
            result["error"] = download.error
        return result

    def list(self, target_id: str) -> list[dict[str, Any]]:
        with self._condition:
            self._page(target_id)
            return [
                self._snapshot(item)
                for item in self._downloads.values()
                if item.target_id == target_id
            ]

    def status(self, target_id: str, download_id: str) -> dict[str, Any]:
        with self._condition:
            return self._snapshot(self._download(target_id, download_id))

    def wait(
        self, target_id: str, download_id: str, *, timeout: float = 10.0
    ) -> dict[str, Any]:
        """Return terminal state or timed_out=True; never wait more than 30 seconds."""
        if (
            type(timeout) not in {int, float}
            or not 0 <= timeout <= _MAX_WAIT
            or not math.isfinite(timeout)
        ):
            raise TransferError("Download wait must be between 0 and 30 seconds")
        deadline = time.monotonic() + timeout
        with self._condition:
            download = self._download(target_id, download_id)
            while download.state not in _TERMINAL:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return {**self._snapshot(download), "timed_out": True}
                self._condition.wait(remaining)
            return self._snapshot(download)

    def cancel(self, target_id: str, download_id: str) -> dict[str, Any]:
        with self._operations:
            with self._condition:
                download = self._download(target_id, download_id)
                if download.state in _TERMINAL:
                    return self._snapshot(download)
                page = self._page(target_id)
                if not page.active or self._connection is None:
                    raise TransferError("Private download target is unavailable")
                context_id = page.context_id
            self._require_owned_process()
            self._connection.command(
                "Browser.cancelDownload",
                {
                    "guid": download_id,
                    "browserContextId": context_id,
                },
            )
            with self._condition:
                if download.state not in _TERMINAL:
                    download.state = "canceled"
                self._condition.notify_all()
                return self._snapshot(download)

    def _end_page(self, page: _Page, error: str) -> None:
        page.active = False
        page.frames.clear()
        for download in self._downloads.values():
            if download.target_id == page.target_id and download.state not in _TERMINAL:
                download.state = "failed"
                download.error = error
        self._condition.notify_all()

    def is_disposed(self, target_id: str) -> bool:
        """Whether context disposal or its owning connection's detach is confirmed."""
        with self._condition:
            page = self._pages.get(target_id)
            return page is not None and page.disposed

    def close_target(self, target_id: str) -> None:
        """Dispose only this context; retain failed cleanup for bounded retry."""
        with self._operations:
            with self._condition:
                page = self._page(target_id)
            self._dispose_page(page)

    def _dispose_page(self, page: _Page) -> None:
        with self._condition:
            self._end_page(page, "Private download target was closed")
        if not page.disposed:
            if page.context_id:
                if self._connection is None or self._disconnected:
                    raise TransferError(
                        "Private download context disposal is unavailable"
                    )
                try:
                    self._connection.command(
                        "Target.disposeBrowserContext",
                        {"browserContextId": page.context_id},
                    )
                except Exception:
                    raise TransferError(
                        "Private download context could not be disposed"
                    ) from None
            with self._condition:
                page.disposed = True
        with self._condition:
            self._cleanup_page(page)

    def _cleanup_page(self, page: _Page) -> None:
        if page.directory_fd < 0:
            return
        try:
            preserve = frozenset(
                download.download_id
                for download in self._downloads.values()
                if download.target_id == page.target_id
                and self._snapshot(download)["state"] == "completed"
            )
            _remove_private_directory(
                page.directory, page.directory_fd, page.directory_identity, preserve
            )
            os.close(page.directory_fd)
            page.directory_fd = -1
        except Exception:
            raise TransferError(
                "Private download directory cleanup could not be completed"
            ) from None

    def close(self) -> None:
        """Stop owned contexts/connections only; never call Browser.close."""
        with self._operations:
            with self._condition:
                if self._closed:
                    return
                self._closed = True
                pages = (*self._pages.values(), *self._pending_pages)
            try:
                self._retry_detaches()
                for page in pages:
                    try:
                        self._dispose_page(page)
                    except TransferError:
                        logger.warning("Could not finish private browser target cleanup")
            finally:
                try:
                    if self._connection is not None:
                        self._connection.close()
                finally:
                    for page in pages:
                        try:
                            self._cleanup_page(page)
                        except TransferError:
                            logger.warning(
                                "Could not clean a private browser download directory"
                            )
                            if page.directory_fd >= 0:
                                try:
                                    os.close(page.directory_fd)
                                except OSError:
                                    pass
                                page.directory_fd = -1
