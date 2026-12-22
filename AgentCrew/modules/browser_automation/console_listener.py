"""Target-bound CDP console, network metadata, and native dialog listener."""

import collections
import json
import threading
import time
from datetime import UTC, datetime
from typing import Any
from urllib.parse import urlsplit

import PyChromeDevTools
import requests
import websocket
from loguru import logger

from .dialogs import DIALOG_RESPONSE_TIMEOUT_SECONDS, DialogState
from .network_listener import NetworkListener

BUFFER_SIZE = 500
TAB_CHECK_INTERVAL_SECONDS = 5.0
REMOTE_CONNECT_TIMEOUT_SECONDS = 5.0
LISTENER_POLL_SECONDS = 0.1

CDP_LEVEL_MAP: dict[str, str] = {
    "verbose": "debug",
    "info": "info",
    "warning": "warn",
    "error": "error",
}


def _find_page_tab_index(host: str, port: int) -> int:
    try:
        tabs = requests.get(f"http://{host}:{port}/json", timeout=2).json()
        for i, tab in enumerate(tabs):
            if tab.get("type") == "page":
                return i
    except requests.RequestException:
        pass
    return 0


def connect_remote_tab(
    interface: PyChromeDevTools.ChromeInterface,
    tab: dict[str, Any],
    stop_event: threading.Event | None = None,
) -> None:
    """Connect only the owned target, bounding the handshake and closing on stop."""
    connection = None
    try:
        interface.close()
        interface.ws = None
        interface.tabs = [tab]
        if stop_event is not None and stop_event.is_set():
            raise RuntimeError("Remote CDP connection stopped")
        connection = websocket.create_connection(
            tab["webSocketDebuggerUrl"],
            timeout=REMOTE_CONNECT_TIMEOUT_SECONDS,
            suppress_origin=True,
        )
        connection.settimeout(interface.timeout)
        interface.ws = connection
        if stop_event is not None and stop_event.is_set():
            raise RuntimeError("Remote CDP connection stopped")
    except Exception:
        if connection is not None:
            try:
                connection.close()
            except Exception:
                logger.debug("Failed to disconnect remote CDP socket")
        interface.ws = None
        raise RuntimeError("Remote CDP connection failed or was stopped") from None


class ConsoleListener:
    """Observe one page socket; only its worker reads or sends CDP commands.

    The synchronous client domain helpers drain events, so domain activation and
    dialog responses use raw asynchronous commands on the same event connection.
    Existing console storage and shared-consumer cursor semantics are unchanged.
    """

    def __init__(self, debug_port: int = 9222):
        self._host = "localhost"
        self._remote_tab: dict[str, Any] | None = None
        self._port = debug_port

        self._interface: PyChromeDevTools.ChromeInterface | None = None
        self._thread: threading.Thread | None = None
        self._stop_event = threading.Event()

        self._buffer: collections.deque = collections.deque(maxlen=BUFFER_SIZE)
        self._buffer_lock = threading.Lock()
        self._lifecycle_lock = threading.Lock()
        self._read_cursor = 0
        self._write_counter = 0
        self._current_tab_index: int | None = None
        self._last_tab_check_at = 0.0
        self._events_lock = threading.RLock()
        self._network = NetworkListener()
        self._dialogs = DialogState()
        self._event_socket: Any | None = None
        self._target_identity: tuple[str, str] | None = None
        self._domains_need_enable = False
        self._domain_commands: set[int] = set()
        self._command_counter = 0
        self._reconnect_needed = False

    def start(self, remote_tab: dict[str, Any] | None = None):
        with self._lifecycle_lock:
            if self._thread and self._thread.is_alive():
                if self._stop_event.is_set():
                    logger.warning(
                        "Console listener is still stopping; restart deferred"
                    )
                return

            if remote_tab is not None and self._page_identity(remote_tab) is None:
                logger.warning("Console listener requires a page-specific target")
                return
            self._reset_observations()
            self._remote_tab = remote_tab
            self._stop_event.clear()
            self._current_tab_index = None
            self._last_tab_check_at = 0.0
            try:
                self._interface = PyChromeDevTools.ChromeInterface(
                    host=self._host,
                    port=self._port,
                    auto_connect=False,
                    suppress_origin=True,
                )
                self._reconnect_interface(force_tab_refresh=True)
                if self._stop_event.is_set():
                    self._close_interface()
                    return
            except Exception:
                if self._remote_tab is not None:
                    logger.warning(
                        "Failed to initialize remote browser console listener"
                    )
                else:
                    logger.warning("Failed to initialize console listener")
                self._close_interface()
                return

            self._thread = threading.Thread(
                target=self._worker,
                daemon=True,
                name="console-log-listener",
            )
            self._thread.start()
            logger.info("Console log listener started")

    def stop(self):
        self._stop_event.set()
        interface = self._interface
        if self._thread and self._thread.is_alive() and interface is not None:
            try:
                interface.close()
            except Exception:
                logger.debug("Failed to interrupt CDP listener socket")
        self._reset_observations()
        with self._lifecycle_lock:
            self._stop_event.set()
            if self._thread and self._thread.is_alive():
                self._thread.join(timeout=3)
                if self._thread.is_alive():
                    return
            self._thread = None
            self._close_interface()
            self._current_tab_index = None
            self._last_tab_check_at = 0.0

    def get_logs(
        self,
        limit: int = 50,
        levels: list[str] | None = None,
        since_last_read: bool = True,
    ) -> dict[str, Any]:
        """Return buffered console entries.

        When since_last_read=True, this method uses a single shared read cursor for the
        listener instance. Reads are global to the listener, not tracked per caller.
        Cursor snapshotting and advancement are performed under the same lock to keep
        the shared-consumer semantics thread-safe and internally consistent.
        """
        with self._buffer_lock:
            all_entries = list(self._buffer)
            current_write = self._write_counter

            if since_last_read:
                buffer_start = max(0, current_write - len(all_entries))
                start_offset = max(0, self._read_cursor - buffer_start)
                entries = all_entries[start_offset:]
                self._read_cursor = current_write
            else:
                entries = all_entries

        if levels:
            normalized = {lv.upper() for lv in levels}
            entries = [e for e in entries if e["level"] in normalized]

        entries = entries[-limit:] if len(entries) > limit else entries

        return {"success": True, "count": len(entries), "logs": entries}

    def clear_logs(self) -> dict[str, Any]:
        with self._buffer_lock:
            self._buffer.clear()
            self._write_counter = 0
            self._read_cursor = 0
        return {"success": True, "message": "Console log buffer cleared"}

    def get_network_logs(
        self,
        limit: int = 50,
        resource_types: list[str] | None = None,
        status_min: int | None = None,
        since_last_read: bool = True,
    ) -> list[dict[str, Any]]:
        """Return allowlisted completed network hops for this page connection.

        Filtered since-last reads consume the entire snapshot, like console reads.
        History and in-flight requests are cleared on disconnect or target reset.
        """
        with self._events_lock:
            if not self._target_is_current():
                self._reset_observations()
            return self._network.get_logs(
                limit, resource_types, status_min, since_last_read
            )

    def pending_dialog(self) -> dict[str, Any] | None:
        """Return the unconsumed dialog identity, origin, and fully redacted message."""
        with self._events_lock:
            if not self._target_is_current():
                self._reset_observations()
                return None
            return self._dialogs.pending()

    def dialog_approval_details(self, dialog_id: str) -> dict[str, Any] | None:
        """Return exact text exclusively for the host's plain-text consent display.

        Never expose this copy to model observations, logs, errors, or storage.
        Stale identities and undisplayable messages return None, not partial text.
        The exact contract is dialog_id, origin, type, message. The opaque one-shot
        dialog_id is the approval generation; default prompts are never included.
        The host must discard its copy and revalidate all fields before responding.
        """
        with self._events_lock:
            if not self._target_is_current():
                self._reset_observations()
                return None
            return self._dialogs.approval_details(dialog_id)

    def respond_dialog(
        self,
        dialog_id: str,
        action: str,
        prompt_text: str | None = None,
    ) -> dict[str, Any]:
        """Consume caller-authorized identity once; do not retry an uncertain result.

        Only the worker dispatches the command and reads its acknowledgment. This
        method never invokes JavaScript, focuses a target, or starts a browser.
        """
        with self._events_lock:
            if (
                not self._target_is_current()
                or self._thread is None
                or not self._thread.is_alive()
                or threading.current_thread() is self._thread
            ):
                return {"success": False, "error": "Dialog listener is unavailable"}
            response = self._dialogs.claim(
                dialog_id, action, prompt_text, DIALOG_RESPONSE_TIMEOUT_SECONDS
            )
        if isinstance(response, dict):
            return response
        return self._dialogs.wait(response)

    def _worker(self):
        while not self._stop_event.is_set():
            try:
                if self._interface is None:
                    self._stop_event.wait(1.0)
                    continue

                if self._should_refresh_tab_index():
                    refreshed_tab_index = self._refresh_tab_index()
                    if refreshed_tab_index != self._current_tab_index:
                        self._reconnect_interface(force_tab_refresh=False)

                if not self._interface.ws or self._reconnect_needed:
                    self._reconnect_interface(force_tab_refresh=True)
                    continue

                if self._domains_need_enable:
                    self._enable_domains()
                timeout = (
                    0 if self._dialogs.has_queued_response() else LISTENER_POLL_SECONDS
                )
                self._interface.ws.settimeout(timeout)
                try:
                    raw = self._interface.ws.recv()
                except (
                    BlockingIOError,
                    TimeoutError,
                    websocket.WebSocketTimeoutException,
                ):
                    self._flush_dialog_response()
                    continue
                if not raw:
                    raise RuntimeError("CDP listener disconnected")
                try:
                    self._dispatch(json.loads(raw))
                    self._dialogs.note_drained_event()
                finally:
                    raw = None

            except (TimeoutError, websocket.WebSocketTimeoutException):
                self._reset_observations()
                self._reconnect_needed = True
            except Exception:
                self._reset_observations()
                if not self._stop_event.is_set():
                    if self._remote_tab is not None:
                        logger.warning("Remote browser console listener disconnected")
                    else:
                        logger.warning("Console listener disconnected")
                    try:
                        self._reconnect_interface(force_tab_refresh=True)
                    except Exception:
                        if not self._stop_event.is_set():
                            if self._remote_tab is not None:
                                logger.warning(
                                    "Remote console listener reconnect failed"
                                )
                            else:
                                logger.warning("Listener reconnect failed")
                            self._stop_event.wait(1.0)
        self._close_interface()

    def _should_refresh_tab_index(self) -> bool:
        return (
            time.monotonic() - self._last_tab_check_at
        ) >= TAB_CHECK_INTERVAL_SECONDS

    def _refresh_tab_index(self) -> int:
        self._last_tab_check_at = time.monotonic()
        if self._remote_tab is not None:
            return 0
        return _find_page_tab_index(self._host, self._port)

    def _reconnect_interface(self, force_tab_refresh: bool):
        interface = self._interface
        if interface is None:
            raise RuntimeError("Console listener interface is not initialized")

        self._reset_observations()
        if force_tab_refresh or self._current_tab_index is None:
            self._current_tab_index = self._refresh_tab_index()

        if self._remote_tab is not None:
            connect_remote_tab(interface, self._remote_tab, self._stop_event)
        else:
            interface.connect(tab=self._current_tab_index)
        if self._stop_event.is_set():
            interface.close()
            return
        with self._events_lock:
            if self._stop_event.is_set():
                return
            tab = self._remote_tab
            if tab is None and isinstance(interface.tabs, list):
                index = self._current_tab_index
                if isinstance(index, int) and 0 <= index < len(interface.tabs):
                    tab = interface.tabs[index]
            self._target_identity = self._page_identity(tab)
            self._event_socket = interface.ws
            self._domains_need_enable = True
            self._reconnect_needed = False

    @staticmethod
    def _page_identity(tab: Any) -> tuple[str, str] | None:
        if not isinstance(tab, dict) or tab.get("type") != "page":
            return None
        target_id = tab.get("id")
        endpoint = tab.get("webSocketDebuggerUrl")
        if (
            not isinstance(target_id, str)
            or not 0 < len(target_id) <= 256
            or not isinstance(endpoint, str)
        ):
            return None
        try:
            parsed = urlsplit(endpoint)
        except ValueError:
            return None
        if (
            parsed.scheme not in {"ws", "wss"}
            or parsed.path != f"/devtools/page/{target_id}"
        ):
            return None
        return target_id, endpoint

    def _target_is_current(self) -> bool:
        return (
            not self._stop_event.is_set()
            and self._target_identity is not None
            and self._interface is not None
            and self._event_socket is not None
            and getattr(self._event_socket, "connected", True)
            and self._interface.ws is self._event_socket
            and (
                self._remote_tab is None
                or self._page_identity(self._remote_tab) == self._target_identity
            )
        )

    def _reset_observations(self) -> None:
        with self._events_lock:
            self._dialogs.reset()
            self._network.reset()
            self._target_identity = None
            self._event_socket = None
            self._domain_commands.clear()
            self._domains_need_enable = False

    def _send_command(self, method: str, params: dict[str, Any]) -> int:
        self._command_counter += 1
        command_id = self._command_counter
        self._interface.ws.send(
            json.dumps({"id": command_id, "method": method, "params": params})
        )
        return command_id

    def _enable_domains(self) -> None:
        with self._events_lock:
            if self._stop_event.is_set():
                return
            self._interface.ws.settimeout(LISTENER_POLL_SECONDS)
            domains = (
                ("Log", "Runtime", "Network", "Page")
                if self._target_is_current()
                else ("Log", "Runtime")
            )
            for domain in domains:
                params = {"maxPostDataSize": 0} if domain == "Network" else {}
                command_id = self._send_command(f"{domain}.enable", params)
                self._domain_commands.add(command_id)
            self._domains_need_enable = False

    def _flush_dialog_response(self) -> None:
        with self._events_lock:
            if not self._target_is_current():
                self._dialogs.reset()
                return
            self._interface.ws.settimeout(LISTENER_POLL_SECONDS)
            self._dialogs.dispatch(
                lambda params: self._send_command("Page.handleJavaScriptDialog", params)
            )

    def _close_interface(self):
        self._reset_observations()
        if self._interface:
            try:
                self._interface.close()
            except Exception:
                logger.debug("Failed to close CDP interface")
        self._interface = None

    def _dispatch(self, message: dict):
        if not isinstance(message, dict) or message.get("sessionId"):
            return
        method = message.get("method", "")
        params = message.get("params", {})
        if not isinstance(params, dict) or not isinstance(method, str):
            return
        with self._events_lock:
            if self._target_is_current():
                target_id = params.get("targetId")
                if target_id is not None and target_id != self._target_identity[0]:
                    return
                command_id = message.get("id")
                if type(command_id) is int and command_id in self._domain_commands:
                    self._domain_commands.remove(command_id)
                    if "error" in message:
                        self._reset_observations()
                        self._reconnect_needed = True
                    return
                if "id" in message:
                    self._dialogs.reply(message)
                    return
                if method in {
                    "Inspector.detached",
                    "Inspector.targetCrashed",
                    "Target.targetDestroyed",
                    "Target.detachedFromTarget",
                }:
                    self._reset_observations()
                    self._reconnect_needed = True
                    return
                if method.startswith("Network."):
                    self._network.dispatch(method, params)
                    return
                if method == "Page.javascriptDialogOpening":
                    self._dialogs.opened(params)
                    return
                if method == "Page.javascriptDialogClosed":
                    self._dialogs.closed()
                    return

        if method == "Log.entryAdded":
            entry = params.get("entry", {})
            self._store(
                level=CDP_LEVEL_MAP.get(entry.get("level", ""), "log"),
                source=entry.get("source", "other"),
                text=entry.get("text", ""),
                url=entry.get("url", ""),
                line_number=entry.get("lineNumber"),
                timestamp=entry.get("timestamp"),
            )
        elif method == "Runtime.consoleAPICalled":
            args = params.get("args", [])
            text_parts = []
            for arg in args:
                val = arg.get("value")
                if val is not None:
                    text_parts.append(str(val))
                else:
                    text_parts.append(arg.get("description", arg.get("type", "")))

            stack = params.get("stackTrace", {})
            frames = stack.get("callFrames", [{}])
            top_frame = frames[0] if frames else {}

            self._store(
                level=CDP_LEVEL_MAP.get(params.get("type", ""), "log"),
                source="console-api",
                text=" ".join(text_parts),
                url=top_frame.get("url", "") if params.get("stackTrace") else "",
                line_number=top_frame.get("lineNumber")
                if params.get("stackTrace")
                else None,
                timestamp=params.get("timestamp"),
            )
        elif method == "Runtime.exceptionThrown":
            exc_details = params.get("exceptionDetails", {})
            exc_obj = exc_details.get("exception", {})
            text = exc_obj.get("description", exc_obj.get("value", str(exc_obj)))
            self._store(
                level="error",
                source="exception",
                text=str(text),
                url=exc_details.get("url", ""),
                line_number=exc_details.get("lineNumber"),
                timestamp=params.get("timestamp"),
            )

    def _store(
        self,
        level: str,
        source: str,
        text: str,
        url: str = "",
        line_number: int | None = None,
        timestamp: float | None = None,
    ):
        if timestamp:
            ts = datetime.fromtimestamp(timestamp / 1000, tz=UTC).isoformat()
        else:
            ts = datetime.now(tz=UTC).isoformat()

        entry = {
            "timestamp": ts,
            "level": level.upper(),
            "source": source,
            "text": text,
            "url": url,
            "lineNumber": line_number,
        }
        with self._buffer_lock:
            self._buffer.append(entry)
            self._write_counter += 1
