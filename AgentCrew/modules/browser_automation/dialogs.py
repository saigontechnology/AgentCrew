"""One-shot native dialog state; transport stays on the listener worker."""

import re
import threading
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any
from urllib.parse import urlsplit

DIALOG_RESPONSE_TIMEOUT_SECONDS = 2.0
MAX_PROMPT_LENGTH = 4096
MAX_DIALOG_MESSAGE_LENGTH = 4096
MAX_DIALOG_DRAIN_EVENTS = 128
REDACTED_MESSAGE = "[Dialog message redacted]"
_DIALOG_TYPES = frozenset({"alert", "confirm", "prompt", "beforeunload"})


def _safe_origin(value: Any) -> str:
    if (
        not isinstance(value, str)
        or len(value) > 8192
        or any(ord(char) < 32 or ord(char) > 126 for char in value)
    ):
        return "opaque"
    try:
        parsed = urlsplit(value)
        host = parsed.hostname
        port = parsed.port
        if parsed.scheme not in {"http", "https"} or not host or len(host) > 253:
            return "opaque"
        if not re.fullmatch(r"[a-zA-Z0-9.:-]+", host) or port == 0:
            return "opaque"
        host = f"[{host}]" if ":" in host else host
        suffix = f":{port}" if port is not None else ""
        return f"{parsed.scheme}://{host}{suffix}"
    except ValueError:
        return "opaque"


@dataclass(repr=False)
class _DialogApproval:
    dialog_id: str
    message: str


@dataclass(repr=False)
class DialogResponse:
    generation: int
    action: str
    prompt_text: str | None
    deadline: float
    done: threading.Event = field(default_factory=threading.Event)
    command_id: int | None = None
    sent: bool = False
    drained_events: int = 0
    result: dict[str, Any] = field(
        default_factory=lambda: {
            "success": False,
            "error": "Dialog response is pending",
        }
    )


class DialogState:
    """A bounded single-slot response queue with no implicit authorization.

    Model observations are fully redacted. Exact printable messages are retained
    only in private transient state for host approval, never in diagnostics or
    history. Neither default prompts nor returned userInput are retained. A timeout
    consumes the opaque dialog ID even when delivery is uncertain; never retry it.
    The ID is the approval generation; the integer counter is transport-local only.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._generation = 0
        self._pending: dict[str, Any] | None = None
        self._approval: _DialogApproval | None = None
        self._response: DialogResponse | None = None

    def reset(self, error: str = "Dialog session changed or disconnected") -> None:
        with self._lock:
            self._generation += 1
            self._pending = None
            self._approval = None
            self._finish({"success": False, "error": error})

    def opened(self, params: dict[str, Any]) -> None:
        with self._lock:
            self._generation += 1
            self._pending = None
            self._approval = None
            self._finish({"success": False, "error": "Dialog was replaced"})
            dialog_type = params.get("type")
            if not isinstance(dialog_type, str) or dialog_type not in _DIALOG_TYPES:
                return
            self._pending = {
                "dialog_id": uuid.uuid4().hex,
                "type": dialog_type,
                "origin": _safe_origin(params.get("url")),
                "message": "" if params.get("message") == "" else REDACTED_MESSAGE,
            }
            message = params.get("message")
            if (
                isinstance(message, str)
                and len(message) <= MAX_DIALOG_MESSAGE_LENGTH
                and (not message or message.isprintable())
            ):
                self._approval = _DialogApproval(self._pending["dialog_id"], message)

    def closed(self) -> None:
        with self._lock:
            self._generation += 1
            self._pending = None
            self._approval = None
            if self._response is not None and not self._response.sent:
                self._finish(
                    {"success": False, "error": "Dialog closed before response"}
                )

    def pending(self) -> dict[str, Any] | None:
        with self._lock:
            return dict(self._pending) if self._pending is not None else None

    def approval_details(self, dialog_id: str) -> dict[str, Any] | None:
        """Copy exact pending text for host-only plain-text approval, never model use.

        Unsafe or oversized text is unavailable, not truncated or normalized. The
        host must discard its copy after approval and revalidate the opaque dialog
        ID and all four fields: dialog_id, origin, type, message. Defaults are never
        retained or implicitly submitted.
        """
        with self._lock:
            if (
                not isinstance(dialog_id, str)
                or self._pending is None
                or self._approval is None
                or self._pending["dialog_id"] != dialog_id
                or self._approval.dialog_id != dialog_id
            ):
                return None
            return {**self._pending, "message": self._approval.message}

    def claim(
        self,
        dialog_id: str,
        action: str,
        prompt_text: str | None,
        timeout: float,
    ) -> DialogResponse | dict[str, Any]:
        if (
            not isinstance(dialog_id, str)
            or not isinstance(action, str)
            or action not in {"accept", "dismiss", "prompt"}
        ):
            return {"success": False, "error": "Invalid dialog response arguments"}
        if prompt_text is not None and (
            not isinstance(prompt_text, str)
            or len(prompt_text) > MAX_PROMPT_LENGTH
            or (prompt_text and not prompt_text.isprintable())
        ):
            return {"success": False, "error": "Invalid dialog prompt text"}
        with self._lock:
            if (
                self._pending is None
                or self._pending["dialog_id"] != dialog_id
                or self._response is not None
            ):
                return {
                    "success": False,
                    "error": "Dialog identity is stale or already consumed",
                }
            if self._approval is None:
                return {
                    "success": False,
                    "error": "Dialog message is unavailable for approval",
                }
            if prompt_text is not None and action != "prompt":
                return {
                    "success": False,
                    "error": "Prompt text requires an explicit prompt action",
                }
            if action == "accept" and self._pending["type"] == "prompt":
                return {
                    "success": False,
                    "error": "Use an explicit prompt response or dismiss the prompt",
                }
            if action == "prompt" and self._pending["type"] != "prompt":
                return {
                    "success": False,
                    "error": "Prompt text requires accepting a prompt dialog",
                }
            if action == "prompt" and prompt_text is None:
                return {"success": False, "error": "Prompt action requires prompt text"}
            response = DialogResponse(
                self._generation, action, prompt_text, time.monotonic() + timeout
            )
            self._pending = None
            self._approval = None
            self._response = response
            return response

    def has_queued_response(self) -> bool:
        with self._lock:
            response = self._response
            if response is None or response.sent:
                return False
            if time.monotonic() >= response.deadline:
                self._finish(
                    {
                        "success": False,
                        "error": "Dialog response timed out; do not retry",
                    }
                )
                return False
            return True

    def note_drained_event(self) -> None:
        """Fail closed rather than sending through a continuously busy event queue."""
        with self._lock:
            response = self._response
            if response is None or response.sent:
                return
            response.drained_events += 1
            if response.drained_events >= MAX_DIALOG_DRAIN_EVENTS:
                self._finish(
                    {
                        "success": False,
                        "error": "Dialog response blocked by pending page events; not sent",
                    }
                )

    def dispatch(self, send: Callable[[dict[str, Any]], int]) -> None:
        """Called only by the transport owner, after draining queued CDP events."""
        with self._lock:
            response = self._response
            if response is None or response.sent:
                return
            if response.generation != self._generation:
                self._finish({"success": False, "error": "Dialog identity is stale"})
                return
            if time.monotonic() >= response.deadline:
                self._finish(
                    {
                        "success": False,
                        "error": "Dialog response timed out; do not retry",
                    }
                )
                return
            params: dict[str, Any] = {"accept": response.action != "dismiss"}
            if response.prompt_text is not None:
                params["promptText"] = response.prompt_text
            response.sent = True
            response.prompt_text = None
        try:
            command_id = send(params)
        except Exception:
            with self._lock:
                if self._response is response:
                    self._finish(
                        {
                            "success": False,
                            "error": "Dialog response delivery uncertain; do not retry",
                        }
                    )
            raise
        with self._lock:
            if self._response is response:
                response.command_id = command_id

    def reply(self, message: dict[str, Any]) -> None:
        with self._lock:
            response = self._response
            if (
                response is None
                or not response.sent
                or type(message.get("id")) is not int
                or response.command_id != message.get("id")
            ):
                return
            if time.monotonic() >= response.deadline:
                self._finish(
                    {
                        "success": False,
                        "error": "Dialog response timed out; do not retry",
                    }
                )
            elif "error" in message or not isinstance(message.get("result"), dict):
                self._finish(
                    {"success": False, "error": "Browser rejected dialog response"}
                )
            else:
                self._finish({"success": True})

    def wait(self, response: DialogResponse) -> dict[str, Any]:
        response.done.wait(max(0, response.deadline - time.monotonic()))
        with self._lock:
            if not response.done.is_set() and self._response is response:
                self._finish(
                    {
                        "success": False,
                        "error": "Dialog response timed out; do not retry",
                    }
                )
            return dict(response.result)

    def _finish(self, result: dict[str, Any]) -> None:
        response = self._response
        if response is not None:
            response.prompt_text = None
            response.result = result
            self._response = None
            response.done.set()
