"""Best-effort, live-only JSONL output owned by a single job invocation."""

from __future__ import annotations

import json
import math
import os
import re
import stat
import threading
from collections.abc import Callable
from datetime import UTC, datetime
from typing import Any

from loguru import logger

EventCallback = Callable[[str, dict[str, Any]], None]
OMITTED = "[OMITTED: non-text or private content]"
CREDENTIAL_KEYS = r"password|passwd|secret|credential|api[_-]?key|access[_-]?key|token|authorization|cookie|private[_-]?key"


def emit_event(callback: EventCallback | None, event_type: str, **fields: Any) -> None:
    """Keep optional observers outside the job's success/failure contract."""
    if callback is not None:
        try:
            callback(event_type, fields)
        except Exception:
            logger.warning("Job event observer disabled an event; details omitted")


def _text_value(value: Any, ancestors: set[int] | None = None) -> Any:
    """Copy textual JSON without invoking opaque object serializers or repr."""
    from AgentCrew.modules.agents.tool_result_summary import ToolResultSummaryService

    ancestors = ancestors if ancestors is not None else set()
    if isinstance(value, str):
        try:
            parsed = json.loads(value)
        except (ValueError, RecursionError):
            parsed = None
        if isinstance(parsed, (dict, list)):
            sanitized = _text_value(parsed, ancestors)
            return (
                value
                if sanitized == parsed
                else json.dumps(sanitized, ensure_ascii=False)
            )
        value = re.sub(r"data:[^\s\"'<>]+", OMITTED, value, flags=re.IGNORECASE)
        value = re.sub(r"[A-Za-z0-9+/=_-]{128,}", OMITTED, value)
        value = re.sub(
            r"-----BEGIN [^-]*PRIVATE KEY-----.*?-----END [^-]*PRIVATE KEY-----",
            OMITTED,
            value,
            flags=re.DOTALL,
        )
        value = re.sub(
            r"(?i)\b(?:sk-|ghp_|github_pat_)[A-Za-z0-9_-]{16,}", "[REDACTED]", value
        )
        value = re.sub(
            r"(?i)([a-z][a-z0-9+.-]*://)[^/@\s]+:[^/@\s]+@", r"\1[REDACTED]@", value
        )
        value = ToolResultSummaryService._redact_text(value)
        return re.sub(
            r"(?i)((?:[\w-]*(?:"
            + CREDENTIAL_KEYS
            + r""")[\w-]*)["']?\s*[:=]\s*)(?:\[REDACTED\]|"(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*'|[^\s,;}\]]+)""",
            lambda match: match[1] + "[REDACTED]",
            value,
        )
    if value is None or isinstance(value, (bool, int)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else OMITTED
    if not isinstance(value, (dict, list, tuple)) or id(value) in ancestors:
        return OMITTED
    ancestors.add(id(value))
    try:
        if isinstance(value, dict):
            if isinstance(value.get("type"), str) and value["type"] in {
                "image",
                "image_url",
                "input_image",
                "audio",
                "file",
                "resource",
                "blob",
            }:
                return OMITTED
            nested_name = value.get("name", value.get("recipient_name", ""))
            if isinstance(nested_name, str) and "browser" in nested_name.lower():
                return OMITTED
            safe = {}
            for key, item in value.items():
                if not isinstance(key, str):
                    continue
                if re.search(CREDENTIAL_KEYS, key, re.IGNORECASE):
                    safe[key] = "[REDACTED]"
                elif re.search(
                    r"(?i)base64|binary|encrypted_content|signature|thinking|reasoning|provider_state|provider_metadata|browser|^_metadata$|^history$|^messages$",
                    key,
                ) or key in {
                    "image",
                    "image_url",
                }:
                    safe[key] = OMITTED
                else:
                    safe[key] = _text_value(item, ancestors)
            return safe
        return [_text_value(item, ancestors) for item in value]
    finally:
        ancestors.remove(id(value))


def _safe_fields(event_type: str, fields: dict[str, Any]) -> dict[str, Any]:
    from AgentCrew.modules.agents.tool_result_summary import ToolResultSummaryService

    safe = dict(fields)
    if event_type in {"tool.call", "tool.result"}:
        name = fields.get("name", "")
        browser = (
            ToolResultSummaryService.is_browser_tool(name) or "browser" in name.lower()
        )
        if browser:
            if event_type == "tool.call":
                safe["input"] = (
                    ToolResultSummaryService.sanitize_browser_arguments(
                        name, fields.get("input")
                    )
                    if ToolResultSummaryService.is_browser_tool(name)
                    else OMITTED
                )
            else:
                safe["result"] = OMITTED
    identifiers = {key: safe.pop(key) for key in ("name", "call_id") if key in safe}
    return {**_text_value(safe), **identifiers}


class JobEventWriter:
    """Flush one private regular file; the consumer, never the CLI, deletes it."""

    def __init__(self, path: str, token_usage_file: str | None = None) -> None:
        self._file = None
        self._seq = 0
        self._lock = threading.Lock()
        destination = os.path.normcase(os.path.realpath(os.path.expanduser(path)))
        if token_usage_file and destination == os.path.normcase(
            os.path.realpath(os.path.expanduser(token_usage_file))
        ):
            raise ValueError("Events and token usage require different files")
        fd = None
        try:
            flags = (
                os.O_WRONLY
                | os.O_CREAT
                | os.O_EXCL
                | getattr(os, "O_NOFOLLOW", 0)
                | getattr(os, "O_CLOEXEC", 0)
            )
            fd = os.open(os.path.expanduser(path), flags, 0o600)
            if not stat.S_ISREG(os.fstat(fd).st_mode):
                raise OSError("Event destination is not a regular file")
            self._file = os.fdopen(fd, "w", encoding="utf-8", newline="\n")
            fd = None
        except (OSError, ValueError):
            logger.warning("Job events unavailable; destination details omitted")
        finally:
            if fd is not None:
                os.close(fd)

    def __call__(self, event_type: str, fields: dict[str, Any]) -> None:
        with self._lock:
            if self._file is None:
                return
            try:
                payload = _safe_fields(event_type, fields)
                self._seq += 1
                event = {
                    **payload,
                    "v": 1,
                    "seq": self._seq,
                    "timestamp": datetime.now(UTC).isoformat(),
                    "type": event_type,
                }
                line = json.dumps(event, ensure_ascii=False, allow_nan=False) + "\n"
                self._file.write(line)
                self._file.flush()
            except Exception:
                self._close()
                logger.warning("Job events stopped; event and error details omitted")

    def _close(self) -> None:
        file, self._file = self._file, None
        if file is not None:
            try:
                file.close()
            except Exception:
                logger.warning("Job event close failed; details omitted")

    def close(self) -> None:
        """Close without unlinking, including after partial writes or cancellation."""
        with self._lock:
            self._close()
