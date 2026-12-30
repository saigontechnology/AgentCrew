"""Best-effort live-only JSONL events containing unredacted visible text."""

import json
import math
import os
import stat
import threading
from collections.abc import Callable
from datetime import UTC, datetime
from typing import Any

from loguru import logger

EventCallback = Callable[[str, dict[str, Any]], None]
OMITTED = "[OMITTED: non-text or private content]"
MEDIA_BLOCK_TYPES = frozenset(
    {
        "image",
        "image_url",
        "input_image",
        "output_image",
        "audio",
        "input_audio",
        "output_audio",
        "video",
        "blob",
        "base64",
    }
)
PRIVATE_BLOCK_TYPES = frozenset(
    {
        "reasoning",
        "thinking",
        "redacted_thinking",
        "reasoning_text",
        "thinking_content",
        "reasoning_content",
        "reasoning_summary",
        "reasoning_summary_text",
        "analysis",
        "analysis_text",
        "thought",
        "thoughts",
    }
)
INTERNAL_FIELDS = frozenset(
    {
        "_metadata",
        "provider_state",
        "provider_metadata",
        "encrypted_content",
        "thinking_content",
        "thinking_signature",
        "reasoning_content",
    }
)
MESSAGE_ROLES = frozenset({"system", "developer", "user", "assistant", "tool"})


def emit_event(callback: EventCallback | None, event_type: str, **fields: Any) -> None:
    """Keep optional observers outside the job's success/failure contract."""
    if callback is not None:
        try:
            callback(event_type, fields)
        except Exception:
            logger.warning("Job event observer disabled an event; details omitted")


def _json_value(value: Any, ancestors: set[int] | None = None) -> Any:
    """Copy JSON-safe visible data without scanning, parsing or rewriting text."""
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else OMITTED
    ancestors = ancestors if ancestors is not None else set()
    if not isinstance(value, (dict, list, tuple)) or id(value) in ancestors:
        return OMITTED
    ancestors.add(id(value))
    try:
        if isinstance(value, dict):
            if not all(isinstance(key, str) for key in value):
                return OMITTED
            kind = value.get("type")
            if (
                isinstance(kind, str)
                and kind.lower() in MEDIA_BLOCK_TYPES | PRIVATE_BLOCK_TYPES
            ):
                return OMITTED
            if (
                isinstance(kind, str)
                and kind.lower() in {"file", "input_file", "output_file"}
                and any(key in value for key in ("blob", "file_data", "file"))
            ):
                return OMITTED
            resource = value.get("resource")
            if (
                isinstance(kind, str)
                and kind == "resource"
                and isinstance(resource, dict)
                and "blob" in resource
            ):
                return OMITTED
            mime = value.get(
                "mimeType", value.get("mime_type", value.get("media_type"))
            )
            if (
                isinstance(mime, str)
                and any(key in value for key in ("data", "blob", "source", "content"))
                and (
                    "blob" in value
                    or mime.lower().split("/", 1)[0] in {"image", "audio", "video"}
                    or mime.lower() == "application/octet-stream"
                )
            ):
                return OMITTED
            return {
                key: OMITTED if key in INTERNAL_FIELDS else _json_value(item, ancestors)
                for key, item in value.items()
            }
        if value and all(
            isinstance(item, dict)
            and isinstance(item.get("role"), str)
            and item["role"] in MESSAGE_ROLES
            and ("content" in item or "tool_calls" in item)
            for item in value
        ):
            return [OMITTED for _item in value]
        return [_json_value(item, ancestors) for item in value]
    finally:
        ancestors.remove(id(value))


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
                payload = _json_value(fields)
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
