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
TOKEN_COUNTS = frozenset(
    {
        "input_tokens",
        "output_tokens",
        "max_tokens",
        "max_input_tokens",
        "max_output_tokens",
        "total_tokens",
        "total_input_tokens",
        "billed_input_tokens",
        "billed_output_tokens",
        "billed_cached_tokens",
        "billed_cache_creation_tokens",
        "cached_tokens",
        "cache_read_tokens",
        "cache_creation_tokens",
        "delegated_tokens",
        "reasoning_tokens",
        "token_count",
        "token_counts",
        "token_usage",
    }
)
PRIVATE_BLOCK_TYPES = frozenset(
    {
        "reasoning",
        "thinking",
        "redacted_thinking",
        "reasoning_content",
        "thinking_content",
        "reasoning_text",
        "reasoning_summary",
        "reasoning_summary_text",
        "analysis",
        "analysis_text",
        "thought",
        "thoughts",
    }
)
DATA_URI = re.compile(r"(?i)(?<![\w])data:[^\s\"'<>,]*,[^\s\"'<>]*")
PRIVATE_KEY_PREFIX = "-----BEGIN "
PRIVATE_KEY_BEGIN = re.compile(re.escape(PRIVATE_KEY_PREFIX) + r"[^-]*PRIVATE KEY-----")
PRIVATE_KEY_END = re.compile(r"-----END [^-]*PRIVATE KEY-----")


def _is_credential_key(key: str) -> bool:
    normalized = key.lower().strip().removeprefix("--").replace("-", "_")
    return normalized not in TOKEN_COUNTS and bool(
        re.search(CREDENTIAL_KEYS, key, re.IGNORECASE)
    )


class AssistantTextFilter:
    """Bounded, per-round lookahead; never emit a value before recognizing its label."""

    MAX_PENDING = 256

    def __init__(self) -> None:
        self._mode = "text"
        self._pending = ""
        self._header = False
        self._quote = ""
        self._escaped = False
        self._previous = ""
        self._word_boundary = True
        self._redacted = False
        self._scheme = ""

    @staticmethod
    def _safe_url_authority(authority: str) -> str:
        """Do not release an unfinished password as a purported host/port."""
        if ":" in authority and not re.fullmatch(
            r"(?:\[[^\]\s@]+\](?::[0-9]{1,5})?|[^:@\s]+:[0-9]{1,5})", authority
        ):
            return OMITTED
        return authority

    def feed(self, text: str) -> str:
        """Return safe text now, retaining only bounded recognition lookahead."""
        output = []
        for char in text:
            again = True
            while again:
                again = False
                if self._mode == "url_slashes":
                    if char == "/" and not self._pending:
                        self._pending = char
                    elif char == "/" and self._pending == "/":
                        output.append("//")
                        self._pending = ""
                        self._mode = "url_authority"
                    else:
                        output.append(self._pending)
                        self._pending = ""
                        self._mode = "text"
                        again = True
                    continue
                if self._mode in {"url_authority", "url_overflow"}:
                    if char == "@":
                        output.append(
                            "[REDACTED]@" if self._mode == "url_authority" else "@"
                        )
                        self._pending = ""
                        self._mode = "text"
                    elif char.isspace() or char in "/?#\"'<>":
                        if self._mode == "url_authority":
                            output.append(self._safe_url_authority(self._pending))
                        self._pending = ""
                        self._mode = "text"
                        again = True
                    elif self._mode == "url_authority":
                        self._pending += char
                        if len(self._pending) > self.MAX_PENDING:
                            output.append(OMITTED)
                            self._pending = ""
                            self._mode = "url_overflow"
                    continue
                if self._mode == "pem_header":
                    self._pending += char
                    if (
                        PRIVATE_KEY_BEGIN.fullmatch(self._pending)
                        or len(self._pending) > self.MAX_PENDING
                    ):
                        if not self._redacted:
                            output.append(OMITTED)
                        self._redacted = True
                        self._pending = ""
                        self._mode = "pem_body"
                    elif char in "\r\n" or self._pending.endswith("-----"):
                        output.append(
                            self._pending[len(PRIVATE_KEY_PREFIX) - 1 :]
                            if self._redacted
                            else self._pending
                        )
                        self._pending = ""
                        self._mode = "text"
                    continue
                if self._mode == "pem_body":
                    self._pending = (self._pending + char)[-self.MAX_PENDING :]
                    if char == "-" and PRIVATE_KEY_END.search(self._pending):
                        self._pending = ""
                        self._mode = "text"
                    continue
                if self._mode == "secret_wait":
                    if char.isspace():
                        if not self._redacted:
                            output.append(char)
                    else:
                        output.append(
                            (char if char in "\"'" else "")
                            + ("" if self._redacted else "[REDACTED]")
                        )
                        self._redacted = True
                        if char in "\"'":
                            self._quote = char
                            self._escaped = False
                            self._mode = "quoted_secret"
                        else:
                            self._scheme = char
                            self._mode = "secret"
                    continue
                if self._mode == "quoted_secret":
                    if char == self._quote and not self._escaped:
                        output.append(char)
                        self._mode = "text"
                    self._escaped = char == "\\" and not self._escaped
                    continue
                if self._mode == "secret":
                    if (
                        self._scheme == PRIVATE_KEY_PREFIX[:-1]
                        and char == PRIVATE_KEY_PREFIX[-1]
                    ):
                        self._pending = PRIVATE_KEY_PREFIX
                        self._mode = "pem_header"
                        continue
                    if (
                        not self._header
                        and char.isspace()
                        and self._scheme.lower() in {"bearer", "basic"}
                    ):
                        self._scheme = ""
                        self._mode = "secret_wait"
                        continue
                    self._scheme = (
                        (self._scheme + char)[: len(PRIVATE_KEY_PREFIX)]
                        if len(self._scheme) < len(PRIVATE_KEY_PREFIX)
                        else self._scheme
                    )
                    if char in "\r\n" or (
                        not self._header and (char.isspace() or char in ",;}\"'<>]")
                    ):
                        self._mode = "text"
                        again = True
                    continue
                if self._mode == "label":
                    if char in ":=":
                        output.append(char)
                        self._redacted = False
                        self._mode = "secret_wait"
                    elif char.isspace() or char in "\"'":
                        output.append(char)
                    else:
                        self._mode = "text"
                        again = True
                    continue
                if self._mode in {"data", "data_overflow"}:
                    if char == ",":
                        if self._mode == "data":
                            output.append(OMITTED)
                        self._pending = ""
                        self._mode = "data_payload"
                    elif char.isspace() or char in "\"'<>":
                        output.append(self._pending)
                        self._pending = ""
                        self._mode = "text"
                        again = True
                    elif self._mode == "data":
                        self._pending += char
                        if len(self._pending) > self.MAX_PENDING:
                            output.append(OMITTED)
                            self._pending = ""
                            self._mode = "data_overflow"
                    continue
                if self._mode == "data_payload":
                    if char.isspace() or char in "\"'<>":
                        self._mode = "text"
                        again = True
                    continue
                if self._mode == "word_overflow":
                    if not (char.isalnum() or char in "_-"):
                        self._mode = "text"
                        again = True
                    continue
                if char.isalnum() or char in "_-":
                    if not self._pending:
                        self._word_boundary = not (
                            self._previous.isalnum() or self._previous == "_"
                        )
                    self._pending += char
                    if len(self._pending) > self.MAX_PENDING:
                        output.append(OMITTED)
                        self._pending = ""
                        self._mode = "word_overflow"
                    continue
                word, self._pending = self._pending, ""
                if word == PRIVATE_KEY_PREFIX[:-1] and char == PRIVATE_KEY_PREFIX[-1]:
                    self._pending = PRIVATE_KEY_PREFIX
                    self._redacted = False
                    self._mode = "pem_header"
                elif word.lower() == "data" and char == ":" and self._word_boundary:
                    self._pending = word + char
                    self._mode = "data"
                elif word.lower() == "bearer" and char.isspace():
                    output.append(word + char)
                    self._header = False
                    self._redacted = False
                    self._mode = "secret_wait"
                elif (
                    word
                    and _is_credential_key(word)
                    and (char.isspace() or char in "\"':=")
                ):
                    output.append(word + char)
                    self._header = word.lower() in {"authorization", "cookie"}
                    self._redacted = False
                    self._mode = "secret_wait" if char in ":=" else "label"
                elif char == ":" and re.fullmatch(r"[A-Za-z][A-Za-z0-9-]*", word):
                    output.append(word + char)
                    self._mode = "url_slashes"
                else:
                    output.append(word + char)
            self._previous = char
        return "".join(output)

    def finish(self) -> str:
        """Flush incomplete safe tokens; discard only already-classified values."""
        if self._mode == "url_authority":
            pending = self._safe_url_authority(self._pending)
        elif self._mode == "pem_header":
            pending = "" if self._redacted else OMITTED
        else:
            pending = (
                self._pending if self._mode in {"text", "data", "url_slashes"} else ""
            )
        self._pending = ""
        self._mode = "text"
        self._header = False
        self._quote = ""
        self._escaped = False
        self._previous = ""
        self._word_boundary = True
        self._redacted = False
        self._scheme = ""
        return pending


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
        value = DATA_URI.sub(OMITTED, value)
        value = re.sub(r"[A-Za-z0-9+/=_-]{128,}", OMITTED, value)
        value = re.sub(
            PRIVATE_KEY_BEGIN.pattern + r".*?(?:" + PRIVATE_KEY_END.pattern + r"|\Z)",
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
            lambda match: (
                match[1] + "[REDACTED]"
                if _is_credential_key(re.split(r"[\"'\s:=]", match[1], maxsplit=1)[0])
                else match[0]
            ),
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
            if (
                isinstance(value.get("type"), str)
                and value["type"].lower() in PRIVATE_BLOCK_TYPES
            ):
                return OMITTED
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
                if _is_credential_key(key):
                    safe[key] = "[REDACTED]"
                elif (
                    key.lower() not in TOKEN_COUNTS
                    and re.search(
                        r"(?i)base64|binary|encrypted_content|signature|thinking|reasoning|provider_state|provider_metadata|browser|^_metadata$|^history$|^messages$",
                        key,
                    )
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
