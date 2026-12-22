"""Bounded, data-only browser snapshots and structured semantic differences."""

from __future__ import annotations

import json
import re
import unicodedata
from typing import Any
from uuid import uuid4

MAX_ELEMENTS = 100
MAX_TEXT = 160
MAX_SNAPSHOT_CHARS = 24_000
MAX_OUTPUT_CHARS = 32_000
SNAPSHOT_VERSION = 1
_TEXT_FIELDS = (
    "name",
    "label",
    "placeholder",
    "text",
    "context",
    "dialog",
    "status",
    "alert",
)
_STATE_FIELDS = (
    "enabled",
    "disabled",
    "expanded",
    "selected",
    "checked",
    "focused",
    "indeterminate",
    "required",
    "readonly",
    "pressed",
    "modal",
    "busy",
    "invalid",
)
_EDITABLE_ROLES = {"textbox", "searchbox", "combobox", "spinbutton"}
_VALUE_FIELDS = ("value", "inputValue", "currentValue", "raw_value", "password")
_ID = re.compile(r"[A-Za-z0-9_-]{1,128}\Z")
_SENSITIVE = re.compile(
    r"(?i)\b(?:[a-z][a-z0-9+.-]*://|(?:https?|file|about|blob|data|javascript|mailto|tel):|www\.)[^\s<>\"']*"
    r"|\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b"
    r"|(?<!\w)(?:[A-Z]:[\\/]|\\\\|/|\.{1,2}/|~/)[^\s<>\"']+"
    r"|\b(?:[\w.-]+/)+[\w.-]+(?:[?#][^\s<>\"']*)?"
    r"|\b(?:[\w-]+\.)+(?:com|org|net|io|dev|local|test)(?:[/?:][^\s<>\"']*)?\b"
    r"|\b(?:password|passwd|secret|token|api[_ -]?key|authorization)\s*[:=]\s*\S+"
    r"|\b[A-Za-z0-9_+=-]{40,}\b"
    r"|<[^>]*>"
)


def safe_uuid(value: Any) -> str:
    """Accept only the bounded public reference format, not DOM paths or metadata."""
    return value if isinstance(value, str) and _ID.fullmatch(value) else ""


def sensitive_values(rows: list[dict[str, Any]]) -> tuple[str, ...]:
    """Collect known form values solely for exclusion, never for a snapshot."""
    return tuple(
        sorted(
            {
                value
                for row in rows
                for field in _VALUE_FIELDS
                if isinstance((value := row.get(field)), str) and value.strip()
            },
            key=len,
            reverse=True,
        )
    )


def sanitize_text(
    value: Any, *, limit: int = MAX_TEXT, redactions: tuple[str, ...] = ()
) -> str:
    """Return plain, bounded semantic text with paths, URLs and known values removed."""
    if not isinstance(value, str):
        return ""
    if len(value) > 4096:
        return "[REDACTED: oversized text]"
    for secret in redactions:
        if value == secret or len(secret) >= 3:
            value = value.replace(secret, "[REDACTED]")
        elif secret:
            value = re.sub(
                r"(?<!\w)" + re.escape(secret) + r"(?!\w)", "[REDACTED]", value
            )
    value = unicodedata.normalize("NFKC", value)
    value = "".join(
        char
        for char in value
        if char.isspace() or not unicodedata.category(char).startswith("C")
    )
    value = " ".join(value.split())
    value = _SENSITIVE.sub("[REDACTED]", value)
    return value if len(value) <= limit else value[: limit - 1] + "…"


def _sanitize_element(
    row: dict[str, Any], redactions: tuple[str, ...]
) -> tuple[dict[str, Any], bool]:
    result: dict[str, Any] = {
        "role": sanitize_text(row.get("role"), limit=40, redactions=redactions)
        or "element"
    }
    truncated = isinstance(row.get("role"), str) and len(row["role"]) > 40
    password = row.get("isPassword") is True or any(
        isinstance(row.get(key), str) and row[key].casefold() == "password"
        for key in ("type", "inputType")
    )
    editable = (
        result["role"].casefold() in _EDITABLE_ROLES
        or row.get("editable") is True
        or row.get("contenteditable") is True
    )
    if password:
        result["name"] = "[REDACTED]"
    for field in _TEXT_FIELDS:
        value = row.get(field)
        if password and field not in {"context", "dialog", "status", "alert"}:
            continue
        if editable and field == "text":
            continue
        if isinstance(value, bool) and field in {"dialog", "status", "alert"}:
            result[field] = value
        elif isinstance(value, str) and value:
            result[field] = sanitize_text(value, redactions=redactions)
            truncated |= len(value) > MAX_TEXT
    for field in _STATE_FIELDS:
        value = row.get(field)
        if isinstance(value, bool) or (
            field in {"checked", "pressed"} and value == "mixed"
        ):
            result[field] = value
    contexts = row.get("contexts", [])
    if isinstance(contexts, list):
        clean_contexts = []
        truncated |= len(contexts) > 4
        for context in contexts[:4]:
            if not isinstance(context, dict):
                truncated = True
                continue
            clean = {
                field: sanitize_text(context[field], redactions=redactions)
                for field in ("role", "name", "text")
                if isinstance(context.get(field), str) and context[field]
            }
            truncated |= any(len(context.get(field, "")) > MAX_TEXT for field in clean)
            if reference := safe_uuid(context.get("uuid")):
                clean["uuid"] = reference
            if clean:
                clean_contexts.append(clean)
        if clean_contexts:
            result["contexts"] = clean_contexts
    else:
        truncated = True
    return result, truncated


def _snapshot(rows: list[dict[str, Any]]) -> dict[str, Any]:
    snapshot: dict[str, Any] = {
        "version": SNAPSHOT_VERSION,
        "snapshot_id": uuid4().hex,
        "elements": {},
        "truncated": False,
    }
    redactions = sensitive_values([row for row in rows if isinstance(row, dict)])
    size = 512
    for row in rows:
        if not isinstance(row, dict):
            snapshot["truncated"] = True
            continue
        snapshot["truncated"] |= row.get("truncated") is True
        reference = safe_uuid(row.get("uuid"))
        if not reference:
            if row != {"truncated": True}:
                snapshot["truncated"] = True
            continue
        element, cut = _sanitize_element(row, redactions)
        snapshot["truncated"] |= cut
        size += len(json.dumps({reference: element}, ensure_ascii=False))
        if len(snapshot["elements"]) >= MAX_ELEMENTS or size > MAX_SNAPSHOT_CHARS:
            snapshot["truncated"] = True
            break
        if reference in snapshot["elements"]:
            snapshot["truncated"] = True
            continue
        snapshot["elements"][reference] = element
    return snapshot


def _compatible(previous: Any) -> bool:
    if (
        not isinstance(previous, dict)
        or type(previous.get("version")) is not int
        or previous.get("version") != SNAPSHOT_VERSION
    ):
        return False
    if (
        not safe_uuid(previous.get("snapshot_id"))
        or type(previous.get("truncated")) is not bool
    ):
        return False
    elements = previous.get("elements")
    if not isinstance(elements, dict) or len(elements) > MAX_ELEMENTS:
        return False
    for reference, element in elements.items():
        if not safe_uuid(reference) or not isinstance(element, dict):
            return False
        clean, _ = _sanitize_element(element, ())
        if clean != element:
            return False
    return len(json.dumps(elements, ensure_ascii=False)) <= MAX_SNAPSHOT_CHARS


def _line(prefix: str, reference: str, element: dict[str, Any]) -> str:
    return f"- {prefix} UUID `{reference}`: {json.dumps(element, ensure_ascii=False)}"


def render_observation(
    rows: list[dict[str, Any]],
    previous: dict[str, Any] | None,
    *,
    since: str | None,
    changes: bool,
) -> tuple[str, dict[str, Any]]:
    """Render fresh state, or a structured diff against the latest compatible ID.

    The service supplies visible rows with public UUIDs, including dialog/status
    rows, and owns document/frame isolation. A truncation sentinel is supported.
    No XPath, DOM metadata, raw values or provider objects enter the snapshot.
    """
    if not isinstance(rows, list):
        raise TypeError("Observation rows must be a list")
    if type(changes) is not bool or (since is not None and not isinstance(since, str)):
        raise ValueError(
            "Observation changes must be boolean and since must be a string or null"
        )
    snapshot = _snapshot(rows)
    current = snapshot["elements"]
    diff = (
        changes
        and since is not None
        and _compatible(previous)
        and since == previous["snapshot_id"]
    )
    lines = [f"Browser snapshot `{snapshot['snapshot_id']}`"]
    if diff:
        lines.append("Changes since the latest compatible snapshot:")
        old = previous["elements"]
        incomplete = snapshot["truncated"] or previous["truncated"]
        updates = [
            _line("Observed" if previous["truncated"] else "Added", reference, element)
            if reference not in old
            else _line("Changed", reference, element)
            for reference, element in current.items()
            if reference not in old or element != old[reference]
        ]
        if not incomplete:
            updates.extend(
                _line("Removed", reference, element)
                for reference, element in old.items()
                if reference not in current
            )
        if sum(len(line) + 1 for line in lines + updates) > MAX_OUTPUT_CHARS - 400:
            snapshot["truncated"] = True
            incomplete = True
            updates = [line for line in updates if not line.startswith("- Removed ")]
        lines.extend(
            updates
            or ["No confirmed semantic or state changes among observed elements."]
        )
        if not updates and current:
            references = ", ".join(f"`{reference}`" for reference in list(current)[:5])
            lines.append(f"Observed UUIDs (up to five): {references}")
        if incomplete:
            lines.append(
                "Incomplete snapshot coverage; removals are not inferred. Request fresh interactive state if needed."
            )
    else:
        lines.append("Fresh interactive observation:")
        if changes or since is not None:
            lines.append(
                "No requested compatible latest baseline; showing fresh state instead of differences."
            )
        lines.extend(
            _line("Element", reference, element)
            for reference, element in current.items()
        )
        if not current:
            lines.append("No interactive, dialog or status elements were observed.")
    bounded = []
    size = 0
    for line in lines:
        if size + len(line) + 1 > MAX_OUTPUT_CHARS - 200:
            snapshot["truncated"] = True
            break
        bounded.append(line)
        size += len(line) + 1
    if snapshot["truncated"]:
        bounded.append(
            "Observation truncated; only bounded sanitized state is retained. Removals cannot be inferred."
        )
    return "\n".join(bounded), snapshot
