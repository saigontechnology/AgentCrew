"""Opt-in, depth-limited accessibility observation without AX session mutation."""

from __future__ import annotations

import json
from typing import Any

from .observations import sanitize_text

MAX_AX_DEPTH = 4
MAX_AX_NODES = 200
MAX_AX_OUTPUT_CHARS = 20_000
_EDITABLE_ROLES = {
    "textbox",
    "searchbox",
    "combobox",
    "spinbutton",
    "slider",
    "input",
    "textarea",
}
_FRAME_ROLES = {"iframe", "iframepresentational"}
_STATES = {
    "disabled",
    "expanded",
    "selected",
    "checked",
    "focused",
    "required",
    "readonly",
    "pressed",
    "modal",
    "busy",
}
_UNAVAILABLE = (
    "Accessibility observation unavailable: bounded AX reads are unsupported or failed. "
    "Accessibility was not enabled or disabled by this observation."
)
_MALFORMED = (
    "Accessibility observation unavailable: malformed or unsupported CDP response."
)


def _ax_value(value: Any) -> Any:
    return value.get("value") if isinstance(value, dict) else None


def _properties(node: dict[str, Any]) -> dict[str, Any]:
    properties = node.get("properties", [])
    if not isinstance(properties, list) or len(properties) > 100:
        raise RuntimeError(_MALFORMED)
    result = {}
    for prop in properties:
        if not isinstance(prop, dict) or not isinstance(prop.get("name"), str):
            raise TypeError(_MALFORMED)
        result[prop["name"]] = _ax_value(prop.get("value"))
    return result


def _render_nodes(nodes: Any, frame_id: str | None) -> str:
    if not isinstance(nodes, list) or not nodes:
        raise RuntimeError(_MALFORMED)
    truncated = len(nodes) > MAX_AX_NODES
    bounded = nodes[:MAX_AX_NODES]
    if any(not isinstance(node, dict) for node in bounded):
        raise RuntimeError(_MALFORMED)
    indexed: dict[str, dict[str, Any]] = {}
    props: dict[str, dict[str, Any]] = {}
    parents: dict[str, str] = {}
    redactions = []
    for node in bounded:
        node_id = node.get("nodeId")
        if not isinstance(node_id, str) or not node_id or node_id in indexed:
            raise RuntimeError(_MALFORMED)
        role = _ax_value(node.get("role"))
        if not node.get("ignored") and not isinstance(role, str):
            raise RuntimeError(_MALFORMED)
        children = node.get("childIds", [])
        if not isinstance(children, list) or any(
            not isinstance(child, str) for child in children
        ):
            raise RuntimeError(_MALFORMED)
        truncated |= len(children) > MAX_AX_NODES
        indexed[node_id] = node
        props[node_id] = _properties(node)
        parent = node.get("parentId")
        if isinstance(parent, str):
            if node_id in parents and parents[node_id] != parent:
                raise RuntimeError(_MALFORMED)
            parents[node_id] = parent
        for child in children[:MAX_AX_NODES]:
            if child in parents and parents[child] != node_id:
                raise RuntimeError(_MALFORMED)
            parents[child] = node_id
        value = _ax_value(node.get("value"))
        if isinstance(value, str) and value.strip():
            redactions.append(value)
    secrets = tuple(sorted(set(redactions), key=len, reverse=True))
    root_frames = [
        node.get("frameId")
        for node in bounded
        if str(_ax_value(node.get("role"))).casefold() == "rootwebarea"
    ]
    main_frame = frame_id or (root_frames[0] if root_frames else None)
    root_ids = [
        node_id
        for node_id, node in indexed.items()
        if str(_ax_value(node.get("role"))).casefold() == "rootwebarea"
    ]
    truncated |= any(parent not in indexed for parent in parents.values())
    editable = {
        node_id
        for node_id, node in indexed.items()
        if str(_ax_value(node.get("role"))).casefold() in _EDITABLE_ROLES
        or props[node_id].get("editable") in {True, "plaintext", "richtext"}
        or props[node_id].get("protected") is True
    }
    excluded = {
        node_id
        for node_id, node in indexed.items()
        if str(_ax_value(node.get("role"))).casefold() in _FRAME_ROLES
        or node_id in root_ids[1:]
        or (node.get("frameId") is not None and node.get("frameId") != main_frame)
    }

    def ancestor_in(node_id: str, identities: set[str]) -> bool:
        visited = set()
        while node_id in indexed:
            if node_id in visited:
                raise RuntimeError(_MALFORMED)
            visited.add(node_id)
            if node_id in identities:
                return True
            node_id = parents.get(node_id, "")
        return bool(node_id)

    lines = [
        (
            f"Accessibility observation (main frame only; depth limit {MAX_AX_DEPTH}; "
            "read-only, no action UUIDs):"
        )
    ]
    size = len(lines[0]) + 1
    count = 0
    frames_omitted = bool(excluded)
    for node_id, node in indexed.items():
        if node.get("ignored") or ancestor_in(node_id, excluded):
            continue
        role = sanitize_text(_ax_value(node.get("role")), limit=40, redactions=secrets)
        if role.casefold() == "inlinetextbox":
            continue
        record: dict[str, Any] = {"role": role}
        if ancestor_in(node_id, editable):
            record["name"] = "[editable text omitted]"
        elif name := sanitize_text(_ax_value(node.get("name")), redactions=secrets):
            record["name"] = name
        for key in sorted(_STATES):
            value = props[node_id].get(key)
            if isinstance(value, bool) or (
                key in {"checked", "pressed"} and value == "mixed"
            ):
                record[key] = value
        line = "- " + json.dumps(record, ensure_ascii=False)
        if size + len(line) + 1 > MAX_AX_OUTPUT_CHARS - 240:
            truncated = True
            break
        lines.append(line)
        size += len(line) + 1
        count += 1
    if not count:
        lines.append("No accessible nodes in the bounded main-frame observation.")
    if frames_omitted:
        lines.append("Embedded or unsupported frame subtrees omitted.")
    lines.append(
        "Partial depth-limited view; deeper nodes, editable text, values and DOM metadata are omitted."
    )
    if truncated:
        lines.append("Accessibility observation truncated at the node/text limit.")
    return "\n".join(lines)


def read_accessibility(interface: Any) -> str:
    """Read the selected interface's main-frame AX tree on demand, without enabling AX.

    Uses getFullAXTree with an explicit depth rather than an unbounded page read.
    CDP/browser versions that require Accessibility.enable are unsupported: the
    caller receives a safe RuntimeError, and prior accessibility state is intact.
    """
    from .js_loader import JavaScriptExecutor

    try:
        document = JavaScriptExecutor.parse_cdp_response(
            interface.DOM.getDocument(depth=0, pierce=False)
        )
    except Exception:
        raise RuntimeError(_UNAVAILABLE) from None
    root = document.get("root")
    if (
        not isinstance(root, dict)
        or type(root.get("nodeId")) is not int
        or root["nodeId"] <= 0
    ):
        raise RuntimeError(_MALFORMED)
    frame_id = root.get("frameId")
    if frame_id is not None and (
        not isinstance(frame_id, str) or not frame_id or len(frame_id) > 256
    ):
        raise RuntimeError(_MALFORMED)
    parameters: dict[str, Any] = {"depth": MAX_AX_DEPTH}
    if frame_id:
        parameters["frameId"] = frame_id
    try:
        payload = JavaScriptExecutor.parse_cdp_response(
            interface.Accessibility.getFullAXTree(**parameters)
        )
    except Exception:
        raise RuntimeError(_UNAVAILABLE) from None
    try:
        return _render_nodes(payload.get("nodes"), frame_id)
    except Exception:
        raise RuntimeError(_MALFORMED) from None
