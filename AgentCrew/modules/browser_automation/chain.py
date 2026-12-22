"""Ordered browser actions with side-effect-free preflight and shared tool formatting."""

from __future__ import annotations

import html
import json
import math
import re
import time
import urllib.parse
from typing import Any

MAX_ACTIONS = 12
MIN_WAIT_MS = 50
MAX_WAIT_MS = 2000
DEFAULT_WAIT_MS = 300
DEFAULT_TIMEOUT_MS = 5000
MAX_TOTAL_WAIT_MS = 8000

_SELECTOR_ACTIONS = {"click", "scroll_to", "input_text", "select_option", "set_checked"}
_EXPECT_ACTIONS = _SELECTOR_ACTIONS | {"scroll", "send_key"}
_CONTENT_MODES = ("full", "interactive", "text", "changes", "accessibility")
_CONDITION_FIELDS = {"condition", "text", "element_uuid", "timeout_ms"}
_ELEMENT_FIELDS = {"element_uuid", "text", "selector", "document_frame_id", "expect"}
_OBSERVATIONS = {"get_content", "get_visual_context"}
_VISUAL_MOTION = {"scroll", "drag"}
_BLOCKING_BEFORE_VISUAL = {
    "open_url",
    "refresh",
    "click",
    "scroll_to",
    "input_text",
    "send_key",
    "select_option",
    "set_checked",
    "scroll",
}
_MODIFIERS = {"ctrl", "alt", "shift", "meta"}
_TEXT_CONDITIONS = {"text_visible", "text_hidden", "url_contains"}
_ELEMENT_CONDITIONS = {"element_visible", "element_enabled"}
_VISUAL_FIELDS = {
    "x",
    "y",
    "grid_cell",
    "to_x",
    "to_y",
    "to_grid_cell",
    "delta_x",
    "delta_y",
    "text",
}
_ZOOM_FIELDS = {"x", "y", "width", "height"}
_UNEXPECTED_ERROR = (
    "Browser step failed unexpectedly. Re-observe the page before retrying."
)
_CONFIRMATION_ERROR = (
    "Confirmation unavailable. The action was dispatched; "
    "do not repeat it solely to obtain a crop."
)
_ERROR_PAYLOAD = re.compile(
    r"Traceback \(most recent call last\)|"
    r"\b\w*(?:Error|Exception)\s*\(|"
    r"[\"']?\b(?:input_?value|password|secret|token|authorization|cookie|"
    r"value|text|key|exceptionDetails)[\"']?\s*[:=]",
    re.IGNORECASE,
)
_ALLOWED_FIELDS = {
    "open_url": {"action", "target_id", "url", "profile"},
    "wait": {"action", "target_id", "ms"},
    "wait_for": {
        "action",
        "target_id",
        "condition",
        "text",
        "element_uuid",
        "timeout_ms",
    },
    "click": {"action", "target_id"} | _ELEMENT_FIELDS,
    "scroll_to": {"action", "target_id"} | _ELEMENT_FIELDS,
    "scroll": {"action", "target_id", "direction", "amount", "element_uuid", "expect"},
    "set_checked": {"action", "target_id", "checked"} | _ELEMENT_FIELDS,
    "input_text": {"action", "target_id", "value", "method"} | _ELEMENT_FIELDS,
    "select_option": {"action", "target_id", "value"} | _ELEMENT_FIELDS,
    "send_key": {"action", "target_id", "value", "modifiers", "expect"},
    "refresh": {"action", "target_id"},
    "visual": {"action", "target_id", "visual_action", "frame_id"} | _VISUAL_FIELDS,
    "get_content": {"action", "target_id", "mode", "since", "document_frame_id"},
    "get_visual_context": {"action", "target_id"} | _ZOOM_FIELDS,
}


class BrowserChainError(RuntimeError):
    """The request was rejected before any browser side effect."""


def run_browser_action_chain(
    browser_service: Any,
    actions: Any,
    target_id: str | None = None,
) -> str | list[dict[str, Any]]:
    """Validate every step before dispatch, then stop on the first runtime failure."""
    _preflight(actions, target_id, browser_service)
    executed: list[dict[str, Any]] = []
    observation = None
    failure = None
    for index, step in enumerate(actions, start=1):
        record, observation = _execute_step(browser_service, step, target_id, index)
        executed.append(record)
        if not record["ok"]:
            failure = record["error"]
            break
    report = _format_report(executed, len(actions), target_id, failure)
    if failure is None and observation is not None:
        return format_browser_observation(observation, report)
    if failure is None and executed[-1].get("image"):
        return format_browser_observation(
            {"text": report, "image": executed[-1]["image"]}
        )
    return report


def run_browser_action(
    service: Any,
    step: dict[str, Any],
    allowed_actions: set[str],
) -> tuple[dict[str, Any], dict[str, Any] | None]:
    """Use the same preflight and dispatch for a standalone UUID or semantic target."""
    if (
        not isinstance(step, dict)
        or not isinstance(step.get("action"), str)
        or step["action"] not in allowed_actions
    ):
        _reject("Unsupported standalone action.")
    _preflight([step], None, service)
    if step["action"] in _SELECTOR_ACTIONS and "text" in step:
        _reject("Standalone actions require element_uuid or selector, not text.")
    return _execute_step(service, step, None, 1)


def _execute_step(
    service: Any,
    step: dict[str, Any],
    target_id: str | None,
    index: int,
) -> tuple[dict[str, Any], dict[str, Any] | None]:
    dispatch = {"dispatched": False}
    effective_target = step.get("target_id", target_id)
    try:
        record, observation = _run_step(service, step, target_id, index, dispatch)
    except Exception:
        record = _failed(index, step["action"], _UNEXPECTED_ERROR, effective_target)
        observation = None
    if "expect" in step:
        dispatched = (
            "true"
            if record["ok"]
            else ("unknown" if dispatch["dispatched"] else "false")
        )
        record["dispatched"] = dispatched
        record["detail"] += f" dispatched={dispatched}"
        if not record["ok"]:
            record["verification"] = "not_run"
            record["detail"] += " verification=not_run"
        else:
            try:
                result = _wait_for(service, step["expect"], effective_target)
                error = _failure_text(result, step.get("value"))
            except Exception:
                error = "Expectation verification failed unexpectedly."
            if error is not None:
                record["ok"] = False
                record["error"] = (
                    f"Action was dispatched once; verification failed: {error} "
                    "Inspect the page before retrying; do not repeat the action solely "
                    "because verification timed out."
                )
                record["verification"] = "failed"
                record["detail"] += " verified=false verification=failed"
            else:
                record["verification"] = "succeeded"
                record["detail"] += " verified=true verification=succeeded"
    return record, observation


def _preflight(actions: Any, target_id: Any, service: Any = None) -> None:
    if target_id is not None and not _nonempty_str(target_id):
        _reject("target_id must be a non-empty string.")
    if not isinstance(actions, list):
        _reject("actions must be an array.")
    if not actions or len(actions) > MAX_ACTIONS:
        _reject("actions must contain 1 to 12 steps.")

    total_wait = 0
    blocked_visual: set[str | None] = set()
    seen_visual: set[str | None] = set()
    invalid_uuids: set[str | None] = set()
    active_target = _active_target_id(service)
    for index, step in enumerate(actions, start=1):
        if not isinstance(step, dict):
            _reject(f"Step {index} must be an object.")
        action = step.get("action")
        if not isinstance(action, str) or action not in _ALLOWED_FIELDS:
            _reject(f"Step {index} has an unknown action.")
        if set(step) - _ALLOWED_FIELDS[action]:
            _reject(f"Step {index} has unknown fields for {action}.")
        if "target_id" in step and not _nonempty_str(step["target_id"]):
            _reject(f"Step {index} target_id must be a non-empty string.")
        effective_target = step.get("target_id", target_id) or active_target
        total_wait += _validate_action_fields(step, index)
        if "document_frame_id" in step:
            if not _nonempty_str(step["document_frame_id"]):
                _reject(f"Step {index} document_frame_id must be a non-empty string.")
            if not (
                (action in _SELECTOR_ACTIONS and "selector" in step)
                or (
                    action == "get_content"
                    and step.get("mode") in ("interactive", "changes")
                )
            ):
                _reject(
                    f"Step {index} document_frame_id requires a selector action or interactive/changes observation."
                )
        if "expect" in step:
            expect = step["expect"]
            if action not in _EXPECT_ACTIONS or not isinstance(expect, dict):
                _reject(
                    f"Step {index} expect must be an object on a DOM or key action."
                )
            if set(expect) - _CONDITION_FIELDS:
                _reject(f"Step {index} expect has unknown fields.")
            total_wait += _validate_condition(expect, index)
        if _references_uuid(step) and effective_target in invalid_uuids:
            _reject(
                f"Step {index} cannot reuse an element UUID after open_url or refresh "
                "on the same target. Re-observe or use a fresh semantic/text selector without UUID context."
            )
        if action in _OBSERVATIONS and index != len(actions):
            _reject("get_content and get_visual_context must be the final step.")
        if action == "visual":
            if effective_target in blocked_visual:
                _reject(
                    f"Step {index} visual action cannot follow page navigation, "
                    "DOM interaction, or an earlier visual scroll or drag on the same target."
                )
            seen_visual.add(effective_target)
            if step["visual_action"] in _VISUAL_MOTION:
                blocked_visual.add(effective_target)
        elif action in {"open_url", "refresh"}:
            if effective_target in seen_visual:
                _reject(
                    "Do not mix page navigation and visual actions on the same target."
                )
            invalid_uuids.add(effective_target)
            blocked_visual.add(effective_target)
        elif action in _BLOCKING_BEFORE_VISUAL:
            blocked_visual.add(effective_target)
    if total_wait > MAX_TOTAL_WAIT_MS:
        _reject(f"Requested waits total {total_wait} ms, which exceeds 8000 ms.")


def _validate_action_fields(step: dict[str, Any], index: int) -> int:
    action = step["action"]
    if action == "open_url":
        url = step.get("url")
        if not _nonempty_str(url) or not _is_http_url(url):
            _reject(f"Step {index} open_url requires an HTTP or HTTPS url.")
        if "profile" in step and not _nonempty_str(step["profile"]):
            _reject(f"Step {index} profile must be a non-empty string.")
    elif action == "wait":
        return _integer_range(
            step.get("ms", DEFAULT_WAIT_MS), "wait ms", MIN_WAIT_MS, MAX_WAIT_MS, index
        )
    elif action == "wait_for":
        return _validate_condition(step, index)
    elif action in _SELECTOR_ACTIONS:
        _require_one_selector(step, index)
        if action in {"input_text", "select_option"} and not _valid_text(
            step.get("value")
        ):
            _reject(f"Step {index} {action} requires a string value.")
        if action == "input_text" and step.get("method", "fill") not in (
            "fill",
            "type",
        ):
            _reject(f"Step {index} input_text method must be fill or type.")
        if action == "set_checked" and not isinstance(step.get("checked"), bool):
            _reject(f"Step {index} set_checked requires a boolean checked.")
    elif action == "scroll":
        if step.get("direction") not in ("up", "down", "left", "right"):
            _reject(f"Step {index} scroll direction must be up, down, left, or right.")
        _integer_range(step.get("amount", 500), "scroll amount", 1, 10000, index)
        if "element_uuid" in step and not _nonempty_str(step["element_uuid"]):
            _reject(f"Step {index} element_uuid must be a non-empty string.")
    elif action == "send_key":
        from .js_loader import JavaScriptExecutor

        if not _nonempty_str(step.get("value")):
            _reject(f"Step {index} send_key requires a value.")
        try:
            key_definition = JavaScriptExecutor._get_key_definition(step["value"])
        except (TypeError, ValueError, OverflowError):
            key_definition = None
        if key_definition is None:
            _reject(
                f"Step {index} send_key requires a supported key name or character."
            )
        modifiers = step.get("modifiers", [])
        if not isinstance(modifiers, list) or any(
            not isinstance(item, str) or item not in _MODIFIERS for item in modifiers
        ):
            _reject(f"Step {index} modifiers must be ctrl, alt, shift, or meta.")
    elif action == "get_content":
        if step.get("mode", "full") not in _CONTENT_MODES:
            _reject(
                f"Step {index} content mode must be full, interactive, text, changes, or accessibility."
            )
        if "since" in step and (
            step.get("mode") != "changes" or not _nonempty_str(step["since"])
        ):
            _reject(
                f"Step {index} since must be a non-empty snapshot ID with mode=changes."
            )
    elif action == "get_visual_context":
        from .visual import VisualCoordinateError, validate_zoom

        try:
            validate_zoom(**{name: step[name] for name in _ZOOM_FIELDS if name in step})
        except VisualCoordinateError as exc:
            _reject(f"Step {index} {exc}")
    elif action == "visual":
        from .visual import VisualCoordinateError, validate_visual_action

        if not _nonempty_str(step.get("frame_id")):
            _reject(f"Step {index} visual frame_id is required.")
        try:
            validate_visual_action(
                step.get("visual_action"),
                **{name: step[name] for name in _VISUAL_FIELDS if name in step},
            )
        except VisualCoordinateError as exc:
            _reject(f"Step {index} {exc}")
    return 0


def _integer_range(value: Any, name: str, low: int, high: int, index: int) -> int:
    if (
        isinstance(value, bool)
        or not isinstance(value, int)
        or not low <= value <= high
    ):
        _reject(f"Step {index} {name} must be an integer from {low} to {high}.")
    return value


def _require_one_selector(step: dict[str, Any], index: int) -> None:
    if sum(name in step for name in ("element_uuid", "text", "selector")) != 1:
        _reject(
            f"Step {index} must use element_uuid or text, not both, or selector alone (mutually exclusive)."
        )
    for name in ("element_uuid", "text"):
        if name in step and not _nonempty_str(step[name]):
            _reject(f"Step {index} {name} must be a non-empty string.")
    if "selector" in step:
        from .selectors import validate_selector

        try:
            validate_selector(step["selector"])
        except ValueError as exc:
            _reject(f"Step {index} invalid selector: {exc}")


def _validate_condition(condition: dict[str, Any], index: int) -> int:
    name = condition.get("condition")
    if not isinstance(name, str) or name not in _TEXT_CONDITIONS | _ELEMENT_CONDITIONS:
        _reject(f"Step {index} wait_for condition is missing or unknown.")
    required, forbidden = (
        ("text", "element_uuid")
        if name in _TEXT_CONDITIONS
        else ("element_uuid", "text")
    )
    if forbidden in condition or not _nonempty_str(condition.get(required)):
        _reject(f"Step {index} {name} requires {required} and forbids {forbidden}.")
    return _integer_range(
        condition.get("timeout_ms", DEFAULT_TIMEOUT_MS),
        "timeout_ms",
        1,
        MAX_TOTAL_WAIT_MS,
        index,
    )


def _references_uuid(step: dict[str, Any]) -> bool:
    selector = step.get("selector", {})
    within = selector.get("within", {}) if isinstance(selector, dict) else {}
    return (
        "element_uuid" in step
        or "element_uuid" in step.get("expect", {})
        or (isinstance(within, dict) and "element_uuid" in within)
    )


def _wait_for(service: Any, condition: dict[str, Any], target_id: str | None) -> Any:
    kwargs = {
        name: condition[name] for name in ("text", "element_uuid") if name in condition
    }
    kwargs["timeout_ms"] = condition.get("timeout_ms", DEFAULT_TIMEOUT_MS)
    if target_id is not None:
        kwargs["target_id"] = target_id
    return service.wait_for(condition["condition"], **kwargs)


def _run_step(
    service: Any,
    step: dict[str, Any],
    chain_target_id: str | None,
    index: int,
    dispatch: dict[str, bool],
) -> tuple[dict[str, Any], dict[str, Any] | None]:
    action = step["action"]
    target_id = step.get("target_id", chain_target_id)
    if action in {"open_url", "refresh"}:
        return _open_or_refresh(service, step, target_id, index), None
    if action == "wait":
        ms = step.get("ms", DEFAULT_WAIT_MS)
        time.sleep(ms / 1000)
        return _ok(index, action, f"ms={ms}", target_id), None
    if action == "wait_for":
        result = _wait_for(service, step, target_id)
        detail = f"condition={step['condition']} timeout_ms={step.get('timeout_ms', DEFAULT_TIMEOUT_MS)}"
        return _result_record(index, action, result, detail, target_id), None
    if action in _SELECTOR_ACTIONS:
        return _element_action(service, step, target_id, index, dispatch), None
    if action == "scroll":
        dispatch["dispatched"] = True
        result = service.scroll(
            step["direction"],
            amount=step.get("amount", 500),
            element_uuid=step.get("element_uuid"),
            target_id=target_id,
        )
        detail = f"direction={step['direction']} amount={step.get('amount', 500)}"
        detail += _safe_result_fields(result, ("scroll_x", "scroll_y", "at_boundary"))
        return _result_record(index, action, result, detail, target_id), None
    if action == "send_key":
        dispatch["dispatched"] = True
        result = service.dispatch_key_event(
            step["value"], step.get("modifiers") or [], target_id=target_id
        )
        detail = f"key_chars={len(step['value'])} modifiers={','.join(step.get('modifiers') or []) or 'none'}"
        return _result_record(
            index, action, result, detail, target_id, step["value"]
        ), None
    if action == "visual":
        result = service.perform_visual_action(
            action=step["visual_action"],
            frame_id=step["frame_id"],
            target_id=target_id,
            **{name: step.get(name) for name in _VISUAL_FIELDS},
        )
        detail = f"visual_action={step['visual_action']} frame_id={step['frame_id']}"
        if isinstance(step.get("text"), str):
            detail += f" input_chars={len(step['text'])}"
        for name in sorted(_VISUAL_FIELDS - {"text"}):
            if step.get(name) is not None:
                detail += f" {name}={step[name]}"
        if isinstance(result, dict) and result.get("confirmation_error"):
            diagnostic = _safe_diagnostic(
                result["confirmation_error"], _CONFIRMATION_ERROR, step.get("text")
            )
            detail += f"\nconfirmation_error={diagnostic}"
        record = _result_record(
            index, action, result, detail, target_id, step.get("text")
        )
        if record["ok"] and isinstance(result.get("confirmation"), dict):
            record["image"] = result["confirmation"]
        return record, None
    if action == "get_content":
        return _get_content(service, step, target_id, index)
    return _get_visual_context(service, step, target_id, index)


def _open_or_refresh(
    service: Any,
    step: dict[str, Any],
    target_id: str | None,
    index: int,
) -> dict[str, Any]:
    action = step["action"]
    result = (
        service.refresh(target_id=target_id)
        if action == "refresh"
        else service.navigate(
            step["url"], profile=step.get("profile", "Default"), target_id=target_id
        )
    )
    error = _failure_text(result)
    if error is not None:
        return _failed(index, action, error, target_id)
    ready = service.wait_until_ready(target_id=target_id)
    error = _failure_text(ready)
    if error is not None:
        return _failed(index, action, error, target_id)
    ready_state = ready.get("ready")
    if ready_state not in {"complete", "timeout"}:
        return _failed(
            index, action, "Ready wait returned an invalid state.", target_id
        )
    detail = f"ready={ready_state}"
    if action == "open_url":
        detail = f"url={step['url']} {detail}"
    return _ok(index, action, detail, target_id)


def _element_action(
    service: Any,
    step: dict[str, Any],
    target_id: str | None,
    index: int,
    dispatch: dict[str, bool],
) -> dict[str, Any]:
    action = step["action"]
    kind = "input" if action in {"input_text", "select_option"} else "clickable"
    uuid, error = _selector_uuid(service, step, target_id, kind)
    detail = f"uuid={uuid}" if uuid else "selector=unresolved"
    if "text" in step:
        detail += f" selector_chars={len(step['text'])}"
    if action in {"input_text", "select_option"}:
        detail += f" value_chars={len(step['value'])}"
    if action == "input_text":
        detail += f" method={step.get('method', 'fill')}"
    if error is not None:
        return _failed(index, action, error, target_id, extra=detail)
    dispatch["dispatched"] = True
    if action == "click":
        result = service.click_element(uuid, target_id=target_id)
    elif action == "scroll_to":
        result = service.scroll_to_element(uuid, target_id=target_id)
    elif action == "input_text":
        kwargs = {"method": "type"} if step.get("method", "fill") == "type" else {}
        result = service.input_data(uuid, step["value"], target_id=target_id, **kwargs)
    elif action == "select_option":
        result = service.select_option(uuid, step["value"], target_id=target_id)
    else:
        result = service.set_checked(uuid, step["checked"], target_id=target_id)
        detail += f" checked={str(step['checked']).lower()}"
    fields = ("checked",) if "expect" in step else ("verified", "checked")
    detail += _safe_result_fields(result, fields)
    input_value = step["value"] if action in {"input_text", "select_option"} else None
    return _result_record(index, action, result, detail, target_id, input_value)


def _get_content(
    service: Any,
    step: dict[str, Any],
    target_id: str | None,
    index: int,
) -> tuple[dict[str, Any], dict[str, Any] | None]:
    mode = step.get("mode", "full")
    kwargs = {"target_id": target_id} if target_id else {}
    if mode != "full":
        kwargs["mode"] = mode
    for name in ("since", "document_frame_id"):
        if name in step:
            kwargs[name] = step[name]
    result = service.get_page_content(**kwargs)
    failure = _failure_text(result)
    if failure is not None:
        return _failed(index, "get_content", failure, target_id), None
    content = result.get("content", "")
    if not isinstance(content, str):
        return _failed(
            index,
            "get_content",
            "Content extraction returned invalid content.",
            target_id,
        ), None
    service.remember_page_content(content, target_id)
    image = None
    warning = ""
    if mode == "full":
        screenshot_kwargs = {"format": "jpeg", "quality": 70}
        if target_id:
            screenshot_kwargs["target_id"] = target_id
        try:
            screenshot = service.capture_screenshot(**screenshot_kwargs)
            screenshot_error = _failure_text(screenshot)
            if screenshot_error is None and _is_image_part(
                screenshot.get("screenshot")
            ):
                image = screenshot["screenshot"]
            else:
                warning = f"\nScreenshot unavailable: {screenshot_error or 'Invalid image result.'}"
        except Exception:
            warning = "\nScreenshot unavailable: Capture failed. Use a fresh observation if an image is needed."
    detail = f"mode={mode} content_chars={len(content)}"
    return _ok(index, "get_content", detail, target_id), {
        "text": content,
        "image": image,
        "unique": True,
        "suffix": f"{target_suffix(service, target_id)}{warning}",
    }


def _get_visual_context(
    service: Any,
    step: dict[str, Any],
    target_id: str | None,
    index: int,
) -> tuple[dict[str, Any], dict[str, Any] | None]:
    kwargs = {name: step[name] for name in _ZOOM_FIELDS if name in step}
    if target_id is not None:
        kwargs["target_id"] = target_id
    result = service.get_visual_context(**kwargs)
    failure = _failure_text(result)
    if failure is not None:
        return _failed(index, "get_visual_context", failure, target_id), None
    image = result.get("screenshot")
    if not _is_image_part(image) or not _nonempty_str(result.get("frame_id")):
        return _failed(
            index,
            "get_visual_context",
            "Visual observation did not return an image and frame. Re-observe before acting.",
            target_id,
        ), None
    return _ok(
        index, "get_visual_context", f"frame_id={result.get('frame_id', '')}", target_id
    ), {
        "text": str(result.get("text") or ""),
        "image": image if isinstance(image, dict) else None,
        "unique": True,
        "suffix": target_suffix(service, target_id),
    }


def _is_image_part(image: Any) -> bool:
    if not isinstance(image, dict):
        return False
    if image.get("type") == "image_url":
        payload = image.get("image_url")
        return isinstance(payload, dict) and _nonempty_str(payload.get("url"))
    if image.get("type") == "image":
        payload = image.get("source")
        return isinstance(payload, dict) and _nonempty_str(payload.get("data"))
    return False


def _selector_uuid(
    service: Any,
    step: dict[str, Any],
    target_id: str | None,
    kind: str,
) -> tuple[str | None, str | None]:
    if "element_uuid" in step:
        return step["element_uuid"], None
    if "selector" in step:
        kwargs = {"selector": step["selector"]}
        if target_id is not None:
            kwargs["target_id"] = target_id
        if "document_frame_id" in step:
            kwargs["document_frame_id"] = step["document_frame_id"]
        result = service.resolve_action_target(kind, **kwargs)
    else:
        result = service.resolve_action_target(kind, step["text"], target_id=target_id)
    failure = _failure_text(result)
    if failure is not None:
        return None, failure
    uuid = result.get("uuid")
    if not _nonempty_str(uuid):
        return None, "Element resolution did not return a UUID."
    return uuid, None


def _safe_result_fields(result: Any, fields: tuple[str, ...]) -> str:
    if not isinstance(result, dict):
        return ""
    parts = []
    for name in fields:
        value = result.get(name)
        if isinstance(value, bool):
            parts.append(f"{name}={str(value).lower()}")
        elif (
            name in {"scroll_x", "scroll_y"}
            and isinstance(value, (int, float))
            and math.isfinite(value)
        ):
            parts.append(f"{name}={value}")
    return " " + " ".join(parts) if parts else ""


def _result_record(
    index: int,
    action: str,
    result: Any,
    detail: str,
    target_id: str | None,
    input_value: str | None = None,
) -> dict[str, Any]:
    error = _failure_text(result, input_value)
    if error is not None:
        return _failed(index, action, error, target_id, extra=detail)
    return _ok(index, action, detail, target_id)


def _ok(index: int, action: str, detail: str, target_id: str | None) -> dict[str, Any]:
    return {
        "index": index,
        "action": action,
        "ok": True,
        "detail": _with_target(detail, target_id),
        "error": "",
    }


def _failed(
    index: int,
    action: str,
    error: str,
    target_id: str | None,
    extra: str = "",
) -> dict[str, Any]:
    return {
        "index": index,
        "action": action,
        "ok": False,
        "detail": _with_target(extra or "failed", target_id),
        "error": str(error),
    }


def _format_report(
    executed: list[dict[str, Any]],
    total: int,
    target_id: str | None,
    failure: str | None,
) -> str:
    lines = [
        f"status={'stopped' if failure is not None else 'completed'}",
        f"completed={sum(1 for step in executed if step['ok'])}",
        f"failed={sum(1 for step in executed if not step['ok'])}",
        f"skipped={total - len(executed)}",
    ]
    if target_id:
        lines.append(f"target_id={target_id}")
    for step in executed:
        outcome = "success" if step["ok"] else "failed"
        lines.append(
            f"index={step['index']} action={step['action']} {outcome} {step['detail']}".rstrip()
        )
    if failure:
        lines.append(f"error: {failure}")
    return _escape_unique_delimiters("\n".join(lines))


def format_browser_observation(
    observation: dict[str, Any],
    report: str = "",
) -> list[dict[str, Any]]:
    """Keep terminal observation text UNIQUE, with an optional image after it."""
    text = _escape_unique_delimiters(observation["text"])
    if observation.get("unique"):
        suffix = _escape_unique_delimiters(observation.get("suffix", ""))
        text = f"[UNIQUE]{text}[/UNIQUE]{suffix}"
    if report:
        text = f"{_escape_unique_delimiters(report)}\n{text}"
    parts = [{"type": "text", "text": text}]
    image = observation.get("image")
    if isinstance(image, dict) and image:
        parts.append(image)
    return parts


def _failure_text(result: Any, input_value: str | None = None) -> str | None:
    if not isinstance(result, dict):
        return "Browser step returned an invalid result."
    if result.get("success") is not True:
        return _safe_diagnostic(
            result.get("error"), "Browser step did not report success.", input_value
        )
    if result.get("verified") is False:
        return _safe_diagnostic(
            result.get("error"), "Browser step verification failed.", input_value
        )
    return None


def _active_target_id(service: Any) -> str | None:
    active = getattr(service, "active_target_id", None)
    if _nonempty_str(active):
        return active
    session = getattr(service, "_active_session", None)
    active = getattr(session, "target_id", None)
    return active if _nonempty_str(active) else None


def target_suffix(service: Any, explicit: str | None) -> str:
    """Report a target without connecting, listing, or creating a page."""
    target = explicit or _active_target_id(service)
    return f"\ntarget_id={target}" if target else ""


def _with_target(detail: str, target_id: str | None) -> str:
    return f"{detail} target_id={target_id}".strip() if target_id else detail


def _safe_diagnostic(value: Any, fallback: str, input_value: str | None = None) -> str:
    """Omit payloads and distinctive echoes only in the consuming action's errors."""
    if not _nonempty_str(value) or _ERROR_PAYLOAD.search(value):
        return fallback
    if (
        isinstance(input_value, str)
        and len(input_value) >= 8
        and (
            len(input_value) >= 16
            or any(not char.isalnum() and not char.isspace() for char in input_value)
        )
    ):
        variants = (
            input_value,
            repr(input_value)[1:-1],
            json.dumps(input_value, ensure_ascii=True)[1:-1],
            html.escape(input_value),
            urllib.parse.quote(input_value, safe=""),
        )
        if any(variant in value for variant in variants):
            return fallback
    return value


def _escape_unique_delimiters(text: str) -> str:
    for marker in ("[UNIQUE]", "[/UNIQUE]"):
        text = text.replace(marker, marker.replace("[", "&#91;").replace("]", "&#93;"))
    return text


def _is_http_url(url: str) -> bool:
    if any(character.isspace() for character in url):
        return False
    try:
        parsed = urllib.parse.urlparse(url)
    except ValueError:
        return False
    return parsed.scheme.lower() in {"http", "https"} and bool(parsed.netloc)


def _valid_text(value: Any) -> bool:
    return isinstance(value, str) and not any(
        0xD800 <= ord(char) <= 0xDFFF for char in value
    )


def _nonempty_str(value: Any) -> bool:
    return _valid_text(value) and bool(value.strip())


def _reject(message: str) -> None:
    raise BrowserChainError(f"Browser action chain rejected: {message}")
