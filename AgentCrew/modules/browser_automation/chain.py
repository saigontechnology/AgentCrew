"""Ordered browser action chain. Preflight rejects the whole chain before side effects."""

from __future__ import annotations

import time
import urllib.parse
from typing import Any

MAX_ACTIONS = 12
MIN_WAIT_MS = 50
MAX_WAIT_MS = 2000
DEFAULT_WAIT_MS = 300
MAX_TOTAL_WAIT_MS = 8000
INPUT_ECHO_LIMIT = 80

_ACTIONS = {
    "open_url",
    "wait",
    "click",
    "scroll_to",
    "input_text",
    "send_key",
    "refresh",
    "visual",
    "get_content",
    "get_visual_context",
}
_SELECTOR_ACTIONS = {"click", "scroll_to", "input_text"}
_OBSERVATIONS = {"get_content", "get_visual_context"}
_VISUAL_ACTIONS = {
    "click",
    "double_click",
    "right_click",
    "hover",
    "drag",
    "scroll",
    "type_text",
}
_VISUAL_MOTION = {"scroll", "drag"}
_BLOCKING_BEFORE_VISUAL = {
    "open_url",
    "refresh",
    "click",
    "scroll_to",
    "input_text",
    "send_key",
}
_MODIFIERS = {"ctrl", "alt", "shift", "meta"}
_ALLOWED_FIELDS = {
    "open_url": {"action", "target_id", "url", "profile"},
    "wait": {"action", "target_id", "ms"},
    "click": {"action", "target_id", "element_uuid", "text"},
    "scroll_to": {"action", "target_id", "element_uuid", "text"},
    "input_text": {"action", "target_id", "element_uuid", "text", "value"},
    "send_key": {"action", "target_id", "value", "modifiers"},
    "refresh": {"action", "target_id"},
    "visual": {
        "action",
        "target_id",
        "visual_action",
        "frame_id",
        "x",
        "y",
        "grid_cell",
        "to_x",
        "to_y",
        "to_grid_cell",
        "delta_x",
        "delta_y",
        "text",
    },
    "get_content": {"action", "target_id"},
    "get_visual_context": {"action", "target_id", "x", "y", "width", "height"},
}
_NUMBER_FIELDS = {"x", "y", "to_x", "to_y", "delta_x", "delta_y", "width", "height"}


class BrowserChainError(RuntimeError):
    """The chain was rejected before any browser side effect."""


def run_browser_action_chain(
    browser_service: Any,
    actions: Any,
    target_id: str | None = None,
) -> str | list[dict[str, Any]]:
    """Run a preflighted browser chain. Failures after the first step are reported."""
    _preflight(actions, target_id)
    executed: list[dict[str, Any]] = []
    observation: dict[str, Any] | None = None
    failure: str | None = None
    for index, step in enumerate(actions, start=1):
        try:
            record, observation = _run_step(browser_service, step, target_id, index)
        except Exception as exc:
            record = _failed_record(index, step, str(exc))
            failure = record["error"]
            executed.append(record)
            break
        executed.append(record)
        if not record["ok"]:
            failure = record["error"]
            break
    report = _format_report(executed, len(actions), target_id, failure)
    if failure is None and observation is not None:
        return _with_observation(report, observation)
    return report


def _preflight(actions: Any, target_id: Any) -> None:
    if target_id is not None and not _nonempty_str(target_id):
        _reject("target_id must be a non-empty string.")
    if actions is None:
        _reject("actions is required.")
    if not isinstance(actions, list):
        _reject("actions must be an array.")
    if not actions or len(actions) > MAX_ACTIONS:
        _reject("actions must contain 1 to 12 steps.")

    total_wait = 0
    seen_blocking = False
    seen_visual = False
    seen_visual_motion = False
    observation_at: int | None = None
    for index, step in enumerate(actions, start=1):
        if not isinstance(step, dict):
            _reject(f"Step {index} must be an object.")
        action = step.get("action")
        if not isinstance(action, str) or action not in _ACTIONS:
            _reject(f"Step {index} has an unknown action.")
        unknown = sorted(set(step) - _ALLOWED_FIELDS[action])
        if unknown:
            _reject(f"Step {index} has unknown fields: {', '.join(unknown)}.")
        _require_step_target(step, index)
        if action in _OBSERVATIONS:
            if observation_at is not None:
                _reject("A chain can include only one observation step.")
            observation_at = index
        if action == "visual":
            if seen_blocking or seen_visual_motion:
                _reject(
                    f"Step {index} visual action cannot follow page navigation, "
                    "DOM interaction, or an earlier visual scroll or drag."
                )
            _require_visual(step, index)
            seen_visual = True
            if step["visual_action"] in _VISUAL_MOTION:
                seen_visual_motion = True
        elif action in {"open_url", "refresh"} and seen_visual:
            _reject("Do not mix page navigation and visual actions in one chain.")
        elif action in _BLOCKING_BEFORE_VISUAL:
            seen_blocking = True
        total_wait += _validate_action_fields(step, index)
    if total_wait > MAX_TOTAL_WAIT_MS:
        _reject(f"Explicit waits total {total_wait} ms, which exceeds 8000 ms.")
    if observation_at is not None and observation_at != len(actions):
        _reject("get_content and get_visual_context must be the final step.")


def _validate_action_fields(step: dict[str, Any], index: int) -> int:
    action = step["action"]
    if action == "open_url":
        url = step.get("url")
        if not _nonempty_str(url) or not _is_http_url(url):
            _reject(f"Step {index} open_url requires an HTTP or HTTPS url.")
        if "profile" in step and not _nonempty_str(step["profile"]):
            _reject(f"Step {index} profile must be a non-empty string.")
        return 0
    if action == "wait":
        ms = step.get("ms", DEFAULT_WAIT_MS)
        if isinstance(ms, bool) or not isinstance(ms, int) or not MIN_WAIT_MS <= ms <= MAX_WAIT_MS:
            _reject(f"Step {index} wait ms must be an integer from 50 to 2000.")
        return ms
    if action in _SELECTOR_ACTIONS:
        _require_one_selector(step, index)
        if action == "input_text" and not isinstance(step.get("value"), str):
            _reject(f"Step {index} input_text requires a string value.")
        return 0
    if action == "send_key":
        if not _nonempty_str(step.get("value")):
            _reject(f"Step {index} send_key requires a value.")
        modifiers = step.get("modifiers", [])
        if not isinstance(modifiers, list) or any(
            not isinstance(item, str) or item not in _MODIFIERS for item in modifiers
        ):
            _reject(f"Step {index} modifiers must be ctrl, alt, shift, or meta.")
        return 0
    if action == "get_visual_context":
        _require_numbers(step, index)
        return 0
    if action == "visual":
        _require_numbers(step, index)
        for name in ("grid_cell", "to_grid_cell", "text"):
            if name in step and not isinstance(step[name], str):
                _reject(f"Step {index} {name} must be a string.")
        return 0
    return 0


def _require_visual(step: dict[str, Any], index: int) -> None:
    visual_action = step.get("visual_action")
    if not isinstance(visual_action, str) or visual_action not in _VISUAL_ACTIONS:
        _reject(f"Step {index} visual_action is missing or unknown.")
    if not _nonempty_str(step.get("frame_id")):
        _reject(f"Step {index} visual frame_id is required.")


def _require_one_selector(step: dict[str, Any], index: int) -> None:
    has_uuid = "element_uuid" in step
    has_text = "text" in step
    if has_uuid and has_text:
        _reject(f"Step {index} must use element_uuid or text, not both.")
    if not has_uuid and not has_text:
        _reject(f"Step {index} requires element_uuid or text.")
    if has_uuid and not _nonempty_str(step.get("element_uuid")):
        _reject(f"Step {index} element_uuid must be a non-empty string.")
    if has_text and not _nonempty_str(step.get("text")):
        _reject(f"Step {index} text must be a non-empty string.")


def _require_step_target(step: dict[str, Any], index: int) -> None:
    if "target_id" in step and not _nonempty_str(step.get("target_id")):
        _reject(f"Step {index} target_id must be a non-empty string.")


def _require_numbers(step: dict[str, Any], index: int) -> None:
    for name in _NUMBER_FIELDS:
        if name in step and not _is_number(step[name]):
            _reject(f"Step {index} {name} must be a number.")


def _run_step(
    service: Any,
    step: dict[str, Any],
    chain_target_id: str | None,
    index: int,
) -> tuple[dict[str, Any], dict[str, Any] | None]:
    action = step["action"]
    target_id = step.get("target_id", chain_target_id)
    if action == "open_url":
        return _open_or_refresh(service, step, target_id, index, refresh=False), None
    if action == "refresh":
        return _open_or_refresh(service, step, target_id, index, refresh=True), None
    if action == "wait":
        ms = step.get("ms", DEFAULT_WAIT_MS)
        time.sleep(ms / 1000)
        return _ok(index, action, f"ms={ms}", target_id), None
    if action == "click":
        return _click_or_scroll(service, step, target_id, index, scroll=False), None
    if action == "scroll_to":
        return _click_or_scroll(service, step, target_id, index, scroll=True), None
    if action == "input_text":
        return _input_text(service, step, target_id, index), None
    if action == "send_key":
        return _send_key(service, step, target_id, index), None
    if action == "visual":
        return _visual(service, step, target_id, index), None
    if action == "get_content":
        return _get_content(service, target_id, index)
    return _get_visual_context(service, step, target_id, index)


def _open_or_refresh(
    service: Any,
    step: dict[str, Any],
    target_id: str | None,
    index: int,
    *,
    refresh: bool,
) -> dict[str, Any]:
    action = "refresh" if refresh else "open_url"
    if refresh:
        result = service.refresh(target_id=target_id)
    else:
        result = service.navigate(
            step["url"],
            profile=step.get("profile") or "Default",
            target_id=target_id,
        )
    error = _failure_text(result)
    if error is not None:
        return _failed(index, action, error, target_id)
    ready = service.wait_until_ready(target_id=target_id)
    ready_state = ready.get("ready") if isinstance(ready, dict) else None
    if ready_state not in {"complete", "timeout"}:
        ready_state = "timeout"
    detail = f"ready={ready_state}"
    if not refresh:
        detail = f"url={step['url']} {detail}"
    return _ok(index, action, detail, target_id)


def _click_or_scroll(
    service: Any,
    step: dict[str, Any],
    target_id: str | None,
    index: int,
    *,
    scroll: bool,
) -> dict[str, Any]:
    action = "scroll_to" if scroll else "click"
    uuid, error, label = _selector_uuid(service, step, target_id, "clickable")
    if error is not None:
        return _failed(index, action, error, target_id, extra=_selector_detail(step, label))
    if scroll:
        result = service.scroll_to_element(uuid, target_id=target_id)
    else:
        result = service.click_element(uuid, target_id=target_id)
    failure = _failure_text(result)
    detail = _selector_detail(step, label, uuid)
    if failure is not None:
        return _failed(index, action, failure, target_id, extra=detail)
    return _ok(index, action, detail, target_id)


def _input_text(
    service: Any,
    step: dict[str, Any],
    target_id: str | None,
    index: int,
) -> dict[str, Any]:
    value = step["value"]
    uuid, error, label = _selector_uuid(service, step, target_id, "input")
    detail = f"{_selector_detail(step, label, uuid)} value={_echo_value(value)}"
    if error is not None:
        return _failed(index, "input_text", error, target_id, extra=detail)
    result = service.input_data(uuid, value, target_id=target_id)
    failure = _failure_text(result)
    if failure is not None:
        return _failed(index, "input_text", failure, target_id, extra=detail)
    return _ok(index, "input_text", detail, target_id)


def _send_key(
    service: Any,
    step: dict[str, Any],
    target_id: str | None,
    index: int,
) -> dict[str, Any]:
    modifiers = step.get("modifiers") or []
    result = service.dispatch_key_event(step["value"], modifiers, target_id=target_id)
    detail = f"value={_echo_value(step['value'])}"
    if modifiers:
        detail += f" modifiers={','.join(modifiers)}"
    failure = _failure_text(result)
    if failure is not None:
        return _failed(index, "send_key", failure, target_id, extra=detail)
    return _ok(index, "send_key", detail, target_id)


def _visual(
    service: Any,
    step: dict[str, Any],
    target_id: str | None,
    index: int,
) -> dict[str, Any]:
    result = service.perform_visual_action(
        action=step["visual_action"],
        frame_id=step["frame_id"],
        target_id=target_id,
        x=step.get("x"),
        y=step.get("y"),
        grid_cell=step.get("grid_cell"),
        to_x=step.get("to_x"),
        to_y=step.get("to_y"),
        to_grid_cell=step.get("to_grid_cell"),
        delta_x=step.get("delta_x"),
        delta_y=step.get("delta_y"),
        text=step.get("text"),
    )
    detail = f"visual_action={step['visual_action']} frame_id={step['frame_id']}"
    if isinstance(step.get("text"), str):
        detail += f" value={_echo_value(step['text'])}"
    failure = _failure_text(result)
    if failure is not None:
        return _failed(index, "visual", failure, target_id, extra=detail)
    return _ok(index, "visual", detail, target_id)


def _get_content(
    service: Any,
    target_id: str | None,
    index: int,
) -> tuple[dict[str, Any], dict[str, Any] | None]:
    result = service.get_page_content(target_id=target_id)
    if isinstance(result, dict) and result.get("success"):
        service.remember_page_content(result.get("content", ""), target_id)
    screenshot = service.capture_screenshot(
        format="jpeg",
        quality=70,
        target_id=target_id,
    )
    failure = _failure_text(result)
    if failure is not None or not isinstance(result, dict) or result.get("success") is not True:
        return _failed(index, "get_content", failure or "Content extraction failed.", target_id), None
    from AgentCrew.modules.browser_automation.tool import _target_suffix

    text = (
        f"[UNIQUE]{result.get('content', 'Cannot get page content. Please try again.')}"
        f"[/UNIQUE]{_target_suffix(service, target_id)}"
    )
    image = screenshot.get("screenshot") if isinstance(screenshot, dict) else None
    if not (isinstance(screenshot, dict) and screenshot.get("success", False)):
        image = None
    detail = f"content_chars={len(str(result.get('content') or ''))}"
    return _ok(index, "get_content", detail, target_id), {"text": text, "image": image}


def _get_visual_context(
    service: Any,
    step: dict[str, Any],
    target_id: str | None,
    index: int,
) -> tuple[dict[str, Any], dict[str, Any] | None]:
    result = service.get_visual_context(
        target_id=target_id,
        x=step.get("x"),
        y=step.get("y"),
        width=step.get("width"),
        height=step.get("height"),
    )
    failure = _failure_text(result)
    if failure is not None or not isinstance(result, dict) or result.get("success") is not True:
        return (
            _failed(
                index,
                "get_visual_context",
                failure or "Visual context failed.",
                target_id,
            ),
            None,
        )
    from AgentCrew.modules.browser_automation.tool import _target_suffix

    text = (
        f"[UNIQUE]{result.get('text', '')}[/UNIQUE]"
        f"{_target_suffix(service, target_id)}"
    )
    screenshot = result.get("screenshot")
    image = screenshot if isinstance(screenshot, dict) else None
    frame_id = result.get("frame_id") or ""
    detail = f"frame_id={frame_id}" if frame_id else "visual context"
    return _ok(index, "get_visual_context", detail, target_id), {
        "text": text,
        "image": image,
    }


def _selector_uuid(
    service: Any,
    step: dict[str, Any],
    target_id: str | None,
    kind: str,
) -> tuple[str | None, str | None, str]:
    if "element_uuid" in step:
        return step["element_uuid"], None, ""
    result = service.resolve_action_target(kind, step["text"], target_id=target_id)
    failure = _failure_text(result)
    if failure is not None or not isinstance(result, dict):
        return None, failure or "Element resolution failed.", step["text"]
    uuid = result.get("uuid")
    if not isinstance(uuid, str) or not uuid:
        return None, "Element resolution did not return a UUID.", step["text"]
    return uuid, None, str(result.get("text") or step["text"])


def _selector_detail(
    step: dict[str, Any],
    label: str = "",
    uuid: str | None = None,
) -> str:
    parts: list[str] = []
    if "text" in step:
        parts.append(f"text={_echo_value(str(step['text']))}")
    if label and label != step.get("text"):
        parts.append(f"matched={_echo_value(label)}")
    if uuid:
        parts.append(f"uuid={uuid}")
    elif "element_uuid" in step:
        parts.append(f"uuid={step['element_uuid']}")
    return " ".join(parts)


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
    detail = extra or "failed"
    return {
        "index": index,
        "action": action,
        "ok": False,
        "detail": _with_target(detail, target_id),
        "error": " ".join(str(error).split()),
    }


def _failed_record(index: int, step: dict[str, Any], error: str) -> dict[str, Any]:
    action = step.get("action")
    action_name = action if isinstance(action, str) else "unknown"
    return _failed(index, action_name, error, step.get("target_id"))


def _format_report(
    executed: list[dict[str, Any]],
    total: int,
    target_id: str | None,
    failure: str | None,
) -> str:
    completed = sum(1 for step in executed if step["ok"])
    failed = sum(1 for step in executed if not step["ok"])
    skipped = total - len(executed)
    status = "stopped" if failure is not None else "completed"
    lines = [
        f"status={status}",
        f"completed={completed}",
        f"failed={failed}",
        f"skipped={skipped}",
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
    return "\n".join(lines)


def _with_observation(report: str, observation: dict[str, Any]) -> list[dict[str, Any]]:
    parts: list[dict[str, Any]] = [
        {"type": "text", "text": f"{report}\n{observation['text']}"}
    ]
    image = observation.get("image")
    if isinstance(image, dict) and image:
        parts.append(image)
    return parts


def _failure_text(result: Any) -> str | None:
    if not isinstance(result, dict):
        return "Browser step returned an invalid result."
    if result.get("success") is False:
        return str(result.get("error") or "Step failed.")
    return None


def _with_target(detail: str, target_id: str | None) -> str:
    if not target_id or f"target_id={target_id}" in detail:
        return detail
    return f"{detail} target_id={target_id}".strip()


def _echo_value(value: str) -> str:
    if len(value) <= INPUT_ECHO_LIMIT:
        return value
    return f"{value[:INPUT_ECHO_LIMIT]}..."


def _is_http_url(url: str) -> bool:
    if any(character.isspace() for character in url):
        return False
    parsed = urllib.parse.urlparse(url)
    return parsed.scheme.lower() in {"http", "https"} and bool(parsed.netloc)


def _nonempty_str(value: Any) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _reject(message: str) -> None:
    raise BrowserChainError(f"Browser action chain rejected: {message}")
