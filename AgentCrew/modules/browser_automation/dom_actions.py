"""DOM operations on an already-selected CDP session, with no session ownership."""

from __future__ import annotations

import math
import time
from contextlib import contextmanager, suppress
from functools import wraps
from typing import Any

from .element_identity import ElementReference
from .js_loader import JavaScriptExecutor, js_loader

_ACTION_TIMEOUT = 2.0
_VERIFY_TIMEOUT = 1.0
_POLL_INTERVAL = 0.05
_ERRORS = {
    "arguments": "Invalid DOM action arguments",
    "not_found": "Element not found before the actionability deadline",
    "frame_geometry": "Frame geometry is transformed or unsupported; DOM dispatch was refused",
    "target_changed": "Element detached or changed identity; action may be incomplete. Refresh context before retrying",
    "disabled": "Element is disabled or aria-disabled",
    "readonly": "Element is read-only; further input was refused",
    "hidden": "Element is not visible in the viewport",
    "unstable": "Element layout did not stabilize before the actionability deadline",
    "intercepted": "Element is covered or does not receive pointer events; dismiss overlays or choose another target",
    "unsupported": "Unsupported element or input type; use a text field, textarea, contenteditable, native select, or checkbox as appropriate",
    "focus_lost": "Element lost keyboard focus; refresh context before retrying",
    "option": "Requested native option is missing or disabled",
    "number": "Number input requires a native numeric literal satisfying its constraints",
    "verification": "DOM action could not be verified; refresh context before retrying",
    "wait_timeout": "Timed out waiting for the requested DOM condition",
    "command": "Browser command or script failed; action may be incomplete. Refresh context before retrying",
}


class _Refusal(Exception):
    def __init__(self, code: str, *, timed_out: bool = False):
        self.code = code if code in _ERRORS else "command"
        self.timed_out = timed_out


def _safe_action(function):
    @wraps(function)
    def guarded(*args, **kwargs):
        try:
            return function(*args, **kwargs)
        except _Refusal as refusal:
            result = {
                "success": False,
                "error": _ERRORS[refusal.code],
                "code": refusal.code,
            }
            if refusal.timed_out:
                result["timed_out"] = True
            return result
        except Exception:
            return {"success": False, "error": _ERRORS["command"]}

    return guarded


def _validate_xpath(xpath: Any) -> None:
    if isinstance(xpath, ElementReference):
        return
    if not isinstance(xpath, str) or not xpath.strip():
        raise _Refusal("arguments")


def _require(result: dict[str, Any]) -> dict[str, Any]:
    if result.get("success") is not True:
        raise _Refusal(result.get("code", "command"))
    return result


def _pause(deadline: float) -> bool:
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        return False
    time.sleep(min(_POLL_INTERVAL, remaining))
    return True


class _Target:
    def __init__(
        self, interface: Any, xpath: str | None, object_id: str, deadline: float
    ):
        self.interface = interface
        self.xpath = xpath
        self.object_id = object_id
        self.deadline = deadline

    def run(self, operation: str, **options: Any) -> dict[str, Any]:
        payload = JavaScriptExecutor.parse_cdp_response(
            self.interface.Runtime.callFunctionOn(
                objectId=self.object_id,
                functionDeclaration=js_loader.get_dom_action_function(),
                arguments=[
                    {"value": value} for value in (self.xpath, operation, options)
                ],
                returnByValue=True,
                awaitPromise=True,
            )
        )
        result = payload.get("result", {}).get("value")
        if not isinstance(result, dict) or not isinstance(result.get("success"), bool):
            raise _Refusal("command")
        return result


@contextmanager
def _target(interface: Any, xpath: str | None):
    deadline = time.monotonic() + _ACTION_TIMEOUT
    reference = xpath if isinstance(xpath, ElementReference) else None
    xpath = reference.locator if reference else xpath
    context = {"contextId": reference.context_id} if reference else {}
    object_id = None
    try:
        while object_id is None:
            payload = JavaScriptExecutor.parse_cdp_response(
                interface.Runtime.evaluate(
                    expression=js_loader.get_dom_target_js(xpath),
                    returnByValue=False,
                    **context,
                    timeout=max(1, int((deadline - time.monotonic()) * 1000)),
                )
            )
            remote = payload.get("result", {})
            if isinstance(remote.get("objectId"), str):
                object_id = remote["objectId"]
            elif reference is not None:
                raise _Refusal("target_changed")
            elif remote.get("subtype") != "null":
                raise _Refusal("command")
            elif not _pause(deadline):
                raise _Refusal("not_found", timed_out=True)
        yield _Target(interface, xpath, object_id, deadline)
    finally:
        if object_id is not None:
            with suppress(Exception):
                interface.Runtime.releaseObject(objectId=object_id)


def _ready(target: _Target, kind: str | None = None) -> dict[str, Any]:
    previous = None
    do_scroll = True
    while True:
        result = target.run("check", kind=kind, scroll=do_scroll, rect=previous)
        if result.get("success") is True:
            rect = result.get("rect")
            if (
                not isinstance(rect, list)
                or len(rect) != 4
                or not all(
                    type(value) in (int, float) and math.isfinite(value)
                    for value in rect
                )
            ):
                raise _Refusal("command")
            if previous is not None:
                return result
            previous = rect
            do_scroll = False
        else:
            if result.get("retry") is not True:
                _require(result)
            previous = None
        if not _pause(target.deadline):
            raise _Refusal(result.get("code", "unstable"), timed_out=True)


def _command(target: _Target, name: str, **parameters: Any) -> None:
    JavaScriptExecutor.parse_cdp_response(
        getattr(target.interface.Input, name)(**parameters)
    )


def _mouse_click(target: _Target, ready: dict[str, Any]) -> None:
    coordinates = {"x": ready["x"], "y": ready["y"], "button": "left", "clickCount": 1}
    _command(target, "dispatchMouseEvent", type="mousePressed", **coordinates)
    _command(target, "dispatchMouseEvent", type="mouseReleased", **coordinates)


def _verify(target: _Target, operation: str, deadline: float, **options: Any) -> None:
    while True:
        result = _require(target.run(operation, **options))
        if result.get("verified") is True:
            return
        if not isinstance(result.get("verified"), bool):
            raise _Refusal("command")
        if not _pause(deadline):
            raise _Refusal("verification", timed_out=True)


def _select(target: _Target, value: str) -> dict[str, Any]:
    result = _require(target.run("select", kind="select", value=value))
    _verify(target, "verify_input", time.monotonic() + _VERIFY_TIMEOUT, value=value)
    return {"success": True, "verified": True, "changed": result.get("changed", True)}


@_safe_action
def click(interface: Any, xpath: str) -> dict[str, Any]:
    """Click once after identity, stable layout, and pointer hit-test checks."""
    _validate_xpath(xpath)
    with _target(interface, xpath) as target:
        ready = _ready(target)
        _mouse_click(target, ready)
        return {
            "success": True,
            "elementInfo": ready["elementInfo"],
            "coordinates": {"x": ready["x"], "y": ready["y"]},
        }


@contextmanager
def _pressed_key(target: _Target, key: dict[str, Any], event_type: str = "keyDown"):
    try:
        _command(target, "dispatchKeyEvent", type=event_type, **key)
        yield
    finally:
        try:
            _command(target, "dispatchKeyEvent", type="keyUp", **key)
        except Exception:
            with suppress(Exception):
                _command(target, "dispatchKeyEvent", type="keyUp", **key)
            raise


def _type_text(target: _Target, value: str) -> None:
    for char in value:
        key = (
            {"key": "Enter", "code": "Enter", "windowsVirtualKeyCode": 13}
            if char == "\n"
            else {"key": char}
        )
        _require(target.run("input_ready", kind="text"))
        with _pressed_key(target, key, "rawKeyDown"):
            _require(target.run("input_ready", kind="text"))
            _command(
                target,
                "dispatchKeyEvent",
                type="char",
                text="\r" if char == "\n" else char,
                **({"windowsVirtualKeyCode": 13} if char == "\n" else {}),
            )


@_safe_action
def input_text(interface: Any, xpath: str, value: str, method: str) -> dict[str, Any]:
    """Replace text using insertText (fill) or per-character CDP key events (type).

    Number inputs use one native value replacement for either method, not key
    events. Native numeric literals must satisfy min/max/step/required, including
    the original value attribute's step base. Empty is allowed only if valid;
    there is no numeric coercion or locale formatting. Exact native value and
    validity are verified after input/change events (emitted only on change).
    File and other specialized inputs remain refused. Native selects retain
    value-based compatibility. Results never contain entered values.
    """
    _validate_xpath(xpath)
    if (
        not isinstance(value, str)
        or not isinstance(method, str)
        or method not in {"fill", "type"}
    ):
        raise _Refusal("arguments")
    with _target(interface, xpath) as target:
        ready = _ready(target, "input")
        if ready["kind"] == "select":
            return {**_select(target, value), "characters_entered": len(value)}
        if ready["kind"] == "number":
            _require(target.run("set_number", kind="number", value=value))
            _verify(
                target, "verify_input", time.monotonic() + _VERIFY_TIMEOUT, value=value
            )
            return {"success": True, "characters_entered": len(value), "verified": True}
        _require(target.run("focus", kind="text"))
        _require(target.run("input_ready", kind="text"))
        if not value:
            key = {"key": "Backspace", "code": "Backspace", "windowsVirtualKeyCode": 8}
            with _pressed_key(target, key):
                pass
        elif method == "fill":
            _command(target, "insertText", text=value)
        else:
            _type_text(target, value)
        deadline = time.monotonic() + _VERIFY_TIMEOUT
        _verify(target, "verify_input", deadline, value=value)
        _require(target.run("commit_input", kind="text", value=value))
        _verify(target, "verify_input", deadline, value=value)
        return {"success": True, "characters_entered": len(value), "verified": True}


@_safe_action
def select_option(interface: Any, xpath: str, value: str) -> dict[str, Any]:
    """Select an enabled native option by value, then verify without echoing it."""
    _validate_xpath(xpath)
    if not isinstance(value, str):
        raise _Refusal("arguments")
    with _target(interface, xpath) as target:
        _ready(target, "select")
        return _select(target, value)


@_safe_action
def set_checked(interface: Any, xpath: str, checked: bool) -> dict[str, Any]:
    """Idempotently set a native checkbox through at most one real click."""
    _validate_xpath(xpath)
    if not isinstance(checked, bool):
        raise _Refusal("arguments")
    with _target(interface, xpath) as target:
        ready = _ready(target, "checkbox")
        changed = ready["checked"] != checked or ready["indeterminate"]
        if changed:
            _mouse_click(target, ready)
        _verify(
            target,
            "verify_checked",
            time.monotonic() + _VERIFY_TIMEOUT,
            checked=checked,
        )
        return {
            "success": True,
            "checked": checked,
            "changed": changed,
            "verified": True,
        }


@_safe_action
def scroll(
    interface: Any, xpath_or_None: str | None, direction: str, amount: float
) -> dict[str, Any]:
    """Scroll the supplied element, or the window, by 1–10000 CSS pixels."""
    if xpath_or_None is not None:
        _validate_xpath(xpath_or_None)
    if (
        not isinstance(direction, str)
        or direction not in {"up", "down", "left", "right"}
        or type(amount) not in (int, float)
        or not 1 <= amount <= 10000
        or not math.isfinite(amount)
    ):
        raise _Refusal("arguments")
    with _target(interface, xpath_or_None) as target:
        result = _require(target.run("scroll", direction=direction, amount=amount))
        return {
            "success": True,
            "scroll_x": result["scroll_x"],
            "scroll_y": result["scroll_y"],
            "at_boundary": result["at_boundary"],
        }


@_safe_action
def wait_for(
    interface: Any,
    condition: str,
    text: str,
    xpath_or_None: str | None,
    timeout_ms: int,
) -> dict[str, Any]:
    """Synchronously wait up to 30000 ms; zero performs one immediate check.

    Conditions: text_visible, text_hidden, url_contains, element_visible,
    element_enabled. Transport and script failures are never treated as absence.
    Text conditions optionally scope their visible-text search to the XPath.
    """
    conditions = {
        "text_visible",
        "text_hidden",
        "url_contains",
        "element_visible",
        "element_enabled",
    }
    if (
        not isinstance(condition, str)
        or condition not in conditions
        or type(timeout_ms) is not int
        or not 0 <= timeout_ms <= 30000
    ):
        raise _Refusal("arguments")
    if xpath_or_None is not None:
        _validate_xpath(xpath_or_None)
    if condition.startswith("element_"):
        _validate_xpath(xpath_or_None)
    elif not isinstance(text, str) or not text.strip():
        raise _Refusal("arguments")
    deadline = time.monotonic() + timeout_ms / 1000
    reference = xpath_or_None if isinstance(xpath_or_None, ElementReference) else None
    locator = reference.locator if reference else xpath_or_None
    expression = js_loader.get_dom_condition_js(condition, text, locator)
    while True:
        result = _require(
            JavaScriptExecutor.execute_once(
                interface,
                expression,
                1000
                if timeout_ms == 0
                else max(1, int((deadline - time.monotonic()) * 1000)),
                **({"context_id": reference.context_id} if reference else {}),
            )
        )
        if result.get("matched") is True:
            return {"success": True, "condition": condition, "matched": True}
        if not isinstance(result.get("matched"), bool):
            raise _Refusal("command")
        if timeout_ms == 0 or not _pause(deadline):
            raise _Refusal("wait_timeout", timed_out=True)


@_safe_action
def scroll_into_view(interface: Any, reference: ElementReference) -> dict[str, Any]:
    """Reveal the pinned node, never reacquiring a replacement at its XPath."""
    _validate_xpath(reference)
    with _target(interface, reference) as target:
        return _require(target.run("scroll_into_view"))


@contextmanager
def checked_file_input(interface: Any, reference: ElementReference):
    """Keep the native node and its selected interface pinned across a transfer."""
    _validate_xpath(reference)
    with _target(interface, reference) as target:
        _ready(target, "file")
        constraints = _require(target.run("file_input"))
        node = JavaScriptExecutor.parse_cdp_response(
            interface.DOM.describeNode(objectId=target.object_id)
        ).get("node", {})
        backend_id = node.get("backendNodeId")
        if type(backend_id) is not int or backend_id <= 0:
            raise _Refusal("command")
        _require(target.run("file_input"))
        yield {
            "backend_node_id": backend_id,
            "multiple": constraints["multiple"],
            "accept": constraints["accept"],
        }


@_safe_action
def resolve_file_input(interface: Any, reference: ElementReference) -> dict[str, Any]:
    """Resolution only; use checked_file_input to keep routing pinned at transfer."""
    with checked_file_input(interface, reference) as result:
        return {"success": True, **result}
