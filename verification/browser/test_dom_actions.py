"""Offline DOM checks: fake CDP, actual loader scripts in Node, no browser/profile."""

from __future__ import annotations

import json
import shutil
import subprocess
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from AgentCrew.modules.browser_automation import dom_actions as actions
from AgentCrew.modules.browser_automation.js_loader import JavaScriptExecutor, js_loader


def reply(value=None, *, remote=False):
    result = (
        {"type": "object", "objectId": "pinned-node"}
        if remote
        else {"type": "object", "value": value}
    )
    matched = {"id": 7, "result": {"result": result}}
    return matched, [{"method": "Runtime.consoleAPICalled", "params": {}}, matched]


def ready(kind="text"):
    return {
        "success": True,
        "kind": kind,
        "x": 25,
        "y": 30,
        "rect": [0, 0, 50, 60],
        "checked": False,
        "indeterminate": False,
        "elementInfo": {
            "tagName": "input",
            "left": 0,
            "top": 0,
            "width": 50,
            "height": 60,
        },
    }


class FakeSession:
    def __init__(self):
        self.kind = "text"
        self.value = "initial"
        self.checked = False
        self.selected = False
        self.toggle = True
        self.operations = []
        self.overrides = {}
        self.checks = []
        self.Runtime = SimpleNamespace(
            evaluate=Mock(return_value=reply(remote=True)),
            callFunctionOn=Mock(side_effect=self.call),
            releaseObject=Mock(return_value=({"id": 8, "result": {}}, [])),
        )
        self.Input = SimpleNamespace(
            insertText=Mock(side_effect=self.insert),
            dispatchKeyEvent=Mock(side_effect=self.key),
            dispatchMouseEvent=Mock(side_effect=self.mouse),
        )

    def call(self, **kwargs):
        xpath, operation, options = [item["value"] for item in kwargs["arguments"]]
        assert kwargs["objectId"] == "pinned-node"
        self.operations.append((operation, options))
        if operation in self.overrides:
            result = self.overrides[operation]
        elif operation == "check":
            result = (
                self.checks.pop(0)
                if self.checks
                else {**ready(self.kind), "checked": self.checked}
            )
        elif operation == "focus":
            self.selected = True
            result = {"success": True}
        elif operation == "verify_input":
            result = {"success": True, "verified": self.value == options["value"]}
        elif operation == "verify_checked":
            result = {"success": True, "verified": self.checked == options["checked"]}
        elif operation in {"select", "set_number"}:
            self.value = options["value"]
            result = {"success": True, "changed": True}
        elif operation == "scroll":
            assert xpath is None or isinstance(xpath, str)
            result = {
                "success": True,
                "scroll_x": 0,
                "scroll_y": 50,
                "at_boundary": True,
            }
        else:
            result = {"success": True}
        return reply(result)

    def insert(self, **kwargs):
        self.value = kwargs["text"] if self.selected else self.value + kwargs["text"]
        self.selected = False
        return {"id": 9, "result": {}}, []

    def key(self, **kwargs):
        if kwargs["type"] == "char":
            self.insert(text=kwargs["text"].replace("\r", "\n"))
        elif kwargs["type"] == "keyDown" and kwargs["key"] == "Backspace":
            self.value = "" if self.selected else self.value[:-1]
            self.selected = False
        return {"id": 9, "result": {}}, []

    def mouse(self, **kwargs):
        if kwargs["type"] == "mouseReleased" and self.toggle:
            self.checked = not self.checked
        return {"id": 9, "result": {}}, []


@pytest.fixture
def session(monkeypatch):
    now = [0.0]
    monkeypatch.setattr(
        actions,
        "time",
        SimpleNamespace(
            monotonic=lambda: now[0],
            sleep=lambda seconds: now.__setitem__(0, now[0] + seconds),
        ),
    )
    return FakeSession()


def test_click_checks_identity_stability_and_hits_before_single_dispatch(session):
    assert actions.click(session, "//button")["success"]
    assert [item[0] for item in session.operations] == ["check", "check"]
    assert session.operations[-1][1]["rect"] == [0, 0, 50, 60]
    assert [
        item.kwargs["type"] for item in session.Input.dispatchMouseEvent.call_args_list
    ] == ["mousePressed", "mouseReleased"]
    session.Runtime.releaseObject.assert_called_once_with(objectId="pinned-node")


@pytest.mark.parametrize(
    "code,retry",
    [
        ("target_changed", False),
        ("disabled", True),
        ("hidden", True),
        ("readonly", False),
        ("intercepted", True),
        ("unstable", True),
    ],
)
def test_unactionable_targets_never_dispatch(session, code, retry):
    session.overrides["check"] = {"success": False, "code": code, "retry": retry}
    result = actions.click(session, "//button")
    assert not result["success"]
    assert bool(result.get("timed_out")) == retry
    session.Input.dispatchMouseEvent.assert_not_called()
    session.Runtime.releaseObject.assert_called_once()


def test_replaced_target_between_checks_is_not_reacquired(session):
    session.checks = [ready(), {"success": False, "code": "target_changed"}]
    assert not actions.click(session, "//input")["success"]
    assert session.Runtime.evaluate.call_count == 1
    session.Input.dispatchMouseEvent.assert_not_called()


def test_intercepted_element_can_become_ready_before_any_click(session):
    session.checks = [
        {"success": False, "code": "intercepted", "retry": True},
        ready(),
        ready(),
    ]
    assert actions.click(session, "//input")["success"]
    assert session.Input.dispatchMouseEvent.call_count == 2


def test_missing_target_has_bounded_lookup_and_no_input(session):
    session.Runtime.evaluate.return_value = (
        {"id": 7, "result": {"result": {"type": "object", "subtype": "null"}}},
        [],
    )
    result = actions.click(session, "//missing")
    assert not result["success"] and result["timed_out"]
    assert session.Runtime.evaluate.call_count <= 42
    session.Runtime.callFunctionOn.assert_not_called()
    session.Runtime.releaseObject.assert_not_called()
    session.Input.dispatchMouseEvent.assert_not_called()


def test_script_exception_releases_pin_and_never_dispatches(session):
    session.Runtime.callFunctionOn.return_value = (
        {"id": 7, "result": {"exceptionDetails": {"text": "private sentinel"}}},
        [],
    )
    session.Runtime.callFunctionOn.side_effect = None
    result = actions.click(session, "//input")
    assert not result["success"] and "timed_out" not in result
    assert "sentinel" not in json.dumps(result)
    session.Runtime.callFunctionOn.assert_called_once()
    session.Runtime.releaseObject.assert_called_once()
    session.Input.dispatchMouseEvent.assert_not_called()


def test_malformed_postcheck_is_not_a_timeout(session):
    session.overrides["verify_input"] = {"success": True, "verified": None}
    result = actions.input_text(session, "//input", "safe", "fill")
    assert not result["success"] and "timed_out" not in result
    assert [op for op, _ in session.operations].count("verify_input") == 1
    session.Runtime.releaseObject.assert_called_once()


def test_click_protocol_failure_is_not_retried_and_is_redacted(session):
    session.Input.dispatchMouseEvent.side_effect = RuntimeError(
        "private sentinel value"
    )
    result = actions.click(session, "//input")
    assert not result["success"]
    assert "sentinel" not in json.dumps(result)
    assert session.Input.dispatchMouseEvent.call_count == 1
    session.Runtime.releaseObject.assert_called_once()


@pytest.mark.parametrize("method", ["fill", "type"])
@pytest.mark.parametrize(
    "value", ["", "quoted ' \" ` ${globalThis.pwned=true} \\ \n Unicode đ 😀"]
)
def test_input_uses_cdp_and_verifies_without_echoing(session, method, value):
    result = actions.input_text(session, "//input[@id='x']", value, method)
    assert result == {
        "success": True,
        "characters_entered": len(value),
        "verified": True,
    }
    assert session.value == value
    if method == "fill" and value:
        session.Input.insertText.assert_called_once_with(text=value)
        session.Input.dispatchKeyEvent.assert_not_called()
    else:
        session.Input.insertText.assert_not_called()
        assert session.Input.dispatchKeyEvent.called
    assert [op for op, _ in session.operations].count("verify_input") == 2
    assert "input_value" not in result
    session.Runtime.releaseObject.assert_called_once()


def test_failed_input_verification_never_reports_success_or_emits_commit(session):
    session.overrides["verify_input"] = {"success": True, "verified": False}
    result = actions.input_text(session, "//input", "do not echo me", "fill")
    assert not result["success"] and result["timed_out"]
    assert "do not echo me" not in json.dumps(result)
    assert "commit_input" not in [op for op, _ in session.operations]
    session.Input.insertText.assert_called_once()


def test_input_readonly_unsupported_and_focus_loss_do_not_insert(session):
    for code in ("readonly", "unsupported"):
        session.overrides["check"] = {"success": False, "code": code}
        assert not actions.input_text(session, "//input", "private", "fill")["success"]
        assert session.value == "initial"
    session.overrides.clear()
    session.overrides["input_ready"] = {"success": False, "code": "focus_lost"}
    assert not actions.input_text(session, "//input", "private", "fill")["success"]
    session.Input.insertText.assert_not_called()
    session.Input.dispatchKeyEvent.assert_not_called()


@pytest.mark.parametrize("via_input", [False, True])
def test_native_select_compatibility_and_verification(session, via_input):
    session.kind = "select"
    value = "'quoted\\unicodeđ"
    result = (
        actions.input_text(session, "//select", value, "type")
        if via_input
        else actions.select_option(session, "//select", value)
    )
    assert result["success"] and result["verified"]
    assert value not in json.dumps(result)
    session.Input.insertText.assert_not_called()
    session.Input.dispatchKeyEvent.assert_not_called()
    assert [op for op, _ in session.operations] == [
        "check",
        "check",
        "select",
        "verify_input",
    ]


def test_checkbox_idempotency_and_failed_postcheck(session):
    session.kind = "checkbox"
    assert actions.set_checked(session, "//input", False)["changed"] is False
    session.Input.dispatchMouseEvent.assert_not_called()
    assert actions.set_checked(session, "//input", True)["verified"]
    assert session.Input.dispatchMouseEvent.call_count == 2
    session.toggle = False
    failed = actions.set_checked(session, "//input", False)
    assert not failed["success"] and failed["timed_out"]
    assert session.Input.dispatchMouseEvent.call_count == 4


@pytest.mark.parametrize("xpath", [None, "//section"])
def test_directional_scroll_returns_positions_and_boundary(session, xpath):
    assert actions.scroll(session, xpath, "down", 50) == {
        "success": True,
        "scroll_x": 0,
        "scroll_y": 50,
        "at_boundary": True,
    }
    assert session.operations == [("scroll", {"direction": "down", "amount": 50})]


@pytest.mark.parametrize(
    "condition",
    [
        "text_visible",
        "text_hidden",
        "url_contains",
        "element_visible",
        "element_enabled",
    ],
)
def test_wait_zero_is_one_check_and_distinguishes_timeout(session, condition):
    xpath = "//input" if condition.startswith("element_") else None
    session.Runtime.evaluate.return_value = reply({"success": True, "matched": True})
    assert actions.wait_for(session, condition, "safe", xpath, 0)["success"]
    assert session.Runtime.evaluate.call_count == 1
    session.Runtime.evaluate.return_value = reply({"success": True, "matched": False})
    result = actions.wait_for(session, condition, "safe", xpath, 0)
    assert not result["success"] and result["timed_out"]
    assert session.Runtime.evaluate.call_count == 2


def test_bounded_wait_stops_polling_on_success_or_deadline(session):
    session.Runtime.evaluate.side_effect = [
        reply({"success": True, "matched": False}),
        reply({"success": True, "matched": True}),
    ]
    assert actions.wait_for(session, "text_visible", "safe", None, 100)["success"]
    assert session.Runtime.evaluate.call_count == 2
    session.Runtime.evaluate.side_effect = None
    session.Runtime.evaluate.return_value = reply({"success": True, "matched": False})
    result = actions.wait_for(session, "text_visible", "safe", None, 100)
    assert not result["success"] and result["timed_out"]
    assert session.Runtime.evaluate.call_count <= 6


@pytest.mark.parametrize(
    "response",
    [
        (
            None,
            [
                {
                    "id": 7,
                    "result": {"result": {"value": {"success": True, "matched": True}}},
                }
            ],
        ),
        ({"id": 7, "error": {"message": "private sentinel"}}, []),
        ({"id": 7, "result": {"exceptionDetails": {"text": "private sentinel"}}}, []),
        ({"id": 7, "result": {"result": {"value": None}}}, []),
    ],
)
def test_text_hidden_cdp_errors_are_never_absence(session, response):
    session.Runtime.evaluate.return_value = response
    result = actions.wait_for(session, "text_hidden", "private sentinel", None, 1000)
    assert not result["success"] and "timed_out" not in result
    assert "sentinel" not in json.dumps(result)
    session.Runtime.evaluate.assert_called_once()


@pytest.mark.parametrize(
    "call",
    [
        lambda s: actions.click(s, ""),
        lambda s: actions.input_text(s, "//input", "x", "paste"),
        lambda s: actions.select_option(s, "//select", 4),
        lambda s: actions.set_checked(s, "//input", 1),
        lambda s: actions.scroll(s, None, "down", True),
        lambda s: actions.scroll(s, None, "down", 0),
        lambda s: actions.scroll(s, None, "down", 10001),
        lambda s: actions.scroll(s, None, "down", float("nan")),
        lambda s: actions.wait_for(s, "text_visible", "x", None, 30001),
        lambda s: actions.wait_for(s, "element_visible", "", None, 1),
        lambda s: actions.wait_for(s, "text_hidden", "", None, 1),
        lambda s: actions.wait_for(s, "text_hidden", "x", None, True),
    ],
)
def test_invalid_arguments_never_issue_browser_commands(session, call):
    assert not call(session)["success"]
    session.Runtime.evaluate.assert_not_called()


def test_real_pychromedevtools_returns_matched_response_plus_events():
    import PyChromeDevTools
    import websocket

    class Socket:
        def settimeout(self, timeout):
            self.timeout = timeout

        def send(self, message):
            identifier = json.loads(message)["id"]
            self.messages = [
                json.dumps({"method": "Runtime.consoleAPICalled", "params": {}}),
                json.dumps(
                    {
                        "id": identifier,
                        "result": {
                            "result": {"value": {"success": True, "matched": True}}
                        },
                    }
                ),
            ]

        def recv(self):
            if self.timeout == 0:
                raise websocket.WebSocketTimeoutException()
            return self.messages.pop(0)

    interface = PyChromeDevTools.ChromeInterface(auto_connect=False)
    interface.ws = Socket()
    actual = interface.Runtime.evaluate(expression="false")
    assert actual[0]["id"] == interface.message_counter
    assert actual[1][0]["method"] == "Runtime.consoleAPICalled"
    assert len(actual[1]) == 2
    assert (
        JavaScriptExecutor.parse_cdp_response(actual)["result"]["value"]["matched"]
        is True
    )


@pytest.mark.parametrize("value", [2.0, {"success": True, "surfaces": [{"tag": "canvas"}]}, "html", []])
def test_legacy_executor_uses_only_matched_value_and_preserves_shapes(value):
    interface = SimpleNamespace(Runtime=SimpleNamespace(evaluate=Mock(return_value=(
        reply(value)[0], [reply({"success": True, "stale": True})[0]]
    ))))
    assert JavaScriptExecutor.execute_and_parse_result(interface, "mutate()") == value
    interface.Runtime.evaluate.assert_called_once()


@pytest.mark.parametrize("response", [
    (None, [reply({"success": True})[0]]),
    ({"id": 7, "error": {"message": "private sentinel"}}, []),
    ({"id": 7, "result": {"exceptionDetails": {"text": "private sentinel"}}}, []),
    ({"id": 7, "result": {"result": {"type": "undefined"}}}, []),
])
def test_legacy_executor_failures_do_not_replay_or_echo(response):
    interface = SimpleNamespace(Runtime=SimpleNamespace(evaluate=Mock(return_value=response)))
    result = JavaScriptExecutor.execute_and_parse_result(interface, "private sentinel")
    assert result["success"] is False
    assert "sentinel" not in json.dumps(result)
    interface.Runtime.evaluate.assert_called_once()


def test_legacy_script_returned_errors_are_redacted_without_changing_shape():
    interface = SimpleNamespace(Runtime=SimpleNamespace(evaluate=Mock(return_value=reply(
        {"success": False, "error": "private sentinel", "code": "verification"}
    ))))
    result = JavaScriptExecutor.execute_and_parse_result(interface, "mutate()")
    assert result == {"success": False, "error": "Browser command or script failed", "code": "verification"}
    interface.Runtime.evaluate.assert_called_once()


@pytest.mark.parametrize("method,args", [
    ("focus_and_clear_element", ("//input",)),
    ("trigger_input_events", ("//input", "private sentinel")),
    ("draw_element_boxes", ({"id": "//input"},)),
    ("remove_element_boxes", ()),
])
def test_legacy_wrapper_script_loader_exceptions_are_redacted(monkeypatch, method, args):
    monkeypatch.setattr(js_loader, "load_js_file", Mock(side_effect=RuntimeError("private sentinel")))
    result = getattr(JavaScriptExecutor, method)(SimpleNamespace(), *args)
    assert not result["success"] and "sentinel" not in json.dumps(result)


@pytest.mark.parametrize("modifier", ["ctrl", "alt", "shift", "meta"])
def test_release_failure_is_bounded_and_does_not_prevent_modifier_cleanup(monkeypatch, modifier):
    monkeypatch.setattr("AgentCrew.modules.browser_automation.js_loader.time.sleep", lambda _: None)
    dispatch = Mock(side_effect=lambda **kw: (None, []) if kw["type"] == "keyUp" else ({"id": 7, "result": {}}, []))
    interface = SimpleNamespace(Input=SimpleNamespace(dispatchKeyEvent=dispatch))
    assert not JavaScriptExecutor.dispatch_key_event(interface, "a", [modifier])["success"]
    events = [call.kwargs for call in dispatch.call_args_list]
    assert sum(event["type"] == "keyUp" for event in events) == 4
    assert events[-1]["modifiers"] == 0


def test_url_uses_matched_reply_not_stale_event_and_rejects_non_string():
    evaluate = Mock(return_value=(reply("https://matched.invalid")[0], [reply("https://stale.invalid")[0]]))
    interface = SimpleNamespace(Runtime=SimpleNamespace(evaluate=evaluate))
    assert JavaScriptExecutor.get_current_url(interface) == "https://matched.invalid"
    for response in ((None, [reply("https://stale.invalid")[0]]), reply(12)):
        evaluate.return_value = response
        assert JavaScriptExecutor.get_current_url(interface) == "Unknown"
    assert evaluate.call_count == 3


@pytest.mark.parametrize("method,args", [
    ("execute_and_parse_result", ("private sentinel",)),
    ("get_current_url", ()),
    ("focus_and_clear_element", ("//input",)),
    ("trigger_input_events", ("//input", "private sentinel")),
    ("draw_element_boxes", ({"id": "//input"},)),
    ("remove_element_boxes", ()),
    ("simulate_typing", ("private sentinel",)),
    ("dispatch_key_event", ("a", ["ctrl"])),
])
def test_legacy_helper_transport_exceptions_are_redacted(monkeypatch, method, args):
    messages = []
    monkeypatch.setattr("AgentCrew.modules.browser_automation.js_loader.time.sleep", lambda _: None)
    monkeypatch.setattr("AgentCrew.modules.browser_automation.js_loader.logger.error", messages.append)
    monkeypatch.setattr("AgentCrew.modules.browser_automation.js_loader.logger.warning", messages.append)
    failure = Mock(side_effect=RuntimeError("private sentinel"))
    interface = SimpleNamespace(Runtime=SimpleNamespace(evaluate=failure), Input=SimpleNamespace(dispatchKeyEvent=failure))
    result = getattr(JavaScriptExecutor, method)(interface, *args)
    assert "sentinel" not in json.dumps(result)
    assert "sentinel" not in str(messages)
    assert result == "Unknown" or result["success"] is False


@pytest.mark.parametrize("failure_index", range(6))
@pytest.mark.parametrize("failure_kind", ["missing", "error", "exception"])
def test_key_dispatch_checks_replies_and_releases_all_attempted_keys(monkeypatch, failure_index, failure_kind):
    monkeypatch.setattr("AgentCrew.modules.browser_automation.js_loader.time.sleep", lambda _: None)
    events = []

    def dispatch(**kwargs):
        events.append(kwargs)
        if len(events) - 1 == failure_index:
            if failure_kind == "exception":
                raise RuntimeError("private sentinel")
            return (None, []) if failure_kind == "missing" else ({"id": 7, "error": {"message": "private sentinel"}}, [])
        return {"id": 7, "result": {}}, []

    result = JavaScriptExecutor.dispatch_key_event(SimpleNamespace(Input=SimpleNamespace(dispatchKeyEvent=dispatch)), "a", ["ctrl", "shift"])
    assert result["success"] is False
    assert "sentinel" not in json.dumps(result)
    attempted = {event["code"] for event in events if event["type"] == "keyDown"}
    released = {event["code"] for event in events if event["type"] == "keyUp"}
    assert attempted <= released
    assert events[-1]["type"] == "keyUp" and events[-1]["modifiers"] == 0


def test_key_chords_preserve_flags_without_typing_shortcut_characters(monkeypatch):
    monkeypatch.setattr("AgentCrew.modules.browser_automation.js_loader.time.sleep", lambda _: None)
    dispatch = Mock(return_value=({"id": 7, "result": {}}, []))
    interface = SimpleNamespace(Input=SimpleNamespace(dispatchKeyEvent=dispatch))
    assert JavaScriptExecutor.dispatch_key_event(interface, "a", ["Control", "shift", "ctrl"])["success"]
    events = [call.kwargs for call in dispatch.call_args_list]
    assert [event["type"] for event in events] == ["keyDown"] * 3 + ["keyUp"] * 3
    assert [event["modifiers"] for event in events] == [2, 10, 10, 10, 2, 0]
    dispatch.reset_mock()
    assert JavaScriptExecutor.dispatch_key_event(interface, "a", ["shift"])["success"]
    assert next(call.kwargs for call in dispatch.call_args_list if call.kwargs["type"] == "char")["text"] == "A"
    for key in ("private sentinel", "a"):
        result = JavaScriptExecutor.dispatch_key_event(interface, key)
        if key == "private sentinel":
            assert key not in json.dumps(result)
        assert "key" not in result and "key_value" not in result


def test_failed_character_dispatch_and_legacy_newline_release_key(monkeypatch):
    monkeypatch.setattr("AgentCrew.modules.browser_automation.js_loader.time.sleep", lambda _: None)
    events = []

    def dispatch(**kwargs):
        events.append(kwargs)
        return (None, []) if kwargs["type"] == "char" else ({"id": 7, "result": {}}, [])

    interface = SimpleNamespace(Input=SimpleNamespace(dispatchKeyEvent=dispatch))
    assert not JavaScriptExecutor.dispatch_key_event(interface, "a")["success"]
    assert events[-1]["type"] == "keyUp"
    events.clear()
    assert not JavaScriptExecutor.simulate_typing(interface, "\nprivate sentinel")["success"]
    assert events[-1]["type"] == "keyUp"
    assert len(events) == 3


def test_type_focus_loss_after_keydown_still_releases_key(session):
    original = session.call
    checks = [0]

    def call(**kwargs):
        if kwargs["arguments"][1]["value"] == "input_ready":
            checks[0] += 1
            if checks[0] == 3:
                return reply({"success": False, "code": "focus_lost"})
        return original(**kwargs)

    session.Runtime.callFunctionOn.side_effect = call
    result = actions.input_text(session, "//input", "private sentinel", "type")
    assert not result["success"] and "focus" in result["error"]
    assert [call.kwargs["type"] for call in session.Input.dispatchKeyEvent.call_args_list] == ["rawKeyDown", "keyUp"]
    session.Runtime.releaseObject.assert_called_once()


@pytest.mark.parametrize("method,value", [("type", "x"), ("fill", "")])
def test_direct_input_keydown_failure_still_releases_key(session, method, value):
    session.Input.dispatchKeyEvent.side_effect = [(None, []), ({"id": 9, "result": {}}, [])]
    result = actions.input_text(session, "//input", value, method)
    assert not result["success"]
    assert [call.kwargs["type"] for call in session.Input.dispatchKeyEvent.call_args_list][-1] == "keyUp"


@pytest.mark.parametrize("phase", [0, 1])
def test_click_unmatched_reply_never_retries_click(session, phase):
    session.Input.dispatchMouseEvent.side_effect = [({"id": 9, "result": {}}, [])] * phase + [(None, [])]
    assert not actions.click(session, "//button")["success"]
    assert session.Input.dispatchMouseEvent.call_count == phase + 1


_NODE_HARNESS = r"""
const assert = require('node:assert/strict');
global.innerWidth = 800; global.innerHeight = 600;
global.XPathResult = {FIRST_ORDERED_NODE_TYPE: 9};
global.NodeFilter = {SHOW_TEXT: 4};
global.window = global;
global.location = {href: 'https://fixture.invalid/local'};
let current, hit, textNodes = [], selection;
global.getComputedStyle = element => ({display: 'block', visibility: 'visible', opacity: '1',
  contentVisibility: 'visible', overflowX: 'visible', overflowY: 'visible', direction: 'ltr', ...element.style});
global.document = {
  evaluate(xpath) { this.requestedXPath = xpath; return {singleNodeValue: current}; },
  elementFromPoint() { return hit === undefined ? current : hit; },
  createRange() { return {selectNodeContents(node) { this.node = node; },
    getClientRects() { return [this.node.rect || this.node.parentElement.rect]; }}; },
  createTreeWalker() { let index = 0; return {nextNode() { return textNodes[index++]; }}; },
};
document.defaultView = global;
global.getSelection = () => selection;
class Element {
  constructor(tag='INPUT', type='text') {
    Object.assign(this, {tagName: tag, type, nodeType: 1, ownerDocument: document,
      isConnected: true, parentElement: null, attrs: {}, style: {}, value: 'initial',
      isContentEditable: false, readOnly: false, disabled: false, checked: false,
      indeterminate: false, textContent: '', innerText: '', events: [], focusCount: 0,
      rect: {left: 10, top: 10, right: 110, bottom: 50, width: 100, height: 40},
      scrollLeft: 0, scrollTop: 0, scrollWidth: 500, clientWidth: 100,
      scrollHeight: 600, clientHeight: 100});
  }
  getRootNode() { return this.ownerDocument; }
  getAttribute(name) { return this.attrs[name] ?? null; }
  setAttribute(name, value) { this.attrs[name] = String(value); }
  matches() { return this.nativeDisabled || false; }
  closest(selector) { return selector.includes(this.tagName.toLowerCase()) ? this : null; }
  contains(node) { return node === this || node?.parentElement === this; }
  getBoundingClientRect() { return this.rect; }
  getClientRects() { return [this.rect]; }
  scrollIntoView() {}
  focus() { this.focusCount++; document.activeElement = this; }
  select() { this.selected = true; }
  dispatchEvent(event) { this.events.push({type: event.type, value: this.value});
    if (this.onEvent) this.onEvent(event); return true; }
  scrollBy({left, top}) {
    if (this.blockScroll) return;
    this.scrollLeft = Math.max(0, Math.min(this.scrollWidth - this.clientWidth, this.scrollLeft + left));
    this.scrollTop = Math.max(0, Math.min(this.scrollHeight - this.clientHeight, this.scrollTop + top));
  }
}
global.HTMLInputElement = class extends Element {
  get value() { return this._value; }
  set value(value) {
    const literal = /^-?(?:\d+(?:\.\d+)?|\.\d+)(?:[eE][+-]?\d+)?$/;
    this._value = this.type === 'number' && value !== '' &&
      (!literal.test(value) || !Number.isFinite(Number(value))) ? '' : value;
  }
  get valueAsNumber() { return this.value === '' ? NaN : Number(this.value); }
  get validity() {
    if (this.value === '') return {valid: !this.required};
    const number = this.valueAsNumber;
    const attribute = name => {
      const value = this.getAttribute(name);
      return value !== null && value !== '' && Number.isFinite(Number(value)) ? Number(value) : null;
    };
    const min = attribute('min'), max = attribute('max');
    const base = min ?? attribute('value') ?? 0;
    const step = attribute('step') > 0 ? attribute('step') : 1;
    const offset = (number - base) / step;
    return {valid: Number.isFinite(number) && (min === null || number >= min) &&
      (max === null || number <= max) && (this.getAttribute('step') === 'any' ||
      Math.abs(offset - Math.round(offset)) < 1e-8)};
  }
};
document.createElement = () => new HTMLInputElement();
global.HTMLSelectElement = class extends Element {
  constructor() { super('SELECT'); this.options = []; }
  get value() { return this._value; }
  set value(value) { this._value = value; }
};
function reset(tag='INPUT', type='text') {
  hit = undefined;
  current = tag === 'INPUT' ? new HTMLInputElement(tag, type) : new Element(tag, type);
  document.body = current;
  selection = {rangeCount: 1, anchorNode: current, focusNode: current,
    removeAllRanges() {}, addRange() {}};
  return current;
}
const opts = extra => ({kind: null, ...extra});
const run = (op, extra={}) => domAction(current, '//fixture', op, opts(extra));
reset();
"""


def run_node(body):
    node = shutil.which("node")
    if node is None:
        pytest.skip("Node is needed for isolated JavaScript helper verification")
    source = _NODE_HARNESS + "\n" + js_loader._dom_source() + "\n" + body
    completed = subprocess.run(
        [node, "-"],
        input=source,
        capture_output=True,
        text=True,
        timeout=10,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr


def test_generated_cdp_function_and_condition_wrappers_execute():
    xpath = '//input[@id="\'` ${globalThis.pwned=true} đ"]'
    run_node(
        f"const action = eval('(' + {json.dumps(js_loader.get_dom_action_function())} + ')');\n"
        + f"assert.equal(action.call(current, {json.dumps(xpath)}, 'check', {{}}).success, true);\n"
        + f"assert.equal(document.requestedXPath, {json.dumps(xpath)});\n"
        + f"assert.equal(eval({json.dumps(js_loader.get_dom_condition_js('url_contains', 'fixture.invalid', None))}).matched, true);\n"
        + "assert.equal(globalThis.pwned, undefined);\n"
    )


def test_actual_javascript_identity_actionability_and_no_readonly_mutation():
    run_node(r"""
assert.equal(run('check').success, true);
const old = current; current = new Element();
assert.equal(domAction(old, '//fixture', 'check', opts()).code, 'target_changed');
current = old; old.isConnected = false;
assert.equal(run('check').code, 'target_changed');
reset(); current.readOnly = true;
assert.equal(run('focus', {kind:'text'}).code, 'readonly');
assert.equal(current.value, 'initial'); assert.equal(current.focusCount, 0);
reset(); current.attrs['aria-readonly'] = 'TRUE';
assert.equal(run('focus').code, 'readonly');
for (const type of ['file','range','color','date','checkbox','radio','hidden','submit']) {
  reset('INPUT', type);
  assert.equal(run('focus', {kind:'input'}).code, 'unsupported');
  assert.equal(current.value, 'initial'); assert.equal(current.focusCount, 0);
}
reset(); const parent = new Element(); current.parentElement = parent;
parent.attrs['aria-disabled'] = 'true'; assert.equal(run('check').code, 'disabled');
assert.equal(domCondition('element_enabled', '', '//fixture').matched, false);
parent.attrs = {}; current.nativeDisabled = true;
assert.equal(run('check').code, 'disabled');
reset(); hit = new Element(); assert.equal(run('check').code, 'intercepted');
hit.parentElement = current; assert.equal(run('check').success, true);
assert.equal(run('check', {rect:[0,0,100,40]}).code, 'unstable');
reset(); current.style.opacity = '0'; assert.equal(run('check').code, 'hidden');
reset(); current.parentElement = new Element(); current.parentElement.style.display = 'none';
assert.equal(run('check').code, 'hidden');
""")


def test_actual_javascript_text_editables_select_event_order_and_safe_json():
    value = "' \" ` ${globalThis.pwned=true} \\ \n đ 😀"
    xpath = '//textarea[@id="\'` ${globalThis.pwned=true} đ"]'
    run_node(
        r"""
reset('TEXTAREA'); assert.equal(run('focus', {kind:'text'}).success, true);
assert.equal(current.selected, true);
current.value = 'typed';
assert.equal(run('commit_input', {kind:'text',value:'wrong'}).code, 'verification');
assert.deepEqual(current.events, []);
assert.equal(run('commit_input', {kind:'text',value:'typed'}).success, true);
assert.deepEqual(current.events.map(event => event.type), ['change']);
reset('DIV'); current.isContentEditable = true;
assert.equal(run('focus', {kind:'text'}).success, true);
current.textContent = ''; current.innerText = '\n';
assert.equal(run('verify_input', {value:''}).verified, true);
current.textContent = 'typed'; current.innerText = 'typed';
assert.equal(run('verify_input', {value:'typed'}).verified, true);
current = new HTMLSelectElement();
current.options = [{value:'new',disabled:false,parentElement:current}];
assert.equal(run('select', {kind:'select',value:'new'}).success, true);
assert.deepEqual(current.events, [{type:'input',value:'new'},{type:'change',value:'new'}]);
assert.equal(run('verify_input', {value:'new'}).verified, true);
assert.equal(run('select', {kind:'select',value:'new'}).changed, false);
current.options[0].disabled = true; current.value = 'initial';
assert.equal(run('select', {kind:'select',value:'new'}).code, 'option');
assert.equal(current.value, 'initial');
current.multiple = true;
assert.equal(run('select', {kind:'select',value:'new'}).code, 'unsupported');
reset('TEXTAREA'); current.focus();
"""
        + f"\ncurrent.value = {json.dumps(value)};\n"
        + f"const result = eval({json.dumps(js_loader.get_trigger_input_events_js(xpath, value))});\n"
        + f"assert.equal(result.success, true); assert.equal(document.requestedXPath, {json.dumps(xpath)});\n"
        + "assert.equal(globalThis.pwned, undefined);\n"
    )


@pytest.mark.parametrize("method", ["fill", "type"])
def test_number_input_uses_native_dom_replacement_and_exact_verification(session, method):
    session.kind = "number"
    result = actions.input_text(session, "//input", "1.25", method)
    assert result == {"success": True, "characters_entered": 4, "verified": True}
    assert [op for op, _ in session.operations] == ["check", "check", "set_number", "verify_input"]
    session.Input.insertText.assert_not_called()
    session.Input.dispatchKeyEvent.assert_not_called()
    session.Runtime.releaseObject.assert_called_once()


def test_number_validation_refusal_does_not_echo_input_or_send_keys(session):
    session.kind = "number"
    session.overrides["set_number"] = {"success": False, "code": "number"}
    result = actions.input_text(session, "//input", "private sentinel", "fill")
    assert not result["success"] and "sentinel" not in json.dumps(result)
    assert session.value == "initial"
    session.Input.dispatchKeyEvent.assert_not_called()
    session.Input.insertText.assert_not_called()


def test_actual_javascript_native_number_constraints_and_event_semantics():
    run_node(r"""
const number = (attributes={}) => {
  reset('INPUT', 'number'); current.value = '3';
  current.attrs = attributes;
  current.select = () => { throw Error('number fields cannot select text'); };
  return current;
};
number({step:'any'});
assert.equal(domKind(current), 'number');
assert.equal(run('focus', {kind:'input'}).canSimulateTyping, false);
for (const value of ['1','0','-2','1.25','1e2','.5','01','-0']) {
  number({step:'any'});
  assert.equal(run('set_number', {kind:'number',value}).success, true);
  assert.equal(current.value, value);
  assert.deepEqual(current.events.map(event => event.type), ['input','change']);
  assert.equal(run('verify_input', {value}).verified, true);
}
for (const value of ['1','1.25','2']) {
  number({min:'1',max:'2',step:'0.25'});
  assert.equal(run('set_number', {kind:'number',value}).success, true);
}
for (const value of ['0.75','2.25','1.1']) {
  number({min:'1',max:'2',step:'0.25'});
  assert.equal(run('set_number', {kind:'number',value}).code, 'number');
  assert.equal(current.value, '3'); assert.deepEqual(current.events, []);
  assert.equal(current.focusCount, 0);
}
number();
assert.equal(run('set_number', {kind:'number',value:'1.5'}).code, 'number');
number({value:'0.5'});
assert.equal(run('set_number', {kind:'number',value:'1.5'}).success, true);
assert.equal(run('set_number', {kind:'number',value:'1'}).code, 'number');
number({value:'0.5',min:'0'});
assert.equal(run('set_number', {kind:'number',value:'1'}).success, true);
for (const value of ['NaN','Infinity','1e9999','+1','0x10','1,5',' 1','1 ','1.','private sentinel']) {
  number({step:'any'});
  assert.equal(run('set_number', {kind:'number',value}).code, 'number');
  assert.equal(current.value, '3'); assert.deepEqual(current.events, []);
}
number();
assert.equal(run('set_number', {kind:'number',value:''}).success, true);
assert.equal(current.value, '');
assert.deepEqual(current.events.map(event => event.type), ['input','change']);
current.events = [];
assert.equal(run('set_number', {kind:'number',value:''}).changed, false);
assert.deepEqual(current.events, []);
number(); current.required = true;
assert.equal(run('set_number', {kind:'number',value:''}).code, 'number');
assert.equal(current.value, '3');
number();
assert.equal(run('set_number', {kind:'number',value:'3'}).changed, false);
assert.deepEqual(current.events, []);
number(); current.onEvent = event => { if (event.type === 'input') current.value = '2'; };
assert.equal(run('set_number', {kind:'number',value:'1'}).code, 'verification');
number(); current.onEvent = () => { current.attrs.max = '0'; };
assert.equal(run('set_number', {kind:'number',value:'1'}).code, 'verification');
assert.equal(run('verify_input', {value:'1'}).verified, false);
number(); const old = current;
current.onEvent = () => { current = new HTMLInputElement(); };
assert.equal(run('set_number', {kind:'number',value:'1'}).code, 'target_changed');
assert.equal(old.events.length, 1);
number(); current.readOnly = true;
assert.equal(run('set_number', {kind:'number',value:'1'}).code, 'readonly');
assert.equal(current.value, '3');
number(); current.focus = () => { document.activeElement = null; };
assert.equal(run('set_number', {kind:'number',value:'1'}).code, 'focus_lost');
assert.equal(current.value, '3');
""")


def test_actual_javascript_scroll_and_visible_text_ignore_hidden_nodes():
    run_node(r"""
reset('DIV');
assert.equal(run('scroll', {direction:'down',amount:100}).scroll_y, 100);
assert.equal(run('scroll', {direction:'down',amount:10000}).at_boundary, true);
assert.equal(run('scroll', {direction:'up',amount:10000}).scroll_y, 0);
assert.equal(run('scroll', {direction:'right',amount:10000}).at_boundary, true);
assert.equal(run('scroll', {direction:'left',amount:10000}).scroll_x, 0);
current.blockScroll = true;
assert.equal(run('scroll', {direction:'down',amount:100}).at_boundary, true);
document.scrollingElement = new Element('HTML');
assert.equal(domAction(window, null, 'scroll', {direction:'down',amount:10000}).at_boundary, true);
reset(); const shown = current;
const hidden = new Element(); hidden.style.display = 'none';
const transparent = new Element(); transparent.style.opacity = '0';
const outside = new Element(); outside.rect = {...outside.rect, top:1000,bottom:1100};
textNodes = [
  {parentElement:shown,textContent:'Visible words'},
  {parentElement:hidden,textContent:'Hidden sentinel'},
  {parentElement:transparent,textContent:'Transparent sentinel'},
  {parentElement:outside,textContent:'Outside sentinel'},
];
assert.equal(domCondition('text_visible','Visible words',null).matched, true);
for (const needle of ['Hidden sentinel','Transparent sentinel','Outside sentinel']) {
  assert.equal(domCondition('text_visible',needle,null).matched, false);
  assert.equal(domCondition('text_hidden',needle,null).matched, true);
}
assert.equal(domCondition('url_contains','fixture.invalid',null).matched, true);
current = null;
assert.equal(domCondition('element_visible','', '//fixture').matched, false);
assert.equal(domCondition('text_hidden','anything', '//fixture').matched, true);
""")
