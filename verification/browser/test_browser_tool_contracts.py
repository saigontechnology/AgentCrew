"""Browser-free checks for standalone tool contracts and shared action formatting."""

from __future__ import annotations

import asyncio

import pytest

from AgentCrew.modules.browser_automation.chain import run_browser_action_chain
from AgentCrew.modules.browser_automation.tool import (
    browser_instruction_prompt,
    get_browser_get_content_tool_definition,
    get_browser_get_content_tool_handler,
    get_browser_keyboard_action_tool_definition,
    get_browser_keyboard_action_tool_handler,
    get_browser_mouse_action_tool_definition,
    get_browser_mouse_action_tool_handler,
    get_browser_visual_action_tool_handler,
    get_browser_visual_context_tool_handler,
    get_chain_browser_actions_tool_definition,
)
from verification.browser.test_chain_actions import FakeBrowser


def _call(handler_factory, service, **params):
    return asyncio.run(handler_factory(service)(**params))


@pytest.mark.parametrize("mode", [None, "full", "interactive", "text"])
def test_standalone_content_modes_share_chain_formatting(mode):
    service = FakeBrowser()
    service.results["get_page_content"] = {
        "success": True,
        "content": "Observed controls",
    }
    params = {"target_id": "page-1"}
    if mode is not None:
        params["mode"] = mode
    result = _call(get_browser_get_content_tool_handler, service, **params)
    assert result[0]["text"] == "[UNIQUE]Observed controls[/UNIQUE]\ntarget_id=page-1"
    assert len(result) == (2 if mode in (None, "full") else 1)
    assert ("capture_screenshot" in service.names()) == (mode in (None, "full"))
    assert service.remembered == [("Observed controls", "page-1")]


@pytest.mark.parametrize(
    "failure", [{"success": False, "error": "extraction unavailable"}, {}, None]
)
def test_standalone_extraction_failure_skips_screenshot_and_memory(failure):
    service = FakeBrowser()
    service.results["get_page_content"] = failure
    with pytest.raises(RuntimeError):
        _call(get_browser_get_content_tool_handler, service)
    assert service.names() == ["get_page_content"]
    assert service.remembered == []


def test_optional_screenshot_failure_remains_visible_with_valid_content():
    service = FakeBrowser()
    service.results["get_page_content"] = {"success": True, "content": "Observed"}
    service.results["capture_screenshot"] = {
        "success": False,
        "error": "capture denied",
    }
    result = _call(get_browser_get_content_tool_handler, service)
    assert len(result) == 1
    assert "[UNIQUE]Observed[/UNIQUE]" in result[0]["text"]
    assert "Screenshot unavailable: capture denied" in result[0]["text"]


@pytest.mark.parametrize("method", [None, "fill"])
def test_default_input_and_content_calls_accept_legacy_service_signatures(method):
    class LegacyBrowser(FakeBrowser):
        def input_data(self, element_uuid, value, target_id=None):
            return self._record("input_data", element_uuid, value, target_id=target_id)

        def get_page_content(self):
            self.calls.append(("get_page_content", (), {}))
            return {"success": True, "content": "Observed"}

    service = LegacyBrowser()
    params = {"action": "input_text", "element_uuid": "u", "value": "private"}
    if method is not None:
        params["method"] = method
    result = _call(get_browser_keyboard_action_tool_handler, service, **params)
    assert "value_chars=7" in result
    assert "private" not in result
    result = _call(get_browser_get_content_tool_handler, service, mode="full")
    assert "[UNIQUE]Observed[/UNIQUE]" in result[0]["text"]


@pytest.mark.parametrize(
    "action,params,expected",
    [
        ("scroll", {"direction": "left"}, ("left",)),
        ("scroll", {"direction": "up", "amount": 19, "element_uuid": "u"}, ("up",)),
        ("set_checked", {"element_uuid": "u", "checked": False}, ("u", False)),
    ],
)
def test_new_standalone_mouse_actions_forward_arguments(action, params, expected):
    service = FakeBrowser()
    result = _call(
        get_browser_mouse_action_tool_handler,
        service,
        action=action,
        target_id="page-1",
        **params,
    )
    assert service.names() == [action]
    assert service.calls[0][1] == expected
    assert service.calls[0][2]["target_id"] == "page-1"
    if action == "scroll":
        assert service.calls[0][2]["amount"] == params.get("amount", 500)
        assert service.calls[0][2]["element_uuid"] == params.get("element_uuid")
    assert f"action={action}" in result


@pytest.mark.parametrize(
    "action,params,method",
    [
        ("input_text", {"method": "type"}, "input_data"),
        ("select_option", {}, "select_option"),
    ],
)
def test_new_standalone_keyboard_actions_only_echo_safe_metadata(
    action, params, method
):
    service = FakeBrowser()
    service.results[method] = {
        "success": True,
        "verified": True,
        "message": "Successfully supplied private-value",
        "input_value": "private-value",
    }
    result = _call(
        get_browser_keyboard_action_tool_handler,
        service,
        action=action,
        element_uuid="u",
        value="private-value",
        target_id="page-1",
        **params,
    )
    assert service.names() == [method]
    assert service.calls[0][1] == ("u", "private-value")
    assert "private-value" not in result
    assert "value_chars=13" in result
    assert "verified=true" in result
    if params:
        assert service.calls[0][2]["method"] == "type"


@pytest.mark.parametrize(
    "handler,params",
    [
        (
            get_browser_mouse_action_tool_handler,
            {"action": "set_checked", "element_uuid": "u", "checked": "true"},
        ),
        (
            get_browser_mouse_action_tool_handler,
            {"action": "scroll", "direction": "up", "amount": False},
        ),
        (
            get_browser_mouse_action_tool_handler,
            {"action": "scroll", "direction": "up", "checked": True},
        ),
        (
            get_browser_mouse_action_tool_handler,
            {"action": "set_checked", "text": "Remember", "checked": True},
        ),
        (
            get_browser_keyboard_action_tool_handler,
            {"action": "select_option", "text": "Region", "value": "native"},
        ),
        (
            get_browser_keyboard_action_tool_handler,
            {
                "action": "input_text",
                "element_uuid": "u",
                "value": "v",
                "method": "paste",
            },
        ),
        (
            get_browser_keyboard_action_tool_handler,
            {"action": "send_key", "value": "Enter", "method": "type"},
        ),
        (
            get_browser_keyboard_action_tool_handler,
            {"action": "wait_for", "condition": "text_visible", "text": "Ready"},
        ),
        (get_browser_get_content_tool_handler, {"mode": "bad"}),
        (get_browser_visual_context_tool_handler, {"x": 0, "y": 0}),
        (
            get_browser_visual_action_tool_handler,
            {"action": "click", "frame_id": "f", "x": 0},
        ),
        (
            get_browser_visual_action_tool_handler,
            {"action": "click", "frame_id": "f", "x": 0, "y": 0, "delta_y": 1},
        ),
        (
            get_browser_visual_action_tool_handler,
            {"action": "drag", "frame_id": "f", "grid_cell": "R1C1"},
        ),
    ],
)
def test_invalid_standalone_requests_have_no_browser_side_effects(handler, params):
    service = FakeBrowser()
    with pytest.raises(RuntimeError):
        _call(handler, service, **params)
    assert service.calls == []


@pytest.mark.parametrize(
    "action,method", [("input_text", "input_data"), ("select_option", "select_option")]
)
@pytest.mark.parametrize("exception", [False, True])
def test_standalone_keyboard_failures_redact_supplied_values(action, method, exception):
    service = FakeBrowser()
    service.results[method] = (
        RuntimeError("Could not supply private-value; unrelated-transport-secret")
        if exception
        else {
            "success": False,
            "error": "target missing",
            "input_value": "private-value",
        }
    )
    with pytest.raises(RuntimeError) as raised:
        _call(
            get_browser_keyboard_action_tool_handler,
            service,
            action=action,
            element_uuid="u",
            value="private-value",
        )
    assert "private-value" not in str(raised.value)
    assert "unrelated-transport-secret" not in str(raised.value)
    assert ("failed unexpectedly" if exception else "target missing") in str(
        raised.value
    )
    assert service.names() == [method]


@pytest.mark.parametrize("exception", [False, True])
def test_standalone_visual_typing_redacts_text_on_failure(exception):
    service = FakeBrowser()
    service.results["perform_visual_action"] = (
        RuntimeError("Unable to type private-visual; unrelated-transport-secret")
        if exception
        else {
            "success": False,
            "error": "frame stale",
            "text": "private-visual",
        }
    )
    with pytest.raises(RuntimeError) as raised:
        _call(
            get_browser_visual_action_tool_handler,
            service,
            action="type_text",
            frame_id="f",
            text="private-visual",
        )
    assert "private-visual" not in str(raised.value)
    assert "unrelated-transport-secret" not in str(raised.value)
    assert ("failed unexpectedly" if exception else "frame stale") in str(raised.value)


def test_standalone_visual_typing_preserves_confirmation_diagnostics_not_input():
    service = FakeBrowser()
    service.results["perform_visual_action"] = {
        "success": True,
        "text": "Typed private-visual at point (10,20)",
        "confirmation_error": "capture denied",
    }
    result = _call(
        get_browser_visual_action_tool_handler,
        service,
        action="type_text",
        frame_id="f",
        text="private-visual",
        x=10,
        y=20,
    )
    assert len(result) == 1
    text = result[0]["text"]
    assert "private-visual" not in text
    assert "input_chars=14" in text
    assert "x=10 y=20" in text
    assert "Typed" not in text
    assert "confirmation_error=capture denied" in text


def test_cross_step_exception_redacts_earlier_typed_value():
    service = FakeBrowser()
    service.results["click_element"] = RuntimeError(
        "Page containing private-value was detached"
    )
    report = run_browser_action_chain(
        service,
        [
            {"action": "input_text", "element_uuid": "u", "value": "private-value"},
            {"action": "click", "element_uuid": "button"},
        ],
    )
    assert "private-value" not in report
    assert "was detached" not in report
    assert "failed unexpectedly" in report
    assert "completed=1" in report
    assert "status=stopped" in report


def test_tool_schemas_expose_new_contracts_without_new_registered_tools():
    mouse = get_browser_mouse_action_tool_definition()["function"]
    keyboard = get_browser_keyboard_action_tool_definition()["function"]
    content = get_browser_get_content_tool_definition()["function"]
    chain = get_chain_browser_actions_tool_definition()["function"]
    assert mouse["name"] == "perform_browser_mouse_action"
    assert keyboard["name"] == "perform_browser_keyboard_action"
    assert content["name"] == "get_browser_content"
    assert set(mouse["parameters"]["properties"]["action"]["enum"]) == {
        "click",
        "scroll_to",
        "scroll",
        "set_checked",
    }
    assert "element_uuid" not in mouse["parameters"]["required"]
    assert "select_option" in keyboard["parameters"]["properties"]["action"]["enum"]
    assert "default" not in keyboard["parameters"]["properties"]["method"]
    assert "default" not in keyboard["parameters"]["properties"]["modifiers"]
    assert content["parameters"]["properties"]["mode"]["default"] == "full"
    steps = chain["parameters"]["properties"]["actions"]["items"]["properties"]
    assert "wait_for" in steps["action"]["enum"]
    assert all("default" not in argument for argument in steps.values())
    assert "defaults to 5000" in steps["timeout_ms"]["description"]
    assert steps["mode"]["enum"] == [
        "full",
        "interactive",
        "text",
        "changes",
        "accessibility",
    ]
    prompt = browser_instruction_prompt()
    for term in (
        "wait_for",
        "8000 ms",
        "set_checked",
        "select_option",
        "method=fill",
        "interactive",
    ):
        assert term in prompt


@pytest.mark.parametrize("value", ["UNIQUE", "[UNIQUE]", "[/UNIQUE]"])
def test_unique_delimiters_are_escaped_independently_of_input_values(value):
    service = FakeBrowser()
    service.results["get_page_content"] = {"success": True, "content": f"{value} value"}
    service.results["capture_screenshot"] = {
        "success": False,
        "error": f"capture denied for {value}",
    }
    result = run_browser_action_chain(
        service,
        [
            {"action": "input_text", "element_uuid": "u", "value": value},
            {"action": "get_content"},
        ],
    )
    text = result[0]["text"]
    escaped = value.replace("[", "&#91;").replace("]", "&#93;")
    assert f"[UNIQUE]{escaped} value[/UNIQUE]" in text
    assert text.count("[UNIQUE]") == 1
    assert text.count("[/UNIQUE]") == 1
    assert f"Screenshot unavailable: capture denied for {escaped}" in text
    assert "[redacted]" not in text
    assert "status=completed" in text


@pytest.mark.parametrize("standalone", [True, False])
def test_nullable_visual_text_does_not_fail_reporting_after_dispatch(standalone):
    service = FakeBrowser()
    if standalone:
        result = _call(
            get_browser_visual_action_tool_handler,
            service,
            action="click",
            frame_id="f",
            x=0,
            y=0,
            text=None,
        )
        assert "action=visual" in result[0]["text"]
    else:
        report = run_browser_action_chain(
            service,
            [
                {
                    "action": "visual",
                    "visual_action": "click",
                    "frame_id": "f",
                    "x": 0,
                    "y": 0,
                    "text": None,
                },
            ],
        )
        assert "status=completed" in report
    assert service.names() == ["perform_visual_action"]


def test_false_verification_stops_chain_and_standalone_reports_failure():
    service = FakeBrowser()
    service.results["select_option"] = {"success": True, "verified": False}
    step = {"action": "select_option", "element_uuid": "u", "value": "private"}
    report = run_browser_action_chain(service, [step, {"action": "get_content"}])
    assert service.names() == ["select_option"]
    assert "status=stopped" in report
    assert "verification failed" in report
    with pytest.raises(RuntimeError, match="verification failed"):
        _call(get_browser_keyboard_action_tool_handler, service, **step)


def test_standalone_and_chain_visual_context_forward_same_zoom_and_target():
    service = FakeBrowser()
    params = {"x": 0, "y": 0, "width": 500, "height": 500, "target_id": "page-2"}
    result = _call(get_browser_visual_context_tool_handler, service, **params)
    assert result[0]["text"] == "[UNIQUE]frame ready[/UNIQUE]\ntarget_id=page-2"
    assert result[1]["type"] == "image_url"
    assert service.calls[0] == ("get_visual_context", (), params)
    service.calls.clear()
    run_browser_action_chain(service, [{"action": "get_visual_context", **params}])
    assert service.calls[0] == ("get_visual_context", (), params)


def test_visual_validator_only_receives_action_coordinate_delta_and_text_fields(
    monkeypatch,
):
    from AgentCrew.modules.browser_automation import visual

    original = visual.validate_visual_action
    calls = []

    def validate(action, **kwargs):
        calls.append((action, kwargs))
        original(action, **kwargs)

    monkeypatch.setattr(visual, "validate_visual_action", validate)
    service = FakeBrowser()
    _call(
        get_browser_visual_action_tool_handler,
        service,
        action="scroll",
        frame_id="f",
        target_id="page-1",
        x=0,
        y=0,
        delta_y=20,
    )
    assert calls == [("scroll", {"x": 0, "y": 0, "delta_y": 20})]
    assert service.calls[0][2]["target_id"] == "page-1"
    assert service.calls[0][2]["frame_id"] == "f"


def test_active_target_fallback_tolerates_legacy_service_fakes():
    from types import SimpleNamespace

    service = FakeBrowser()
    del service.active_target_id
    service._active_session = SimpleNamespace(target_id="active-page")
    with pytest.raises(RuntimeError, match="cannot reuse an element UUID"):
        run_browser_action_chain(
            service,
            [
                {"action": "refresh", "target_id": "active-page"},
                {"action": "click", "element_uuid": "u"},
            ],
        )
    assert service.calls == []


def test_visual_action_on_other_target_does_not_use_active_target_invalidation():
    service = FakeBrowser()
    service.active_target_id = "page-1"
    report = run_browser_action_chain(
        service,
        [
            {"action": "scroll", "direction": "down"},
            {
                "action": "visual",
                "visual_action": "click",
                "frame_id": "f",
                "x": 0,
                "y": 0,
                "target_id": "page-2",
            },
        ],
    )
    assert "status=completed" in report
    assert service.names() == ["scroll", "perform_visual_action"]


@pytest.mark.parametrize(
    "step",
    [
        {"action": "input_text", "element_uuid": "u", "value": "\ud800private"},
        {"action": "select_option", "element_uuid": "u", "value": "\ud800private"},
        {"action": "wait_for", "condition": "text_visible", "text": "\ud800private"},
        {
            "action": "visual",
            "visual_action": "type_text",
            "frame_id": "f",
            "text": "\ud800private",
        },
    ],
)
def test_malformed_text_is_rejected_before_any_earlier_dispatch(step, monkeypatch):
    from unittest.mock import Mock

    service = FakeBrowser()
    sleep = Mock()
    monkeypatch.setattr("AgentCrew.modules.browser_automation.chain.time.sleep", sleep)
    with pytest.raises(RuntimeError):
        run_browser_action_chain(service, [{"action": "wait", "ms": 50}, step])
    assert service.calls == []
    sleep.assert_not_called()


def _inject_flat_defaults(params, schema):
    return {
        **{
            name: argument["default"]
            for name, argument in schema["properties"].items()
            if "default" in argument
        },
        **params,
    }


@pytest.mark.parametrize(
    "definition,handler,params",
    [
        (
            get_browser_keyboard_action_tool_definition,
            get_browser_keyboard_action_tool_handler,
            {"action": "input_text", "element_uuid": "u", "value": "a"},
        ),
        (
            get_browser_keyboard_action_tool_definition,
            get_browser_keyboard_action_tool_handler,
            {"action": "select_option", "element_uuid": "u", "value": "1"},
        ),
        (
            get_browser_keyboard_action_tool_definition,
            get_browser_keyboard_action_tool_handler,
            {"action": "send_key", "value": "Enter"},
        ),
        (
            get_browser_mouse_action_tool_definition,
            get_browser_mouse_action_tool_handler,
            {"action": "click", "element_uuid": "u"},
        ),
        (
            get_browser_mouse_action_tool_definition,
            get_browser_mouse_action_tool_handler,
            {"action": "set_checked", "element_uuid": "u", "checked": False},
        ),
        (
            get_browser_mouse_action_tool_definition,
            get_browser_mouse_action_tool_handler,
            {"action": "scroll", "direction": "down"},
        ),
    ],
)
def test_standalone_multi_action_schema_defaults_cannot_inject_unrelated_fields(
    definition, handler, params
):
    from AgentCrew.modules.tools.input_validation import validate_tool_input

    schema = definition()["function"]["parameters"]
    normalized = _inject_flat_defaults(params, schema)
    assert normalized == params
    assert validate_tool_input(normalized, schema).valid
    service = FakeBrowser()
    result = _call(handler, service, **normalized)
    assert f"action={params['action']}" in result
    if params["action"] == "input_text":
        assert "method=fill" in result
    if params["action"] == "scroll":
        assert service.calls[0][2]["amount"] == 500


@pytest.mark.parametrize(
    "step",
    [
        {"action": "input_text", "element_uuid": "u", "value": "a"},
        {"action": "select_option", "element_uuid": "u", "value": "1"},
        {"action": "send_key", "value": "Enter"},
        {"action": "click", "element_uuid": "u"},
        {"action": "scroll", "direction": "down"},
        {"action": "wait_for", "condition": "text_visible", "text": "Name a"},
        {
            "action": "visual",
            "visual_action": "type_text",
            "frame_id": "f",
            "text": "a",
        },
        {"action": "get_content"},
        {"action": "get_visual_context"},
    ],
)
def test_chain_schema_defaults_cannot_inject_unrelated_fields(step):
    schema = get_chain_browser_actions_tool_definition()["function"]["parameters"]
    normalized = _inject_flat_defaults(step, schema["properties"]["actions"]["items"])
    assert normalized == step
    service = FakeBrowser()
    result = run_browser_action_chain(service, [normalized])
    report = result[0]["text"] if isinstance(result, list) else result
    assert "status=completed" in report


@pytest.mark.parametrize(
    "key", ["NoSuchKey", "Ctrl+A", "ß", "ﬀ", "\ud800", None, [], {}, 1]
)
def test_standalone_unsupported_keys_are_rejected_before_dispatch(key):
    service = FakeBrowser()
    with pytest.raises(RuntimeError):
        _call(
            get_browser_keyboard_action_tool_handler,
            service,
            action="send_key",
            value=key,
        )
    assert service.calls == []


@pytest.mark.parametrize("step", [None, [], "input_text", 1, {"action": []}])
def test_shared_standalone_dispatch_rejects_non_object_or_malformed_steps(step):
    from AgentCrew.modules.browser_automation.chain import run_browser_action

    service = FakeBrowser()
    with pytest.raises(RuntimeError):
        run_browser_action(service, step, {"input_text"})
    assert service.calls == []


@pytest.mark.parametrize(
    "handler,params,method",
    [
        (
            get_browser_keyboard_action_tool_handler,
            {"action": "input_text", "element_uuid": "u", "value": "a"},
            "input_data",
        ),
        (
            get_browser_keyboard_action_tool_handler,
            {"action": "select_option", "element_uuid": "u", "value": "1"},
            "select_option",
        ),
        (
            get_browser_keyboard_action_tool_handler,
            {"action": "send_key", "value": "Enter"},
            "dispatch_key_event",
        ),
        (
            get_browser_mouse_action_tool_handler,
            {"action": "click", "element_uuid": "u"},
            "click_element",
        ),
        (
            get_browser_visual_action_tool_handler,
            {"action": "type_text", "frame_id": "f", "text": "a"},
            "perform_visual_action",
        ),
        (get_browser_get_content_tool_handler, {}, "get_page_content"),
        (get_browser_visual_context_tool_handler, {}, "get_visual_context"),
    ],
)
def test_raised_exception_payloads_are_never_stringified(handler, params, method):
    class PayloadError(RuntimeError):
        def __str__(self):
            raise AssertionError("raw-exception-payload-must-not-be-read")

    service = FakeBrowser()
    service.results[method] = PayloadError("unrelated-private-transport-data")
    with pytest.raises(RuntimeError) as raised:
        _call(handler, service, **params)
    assert "Browser step failed unexpectedly." in str(raised.value)
    assert "unrelated-private" not in str(raised.value)
    assert "raw-exception" not in str(raised.value)


@pytest.mark.parametrize(
    "error",
    [
        RuntimeError("unrelated-private-transport-data"),
        {"exceptionDetails": "unrelated-private-transport-data"},
        'input_value="unrelated-private-transport-data"',
        "password='unrelated-private-transport-data'",
        "Traceback (most recent call last): unrelated-private-transport-data",
        "RuntimeError('unrelated-private-transport-data')",
    ],
)
def test_returned_error_payloads_are_not_reflected_in_action_reports(error):
    service = FakeBrowser()
    service.results["input_data"] = {"success": False, "error": error}
    with pytest.raises(RuntimeError) as raised:
        _call(
            get_browser_keyboard_action_tool_handler,
            service,
            action="input_text",
            element_uuid="u",
            value="a",
        )
    assert "unrelated-private" not in str(raised.value)
    assert "Browser step did not report success." in str(raised.value)


@pytest.mark.parametrize("exception", [True, False])
def test_screenshot_diagnostics_do_not_expose_raw_payloads(exception):
    service = FakeBrowser()
    content = "Name a 1 Enter and legitimate page text"
    service.results["get_page_content"] = {"success": True, "content": content}
    service.results["capture_screenshot"] = (
        RuntimeError("unrelated-private-transport-data")
        if exception
        else {"success": False, "error": {"secret": "unrelated-private-transport-data"}}
    )
    result = _call(get_browser_get_content_tool_handler, service)
    assert len(result) == 1
    assert f"[UNIQUE]{content}[/UNIQUE]" in result[0]["text"]
    assert "Screenshot unavailable:" in result[0]["text"]
    assert "unrelated-private" not in result[0]["text"]
    assert service.remembered == [(content, None)]


@pytest.mark.parametrize(
    "action",
    ["click", "double_click", "right_click", "hover", "drag", "scroll", "type_text"],
)
def test_visual_reports_only_include_allowed_action_metadata(action):
    service = FakeBrowser()
    image = {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,aa"}}
    service.results["perform_visual_action"] = {
        "success": True,
        "text": "RAW_ACTION_PAYLOAD unrelated-private-transport-data",
        "message": "RAW_ACTION_PAYLOAD unrelated-private-transport-data",
        "confirmation": image,
        "confirmation_error": "Page state changed. Call get_browser_visual_context again.",
    }
    params = {"action": action, "frame_id": "frame-a-1", "x": 10, "y": 20}
    if action == "type_text":
        params["text"] = "private-input"
    if action == "drag":
        params.update(to_x=30, to_y=40)
    result = _call(get_browser_visual_action_tool_handler, service, **params)
    text = result[0]["text"]
    assert "RAW_ACTION_PAYLOAD" not in text
    assert "private" not in text
    assert f"visual_action={action} frame_id=frame-a-1" in text
    assert "x=10 y=20" in text
    assert (
        "confirmation_error=Page state changed. Call get_browser_visual_context again."
        in text
    )
    assert result[1] == image


def test_visual_confirmation_payload_is_filtered_without_repeating_the_action():
    service = FakeBrowser()
    service.results["perform_visual_action"] = {
        "success": True,
        "confirmation_error": "input_value='private-input'",
    }
    result = _call(
        get_browser_visual_action_tool_handler,
        service,
        action="type_text",
        frame_id="f",
        text="private-input",
    )
    text = result[0]["text"]
    assert "private-input" not in text
    assert "action=visual" in text
    assert "The action was dispatched; do not repeat it" in text
    assert service.names() == ["perform_visual_action"]


def test_unique_delimiter_escaping_does_not_require_any_earlier_input():
    service = FakeBrowser()
    content = "UNIQUE [UNIQUE] page [/UNIQUE]"
    service.results["get_page_content"] = {"success": True, "content": content}
    result = _call(get_browser_get_content_tool_handler, service, mode="text")
    assert (
        result[0]["text"]
        == "[UNIQUE]UNIQUE &#91;UNIQUE&#93; page &#91;/UNIQUE&#93;[/UNIQUE]"
    )
    assert service.remembered == [(content, None)]


@pytest.mark.parametrize(
    "value", ["private-value", 'distinctive <"日本語">\ninput with spaces']
)
@pytest.mark.parametrize("encoding", ["raw", "repr", "json", "html", "url"])
@pytest.mark.parametrize(
    "handler,params,method,field",
    [
        (
            get_browser_keyboard_action_tool_handler,
            {"action": "input_text", "element_uuid": "u"},
            "input_data",
            "value",
        ),
        (
            get_browser_keyboard_action_tool_handler,
            {"action": "select_option", "element_uuid": "u"},
            "select_option",
            "value",
        ),
        (
            get_browser_visual_action_tool_handler,
            {"action": "type_text", "frame_id": "f"},
            "perform_visual_action",
            "text",
        ),
    ],
)
def test_unlabelled_distinctive_input_echoes_are_filtered_only_in_action_errors(
    handler, params, method, field, value, encoding
):
    import html
    import json
    import urllib.parse

    echo = {
        "raw": value,
        "repr": repr(value),
        "json": json.dumps(value, ensure_ascii=True),
        "html": html.escape(value),
        "url": urllib.parse.quote(value, safe=""),
    }[encoding]
    service = FakeBrowser()
    service.results[method] = {
        "success": False,
        "error": f"Could not supply {echo}: target missing",
    }
    with pytest.raises(RuntimeError) as raised:
        _call(handler, service, **params, **{field: value})
    assert value not in str(raised.value)
    assert echo not in str(raised.value)
    assert "Browser step did not report success." in str(raised.value)
    assert service.names() == [method]


@pytest.mark.parametrize(
    "value", ["a", "1", "Enter", "disabled", "not visible", "standard"]
)
def test_common_input_words_do_not_hide_controlled_action_diagnostics(value):
    service = FakeBrowser()
    error = (
        "Target a-1 is disabled; not visible. Press Enter or use a standard control."
    )
    service.results["input_data"] = {"success": False, "error": error}
    with pytest.raises(RuntimeError) as raised:
        _call(
            get_browser_keyboard_action_tool_handler,
            service,
            action="input_text",
            element_uuid="u",
            value=value,
        )
    assert error in str(raised.value)


def test_unlabelled_confirmation_echo_is_filtered_without_hiding_action_metadata():
    service = FakeBrowser()
    service.results["perform_visual_action"] = {
        "success": True,
        "confirmation_error": "Capture denied for private-value",
    }
    result = _call(
        get_browser_visual_action_tool_handler,
        service,
        action="type_text",
        frame_id="frame-a-1",
        text="private-value",
        x=10,
        y=20,
    )
    text = result[0]["text"]
    assert "private-value" not in text
    assert "input_chars=13 x=10 y=20" in text
    assert "frame_id=frame-a-1" in text
    assert "The action was dispatched; do not repeat it" in text
    assert service.names() == ["perform_visual_action"]
