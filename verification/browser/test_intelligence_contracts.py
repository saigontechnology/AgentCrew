"""Offline Phase 3/4 tool, chain, and observation integration contracts."""

from __future__ import annotations

import asyncio
import importlib
import sys
from types import ModuleType
from unittest.mock import Mock

import pytest
from jsonschema import Draft202012Validator

from AgentCrew.modules.browser_automation import tool
from AgentCrew.modules.browser_automation.chain import (
    BrowserChainError,
    format_browser_observation,
    run_browser_action_chain,
)
from AgentCrew.modules.tools.parallel_executor import is_sequential_tool
from verification.browser.test_chain_actions import FakeBrowser


def _call(factory, service, **params):
    return asyncio.run(factory(service)(**params))


def _text(result):
    return result[0]["text"] if isinstance(result, list) else result


@pytest.fixture
def selector_validator(monkeypatch):
    name = "AgentCrew.modules.browser_automation.selectors"
    try:
        module = importlib.import_module(name)
    except ModuleNotFoundError as exc:
        if exc.name != name:
            raise
        module = ModuleType(name)
        monkeypatch.setitem(sys.modules, name, module)
    validator = Mock()
    monkeypatch.setattr(module, "validate_selector", validator, raising=False)
    return validator


@pytest.mark.parametrize(
    "factory,action,extra,method,kind",
    [
        (
            tool.get_browser_mouse_action_tool_handler,
            "click",
            {},
            "click_element",
            "clickable",
        ),
        (
            tool.get_browser_mouse_action_tool_handler,
            "scroll_to",
            {},
            "scroll_to_element",
            "clickable",
        ),
        (
            tool.get_browser_mouse_action_tool_handler,
            "set_checked",
            {"checked": True},
            "set_checked",
            "clickable",
        ),
        (
            tool.get_browser_keyboard_action_tool_handler,
            "input_text",
            {"value": "private"},
            "input_data",
            "input",
        ),
        (
            tool.get_browser_keyboard_action_tool_handler,
            "select_option",
            {"value": "native"},
            "select_option",
            "input",
        ),
    ],
)
@pytest.mark.parametrize("standalone", [False, True])
def test_semantic_target_resolves_once_with_frame_and_target(
    selector_validator, factory, action, extra, method, kind, standalone
):
    service = FakeBrowser()
    selector = {
        "role": "button",
        "name": "Save",
        "within": {"role": "dialog", "name": "Draft"},
    }
    step = {
        "action": action,
        "selector": selector,
        "document_frame_id": "doc-child",
        "target_id": "tab-2",
        **extra,
    }
    result = (
        _call(factory, service, **step)
        if standalone
        else run_browser_action_chain(service, [step])
    )
    selector_validator.assert_called_once_with(selector)
    assert service.names() == ["resolve_action_target", method]
    assert service.calls[0] == (
        "resolve_action_target",
        (kind,),
        {"selector": selector, "document_frame_id": "doc-child", "target_id": "tab-2"},
    )
    assert service.calls[1][2]["target_id"] == "tab-2"
    assert service.calls[1][1][0] == "resolved-uuid"
    assert "private" not in _text(result)


def test_unset_selector_frame_kwargs_are_not_forwarded(selector_validator):
    service = FakeBrowser()
    run_browser_action_chain(
        service, [{"action": "click", "selector": {"text": "Save"}}]
    )
    assert service.calls[0] == (
        "resolve_action_target",
        ("clickable",),
        {"selector": {"text": "Save"}},
    )
    assert "document_frame_id" not in service.calls[1][2]


@pytest.mark.parametrize(
    "conflicting",
    [{"text": "Save"}, {"element_uuid": "u"}, {"text": "Save", "element_uuid": "u"}],
)
def test_semantic_target_conflicts_reject_all_dispatch(selector_validator, conflicting):
    service = FakeBrowser()
    with pytest.raises(BrowserChainError, match="mutually exclusive"):
        run_browser_action_chain(
            service,
            [
                {"action": "send_key", "value": "Enter"},
                {"action": "click", "selector": {"name": "Save"}, **conflicting},
            ],
        )
    assert service.calls == []


def test_selector_validation_failure_is_preflight_not_runtime(selector_validator):
    selector_validator.side_effect = ValueError("Unsupported selector field.")
    service = FakeBrowser()
    with pytest.raises(BrowserChainError, match="Unsupported selector field"):
        run_browser_action_chain(
            service,
            [
                {"action": "send_key", "value": "Enter"},
                {"action": "click", "selector": {"invalid": "value"}},
            ],
        )
    assert service.calls == []


def test_real_selector_validator_integration_when_available():
    pytest.importorskip("AgentCrew.modules.browser_automation.selectors")
    service = FakeBrowser()
    run_browser_action_chain(
        service, [{"action": "click", "selector": {"role": "button", "name": "Save"}}]
    )
    assert service.names() == ["resolve_action_target", "click_element"]
    service.calls.clear()
    with pytest.raises(BrowserChainError):
        run_browser_action_chain(
            service, [{"action": "click", "selector": {"exact": "yes"}}]
        )
    assert service.calls == []


@pytest.mark.parametrize(
    "mode", ["full", "interactive", "text", "changes", "accessibility"]
)
@pytest.mark.parametrize("standalone", [False, True])
def test_all_content_modes_have_one_envelope_and_only_full_captures(mode, standalone):
    service = FakeBrowser()
    service.results["get_page_content"] = {
        "success": True,
        "content": "state [UNIQUE]unsafe[/UNIQUE]",
    }
    params = {"mode": mode, "target_id": "tab-2"}
    result = (
        _call(tool.get_browser_get_content_tool_handler, service, **params)
        if standalone
        else run_browser_action_chain(service, [{"action": "get_content", **params}])
    )
    text = _text(result)
    assert text.count("[UNIQUE]") == text.count("[/UNIQUE]") == 1
    assert "&#91;UNIQUE&#93;unsafe&#91;/UNIQUE&#93;" in text
    assert len(result) == (2 if mode == "full" else 1)
    assert ("capture_screenshot" in service.names()) == (mode == "full")
    assert service.remembered == [("state [UNIQUE]unsafe[/UNIQUE]", "tab-2")]
    if not standalone:
        assert text.startswith("status=completed\ncompleted=1\nfailed=0\nskipped=0\n")


@pytest.mark.parametrize("mode", ["interactive", "changes"])
@pytest.mark.parametrize("standalone", [False, True])
def test_content_optional_arguments_forward_only_when_set(mode, standalone):
    service = FakeBrowser()
    service.results["get_page_content"] = {"success": True, "content": "controls"}
    params = {"mode": mode, "document_frame_id": "doc-child", "target_id": "tab-3"}
    if mode == "changes":
        params["since"] = "snapshot-opaque"
    if standalone:
        _call(tool.get_browser_get_content_tool_handler, service, **params)
    else:
        run_browser_action_chain(service, [{"action": "get_content", **params}])
    assert service.calls[0] == ("get_page_content", (), params)
    assert "capture_screenshot" not in service.names()


@pytest.mark.parametrize(
    "step",
    [
        {"action": "get_content", "since": "snapshot"},
        {"action": "get_content", "mode": "interactive", "since": "snapshot"},
        {"action": "get_content", "mode": "changes", "since": ""},
        {"action": "get_content", "mode": "changes", "since": 1},
        {"action": "get_content", "mode": "changes", "since": None},
        {"action": "get_content", "document_frame_id": "doc"},
        {"action": "get_content", "mode": "text", "document_frame_id": "doc"},
        {"action": "get_content", "mode": "accessibility", "document_frame_id": "doc"},
        {"action": "get_content", "mode": "interactive", "document_frame_id": ""},
        {"action": "click", "element_uuid": "u", "document_frame_id": "doc"},
        {"action": "click", "text": "Save", "document_frame_id": "doc"},
        {"action": "send_key", "value": "Enter", "document_frame_id": "doc"},
        {
            "action": "visual",
            "visual_action": "click",
            "frame_id": "f",
            "x": 1,
            "y": 2,
            "document_frame_id": "doc",
        },
    ],
)
def test_incompatible_observation_and_frame_arguments_prevent_all_dispatch(step):
    service = FakeBrowser()
    with pytest.raises(BrowserChainError):
        run_browser_action_chain(
            service, [{"action": "send_key", "value": "Enter"}, step]
        )
    assert service.calls == []


@pytest.mark.parametrize(
    "step,method",
    [
        ({"action": "click", "element_uuid": "u"}, "click_element"),
        ({"action": "scroll_to", "element_uuid": "u"}, "scroll_to_element"),
        (
            {"action": "input_text", "element_uuid": "u", "value": "private"},
            "input_data",
        ),
        (
            {"action": "select_option", "element_uuid": "u", "value": "native"},
            "select_option",
        ),
        (
            {"action": "set_checked", "element_uuid": "u", "checked": False},
            "set_checked",
        ),
        ({"action": "scroll", "direction": "down"}, "scroll"),
        ({"action": "send_key", "value": "Enter"}, "dispatch_key_event"),
    ],
)
@pytest.mark.parametrize("standalone", [False, True])
def test_expect_runs_once_after_dispatch_on_the_same_target(step, method, standalone):
    service = FakeBrowser()
    service.active_target_id = "active-tab"
    step = {
        **step,
        "target_id": "other-tab",
        "expect": {"condition": "text_visible", "text": "Saved", "timeout_ms": 17},
    }
    if standalone:
        factory = (
            tool.get_browser_keyboard_action_tool_handler
            if step["action"] in {"input_text", "select_option", "send_key"}
            else tool.get_browser_mouse_action_tool_handler
        )
        result = _call(factory, service, **step)
    else:
        result = run_browser_action_chain(service, [step], "chain-tab")
    assert service.names() == [method, "wait_for"]
    assert all(call[2]["target_id"] == "other-tab" for call in service.calls)
    assert service.calls[-1][1] == ("text_visible",)
    assert service.calls[-1][2]["timeout_ms"] == 17
    assert "dispatched=true" in _text(result)
    assert "verification=succeeded" in _text(result)
    assert "private" not in _text(result)
    assert service.active_target_id == "active-tab"


@pytest.mark.parametrize(
    "failure",
    [
        {"success": False, "error": "Condition timed out after 17 ms"},
        RuntimeError("private transport detail"),
    ],
)
@pytest.mark.parametrize("standalone", [False, True])
def test_expect_failure_never_replays_and_reports_dispatch_separately(
    failure, standalone
):
    service = FakeBrowser()
    service.results["wait_for"] = failure
    step = {
        "action": "click",
        "element_uuid": "u",
        "expect": {"condition": "text_visible", "text": "Saved", "timeout_ms": 17},
    }
    if standalone:
        with pytest.raises(RuntimeError) as raised:
            _call(tool.get_browser_mouse_action_tool_handler, service, **step)
        text = str(raised.value)
    else:
        text = run_browser_action_chain(
            service, [step, {"action": "send_key", "value": "Enter"}]
        )
        assert "status=stopped" in text and "skipped=1" in text
    assert service.names() == ["click_element", "wait_for"]
    assert "dispatched=true" in text and "verification=failed" in text
    assert "verified=false" in text and "verified=true" not in text
    assert "Inspect the page before retrying" in text
    assert "private transport" not in text


def test_unresolved_action_does_not_run_expectation(selector_validator):
    service = FakeBrowser()
    service.resolve_result = {"success": False, "error": "Ambiguous control."}
    text = run_browser_action_chain(
        service,
        [
            {
                "action": "click",
                "selector": {"name": "Save"},
                "expect": {"condition": "text_visible", "text": "Saved"},
            }
        ],
    )
    assert service.names() == ["resolve_action_target"]
    assert "dispatched=false" in text and "verification=not_run" in text


@pytest.mark.parametrize(
    "expect",
    [
        None,
        [],
        {},
        {"condition": "unknown"},
        {"condition": "text_visible", "element_uuid": "u"},
        {"condition": "element_visible", "text": "Saved"},
        {"condition": "text_visible", "text": "Saved", "element_uuid": "u"},
        {"condition": "text_visible", "text": "Saved", "timeout_ms": False},
        {"condition": "text_visible", "text": "Saved", "timeout_ms": 8001},
        {"condition": "text_visible", "text": "\ud800"},
        {"condition": "text_visible", "text": "Saved", "target_id": "elsewhere"},
        {
            "condition": "element_visible",
            "element_uuid": "u",
            "document_frame_id": "doc",
        },
        {"condition": "element_visible", "selector": {"name": "Saved"}},
    ],
)
def test_invalid_expectation_rejects_before_any_earlier_dispatch(expect):
    service = FakeBrowser()
    with pytest.raises(BrowserChainError):
        run_browser_action_chain(
            service,
            [
                {"action": "send_key", "value": "Enter"},
                {"action": "click", "element_uuid": "u", "expect": expect},
            ],
        )
    assert service.calls == []


@pytest.mark.parametrize("stale", ["expect", "within"])
@pytest.mark.parametrize("navigation", ["open_url", "refresh"])
def test_navigation_invalidates_uuid_context_and_expectations(
    selector_validator, stale, navigation
):
    service = FakeBrowser()
    service.active_target_id = "tab"
    first = {"action": navigation, "target_id": "tab"}
    if navigation == "open_url":
        first["url"] = "https://example.com"
    step = {"action": "click", "selector": {"name": "Save"}}
    if stale == "within":
        step["selector"]["within"] = {"element_uuid": "old-container"}
    else:
        step["expect"] = {"condition": "element_enabled", "element_uuid": "old-button"}
    with pytest.raises(BrowserChainError, match="cannot reuse an element UUID"):
        run_browser_action_chain(service, [first, step])
    assert service.calls == []


def test_navigation_on_other_target_preserves_expect_uuid():
    service = FakeBrowser()
    service.active_target_id = "active-tab"
    text = run_browser_action_chain(
        service,
        [
            {"action": "refresh", "target_id": "other-tab"},
            {
                "action": "click",
                "element_uuid": "u",
                "expect": {"condition": "element_enabled", "element_uuid": "known"},
            },
        ],
    )
    assert "verification=succeeded" in text
    assert service.calls[-1][2]["element_uuid"] == "known"


@pytest.mark.parametrize(
    "extra_wait",
    [
        [
            {
                "action": "click",
                "element_uuid": "u",
                "expect": {"condition": "text_visible", "text": "Done"},
            }
        ],
        [{"action": "wait_for", "condition": "url_contains", "text": "done"}],
        [{"action": "wait", "ms": 2000}, {"action": "wait", "ms": 1001}],
    ],
)
def test_expectations_share_combined_eight_second_budget(extra_wait):
    service = FakeBrowser()
    first = {
        "action": "send_key",
        "value": "Enter",
        "expect": {"condition": "text_visible", "text": "Saved"},
    }
    with pytest.raises(BrowserChainError, match="exceeds 8000"):
        run_browser_action_chain(service, [first, *extra_wait])
    assert service.calls == []


def test_expectation_exact_budget_and_default_timeout(monkeypatch):
    monkeypatch.setattr("AgentCrew.modules.browser_automation.chain.time.sleep", Mock())
    service = FakeBrowser()
    text = run_browser_action_chain(
        service,
        [
            {
                "action": "send_key",
                "value": "Enter",
                "expect": {"condition": "text_visible", "text": "Saved"},
            },
            {
                "action": "wait_for",
                "condition": "url_contains",
                "text": "saved",
                "timeout_ms": 3000,
            },
        ],
    )
    assert "status=completed" in text
    assert [
        call[2]["timeout_ms"] for call in service.calls if call[0] == "wait_for"
    ] == [5000, 3000]


@pytest.mark.parametrize(
    "failure",
    [{"success": False, "error": "Not actionable."}, RuntimeError("private transport")],
)
def test_failed_action_has_unknown_dispatch_and_never_verifies(failure):
    service = FakeBrowser()
    service.results["click_element"] = failure
    text = run_browser_action_chain(
        service,
        [
            {
                "action": "click",
                "element_uuid": "u",
                "expect": {"condition": "text_visible", "text": "Saved"},
            }
        ],
    )
    assert service.names() == ["click_element"]
    assert "dispatched=unknown" in text and "verification=not_run" in text
    assert "private transport" not in text


def test_condition_failure_does_not_retain_low_level_verification_success():
    service = FakeBrowser()
    service.results["set_checked"] = {
        "success": True,
        "verified": True,
        "checked": True,
    }
    service.results["wait_for"] = {"success": False, "error": "Condition timed out."}
    with pytest.raises(RuntimeError) as raised:
        _call(
            tool.get_browser_mouse_action_tool_handler,
            service,
            action="set_checked",
            element_uuid="u",
            checked=True,
            expect={"condition": "text_visible", "text": "Saved"},
        )
    text = str(raised.value)
    assert text.startswith("Browser verification failed:")
    assert "dispatched=true" in text and "verified=false" in text
    assert "verified=true" not in text and "checked=true" in text


def test_report_and_observation_escape_untrusted_delimiters():
    service = FakeBrowser()
    service.results["get_page_content"] = {
        "success": True,
        "content": "Page [UNIQUE]nested[/UNIQUE]",
    }
    target = "tab[UNIQUE]name[/UNIQUE]"
    result = run_browser_action_chain(
        service,
        [
            {"action": "open_url", "url": "https://example.com/[UNIQUE]path[/UNIQUE]"},
            {"action": "get_content", "mode": "text"},
        ],
        target,
    )
    text = result[0]["text"]
    assert text.count("[UNIQUE]") == text.count("[/UNIQUE]") == 1
    assert "url=https://example.com/&#91;UNIQUE&#93;path&#91;/UNIQUE&#93;" in text
    assert text.endswith("\ntarget_id=tab&#91;UNIQUE&#93;name&#91;/UNIQUE&#93;")
    direct = format_browser_observation(
        {"text": "Page", "unique": True}, "report [UNIQUE]x[/UNIQUE]"
    )
    assert direct[0]["text"].count("[UNIQUE]") == 1


@pytest.mark.parametrize(
    "image",
    [
        None,
        {},
        "not-an-image",
        {"text": "partial"},
        {"type": "image_url", "image_url": {"url": ""}},
    ],
)
def test_success_flag_without_visual_image_is_not_an_observation(image):
    class BrokenVisual(FakeBrowser):
        def get_visual_context(self, **kwargs):
            self.calls.append(("get_visual_context", (), kwargs))
            return {
                "success": True,
                "frame_id": "f",
                "text": "partial",
                "screenshot": image,
            }

    service = BrokenVisual()
    with pytest.raises(RuntimeError, match="did not return an image"):
        _call(tool.get_browser_visual_context_tool_handler, service)
    text = run_browser_action_chain(service, [{"action": "get_visual_context"}])
    assert "status=stopped" in text and "[UNIQUE]" not in text


def test_failed_visual_without_image_preserves_previous_real_observation():
    from verification.browser.test_browser_observation_context import _pair, _shrink

    class BrokenVisual(FakeBrowser):
        def get_visual_context(self, **kwargs):
            return {"success": True, "frame_id": "unusable", "text": "partial"}

    service = FakeBrowser()
    good = _call(tool.get_browser_visual_context_tool_handler, service)
    failed = run_browser_action_chain(
        BrokenVisual(), [{"action": "get_visual_context"}]
    )
    history = _pair("get_browser_visual_context", "good", good)
    history += _pair("chain_browser_actions", "failed", failed)
    _shrink(history)
    assert history[1]["content"] == good
    assert "[UNIQUE]" not in failed


def test_real_formatting_replaces_state_but_chain_confirmation_does_not():
    from verification.browser.test_browser_observation_context import (
        _encoded,
        _pair,
        _shrink,
    )

    service = FakeBrowser()
    service.results["get_page_content"] = {"success": True, "content": "OLD-DOM"}
    old = _call(
        tool.get_browser_get_content_tool_handler,
        service,
        mode="changes",
        target_id="tab-1",
    )
    new = run_browser_action_chain(service, [{"action": "get_visual_context"}], "tab-2")
    history = _pair("get_browser_content", "old", old)
    history += _pair("chain_browser_actions", "new", new)
    _shrink(history)
    assert "OLD-DOM" not in _encoded(history)
    prefix = new[0]["text"].split("[UNIQUE]", 1)[0]
    assert prefix.startswith("status=completed\ncompleted=1\nfailed=0\nskipped=0\n")
    assert new[0]["text"].endswith("[/UNIQUE]\ntarget_id=tab-2")
    service.results["perform_visual_action"] = {"success": True, "confirmation": new[1]}
    crop = run_browser_action_chain(
        service,
        [
            {
                "action": "visual",
                "visual_action": "click",
                "frame_id": "frame-1",
                "x": 1,
                "y": 2,
            }
        ],
        "tab-2",
    )
    assert crop[1] == new[1]
    assert "[UNIQUE]" not in crop[0]["text"]
    assert service.names().count("get_visual_context") == 1
    history += _pair("chain_browser_actions", "crop", crop)
    _shrink(history)
    assert history[3]["content"] == new
    assert _encoded(history).count("[UNIQUE]") == 1


@pytest.mark.parametrize("isolated", [None, False, True])
def test_open_target_only_forwards_download_isolation_opt_in(isolated):
    service = FakeBrowser()
    service.open_target = Mock(
        return_value={"success": True, "target_id": "tab", "active": True}
    )
    params = {} if isolated is None else {"isolated_downloads": isolated}
    _call(tool.get_browser_open_target_tool_handler, service, **params)
    expected = {"url": None, "activate": True}
    if isolated:
        expected["isolated_downloads"] = True
    service.open_target.assert_called_once_with(**expected)


@pytest.mark.parametrize(
    "name",
    [
        "view_browser_network_log",
        "manage_browser_downloads",
        "upload_browser_file",
        "handle_browser_dialog",
    ],
)
def test_advanced_tools_are_sequential_but_not_chain_steps(name):
    assert is_sequential_tool(name)
    service = FakeBrowser()
    with pytest.raises(BrowserChainError):
        run_browser_action_chain(service, [{"action": name}])
    assert service.calls == []


def test_register_forwards_service_and_agent_to_advanced_module(monkeypatch):
    name = "AgentCrew.modules.browser_automation.advanced_tools"
    try:
        module = importlib.import_module(name)
    except ModuleNotFoundError as exc:
        if exc.name != name:
            raise
        module = ModuleType(name)
        monkeypatch.setitem(sys.modules, name, module)
    register = Mock()
    monkeypatch.setattr(module, "register", register, raising=False)
    monkeypatch.setattr("AgentCrew.modules.tools.registration.register_tool", Mock())
    service, agent = object(), object()
    tool.register(service, agent)
    register.assert_called_once_with(service, agent)


@pytest.mark.parametrize(
    "definition",
    [
        tool.get_browser_mouse_action_tool_definition,
        tool.get_browser_keyboard_action_tool_definition,
        tool.get_browser_get_content_tool_definition,
        tool.get_chain_browser_actions_tool_definition,
    ],
)
def test_schemas_remain_flat_provider_compatible_and_optional(definition):
    schema = definition()["function"]["parameters"]
    Draft202012Validator.check_schema(schema)
    props = schema["properties"]
    if "actions" in props:
        props = props["actions"]["items"]["properties"]
    assert "selector" in props or "mode" in props
    assert "document_frame_id" in props
    if "expect" in props:
        assert "target_id" not in props["expect"]["properties"]
        assert all(
            "default" not in value for value in props["expect"]["properties"].values()
        )
    assert not any(name in schema for name in ("oneOf", "anyOf", "allOf"))
