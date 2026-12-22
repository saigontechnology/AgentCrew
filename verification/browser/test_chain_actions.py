"""Offline checks for chained browser actions. No Chrome and no network."""

from __future__ import annotations

import asyncio
from unittest.mock import Mock

import pytest

from AgentCrew.modules.browser_automation.chain import (
    BrowserChainError,
    run_browser_action_chain,
)
from AgentCrew.modules.browser_automation.service import BrowserAutomationService
from AgentCrew.modules.browser_automation.tool import (
    browser_instruction_prompt,
    get_browser_navigate_tool_definition,
    get_chain_browser_actions_tool_definition,
    get_chain_browser_actions_tool_handler,
)
from AgentCrew.modules.tools.parallel_executor import is_sequential_tool


class FakeBrowser:
    def __init__(self) -> None:
        self.calls: list[tuple[str, tuple, dict]] = []
        self.resolve_result = {
            "success": True,
            "uuid": "resolved-uuid",
            "text": "Submit",
            "kind": "clickable",
        }
        self.results: dict[str, dict | Exception] = {}
        self.active_target_id: str | None = None
        self.remembered: list[tuple[str, str | None]] = []

    def _record(self, name: str, *args, **kwargs):
        self.calls.append((name, args, kwargs))
        if name in self.results:
            result = self.results[name]
            if isinstance(result, Exception):
                raise result
            return result
        return {"success": True, "message": name}

    def navigate(self, url, profile="Default", target_id=None):
        result = self._record("navigate", url, profile=profile, target_id=target_id)
        if result.get("success") is not False:
            result = {**result, "current_url": url, "profile": profile}
        return result

    def refresh(self, target_id=None):
        return self._record("refresh", target_id=target_id)

    def wait_until_ready(self, target_id=None, timeout_seconds=5):
        return self._record(
            "wait_until_ready",
            target_id=target_id,
            timeout_seconds=timeout_seconds,
        ) | {"ready": "complete"}

    def resolve_action_target(
        self, kind, text=None, target_id=None, *, selector=None, document_frame_id=None
    ):
        kwargs = (
            {"target_id": target_id}
            if target_id is not None or selector is None
            else {}
        )
        if selector is not None:
            kwargs["selector"] = selector
        if document_frame_id is not None:
            kwargs["document_frame_id"] = document_frame_id
        self.calls.append(
            (
                "resolve_action_target",
                (kind, text) if selector is None else (kind,),
                kwargs,
            )
        )
        return dict(self.resolve_result)

    def click_element(self, element_uuid, target_id=None):
        return self._record("click_element", element_uuid, target_id=target_id)

    def scroll_to_element(self, element_uuid, target_id=None):
        return self._record("scroll_to_element", element_uuid, target_id=target_id)

    def input_data(self, element_uuid, value, target_id=None, method="fill"):
        kwargs = {"method": method} if method != "fill" else {}
        return self._record(
            "input_data", element_uuid, value, target_id=target_id, **kwargs
        )

    def select_option(self, element_uuid, value, target_id=None):
        return self._record("select_option", element_uuid, value, target_id=target_id)

    def set_checked(self, element_uuid, checked, target_id=None):
        return self._record("set_checked", element_uuid, checked, target_id=target_id)

    def scroll(self, direction, amount=500, element_uuid=None, target_id=None):
        return self._record(
            "scroll",
            direction,
            amount=amount,
            element_uuid=element_uuid,
            target_id=target_id,
        )

    def wait_for(
        self, condition, text=None, element_uuid=None, timeout_ms=5000, target_id=None
    ):
        return self._record(
            "wait_for",
            condition,
            text=text,
            element_uuid=element_uuid,
            timeout_ms=timeout_ms,
            target_id=target_id,
        )

    def dispatch_key_event(self, key, modifiers=None, target_id=None):
        return self._record(
            "dispatch_key_event",
            key,
            modifiers=modifiers,
            target_id=target_id,
        )

    def perform_visual_action(self, **kwargs):
        return self._record("perform_visual_action", **kwargs)

    def get_page_content(
        self, target_id=None, mode="full", *, since=None, document_frame_id=None
    ):
        kwargs = {"mode": mode} if mode != "full" else {}
        if since is not None:
            kwargs["since"] = since
        if document_frame_id is not None:
            kwargs["document_frame_id"] = document_frame_id
        return self._record("get_page_content", target_id=target_id, **kwargs)

    def capture_screenshot(self, **kwargs):
        result = self._record("capture_screenshot", **kwargs)
        if result.get("success") is not False:
            result = {
                **result,
                "screenshot": {
                    "type": "image_url",
                    "image_url": {"url": "data:image/jpeg;base64,aa"},
                },
            }
        return result

    def remember_page_content(self, content, target_id=None):
        self.remembered.append((content, target_id))
        self.calls.append(
            ("remember_page_content", (content,), {"target_id": target_id})
        )

    def get_visual_context(self, **kwargs):
        result = self._record("get_visual_context", **kwargs)
        if result.get("success") is not False:
            result = {
                **result,
                "text": "frame ready",
                "frame_id": "frame-1",
                "screenshot": {
                    "type": "image_url",
                    "image_url": {"url": "data:image/png;base64,bb"},
                },
            }
        return result

    def connect_target(self, *args, **kwargs):
        self.calls.append(("connect_target", args, kwargs))
        raise AssertionError("chain must not connect a target")

    def _begin_operation(self, *args, **kwargs):
        self.calls.append(("_begin_operation", args, kwargs))
        raise AssertionError("chain must not begin an operation")

    def names(self) -> list[str]:
        return [name for name, _, _ in self.calls]


def _run(service: FakeBrowser, actions, target_id=None):
    return run_browser_action_chain(service, actions, target_id)


def test_preflight_rejects_invalid_later_step_before_side_effects():
    service = FakeBrowser()

    with pytest.raises(BrowserChainError, match="element_uuid or text, not both"):
        _run(
            service,
            [
                {"action": "open_url", "url": "https://example.com"},
                {"action": "click", "element_uuid": "abc", "text": "Go"},
            ],
        )

    assert service.calls == []


def test_steps_run_in_order_and_stop_on_first_failure():
    service = FakeBrowser()
    service.results["click_element"] = {"success": False, "error": "not clickable"}

    report = _run(
        service,
        [
            {"action": "open_url", "url": "https://example.com"},
            {"action": "click", "text": "Submit"},
            {"action": "send_key", "value": "Enter"},
        ],
    )

    assert service.names() == [
        "navigate",
        "wait_until_ready",
        "resolve_action_target",
        "click_element",
    ]
    assert "status=stopped" in report
    assert "completed=1" in report
    assert "failed=1" in report
    assert "skipped=1" in report
    assert "not clickable" in report
    assert "index=1 action=open_url success" in report
    assert "index=2 action=click failed" in report
    assert "ready=complete" in report


def test_text_click_resolves_once_and_forwards_target_id():
    service = FakeBrowser()

    report = _run(
        service,
        [{"action": "click", "text": "Submit"}],
        target_id="page-1",
    )

    assert service.names() == ["resolve_action_target", "click_element"]
    assert service.calls[0][1] == ("clickable", "Submit")
    assert service.calls[0][2] == {"target_id": "page-1"}
    assert service.calls[1][1] == ("resolved-uuid",)
    assert service.calls[1][2] == {"target_id": "page-1"}
    assert "connect_target" not in service.names()
    assert "_begin_operation" not in service.names()
    assert "status=completed" in report
    assert "target_id=page-1" in report


def test_ambiguous_text_does_not_click():
    service = FakeBrowser()
    service.resolve_result = {
        "success": False,
        "error": "Multiple clickable elements match 'Go'. Candidates: Go now; Go later",
        "candidates": ["Go now", "Go later"],
    }

    report = _run(service, [{"action": "click", "text": "Go"}])

    assert service.names() == ["resolve_action_target"]
    assert "status=stopped" in report
    assert "Go now" in report
    assert "completed=0" in report
    assert "failed=1" in report
    assert "skipped=0" in report


def test_visual_after_open_url_is_rejected_before_navigation():
    service = FakeBrowser()

    with pytest.raises(BrowserChainError, match="visual action cannot follow"):
        _run(
            service,
            [
                {"action": "open_url", "url": "https://example.com"},
                {
                    "action": "visual",
                    "visual_action": "click",
                    "frame_id": "frame-1",
                    "x": 10,
                    "y": 10,
                },
            ],
        )

    assert service.calls == []


def test_observation_in_the_middle_is_rejected_before_any_step():
    service = FakeBrowser()

    with pytest.raises(BrowserChainError, match="final step"):
        _run(
            service,
            [
                {"action": "get_content"},
                {"action": "click", "element_uuid": "abc"},
            ],
        )

    assert service.calls == []


def test_more_than_12_actions_is_rejected():
    service = FakeBrowser()

    with pytest.raises(BrowserChainError, match="1 to 12"):
        _run(service, [{"action": "wait", "ms": 50}] * 13)

    assert service.calls == []


def test_target_id_is_forwarded_and_chain_does_not_connect():
    service = FakeBrowser()

    _run(
        service,
        [
            {"action": "send_key", "value": "Enter", "modifiers": ["ctrl"]},
            {"action": "refresh"},
        ],
        target_id="page-9",
    )

    assert [call[2].get("target_id") for call in service.calls] == [
        "page-9",
        "page-9",
        "page-9",
    ]
    assert service.names() == ["dispatch_key_event", "refresh", "wait_until_ready"]
    assert "connect_target" not in service.names()


def test_chain_and_open_url_are_sequential_tools():
    assert is_sequential_tool("chain_browser_actions")
    assert is_sequential_tool("open_browser_url")
    assert is_sequential_tool("browser_custom")
    assert not is_sequential_tool("not_a_browser_tool")


def test_prompt_names_chain_and_drops_one_action_rule():
    prompt = browser_instruction_prompt()

    assert "chain_browser_actions" in prompt
    assert "one action at a time" not in prompt
    assert "long chains of clicks" not in prompt
    assert "get_browser_visual_context" in prompt
    definition = get_chain_browser_actions_tool_definition()
    assert definition["function"]["name"] == "chain_browser_actions"
    navigate = get_browser_navigate_tool_definition()
    assert "Check result before proceeding" not in navigate["function"]["description"]


def test_terminal_content_appends_unique_text_and_screenshot():
    service = FakeBrowser()
    service.results["get_page_content"] = {"success": True, "content": "Hello page"}

    result = _run(
        service,
        [
            {"action": "click", "element_uuid": "abc"},
            {"action": "get_content"},
        ],
        target_id="page-1",
    )

    assert isinstance(result, list)
    assert result[0]["type"] == "text"
    assert "status=completed" in result[0]["text"]
    assert "[UNIQUE]Hello page[/UNIQUE]" in result[0]["text"]
    assert result[1]["type"] == "image_url"
    assert service.remembered == [("Hello page", "page-1")]
    screenshot = next(call for call in service.calls if call[0] == "capture_screenshot")
    assert screenshot[2]["format"] == "jpeg"
    assert screenshot[2]["quality"] == 70
    assert screenshot[2]["target_id"] == "page-1"


def test_handler_rejects_preflight_without_calling_the_service():
    service = FakeBrowser()
    handler = get_chain_browser_actions_tool_handler(service)

    with pytest.raises(BrowserChainError):
        asyncio.run(handler(actions=[]))

    assert service.calls == []


def test_resolve_prefers_exact_match_and_does_not_click(monkeypatch):
    service = BrowserAutomationService()
    service._ensure_chrome_running = Mock()
    service._sync_document_identity = Mock()
    service._chrome_interface = Mock()
    service.click_element = Mock(side_effect=AssertionError("clicked"))
    service._semantic_rows = Mock(
        return_value={
            "success": True,
            "rows": [
                {"uuid": "exact", "text": "Sign in", "kinds": ["clickable"]},
                {"uuid": "partial", "text": "Sign in later", "kinds": ["clickable"]},
            ],
        }
    )
    service._checked_reference = Mock(return_value=object())

    result = service.resolve_action_target("clickable", "  sign   in ")

    assert result["success"] is True
    assert result["kind"] == "clickable"
    assert result["text"] == "Sign in"
    assert result["uuid"] == "exact"
    service._checked_reference.assert_called_once_with("exact")
    service.click_element.assert_not_called()


def test_resolve_accepts_truncated_prefix_and_rejects_duplicates(monkeypatch):
    service = BrowserAutomationService()
    service._ensure_chrome_running = Mock()
    service._sync_document_identity = Mock()
    service._chrome_interface = Mock()
    truncated = "A" * 50 + "..."
    service._semantic_rows = Mock(
        return_value={
            "success": True,
            "rows": [{"uuid": "long", "text": truncated, "kinds": ["clickable"]}],
        }
    )
    service._checked_reference = Mock(return_value=object())

    matched = service.resolve_action_target("clickable", "A" * 60)

    assert matched["success"] is True
    assert matched["uuid"] == "long"
    service._checked_reference.assert_called_once_with("long")

    service._semantic_rows.return_value = {
        "success": True,
        "rows": [
            {"uuid": "a", "text": "Save draft", "kinds": ["clickable"]},
            {"uuid": "b", "text": "Save now", "kinds": ["clickable"]},
        ],
    }
    ambiguous = service.resolve_action_target("clickable", "Save")

    assert ambiguous["success"] is False
    assert [row["text"] for row in ambiguous["candidates"]] == [
        "Save draft",
        "Save now",
    ]
    service._checked_reference.assert_called_once_with("long")


def test_resolve_input_matches_name_and_ready_wait_polls_without_script(monkeypatch):
    service = BrowserAutomationService()
    service._ensure_chrome_running = Mock()
    service._sync_document_identity = Mock()
    service._chrome_interface = Mock()
    service.execute_script = Mock(side_effect=AssertionError("execute_script"))
    service._semantic_rows = Mock(
        return_value={
            "success": True,
            "rows": [{"uuid": "email-input", "name": "email", "kinds": ["input"]}],
        }
    )
    service._checked_reference = Mock(return_value=object())

    resolved = service.resolve_action_target("input", "email")

    assert resolved["success"] is True
    assert resolved["kind"] == "input"
    assert resolved["uuid"] == "email-input"
    service._checked_reference.assert_called_once_with("email-input")
    service.execute_script.assert_not_called()

    states = iter(["loading", "complete"])
    service.chrome_interface.Runtime.evaluate.side_effect = lambda **_kwargs: (
        None,
        {"result": {"result": {"value": next(states)}}},
    )
    sleeps: list[float] = []
    monkeypatch.setattr(
        "AgentCrew.modules.browser_automation.service.time.sleep",
        lambda seconds: sleeps.append(seconds),
    )

    ready = service.wait_until_ready()

    assert ready == {"success": True, "ready": "complete"}
    assert sleeps == [0.2]
    expression = service.chrome_interface.Runtime.evaluate.call_args.kwargs[
        "expression"
    ]
    assert expression == "document.readyState"
    service.execute_script.assert_not_called()


@pytest.mark.parametrize(
    "condition,field",
    [
        ("text_visible", "text"),
        ("text_hidden", "text"),
        ("url_contains", "text"),
        ("element_visible", "element_uuid"),
        ("element_enabled", "element_uuid"),
    ],
)
def test_wait_for_forwards_condition_and_default_timeout(condition, field):
    service = FakeBrowser()
    report = _run(
        service,
        [{"action": "wait_for", "condition": condition, field: "known"}],
        "page-1",
    )
    assert "status=completed" in report
    assert service.names() == ["wait_for"]
    assert service.calls[0][1] == (condition,)
    assert service.calls[0][2] == {
        "text": "known" if field == "text" else None,
        "element_uuid": "known" if field == "element_uuid" else None,
        "timeout_ms": 5000,
        "target_id": "page-1",
    }


def test_wait_for_timeout_stops_before_later_actions():
    service = FakeBrowser()
    service.results["wait_for"] = {
        "success": False,
        "error": "Condition timed out after 17 ms",
    }
    report = _run(
        service,
        [
            {
                "action": "wait_for",
                "condition": "text_visible",
                "text": "Done",
                "timeout_ms": 17,
            },
            {"action": "send_key", "value": "Enter"},
            {"action": "get_content"},
        ],
    )
    assert service.names() == ["wait_for"]
    assert "status=stopped" in report
    assert "failed=1" in report
    assert "skipped=2" in report
    assert "timed out after 17 ms" in report


@pytest.mark.parametrize(
    "bad",
    [
        {
            "action": "input_text",
            "element_uuid": "u",
            "value": "secret",
            "method": "paste",
        },
        {
            "action": "input_text",
            "element_uuid": "u",
            "value": "secret",
            "modifiers": [],
        },
        {
            "action": "select_option",
            "element_uuid": "u",
            "value": "secret",
            "method": "fill",
        },
        {"action": "select_option", "element_uuid": "u", "value": 1},
        {"action": "set_checked", "element_uuid": "u", "checked": 1},
        {"action": "set_checked", "element_uuid": "u"},
        {"action": "scroll", "direction": "back"},
        {"action": "scroll", "direction": "up", "amount": True},
        {"action": "scroll", "direction": "up", "amount": 0},
        {"action": "scroll", "direction": "up", "amount": 10001},
        {"action": "scroll", "direction": "up", "text": "label"},
        {"action": "send_key", "value": "Enter", "element_uuid": "u"},
        {"action": "get_content", "mode": "invalid"},
        {"action": "wait_for", "condition": "unknown", "text": "Ready"},
        {"action": "wait_for", "condition": "text_visible", "element_uuid": "u"},
        {
            "action": "wait_for",
            "condition": "text_visible",
            "text": "Ready",
            "element_uuid": "u",
        },
        {
            "action": "wait_for",
            "condition": "element_visible",
            "element_uuid": "u",
            "text": "Ready",
        },
        {"action": "wait_for", "condition": "url_contains", "text": ""},
        {
            "action": "wait_for",
            "condition": "text_hidden",
            "text": "Wait",
            "timeout_ms": False,
        },
        {
            "action": "wait_for",
            "condition": "text_hidden",
            "text": "Wait",
            "timeout_ms": 0,
        },
        {
            "action": "wait_for",
            "condition": "text_hidden",
            "text": "Wait",
            "timeout_ms": 8001,
        },
        {
            "action": "wait_for",
            "condition": "text_hidden",
            "text": "Wait",
            "timeout_ms": 1.5,
        },
    ],
)
def test_invalid_new_later_step_has_no_side_effects(bad):
    service = FakeBrowser()
    with pytest.raises(BrowserChainError):
        _run(service, [{"action": "click", "element_uuid": "known"}, bad])
    assert service.calls == []


@pytest.mark.parametrize(
    "actions",
    [
        [{"action": "wait_for", "condition": "text_visible", "text": "Ready"}] * 2,
        [{"action": "wait", "ms": 2000}] * 2
        + [{"action": "wait_for", "condition": "url_contains", "text": "done"}],
        [
            {
                "action": "wait_for",
                "condition": "element_enabled",
                "element_uuid": "u",
                "timeout_ms": 8000,
            },
            {"action": "wait"},
        ],
    ],
)
def test_total_wait_budget_includes_default_condition_timeouts(actions):
    service = FakeBrowser()
    with pytest.raises(BrowserChainError, match="exceeds 8000"):
        _run(service, actions)
    assert service.calls == []


def test_exact_wait_budget_is_accepted(monkeypatch):
    service = FakeBrowser()
    sleep = Mock()
    monkeypatch.setattr("AgentCrew.modules.browser_automation.chain.time.sleep", sleep)
    report = _run(
        service,
        [
            {"action": "wait_for", "condition": "text_visible", "text": "Ready"},
            {"action": "wait", "ms": 2000},
            {"action": "wait", "ms": 1000},
        ],
    )
    assert "status=completed" in report
    assert [call.args[0] for call in sleep.call_args_list] == [2, 1]


@pytest.mark.parametrize("navigation", ["open_url", "refresh"])
@pytest.mark.parametrize(
    "nav_target,uuid_target,chain_target",
    [
        (None, None, None),
        ("active-page", None, None),
        (None, "active-page", None),
        (None, None, "active-page"),
        ("active-page", None, "active-page"),
        (None, "active-page", "active-page"),
        ("other-page", "other-page", None),
    ],
)
def test_uuid_after_navigation_rejected_for_same_effective_target(
    navigation, nav_target, uuid_target, chain_target
):
    service = FakeBrowser()
    service.active_target_id = "active-page"
    nav = {"action": navigation}
    if navigation == "open_url":
        nav["url"] = "https://example.com"
    if nav_target:
        nav["target_id"] = nav_target
    action = {"action": "set_checked", "element_uuid": "old", "checked": True}
    if uuid_target:
        action["target_id"] = uuid_target
    with pytest.raises(BrowserChainError, match="cannot reuse an element UUID"):
        _run(service, [nav, action], chain_target)
    assert service.calls == []


@pytest.mark.parametrize(
    "step",
    [
        {"action": "scroll", "direction": "up", "element_uuid": "old"},
        {"action": "wait_for", "condition": "element_enabled", "element_uuid": "old"},
        {"action": "select_option", "element_uuid": "old", "value": "native"},
    ],
)
def test_navigation_uuid_invalidation_applies_to_new_actions(step):
    service = FakeBrowser()
    with pytest.raises(BrowserChainError, match="cannot reuse an element UUID"):
        _run(service, [{"action": "refresh"}, step])
    assert service.calls == []


def test_navigation_on_another_target_does_not_invalidate_active_uuid():
    service = FakeBrowser()
    service.active_target_id = "active-page"
    report = _run(
        service,
        [
            {"action": "refresh", "target_id": "other-page"},
            {"action": "click", "element_uuid": "active-uuid"},
        ],
    )
    assert "status=completed" in report
    assert service.names() == ["refresh", "wait_until_ready", "click_element"]


@pytest.mark.parametrize(
    "zoom",
    [
        {"x": 0},
        {"x": 0, "y": 0, "width": 500},
        {"x": 0, "y": 0, "width": 0, "height": 500},
        {"x": 900, "y": 0, "width": 500, "height": 500},
        {"x": float("nan"), "y": 0, "width": 500, "height": 500},
    ],
)
def test_bad_terminal_zoom_prevents_earlier_side_effects(zoom):
    service = FakeBrowser()
    with pytest.raises(BrowserChainError):
        _run(
            service,
            [
                {"action": "input_text", "element_uuid": "u", "value": "private"},
                {"action": "get_visual_context", **zoom},
            ],
        )
    assert service.calls == []


@pytest.mark.parametrize(
    "visual",
    [
        {"visual_action": "click", "x": 10},
        {"visual_action": "click", "x": 10, "y": 10, "grid_cell": "R1C1"},
        {"visual_action": "click", "grid_cell": "R11C1"},
        {"visual_action": "click", "x": True, "y": 10},
        {"visual_action": "click", "x": float("inf"), "y": 10},
        {"visual_action": "click", "x": 10, "y": 10, "delta_y": 20},
        {"visual_action": "click", "x": 10, "y": 10, "text": "private"},
        {"visual_action": "drag", "grid_cell": "R1C1"},
        {"visual_action": "type_text"},
        {"visual_action": "unknown"},
    ],
)
def test_bad_visual_step_is_rejected_before_earlier_valid_action(visual, monkeypatch):
    service = FakeBrowser()
    sleep = Mock()
    monkeypatch.setattr("AgentCrew.modules.browser_automation.chain.time.sleep", sleep)
    with pytest.raises(BrowserChainError):
        _run(
            service,
            [
                {"action": "wait", "ms": 50},
                {"action": "visual", "frame_id": "f", **visual},
            ],
        )
    assert service.calls == []
    sleep.assert_not_called()


@pytest.mark.parametrize(
    "earlier",
    [
        {"action": "scroll", "direction": "down"},
        {"action": "set_checked", "text": "Remember", "checked": True},
        {"action": "select_option", "text": "Region", "value": "native"},
        {
            "action": "visual",
            "visual_action": "scroll",
            "frame_id": "f",
            "grid_cell": "R1C1",
        },
        {
            "action": "visual",
            "visual_action": "drag",
            "frame_id": "f",
            "grid_cell": "R1C1",
            "to_grid_cell": "R2C2",
        },
    ],
)
def test_new_mutations_invalidate_later_visual_coordinates(earlier):
    service = FakeBrowser()
    with pytest.raises(BrowserChainError, match="visual action cannot follow"):
        _run(
            service,
            [
                earlier,
                {
                    "action": "visual",
                    "visual_action": "click",
                    "frame_id": "f",
                    "x": 1,
                    "y": 1,
                },
            ],
        )
    assert service.calls == []


def test_new_actions_resolve_correct_kinds_and_forward_values_without_echoing():
    service = FakeBrowser()
    service.results["scroll"] = {
        "success": True,
        "scroll_x": 0,
        "scroll_y": 500,
        "at_boundary": False,
    }
    report = _run(
        service,
        [
            {
                "action": "input_text",
                "text": "Name",
                "value": "private-input",
                "method": "type",
            },
            {"action": "select_option", "text": "Region", "value": "private-option"},
            {"action": "set_checked", "text": "Remember", "checked": False},
            {"action": "scroll", "direction": "down"},
        ],
        "page-1",
    )
    assert service.names() == [
        "resolve_action_target",
        "input_data",
        "resolve_action_target",
        "select_option",
        "resolve_action_target",
        "set_checked",
        "scroll",
    ]
    assert [
        call[1][0] for call in service.calls if call[0] == "resolve_action_target"
    ] == ["input", "input", "clickable"]
    assert service.calls[1][1] == ("resolved-uuid", "private-input")
    assert service.calls[1][2] == {"target_id": "page-1", "method": "type"}
    assert service.calls[3][1] == ("resolved-uuid", "private-option")
    assert service.calls[5][1] == ("resolved-uuid", False)
    assert service.calls[-1][2] == {
        "amount": 500,
        "element_uuid": None,
        "target_id": "page-1",
    }
    assert "private-input" not in report
    assert "private-option" not in report
    assert "scroll_y=500" in report
    assert "at_boundary=false" in report
    assert "status=completed" in report


@pytest.mark.parametrize(
    "mode,image_count", [("full", 1), ("interactive", 0), ("text", 0)]
)
def test_content_modes_remember_and_keep_unique_semantics(mode, image_count):
    service = FakeBrowser()
    service.results["get_page_content"] = {"success": True, "content": "Observed"}
    result = _run(service, [{"action": "get_content", "mode": mode}], "page-1")
    assert len(result) == 1 + image_count
    assert "[UNIQUE]Observed[/UNIQUE]" in result[0]["text"]
    assert service.remembered == [("Observed", "page-1")]
    assert ("capture_screenshot" in service.names()) == bool(image_count)
    assert service.calls[0][2] == {
        "target_id": "page-1",
        **({"mode": mode} if mode != "full" else {}),
    }


@pytest.mark.parametrize(
    "result", [{"success": False, "error": "DOM unavailable"}, {}, None]
)
def test_failed_extraction_never_remembers_or_takes_a_screenshot(result):
    service = FakeBrowser()
    service.results["get_page_content"] = result
    report = _run(service, [{"action": "get_content"}])
    assert service.names() == ["get_page_content"]
    assert not service.remembered
    assert "status=stopped" in report
    assert "failed=1" in report


@pytest.mark.parametrize(
    "action,method,field",
    [
        ("input_text", "input_data", "value"),
        ("select_option", "select_option", "value"),
        ("visual", "perform_visual_action", "text"),
    ],
)
@pytest.mark.parametrize("failure_path", ["result", "exception", "selector"])
def test_values_are_omitted_in_all_failure_paths(action, method, field, failure_path):
    service = FakeBrowser()
    secret = "private\nvalue with spaces"
    error = f"Could not dispatch {secret!r}: unrelated-transport-secret"
    failure = {
        "success": False,
        "error": "control disabled",
        "input_value": secret,
        "message": error,
    }
    step = {"action": action, field: secret}
    if action == "visual":
        step.update(visual_action="type_text", frame_id="f")
    else:
        step["text"] = "Control"
    if failure_path == "selector" and action != "visual":
        service.resolve_result = failure
    elif failure_path == "exception":
        service.results[method] = RuntimeError(error)
    else:
        service.results[method] = failure
    report = _run(service, [step, {"action": "get_content"}])
    assert secret not in report
    assert "private" not in report
    assert "unrelated-transport-secret" not in report
    assert (
        "failed unexpectedly" if failure_path == "exception" else "control disabled"
    ) in report
    assert "status=stopped" in report
    assert "get_page_content" not in service.names()


def test_ready_wait_runtime_failure_is_not_reported_as_success():
    service = FakeBrowser()
    service.results["wait_until_ready"] = {"success": False, "error": "target lost"}
    report = _run(service, [{"action": "refresh"}, {"action": "get_content"}])
    assert "status=stopped" in report
    assert "target lost" in report
    assert service.names() == ["refresh", "wait_until_ready"]


@pytest.mark.parametrize(
    "action,method,value",
    [
        (action, method, value)
        for action, method in (
            ("input_text", "input_data"),
            ("select_option", "select_option"),
            ("visual", "perform_visual_action"),
        )
        for value in ("a", "1", "Enter", 'long input <value> with "quotes"\n日本語')
    ]
    + [("send_key", "dispatch_key_event", value) for value in ("a", "1", "Enter")],
)
@pytest.mark.parametrize("mode", ["full", "interactive", "text"])
def test_input_values_do_not_rewrite_reports_or_fresh_page_data(
    action, method, value, mode
):
    service = FakeBrowser()
    service.results[method] = {
        "success": True,
        "verified": True,
        "message": f"RAW_ACTION_PAYLOAD {value}",
        "text": f"RAW_ACTION_PAYLOAD {value}",
        "input_value": value,
        "value": value,
        "key": value,
    }
    content = f"Name Save a 1 Enter; uuid=abc-a-123; https://example.com/a/1; {value}"
    service.results["get_page_content"] = {"success": True, "content": content}
    step = {"action": action}
    if action == "visual":
        step.update(visual_action="type_text", frame_id="frame-a-1", text=value)
        count_field = "input_chars"
    else:
        step["value"] = value
        count_field = "key_chars" if action == "send_key" else "value_chars"
        if action != "send_key":
            step["element_uuid"] = "abc-a-123"
    result = _run(service, [step, {"action": "get_content", "mode": mode}], "page-a-1")
    text = result[0]["text"]
    report = text.split("[UNIQUE]", 1)[0]
    assert "status=completed\ncompleted=2\nfailed=0\nskipped=0" in report
    assert f"index=1 action={action} success" in report
    assert f"{count_field}={len(value)}" in report
    assert f"mode={mode} content_chars={len(content)} target_id=page-a-1" in report
    assert "RAW_ACTION_PAYLOAD" not in text
    assert "[redacted]" not in text
    assert text.endswith(f"[UNIQUE]{content}[/UNIQUE]\ntarget_id=page-a-1")
    assert service.remembered == [(content, "page-a-1")]
    if action in {"input_text", "select_option"}:
        assert "uuid=abc-a-123" in report
        assert service.calls[0][1] == ("abc-a-123", value)
    elif action == "send_key":
        assert service.calls[0][1] == (value,)
    else:
        assert "frame_id=frame-a-1" in report
        assert service.calls[0][2]["text"] == value


@pytest.mark.parametrize("value", ["a", "1", "Enter", "legitimate-long-page-label"])
def test_later_input_does_not_rewrite_earlier_navigation_or_waits(value):
    service = FakeBrowser()
    url = f"https://example.com/{value}"
    content = f"Name {value} is visible"
    service.results["get_page_content"] = {"success": True, "content": content}
    result = _run(
        service,
        [
            {"action": "open_url", "url": url},
            {"action": "input_text", "text": value, "value": value},
            {"action": "wait_for", "condition": "text_visible", "text": value},
            {"action": "get_content", "mode": "text"},
        ],
        "page-a-1",
    )
    text = result[0]["text"]
    assert f"url={url} ready=complete target_id=page-a-1" in text
    assert "condition=text_visible timeout_ms=5000 target_id=page-a-1" in text
    assert f"[UNIQUE]{content}[/UNIQUE]" in text
    assert service.calls[2][1] == ("input", value)
    assert service.calls[4][2]["text"] == value


@pytest.mark.parametrize("value", ["a", "1", "Enter", "legitimate-long-page-label"])
def test_controlled_selector_diagnostics_are_not_input_echoes(value):
    service = FakeBrowser()
    error = f"Multiple clickable elements match '{value}'. Candidates: {value} now; {value} later"
    service.resolve_result = {"success": False, "error": error}
    report = _run(
        service,
        [
            {"action": "input_text", "element_uuid": "abc-a-123", "value": value},
            {"action": "click", "text": value},
        ],
    )
    assert f"error: {error}" in report
    assert "uuid=abc-a-123" in report
    assert "[redacted]" not in report
    assert service.names() == ["input_data", "resolve_action_target"]


@pytest.mark.parametrize("value", ["a", "1", "Enter", "fill"])
def test_preflight_diagnostics_are_not_rewritten_by_earlier_inputs(value):
    service = FakeBrowser()
    with pytest.raises(BrowserChainError) as raised:
        _run(
            service,
            [
                {"action": "input_text", "element_uuid": "u", "value": value},
                {
                    "action": "input_text",
                    "element_uuid": "v",
                    "value": "",
                    "method": "paste",
                },
            ],
        )
    assert (
        str(raised.value)
        == "Browser action chain rejected: Step 2 input_text method must be fill or type."
    )
    assert service.calls == []


@pytest.mark.parametrize(
    "key", ["NoSuchKey", "Ctrl+A", "ß", "ﬀ", "\ud800", None, [], {}, 1]
)
def test_unsupported_or_malformed_keys_fail_before_earlier_steps(key, monkeypatch):
    service = FakeBrowser()
    sleep = Mock()
    monkeypatch.setattr("AgentCrew.modules.browser_automation.chain.time.sleep", sleep)
    with pytest.raises(BrowserChainError):
        _run(
            service,
            [{"action": "wait", "ms": 50}, {"action": "send_key", "value": key}],
        )
    assert service.calls == []
    sleep.assert_not_called()


@pytest.mark.parametrize(
    "key", ["a", "Z", "1", "!", "Enter", "escape", "tab", "space", "f12", "left"]
)
def test_send_key_preflight_accepts_shared_supported_keys(key):
    service = FakeBrowser()
    report = _run(
        service, [{"action": "send_key", "value": key, "modifiers": ["ctrl"]}]
    )
    assert "status=completed" in report
    assert service.calls[0][1] == (key,)
    assert service.calls[0][2]["modifiers"] == ["ctrl"]


def test_send_key_preflight_uses_the_shared_key_helper(monkeypatch):
    from AgentCrew.modules.browser_automation.js_loader import JavaScriptExecutor

    helper = Mock(return_value={"key": "FutureKey"})
    monkeypatch.setattr(JavaScriptExecutor, "_get_key_definition", helper)
    service = FakeBrowser()
    report = _run(service, [{"action": "send_key", "value": "FutureKey"}])
    helper.assert_called_once_with("FutureKey")
    assert "status=completed" in report
    assert service.names() == ["dispatch_key_event"]


@pytest.mark.parametrize(
    "step",
    [
        None,
        [],
        "input_text",
        {"action": []},
        {"action": "send_key", "value": "a", "modifiers": [{}]},
    ],
)
def test_malformed_later_action_arguments_are_rejected_before_dispatch(step):
    service = FakeBrowser()
    with pytest.raises(BrowserChainError):
        _run(service, [{"action": "click", "element_uuid": "u"}, step])
    assert service.calls == []


@pytest.mark.parametrize(
    "action,method", [("input_text", "input_data"), ("select_option", "select_option")]
)
def test_unlabelled_distinctive_error_echo_stops_chain_without_exposure(action, method):
    service = FakeBrowser()
    service.results[method] = {
        "success": False,
        "error": "Could not supply private-value: target missing",
    }
    report = _run(
        service,
        [
            {"action": action, "element_uuid": "abc-a-123", "value": "private-value"},
            {"action": "get_content"},
        ],
    )
    assert "private-value" not in report
    assert "uuid=abc-a-123 value_chars=13" in report
    assert "status=stopped" in report
    assert "skipped=1" in report
    assert "Browser step did not report success." in report
    assert service.names() == [method]
