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
        self.results: dict[str, dict] = {}
        self.remembered: list[tuple[str, str | None]] = []

    def _record(self, name: str, *args, **kwargs):
        self.calls.append((name, args, kwargs))
        if name in self.results:
            return self.results[name]
        return {"success": True, "message": name}

    def navigate(self, url, profile="Default", target_id=None):
        result = self._record(
            "navigate", url, profile=profile, target_id=target_id
        )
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

    def resolve_action_target(self, kind, text, target_id=None):
        self.calls.append(
            ("resolve_action_target", (kind, text), {"target_id": target_id})
        )
        return dict(self.resolve_result)

    def click_element(self, element_uuid, target_id=None):
        return self._record(
            "click_element", element_uuid, target_id=target_id
        )

    def scroll_to_element(self, element_uuid, target_id=None):
        return self._record(
            "scroll_to_element", element_uuid, target_id=target_id
        )

    def input_data(self, element_uuid, value, target_id=None):
        return self._record(
            "input_data", element_uuid, value, target_id=target_id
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

    def get_page_content(self, target_id=None):
        return self._record("get_page_content", target_id=target_id)

    def capture_screenshot(self, **kwargs):
        result = self._record("capture_screenshot", **kwargs)
        if result.get("success") is not False:
            result = {
                **result,
                "screenshot": {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,aa"}},
            }
        return result

    def remember_page_content(self, content, target_id=None):
        self.remembered.append((content, target_id))
        self.calls.append(("remember_page_content", (content,), {"target_id": target_id}))

    def get_visual_context(self, **kwargs):
        result = self._record("get_visual_context", **kwargs)
        if result.get("success") is not False:
            result = {
                **result,
                "text": "frame ready",
                "frame_id": "frame-1",
                "screenshot": {"type": "image_url", "image_url": {"url": "data:image/png;base64,bb"}},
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
            {"action": "click", "element_uuid": "abc"},
            {"action": "send_key", "value": "Enter"},
        ],
    )

    assert service.names() == ["navigate", "wait_until_ready", "click_element"]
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
    service._chrome_interface = Mock()
    service.click_element = Mock(side_effect=AssertionError("clicked"))
    monkeypatch.setattr(
        "AgentCrew.modules.browser_automation.service._evaluate_elements",
        lambda _interface, _js: [
            {"xpath": "//exact", "text": "Sign in"},
            {"xpath": "//partial", "text": "Sign in later"},
        ],
    )

    result = service.resolve_action_target("clickable", "  sign   in ")

    assert result["success"] is True
    assert result["kind"] == "clickable"
    assert result["text"] == "Sign in"
    assert service.uuid_to_xpath_mapping[result["uuid"]] == "//exact"
    service.click_element.assert_not_called()


def test_resolve_accepts_truncated_prefix_and_rejects_duplicates(monkeypatch):
    service = BrowserAutomationService()
    service._ensure_chrome_running = Mock()
    service._chrome_interface = Mock()
    truncated = "A" * 50 + "..."
    monkeypatch.setattr(
        "AgentCrew.modules.browser_automation.service._evaluate_elements",
        lambda _interface, _js: [{"xpath": "//long", "text": truncated}],
    )

    matched = service.resolve_action_target("clickable", "A" * 60)

    assert matched["success"] is True
    assert service.xpath_to_uuid_mapping["//long"] == matched["uuid"]

    monkeypatch.setattr(
        "AgentCrew.modules.browser_automation.service._evaluate_elements",
        lambda _interface, _js: [
            {"xpath": "//a", "text": "Save draft"},
            {"xpath": "//b", "text": "Save now"},
        ],
    )
    ambiguous = service.resolve_action_target("clickable", "Save")

    assert ambiguous["success"] is False
    assert ambiguous["candidates"] == ["Save draft", "Save now"]
    assert "//a" not in service.xpath_to_uuid_mapping
    assert "//b" not in service.xpath_to_uuid_mapping


def test_resolve_input_matches_name_and_ready_wait_polls_without_script(monkeypatch):
    service = BrowserAutomationService()
    service._ensure_chrome_running = Mock()
    service._chrome_interface = Mock()
    service.execute_script = Mock(side_effect=AssertionError("execute_script"))
    monkeypatch.setattr(
        "AgentCrew.modules.browser_automation.service._evaluate_elements",
        lambda _interface, js: [{"xpath": "//input", "description": "Email", "name": "email"}]
        if "inputElements" in js or "Field name" in js
        else [],
    )

    resolved = service.resolve_action_target("input", "email")

    assert resolved["success"] is True
    assert resolved["kind"] == "input"
    assert service.uuid_to_xpath_mapping[resolved["uuid"]] == "//input"
    service.execute_script.assert_not_called()

    states = iter(["loading", "complete"])
    service.chrome_interface.Runtime.evaluate.side_effect = (
        lambda **_kwargs: (None, {"result": {"result": {"value": next(states)}}})
    )
    sleeps: list[float] = []
    monkeypatch.setattr(
        "AgentCrew.modules.browser_automation.service.time.sleep",
        lambda seconds: sleeps.append(seconds),
    )

    ready = service.wait_until_ready()

    assert ready == {"success": True, "ready": "complete"}
    assert sleeps == [0.2]
    expression = service.chrome_interface.Runtime.evaluate.call_args.kwargs["expression"]
    assert expression == "document.readyState"
    service.execute_script.assert_not_called()
