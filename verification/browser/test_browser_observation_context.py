"""Offline browser observation ownership and summary-privacy regressions."""

from __future__ import annotations

import asyncio
import copy
import json
import subprocess
import sys
import textwrap
from contextlib import asynccontextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from AgentCrew.modules.agents.base import MessageType
from AgentCrew.modules.agents.context_manager import AgentContextManager
from AgentCrew.modules.agents.local_agent import LocalAgent
from AgentCrew.modules.agents.message_formatter import AgentMessageFormatter
from AgentCrew.modules.agents.tool_result_summary import (
    AgentToolResultCoordinator,
    ToolResultSummaryService,
)
from AgentCrew.modules.browser_automation import tool as browser_tools
from AgentCrew.modules.browser_automation.chain import format_browser_observation
from AgentCrew.modules.browser_automation.tool import (
    get_browser_get_content_tool_handler,
    get_browser_visual_action_tool_handler,
    get_browser_visual_context_tool_handler,
    get_chain_browser_actions_tool_handler,
)
from verification.browser.test_chain_actions import FakeBrowser, _run


def _agent(*, enabled=False, tokens=0, excluded=()):
    return SimpleNamespace(
        name="offline-browser",
        llm=SimpleNamespace(
            _provider_name="openai", provider_name="openai", model="gpt-4o"
        ),
        services={
            "agent_manager": SimpleNamespace(
                context_shrink_enabled=enabled, shrink_excluded_list=list(excluded)
            )
        },
        token_usage=SimpleNamespace(total_input_tokens=tokens),
        get_model=lambda: "gpt-4o",
    )


def _image(label):
    return {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{label}"}}


def _observation(label, *, report="", image=True, target="page-1"):
    return format_browser_observation(
        {
            "text": label,
            "unique": True,
            "suffix": f"\ntarget_id={target}",
            "image": _image(label + "-image") if image else None,
        },
        report,
    )


def _pair(name, call_id, content, arguments=None, *, errors=None):
    formatter = AgentMessageFormatter(_agent())
    call = formatter.format_assistant_message(
        "", tool_uses=[{"id": call_id, "name": name, "input": arguments or {}}]
    )
    result = formatter.format_tool_result(
        {"id": call_id, "name": name}, content, **(errors or {})
    )
    return [call, result]


def _shrink(messages, *, enabled=False, tokens=0, excluded=()):
    agent = _agent(enabled=enabled, tokens=tokens, excluded=excluded)
    AgentContextManager(agent).shrink_tool_results(messages)
    return messages


def _encoded(messages):
    return json.dumps(messages, sort_keys=True)


def _noop_enhance_messages(messages, *, skill_snapshot=None):
    """Leave messages unchanged while accepting the preprocessing snapshot."""


def test_registered_browser_tools_match_summary_classification():
    registered = []
    agent = SimpleNamespace(
        register_tool=lambda definition, _handler, _service: registered.append(
            definition()["function"]["name"]
        )
    )
    browser_tools.register(object(), agent)
    assert len(registered) == len(set(registered)) == 20
    assert set(registered) == ToolResultSummaryService.BROWSER_TOOLS
    assert all(ToolResultSummaryService.is_browser_tool(name) for name in registered)
    assert not ToolResultSummaryService.is_browser_tool("other_tool")


@pytest.mark.parametrize("name", sorted(ToolResultSummaryService.BROWSER_TOOLS))
@pytest.mark.parametrize("result_kind", ["text", "json", "structured", "parts"])
def test_all_browser_tools_use_metadata_only_summary_pipeline(name, result_kind):
    args = {
        "action": "click",
        "target_id": "tab-1",
        "text": "PRIVATE-INPUT",
        "url": "https://private.test/PRIVATE-URL",
        "script": "return 'PRIVATE-SCRIPT';",
        "selector": {"label": "PRIVATE-SELECTOR"},
        "files": ["private/PRIVATE-FILE.txt"],
        "prompt_text": "PRIVATE-PROMPT",
        "destination": "/private/PRIVATE-DEST",
    }
    structured = {
        "success": True,
        "content": "PRIVATE-PAGE",
        "logs": [{"url": "PRIVATE-NETWORK", "headers": {"x-data": "PRIVATE-HEADER"}}],
        "dialog": {"message": "PRIVATE-DIALOG"},
        "local_path": "/private/PRIVATE-DOWNLOAD",
        "image": _image("PRIVATE-IMAGE"),
        "actions": [{"action": "click", "verified": True, "text": "PRIVATE-ACTION"}],
    }
    result = {
        "text": "PRIVATE-RAW-RESULT",
        "json": json.dumps(structured),
        "structured": structured,
        "parts": [
            {"type": "text", "text": json.dumps(structured)},
            _image("PRIVATE-IMAGE"),
        ],
    }[result_kind]
    original = copy.deepcopy((args, result))
    service = ToolResultSummaryService(None)
    service._llm_service = Mock()
    service.submit = Mock(wraps=service.submit)
    agent = _agent(enabled=True)
    agent.services["tool_result_summary"] = service
    try:
        AgentToolResultCoordinator(agent, AgentMessageFormatter(agent)).format_message(
            MessageType.ToolResult,
            {
                "tool_use": {"id": "call", "name": name, "input": args},
                "tool_result": result,
            },
        )
        service.submit.assert_called_once()
        submitted = _encoded(service.submit.call_args.kwargs)
        assert "PRIVATE" not in submitted and "data:image" not in submitted
        payload = service._queue.get_nowait()
        service._queue.task_done()
        assert payload["arguments"]["action"] == "click"
        assert payload["arguments"]["target_id"] == "tab-1"
        assert payload["arguments"]["text_chars"] == len("PRIVATE-INPUT")
        assert payload["arguments"]["files_count"] == 1
        assert payload["result"]["browser_report"] is True
        assert "PRIVATE" not in _encoded(payload)
        assert "data:image" not in _encoded(payload)
        prompt = service._build_prompt({**payload, "arguments": args, "result": result})
        assert "PRIVATE" not in prompt and "data:image" not in prompt
        asyncio.run(service._summarize_and_store(payload))
        service._llm_service.process_message.assert_not_called()
        scope = payload["scope_id"]
        assert service.get_ready_summary(scope, "call", name) is None
        summary = service.get_summary(scope, "call", name, args, result, False)
        assert summary.startswith("Browser report: status=")
        assert "PRIVATE" not in summary and "data:image" not in summary
        assert (args, result) == original
    finally:
        service.close()


@pytest.mark.parametrize(
    "mode", ["full", "interactive", "text", "changes", "accessibility"]
)
def test_real_standalone_content_then_visual_is_one_state(mode):
    service = FakeBrowser()
    service.results["get_page_content"] = {"success": True, "content": "OLD-DOM"}
    dom = asyncio.run(
        get_browser_get_content_tool_handler(service)(mode=mode, target_id="tab-1")
    )
    visual = asyncio.run(
        get_browser_visual_context_tool_handler(service)(target_id="tab-2")
    )
    history = _pair("get_browser_content", "old", dom)
    history += _pair("get_browser_visual_context", "new", visual)
    _shrink(history)
    text = _encoded(history)
    assert "OLD-DOM" not in text
    assert "data:image/jpeg;base64,aa" not in text
    assert text.count("[UNIQUE]") == 1
    assert history[0]["tool_calls"][0]["id"] == history[1]["tool_call_id"]


@pytest.mark.parametrize(
    "last_name", ["get_browser_content", "get_browser_visual_context"]
)
def test_real_chain_dom_visual_then_observation_preserves_report(last_name):
    service = FakeBrowser()
    service.results["get_page_content"] = {"success": True, "content": "OLD-CHAIN"}
    dom = _run(service, [{"action": "get_content", "mode": "full"}], "tab-1")
    visual = _run(service, [{"action": "get_visual_context"}], "tab-2")
    history = _pair("chain_browser_actions", "dom", dom)
    history += _pair("chain_browser_actions", "visual", visual)
    history += _pair(last_name, "latest", _observation("LATEST", target="tab-3"))
    prefixes = [
        history[index]["content"][0]["text"].split("[UNIQUE]", 1)[0] for index in (1, 3)
    ]
    _shrink(history)
    for index, prefix in zip((1, 3), prefixes, strict=True):
        assert history[index]["content"][0]["text"].startswith(prefix)
    text = _encoded(history)
    assert "OLD-CHAIN" not in text
    assert "frame ready" not in text
    assert "base64,aa" not in text
    assert "base64,bb" not in text
    assert text.count("[UNIQUE]") == 1
    once = copy.deepcopy(history)
    _shrink(history)
    assert history == once


@pytest.mark.parametrize(
    "name,content,errors",
    [
        ("get_browser_visual_context", "ERROR: [UNIQUE]failure[/UNIQUE]", {}),
        ("get_browser_content", _observation("rejected"), {"is_rejected": True}),
        ("get_browser_content", _observation("failed"), {"is_error": True}),
        ("get_browser_content", [{"type": "text", "text": "[UNIQUE]partial"}], {}),
        ("get_browser_content", [{"type": "text", "text": "untagged"}], {}),
        ("get_browser_content", "page says [UNIQUE]not an observation[/UNIQUE]", {}),
        ("run_command", _observation("UNRELATED"), {}),
        ("perform_browser_visual_action", _observation("NOT-A-NEW-FRAME"), {}),
        (
            "chain_browser_actions",
            "status=stopped\nfailed=1\n[UNIQUE]partial[/UNIQUE]",
            {},
        ),
        (
            "chain_browser_actions",
            "status=completed\nfailed=0\nskipped=1\n[UNIQUE]partial[/UNIQUE]",
            {},
        ),
        (
            "chain_browser_actions",
            "status=completed\ncompleted=1\nfailed=0\nskipped=0",
            {},
        ),
    ],
)
def test_nonobservations_do_not_evict_latest_success(name, content, errors):
    history = _pair("get_browser_visual_context", "good", _observation("GOOD"))
    history += _pair(name, "other", content, errors=errors)
    _shrink(history)
    assert history[1]["content"] == _observation("GOOD")
    assert (
        history[3]["content"]
        == _pair(name, "other", content, errors=errors)[1]["content"]
    )


def test_confirmation_crop_pruned_only_after_new_observation_and_unrelated_images_survive():
    crop = [
        {"type": "text", "text": "action=visual frame_id=f verified=true"},
        _image("OLD-CROP"),
    ]
    history = _pair("get_browser_visual_context", "good", _observation("GOOD"))
    history += _pair("perform_browser_visual_action", "crop", crop)
    history += [{"role": "user", "content": [_image("USER-IMAGE")]}]
    history += _pair("other_tool", "unrelated", [_image("TOOL-IMAGE")])
    _shrink(history)
    assert "OLD-CROP" in _encoded(history)
    assert "GOOD-image" in _encoded(history)
    history += _pair("get_browser_content", "fresh", _observation("NEW", image=False))
    _shrink(history)
    text = _encoded(history)
    assert "OLD-CROP" not in text
    assert "GOOD-image" not in text
    assert "action=visual frame_id=f verified=true" in text
    assert "USER-IMAGE" in text and "TOOL-IMAGE" in text


def test_legacy_string_and_matching_call_name_without_tool_name():
    history = _pair("get_browser_content", "old", "[UNIQUE]OLD-STRING[/UNIQUE]")
    history += _pair("get_browser_visual_context", "latest", _observation("LATEST"))
    history[1].pop("tool_name")
    history[3].pop("tool_name")
    history[0]["tool_calls"][0] = {
        "id": "old",
        "type": "function",
        "function": {"name": "get_browser_content", "arguments": "{}"},
    }
    _shrink(history)
    assert "OLD-STRING" not in _encoded(history)
    assert "LATEST-image" in _encoded(history)


def test_native_anthropic_result_blocks_keep_pairing_and_nonbrowser_blocks():
    old_image = {
        "type": "image",
        "source": {"type": "base64", "media_type": "image/png", "data": "OLD-NATIVE"},
    }
    history = [
        {
            "role": "assistant",
            "content": [
                {
                    "type": "tool_use",
                    "id": "a",
                    "name": "get_browser_content",
                    "input": {},
                }
            ],
        },
        {
            "role": "user",
            "content": [
                {
                    "type": "tool_result",
                    "tool_use_id": "a",
                    "content": [
                        {"type": "text", "text": "[UNIQUE]OLD-TEXT[/UNIQUE]"},
                        old_image,
                    ],
                },
                {"type": "text", "text": "[UNIQUE]user marker[/UNIQUE]"},
                _image("UNRELATED-NATIVE"),
            ],
        },
        *_pair("get_browser_visual_context", "b", _observation("LATEST")),
    ]
    _shrink(history)
    text = _encoded(history)
    assert "OLD-TEXT" not in text and "OLD-NATIVE" not in text
    assert "UNRELATED-NATIVE" in text and "user marker" in text
    assert history[1]["content"][0]["tool_use_id"] == "a"


def test_generic_unique_semantics_remain_independent():
    history = _pair("other_tool", "a", "[UNIQUE]generic-older")
    history += _pair("get_browser_content", "b", _observation("BROWSER"))
    history += _pair("another_tool", "c", "[UNIQUE]generic-newer")
    _shrink(history)
    assert history[1]["content"] == "[stale]"
    assert history[3]["content"] == _observation("BROWSER")
    assert history[5]["content"] == "[UNIQUE]generic-newer"


@pytest.mark.parametrize(
    "tokens,excluded", [(0, ()), (90, ()), (110, ()), (110, ("get_browser_content",))]
)
def test_compacts_before_shrink_and_protects_latest_call_result(
    monkeypatch, tokens, excluded
):
    monkeypatch.setenv("AGENTCREW_DEFAULT_MAX_CONTEXT", "100")
    monkeypatch.setenv("AGENTCREW_CONTEXT_SHRINK_THRESHOLD", "1")
    history = _pair("get_browser_content", "old", _observation("OLD"))
    history += _pair("get_browser_visual_context", "latest", _observation("LATEST"))
    history += [{"role": "user", "content": [{"type": "text", "text": "continue"}]}] * 3
    _shrink(history, enabled=True, tokens=tokens, excluded=excluded)
    text = _encoded(history)
    assert "OLD-image" not in text and "[UNIQUE]OLD[/UNIQUE]" not in text
    assert "LATEST-image" in text and "[UNIQUE]LATEST[/UNIQUE]" in text
    latest_call = next(
        msg
        for msg in history
        if any(call.get("id") == "latest" for call in msg.get("tool_calls", []))
    )
    assert latest_call["role"] == "assistant"
    assert (
        next(msg for msg in history if msg.get("tool_call_id") == "latest")["role"]
        == "tool"
    )


@pytest.mark.parametrize("enabled", [False, True])
@pytest.mark.parametrize("hook_observation", [False, True])
def test_preprocessing_does_not_mutate_history_and_prunes_before_vision(
    monkeypatch, enabled, hook_observation
):
    from AgentCrew.modules.events.hooks import HookRegistry
    from AgentCrew.modules.utils import VisionPreprocessingUtils

    monkeypatch.setenv("AGENTCREW_DEFAULT_MAX_CONTEXT", "100")
    monkeypatch.setenv("AGENTCREW_CONTEXT_SHRINK_THRESHOLD", "1")
    agent = _agent(enabled=enabled, tokens=110)
    agent._refresh_agent_skills = lambda: None
    agent._defer_tool_registration = False
    agent.llm.get_system_prompt = lambda: ""
    agent._context_manager = AgentContextManager(agent)
    agent._context_manager.enhance_messages = _noop_enhance_messages

    async def after(point, **kwargs):
        envelope = await _async_after(point, **kwargs)
        if hook_observation:
            envelope["messages"] += _pair(
                "get_browser_content", "hook", _observation("AFTER-HOOK")
            )
        return envelope

    monkeypatch.setattr(
        HookRegistry,
        "get_instance",
        lambda: SimpleNamespace(
            run_before=_async_passthrough,
            run_after=after,
            get_hooks=lambda _point: [SimpleNamespace(phase="after")],
        ),
    )
    seen = []

    async def vision(messages, _llm):
        seen.append(copy.deepcopy(messages))

    monkeypatch.setattr(VisionPreprocessingUtils, "preprocess_messages", vision)
    history = _pair("get_browser_content", "old", _observation("OLD"))
    history += _pair("get_browser_visual_context", "new", _observation("NEW"))
    original = copy.deepcopy(history)
    result = asyncio.run(LocalAgent.pre_process_message(agent, history))
    assert history == original
    assert seen == [result]
    assert "OLD-image" not in _encoded(result)
    assert _encoded(result).count("[UNIQUE]") == 1
    if hook_observation:
        assert "NEW-image" not in _encoded(result)
        assert "AFTER-HOOK-image" in _encoded(result)


async def _async_passthrough(_point, **kwargs):
    return kwargs


async def _async_after(_point, **kwargs):
    return kwargs["result"]


@pytest.mark.parametrize(
    "name,args,secrets",
    [
        (
            "perform_browser_keyboard_action",
            {"action": action, "value": "PRIVATE-KEY", "target_id": "tab"},
            ["PRIVATE-KEY"],
        )
        for action in ("input_text", "select_option", "send_key")
    ]
    + [
        (
            "perform_browser_visual_action",
            {"action": "type_text", "text": "PRIVATE-TYPE", "frame_id": "frame"},
            ["PRIVATE-TYPE"],
        ),
        (
            "upload_browser_file",
            {"files": ["/private/PRIVATE-FILE.txt"]},
            ["PRIVATE-FILE"],
        ),
        (
            "handle_browser_dialog",
            {"action": "prompt", "unfinalized_field": "PRIVATE-PROMPT"},
            ["PRIVATE-PROMPT"],
        ),
        (
            "manage_browser_downloads",
            {"action": "save", "destination": "/private/PRIVATE-DEST"},
            ["PRIVATE-DEST"],
        ),
        (
            "chain_browser_actions",
            {
                "actions": [
                    {"action": "input_text", "value": "PRIVATE-INPUT"},
                    {
                        "action": "visual",
                        "visual_action": "type_text",
                        "text": "PRIVATE-VISUAL",
                    },
                    {"action": "upload_file", "files": ["PRIVATE-UPLOAD"]},
                    {"action": "dialog", "response": "PRIVATE-DIALOG"},
                ]
            },
            ["PRIVATE-INPUT", "PRIVATE-VISUAL", "PRIVATE-UPLOAD", "PRIVATE-DIALOG"],
        ),
    ],
)
def test_browser_arguments_sanitized_before_summary_service_and_prompt(
    name, args, secrets
):
    service = Mock()
    agent = _agent(enabled=True)
    agent.services["tool_result_summary"] = service
    formatter = AgentToolResultCoordinator(agent, AgentMessageFormatter(agent))
    original = copy.deepcopy(args)
    result = (
        _observation("PRIVATE-SNAPSHOT")
        if name == "chain_browser_actions"
        else "action completed"
    )
    formatter.format_message(
        MessageType.ToolResult,
        {
            "tool_use": {"id": "call", "name": name, "input": args},
            "tool_result": result,
        },
    )
    assert service.submit.called
    submitted = service.submit.call_args.kwargs
    if name == "perform_browser_keyboard_action":
        assert submitted["result"]["actions"][0]["action"] == args["action"]
        assert submitted["result"]["actions"][0]["value_chars"] == len("PRIVATE-KEY")
    prompt = ToolResultSummaryService._build_prompt(submitted)
    for secret in secrets + ["PRIVATE-SNAPSHOT", "data:image"]:
        assert secret not in _encoded(submitted)
        assert secret not in prompt
    assert args == original


@pytest.mark.parametrize("mode", ["full", "interactive", "text"])
def test_real_chain_visual_then_dom_across_tabs(mode):
    service = FakeBrowser()
    visual = _run(service, [{"action": "get_visual_context"}], "tab-1")
    service.results["get_page_content"] = {"success": True, "content": "NEW-DOM"}
    dom = _run(service, [{"action": "get_content", "mode": mode}], "tab-2")
    history = _pair("chain_browser_actions", "visual", visual)
    history += _pair("chain_browser_actions", "dom", dom)
    _shrink(history)
    assert "frame ready" not in _encoded(history)
    assert "base64,bb" not in _encoded(history)
    assert _encoded(history).count("[UNIQUE]") == 1
    assert "NEW-DOM" in _encoded(history)


def test_native_responses_json_outputs():
    history = [
        {
            "type": "function_call",
            "call_id": "old",
            "name": "get_browser_content",
            "arguments": "{}",
        },
        {
            "type": "function_call_output",
            "call_id": "old",
            "output": json.dumps(_observation("OLD-RESPONSE")),
        },
        {
            "type": "function_call",
            "call_id": "new",
            "name": "get_browser_visual_context",
            "arguments": "{}",
        },
        {
            "type": "function_call_output",
            "call_id": "new",
            "output": json.dumps(_observation("NEW-RESPONSE")),
        },
    ]
    _shrink(history)
    assert "OLD-RESPONSE" not in _encoded(history)
    assert "NEW-RESPONSE-image" in _encoded(history)
    assert json.loads(history[1]["output"])[0]["type"] == "text"
    once = copy.deepcopy(history)
    _shrink(history)
    assert history == once


def test_confirmation_and_snapshot_do_not_remove_other_parts_in_same_result():
    history = _pair(
        "get_browser_content",
        "old",
        _observation("OLD")
        + [
            {"type": "text", "text": "unrelated attachment"},
            _image("ATTACHMENT"),
        ],
    )
    history += _pair("get_browser_content", "new", _observation("NEW"))
    _shrink(history)
    assert "OLD-image" not in _encoded(history)
    assert "unrelated attachment" in _encoded(history)
    assert "ATTACHMENT" in _encoded(history)


@pytest.mark.parametrize("name", sorted(ToolResultSummaryService.BROWSER_TOOLS))
@pytest.mark.parametrize("json_args", [False, True])
def test_shrink_previews_are_private_and_ignore_cached_browser_summaries(
    monkeypatch, name, json_args
):
    monkeypatch.setenv("AGENTCREW_DEFAULT_MAX_CONTEXT", "100")
    monkeypatch.setenv("AGENTCREW_CONTEXT_SHRINK_THRESHOLD", "1")
    args = {"action": "input_text", "value": "PRIVATE-PREVIEW"}
    history = _pair(
        name,
        "action",
        "action=input_text value_chars=15 verified=true",
        args,
    )
    history += _pair("get_browser_content", "old", _observation("OLD-SNAPSHOT"))
    history += _pair("get_browser_visual_context", "new", _observation("NEW"))
    history.append({"role": "user", "content": "continue"})
    if json_args:
        history[0]["tool_calls"][0]["arguments"] = json.dumps(args)
    agent = _agent(enabled=True, tokens=110)
    summary = Mock()
    summary.get_summary.return_value = "OLD-SNAPSHOT PRIVATE-PREVIEW OLD-image."
    agent.services["tool_result_summary"] = summary
    AgentContextManager(agent).shrink_tool_results(history)
    summary.get_summary.assert_not_called()
    text = _encoded(history)
    assert "PRIVATE-PREVIEW" not in text
    assert "OLD-SNAPSHOT" not in text
    assert "OLD-SNAPSHOT-image" not in text
    if name not in {"get_browser_content", "get_browser_visual_context"}:
        assert "verified=True" in text
    assert "NEW-image" in text


def test_real_summary_queue_and_deterministic_worker_never_see_browser_payload(
    monkeypatch,
):
    service = ToolResultSummaryService(None)
    service._llm_service = Mock()
    args = {
        "actions": [
            {"action": "input_text", "value": "PRIVATE-QUEUE"},
            {"action": "get_content", "mode": "full"},
        ]
    }
    report = "status=completed\ncompleted=2\nfailed=0\nskipped=0\nindex=1 action=input_text success value_chars=13 verified=true"
    result = _observation("PRIVATE-PAGE", report=report)
    original = copy.deepcopy((args, result))
    try:
        assert service.submit(
            "chat:offline", "call", "chain_browser_actions", args, result, False
        )
        payload = service._queue.get_nowait()
        service._queue.task_done()
        text = _encoded(payload)
        assert all(
            secret not in text
            for secret in ("PRIVATE-QUEUE", "PRIVATE-PAGE", "data:image")
        )
        assert payload["result"]["completed"] == 2
        assert payload["arguments"]["actions_count"] == 2
        assert payload["result"]["actions"][0]["verified"] is True
        monkeypatch.setenv("AGENTCREW_TOOL_SUMMARY_MAX_PROMPT_CHARS", "350")
        prompt = service._build_prompt({**payload, "arguments": args, "result": result})
        assert len(prompt) <= 350
        assert "PRIVATE" not in prompt
        asyncio.run(service._summarize_and_store(payload))
        service._llm_service.process_message.assert_not_called()
        assert (
            service.get_ready_summary("chat:offline", "call", "chain_browser_actions")
            is None
        )
        safe = service.get_summary(
            "chat:offline", "call", "chain_browser_actions", args, result, False
        )
        assert "completed=2" in safe and "PRIVATE" not in safe
        assert (args, result) == original
    finally:
        service.close()


def test_latest_observation_survives_watermark_and_sibling_calls(monkeypatch):
    monkeypatch.setenv("AGENTCREW_DEFAULT_MAX_CONTEXT", "100")
    agent = _agent(enabled=True, tokens=90)
    manager = AgentContextManager(agent)
    monkeypatch.setattr(manager, "_watermark_boundary", lambda *_: 5)
    history = _pair("get_browser_content", "latest", _observation("LATEST"))
    history[0]["tool_calls"].append(
        {"id": "sibling", "name": "other_tool", "arguments": {}}
    )
    history.insert(
        2,
        {
            "role": "tool",
            "tool_call_id": "sibling",
            "tool_name": "other_tool",
            "content": "old unrelated result",
        },
    )
    history += [{"role": "assistant", "content": "continue"}] * 5
    manager.shrink_tool_results(history)
    assert history[0]["tool_calls"] == [
        {
            "id": "latest",
            "name": "get_browser_content",
            "arguments": {},
            "type": "tool_call",
        }
    ]
    assert history[1]["tool_call_id"] == "latest"
    assert "LATEST-image" in _encoded(history)
    assert (
        next(msg for msg in history if msg.get("tool_call_id") == "sibling")["role"]
        == "user"
    )


def _provider_converter(provider):
    from AgentCrew.modules.anthropic.service import AnthropicService
    from AgentCrew.modules.openai.response_service import OpenAIResponseService
    from AgentCrew.modules.openai.service import OpenAIService

    cls = {
        "openai": OpenAIService,
        "anthropic": AnthropicService,
        "responses": OpenAIResponseService,
    }[provider]
    service = cls.__new__(cls)
    service._provider_name = "offline"
    service.model = "offline"
    return service


@pytest.mark.parametrize("provider", ["openai", "anthropic", "responses"])
@pytest.mark.parametrize("tokens", [0, 90, 110])
def test_no_old_bits_reach_real_provider_converter(monkeypatch, provider, tokens):
    monkeypatch.setenv("AGENTCREW_DEFAULT_MAX_CONTEXT", "100")
    monkeypatch.setenv("AGENTCREW_CONTEXT_SHRINK_THRESHOLD", "1")
    service = _provider_converter(provider)
    history = _pair(
        "chain_browser_actions",
        "old",
        _observation(
            "OLD-PROVIDER-PAGE",
            report="status=completed\ncompleted=1\nfailed=0\nskipped=0",
        ),
    )
    history += _pair(
        "get_browser_visual_context", "new", _observation("NEW-PROVIDER-PAGE")
    )
    _shrink(history, enabled=True, tokens=tokens)
    outbound = service._convert_internal_format(copy.deepcopy(history))
    assert "OLD-PROVIDER-PAGE" not in _encoded(outbound)
    assert "NEW-PROVIDER-PAGE-image" in _encoded(outbound)
    assert _encoded(outbound).count("[UNIQUE]") == 1


def test_real_visual_confirmation_does_not_evict_and_is_pruned_on_visual_refresh():
    service = FakeBrowser()
    first = asyncio.run(get_browser_visual_context_tool_handler(service)())
    service.results["perform_visual_action"] = {
        "success": True,
        "confirmation": _image("REAL-CROP"),
    }
    crop = asyncio.run(
        get_browser_visual_action_tool_handler(service)(
            action="click", frame_id="frame-1", x=500, y=500
        )
    )
    history = _pair("get_browser_visual_context", "first", first)
    history += _pair("perform_browser_visual_action", "crop", crop)
    _shrink(history)
    assert history[1]["content"] == first
    assert "REAL-CROP" in _encoded(history)
    second = asyncio.run(get_browser_visual_context_tool_handler(service)())
    history += _pair("get_browser_visual_context", "second", second)
    _shrink(history)
    assert len(history[1]["content"]) == 1
    assert len(history[3]["content"]) == 2
    assert history[3]["content"][1]["text"] == "[Browser confirmation superseded]"
    assert "action=visual" in _encoded(history[3])
    assert "REAL-CROP" not in _encoded(history)
    assert _encoded(history).count("[UNIQUE]") == 1
    assert _encoded(history).count("base64,bb") == 1


def test_rejected_argument_preview_does_not_echo_supplied_browser_input(monkeypatch):
    monkeypatch.setenv("AGENTCREW_DEFAULT_MAX_CONTEXT", "100")
    monkeypatch.setenv("AGENTCREW_CONTEXT_SHRINK_THRESHOLD", "1")
    history = _pair(
        "handle_browser_dialog",
        "rejected",
        "PRIVATE-DENIAL",
        {"action": "prompt", "input": "PRIVATE-DENIAL"},
        errors={"is_rejected": True},
    )
    history += _pair("get_browser_content", "good", _observation("GOOD"))
    history.append({"role": "user", "content": "continue"})
    _shrink(history, enabled=True, tokens=110)
    assert "PRIVATE-DENIAL" not in _encoded(history)
    assert "rejected by user" in _encoded(history)
    assert "GOOD-image" in _encoded(history)


@pytest.mark.parametrize(
    "flag",
    [
        {"is_error": True},
        {"status": "partial"},
        {"success": False},
        {"is_partial": True},
    ],
)
def test_flagged_native_observation_does_not_evict(flag):
    history = _pair("get_browser_content", "good", _observation("GOOD"))
    history += _pair("get_browser_visual_context", "flagged", _observation("FLAGGED"))
    history[-1].update(flag)
    _shrink(history)
    assert history[1]["content"] == _observation("GOOD")


def test_untagged_standalone_page_is_not_parsed_as_report():
    args, result = ToolResultSummaryService.summary_inputs(
        "get_browser_content",
        {},
        "status=completed\ncompleted=12345\naction=send_key key_chars=9876",
        False,
    )
    assert args == {}
    assert "12345" not in _encoded(result)
    assert "9876" not in _encoded(result)
    assert result["observation_omitted"] is True


def test_confirmation_pruning_is_idempotent_with_adjacent_unrelated_image():
    history = _pair(
        "perform_browser_visual_action",
        "crop",
        [
            {"type": "text", "text": "action=visual frame_id=f"},
            _image("CROP"),
            _image("UNRELATED-ADJACENT"),
        ],
    )
    history += _pair("get_browser_content", "new", _observation("NEW"))
    _shrink(history)
    once = copy.deepcopy(history)
    _shrink(history)
    assert history == once
    assert "base64,CROP" not in _encoded(history)
    assert "UNRELATED-ADJACENT" in _encoded(history)


def test_report_heading_crlf_and_escaped_page_markers_are_supported():
    report = "Browser action report\r\nstatus=completed\r\ncompleted=1\r\nfailed=0\r\nskipped=0"
    old = _observation("OLD [UNIQUE]page marker[/UNIQUE]", report=report)
    old[0]["text"] = old[0]["text"].replace(
        "[/UNIQUE]\ntarget_id", "[/UNIQUE]\r\ntarget_id"
    )
    _, summary_report = ToolResultSummaryService.summary_inputs(
        "chain_browser_actions", {}, old, False
    )
    assert summary_report["status"] == "completed"
    assert summary_report["completed"] == 1
    history = _pair("chain_browser_actions", "old", old)
    history += _pair("get_browser_content", "new", _observation("NEW", image=False))
    _shrink(history)
    assert history[1]["content"][0]["text"].startswith(report)
    assert "page marker" not in _encoded(history)
    assert "OLD" not in _encoded(history)
    assert _encoded(history).count("[UNIQUE]") == 1


def test_structured_browser_status_and_verification_survive_without_payloads():
    _, report = ToolResultSummaryService.summary_inputs(
        "upload_browser_file",
        {},
        {
            "success": False,
            "verified": False,
            "failed": 1,
            "files": ["PRIVATE-UPLOAD-PATH"],
            "image": _image("PRIVATE-IMAGE"),
        },
        False,
    )
    assert report["status"] == "error"
    assert report["failed"] == 1
    assert report["verified"] is False
    assert "PRIVATE" not in _encoded(report)


def test_nonbrowser_summary_inputs_unchanged():
    service = Mock()
    agent = _agent(enabled=True)
    agent.services["tool_result_summary"] = service
    args = {"value": "UNRELATED", "files": ["/safe/path"]}
    result = [{"type": "text", "text": "[UNIQUE]unrelated"}, _image("NONBROWSER")]
    AgentToolResultCoordinator(agent, AgentMessageFormatter(agent)).format_message(
        MessageType.ToolResult,
        {
            "tool_use": {"id": "call", "name": "other_tool", "input": args},
            "tool_result": result,
        },
    )
    submitted = service.submit.call_args.kwargs
    assert submitted["arguments"] == args
    assert submitted["result"] == result


@pytest.mark.parametrize("tokens", [0, 40, 90, 110])
def test_real_chained_confirmation_pruned_after_refresh_without_becoming_state(
    monkeypatch, tokens
):
    monkeypatch.setenv("AGENTCREW_DEFAULT_MAX_CONTEXT", "100")
    monkeypatch.setenv("AGENTCREW_CONTEXT_SHRINK_THRESHOLD", "1")
    service = FakeBrowser()
    first = asyncio.run(get_browser_visual_context_tool_handler(service)())
    service.results["perform_visual_action"] = {
        "success": True,
        "confirmation": _image("CHAIN-CROP"),
    }
    actions = [
        {
            "action": "visual",
            "visual_action": "click",
            "frame_id": "frame-1",
            "x": 500,
            "y": 500,
        }
    ]
    crop = asyncio.run(get_chain_browser_actions_tool_handler(service)(actions=actions))
    report = crop[0]["text"]
    history = _pair("get_browser_visual_context", "first", first)
    history += _pair("chain_browser_actions", "crop", crop, {"actions": actions})
    _shrink(history)
    assert history[1]["content"] == first
    assert "CHAIN-CROP" in _encoded(history)
    history += _pair("get_browser_content", "fresh", _observation("FRESH", image=False))
    history.append({"role": "user", "content": "continue"})
    _shrink(history, enabled=True, tokens=tokens, excluded=("chain_browser_actions",))
    assert "CHAIN-CROP" not in _encoded(history)
    assert "base64,bb" not in _encoded(history)
    result = next(msg for msg in history if msg.get("tool_call_id") == "crop")
    assert result["role"] == "tool"
    assert result["content"][0]["text"] == report
    assert _encoded(history).count("[UNIQUE]") == 1
    once = copy.deepcopy(history)
    _shrink(history, enabled=True, tokens=tokens, excluded=("chain_browser_actions",))
    assert history == once


@pytest.mark.parametrize("mode", ["changes", "accessibility"])
def test_new_modes_preserved_without_snapshot_in_summary(mode):
    safe, report = ToolResultSummaryService.summary_inputs(
        "get_browser_content", {"mode": mode}, _observation("PRIVATE-NEW-MODE"), False
    )
    assert safe["mode"] == mode
    assert report["observation_omitted"] is True
    assert "PRIVATE" not in _encoded(report)


class SemanticBrowser(FakeBrowser):
    def __init__(self):
        super().__init__()
        self.snapshots = {}
        self.version = 0

    def get_page_content(
        self, target_id=None, mode="full", *, since=None, document_frame_id=None
    ):
        from AgentCrew.modules.browser_automation.observations import render_observation

        if mode not in {"interactive", "changes"}:
            return {"success": True, "content": f"MODE-{mode}-{self.version}"}
        key = (target_id, document_frame_id)
        previous = self.snapshots.get(key)
        rows = [
            {"uuid": "ab12", "role": "button", "name": f"VERSION-{self.version}"},
            {"uuid": "cd34", "role": "button", "name": "UNCHANGED-CONTROL"},
        ]
        baseline = since or (previous["snapshot_id"] if previous else None)
        text, snapshot = render_observation(
            rows, previous, since=baseline, changes=mode == "changes"
        )
        self.snapshots[key] = snapshot
        return {"success": True, "content": text}


@pytest.mark.parametrize("tokens", [0, 40, 90, 110])
def test_repeated_mixed_modes_keep_only_latest_delta_or_fresh_fallback(
    monkeypatch, tokens
):
    monkeypatch.setenv("AGENTCREW_DEFAULT_MAX_CONTEXT", "100")
    monkeypatch.setenv("AGENTCREW_CONTEXT_SHRINK_THRESHOLD", "1")
    service = SemanticBrowser()
    agent = _agent(enabled=True, tokens=tokens)
    agent._context_manager = AgentContextManager(agent)
    history = []
    previous_text = ""
    for index, mode in enumerate(
        (
            "interactive",
            "changes",
            "visual",
            "changes",
            "accessibility",
            "full",
            "text",
            "changes",
            "changes",
        )
    ):
        service.version = index
        target = "tab-2" if index == 8 else "tab-1"
        kwargs = {"target_id": target}
        if index == 7:
            kwargs["since"] = "missing-baseline"
        if mode != "visual":
            kwargs["mode"] = mode
        if index % 2:
            action = {
                "action": "get_visual_context" if mode == "visual" else "get_content",
                **kwargs,
            }
            result = asyncio.run(
                get_chain_browser_actions_tool_handler(service)(actions=[action])
            )
            name, arguments = "chain_browser_actions", {"actions": [action]}
        else:
            handler = (
                get_browser_visual_context_tool_handler
                if mode == "visual"
                else get_browser_get_content_tool_handler
            )
            result = asyncio.run(handler(service)(**kwargs))
            name, arguments = (
                (
                    "get_browser_visual_context"
                    if mode == "visual"
                    else "get_browser_content"
                ),
                kwargs,
            )
        current_text = result[0]["text"]
        if mode == "changes" and index not in (7, 8):
            assert "Changes since the latest compatible snapshot" in current_text
            assert "UNCHANGED-CONTROL" not in current_text
            assert "Fresh interactive observation" not in current_text
        if index in (7, 8):
            assert "Fresh interactive observation" in current_text
            assert "UNCHANGED-CONTROL" in current_text
        history += _pair(name, f"call-{index}", result, arguments)
        original = copy.deepcopy(history)
        request = copy.deepcopy(history)
        agent._context_manager.shrink_tool_results(request)
        assert history == original
        text = _encoded(request)
        assert text.count("[UNIQUE]") == 1
        assert (
            current_text
            in next(
                msg for msg in request if msg.get("tool_call_id") == f"call-{index}"
            )["content"][0]["text"]
        )
        if previous_text:
            assert previous_text not in text
        if mode != "visual":
            assert "base64,bb" not in text
        if mode != "full":
            assert "base64,aa" not in text
        previous_text = current_text.split("[UNIQUE]", 1)[1].split("[/UNIQUE]", 1)[0]
    assert ("tab-1", None) in service.snapshots and ("tab-2", None) in service.snapshots


@pytest.mark.parametrize("tokens", [0, 90, 110])
@pytest.mark.parametrize("chain", [False, True])
def test_real_failed_observation_preserves_latest_and_confirmation(
    monkeypatch, tokens, chain
):
    monkeypatch.setenv("AGENTCREW_DEFAULT_MAX_CONTEXT", "100")
    monkeypatch.setenv("AGENTCREW_CONTEXT_SHRINK_THRESHOLD", "1")
    service = FakeBrowser()
    good = asyncio.run(get_browser_visual_context_tool_handler(service)())
    service.results["get_page_content"] = {
        "success": False,
        "error": "observation unavailable",
    }
    history = _pair("get_browser_visual_context", "good", good)
    service.results["perform_visual_action"] = {
        "success": True,
        "confirmation": _image("CURRENT-CROP"),
    }
    crop = asyncio.run(
        get_browser_visual_action_tool_handler(service)(
            action="click", frame_id="frame-1", x=100, y=100
        )
    )
    history += _pair("perform_browser_visual_action", "crop", crop)
    if chain:
        failure = asyncio.run(
            get_chain_browser_actions_tool_handler(service)(
                actions=[{"action": "get_content", "mode": "changes"}]
            )
        )
        history += _pair("chain_browser_actions", "failed", failure)
    else:
        with pytest.raises(RuntimeError) as error:
            asyncio.run(get_browser_get_content_tool_handler(service)(mode="changes"))
        history += _pair(
            "get_browser_content", "failed", str(error.value), errors={"is_error": True}
        )
    history.append({"role": "user", "content": "continue"})
    _shrink(
        history,
        enabled=True,
        tokens=tokens,
        excluded=("perform_browser_visual_action",),
    )
    latest = next(msg for msg in history if msg.get("tool_call_id") == "good")
    assert latest["content"] == good and latest["role"] == "tool"
    assert "CURRENT-CROP" in _encoded(history)
    assert _encoded(history).count("[UNIQUE]") == 1


@pytest.mark.parametrize("tokens", [0, 40, 90, 110])
@pytest.mark.parametrize(
    "description_header",
    [
        None,
        "[Browser visual grounding by offline/vision]",
        "[Image description generated by offline/vision]",
    ],
)
@pytest.mark.parametrize("provider", ["openai", "anthropic", "responses"])
def test_agent_process_hook_replacement_is_compacted_in_actual_request(
    monkeypatch, tokens, description_header, provider
):
    from AgentCrew.modules.events.hooks import HookPoints, HookRegistry
    from AgentCrew.modules.utils import VisionPreprocessingUtils

    monkeypatch.setenv("AGENTCREW_DEFAULT_MAX_CONTEXT", "100")
    monkeypatch.setenv("AGENTCREW_CONTEXT_SHRINK_THRESHOLD", "1")
    service = FakeBrowser()
    first = asyncio.run(get_browser_visual_context_tool_handler(service)())
    history = _pair("get_browser_visual_context", "first", first)
    history += [{"role": "user", "content": [_image("USER-UNRELATED")]}]
    original = copy.deepcopy(history)
    hook_messages = []
    hook_original = []

    async def before(point, **kwargs):
        if point == HookPoints.AGENT_PROCESS:
            replacement = copy.deepcopy(kwargs["messages"])
            service.results["get_page_content"] = {
                "success": True,
                "content": "AFTER-AGENT-HOOK",
            }
            result = await get_browser_get_content_tool_handler(service)(
                mode="accessibility", target_id="tab-2"
            )
            replacement += _pair("get_browser_content", "hook", result)
            hook_messages.append(replacement)
            hook_original.append(copy.deepcopy(replacement))
            kwargs["messages"] = replacement
        return kwargs

    async def vision(messages, _llm):
        if description_header:
            for message in messages:
                if message.get("tool_name") == "get_browser_visual_context":
                    message["content"][1] = {
                        "type": "text",
                        "text": f"{description_header}\nOLD-VISUAL-DESCRIPTION",
                    }

    seen = []

    @asynccontextmanager
    async def stream_context():
        async def chunks():
            for chunk in ():
                yield chunk

        yield chunks()

    async def stream(messages, **_kwargs):
        converter = _provider_converter(provider)
        seen.append(converter._convert_internal_format(copy.deepcopy(messages)))
        return stream_context()

    agent = _agent(enabled=True, tokens=tokens)
    agent._refresh_agent_skills = lambda: None
    agent._defer_tool_registration = False
    agent.llm.get_system_prompt = lambda: ""
    agent.llm.stream_assistant_response = stream
    agent._context_manager = AgentContextManager(agent)
    agent._context_manager.enhance_messages = _noop_enhance_messages
    agent.pre_process_message = lambda messages: LocalAgent.pre_process_message(
        agent, messages
    )
    monkeypatch.setattr(
        HookRegistry,
        "get_instance",
        lambda: SimpleNamespace(
            run_before=before,
            run_after=_async_after,
            get_hooks=lambda point: (
                [SimpleNamespace(phase="before")]
                if point == HookPoints.AGENT_PROCESS
                else []
            ),
        ),
    )
    monkeypatch.setattr(VisionPreprocessingUtils, "preprocess_messages", vision)

    async def consume():
        async for _ in LocalAgent._stream_messages(agent, history, None, None, {}):
            pass

    asyncio.run(consume())
    assert history == original
    assert hook_messages == hook_original
    assert len(seen) == 1
    text = _encoded(seen[0])
    assert text.count("[UNIQUE]") == 1
    assert "AFTER-AGENT-HOOK" in text
    assert "base64,bb" not in text and "OLD-VISUAL-DESCRIPTION" not in text
    assert "USER-UNRELATED" in text


@pytest.mark.parametrize("tokens", [0, 90, 110])
def test_real_service_changes_and_accessibility_remain_one_state(monkeypatch, tokens):
    from AgentCrew.modules.browser_automation import accessibility
    from AgentCrew.modules.browser_automation.service import (
        BrowserAutomationService,
        JavaScriptExecutor,
    )

    monkeypatch.setenv("AGENTCREW_DEFAULT_MAX_CONTEXT", "100")
    monkeypatch.setenv("AGENTCREW_CONTEXT_SHRINK_THRESHOLD", "1")
    monkeypatch.setattr(
        JavaScriptExecutor, "get_current_url", lambda _: "https://example.invalid"
    )
    monkeypatch.setattr(accessibility, "read_accessibility", lambda _: "AX-CURRENT")
    service = BrowserAutomationService.__new__(BrowserAutomationService)
    service._active_session = None
    service._chrome_interface = Mock()
    for name in (
        "_begin_operation",
        "_end_operation",
        "_ensure_chrome_running",
        "_retain_observed_references",
        "remember_page_content",
    ):
        setattr(service, name, Mock())
    service._sync_document_identity = Mock(return_value=1)
    service._painted_surface_hint = Mock(return_value="")
    contexts = SimpleNamespace(snapshots={})
    service._dom_state = Mock(return_value=(None, contexts))
    history = []
    for index, mode in enumerate(
        ("interactive", "changes", "accessibility", "changes", "changes")
    ):
        service._semantic_rows = Mock(
            return_value={
                "success": True,
                "frames": [],
                "rows": [
                    {"uuid": "ab12", "role": "button", "name": f"CURRENT-{index}"},
                    {"uuid": "cd34", "role": "button", "name": "UNCHANGED-SERVICE"},
                ],
            }
        )
        args = {"mode": mode, "target_id": "tab-1"}
        if index == 4:
            args["since"] = "incompatible"
        if index % 2:
            actions = [{"action": "get_content", **args}]
            result = asyncio.run(
                get_chain_browser_actions_tool_handler(service)(actions=actions)
            )
            name = "chain_browser_actions"
        else:
            result = asyncio.run(get_browser_get_content_tool_handler(service)(**args))
            name = "get_browser_content"
        text = result[0]["text"]
        if index in (1, 3):
            assert "Changes since the latest compatible snapshot" in text
            assert "UNCHANGED-SERVICE" not in text
        if index == 4:
            assert "Fresh interactive observation" in text
            assert "UNCHANGED-SERVICE" in text
        history += _pair(name, f"real-{index}", result)
        request = copy.deepcopy(history)
        _shrink(request, enabled=True, tokens=tokens)
        encoded = _encoded(request)
        assert encoded.count("[UNIQUE]") == 1
        assert "CURRENT-0" not in encoded or index == 0
        assert "AX-CURRENT" not in encoded or index == 2
    assert contexts.snapshots[None]["elements"]
    service.chrome_interface.Page.captureScreenshot.assert_not_called()


@pytest.mark.parametrize("provider", ["anthropic", "responses"])
@pytest.mark.parametrize("image_type", ["image", "input_image", "output_image"])
def test_native_chain_confirmation_owned_image_only_is_removed(provider, image_type):
    service = FakeBrowser()
    service.results["perform_visual_action"] = {
        "success": True,
        "confirmation": _image("NATIVE-CROP"),
    }
    crop = asyncio.run(
        get_chain_browser_actions_tool_handler(service)(
            actions=[
                {
                    "action": "visual",
                    "visual_action": "click",
                    "frame_id": "f",
                    "x": 100,
                    "y": 100,
                }
            ]
        )
    )
    if image_type == "image":
        crop[1] = {
            "type": "image",
            "source": {
                "type": "base64",
                "media_type": "image/png",
                "data": "NATIVE-CROP",
            },
        }
    else:
        crop[1] = {"type": image_type, "image_url": "data:image/png;base64,NATIVE-CROP"}
    crop.append(_image("UNRELATED-ADJACENT"))
    history = _pair("chain_browser_actions", "crop", crop)
    history += _pair("get_browser_content", "new", _observation("CURRENT", image=False))
    converter = _provider_converter(provider)
    native = converter._convert_internal_format(copy.deepcopy(history))
    once = copy.deepcopy(native)
    _shrink(native)
    assert "NATIVE-CROP" not in _encoded(native)
    assert "UNRELATED-ADJACENT" in _encoded(native)
    assert _encoded(native).count("[UNIQUE]") == 1
    assert "action=visual" in _encoded(native)
    assert once != native
    once = copy.deepcopy(native)
    _shrink(native)
    assert native == once


def _fresh_python(source):
    result = subprocess.run(
        [sys.executable, "-B", "-c", textwrap.dedent(source)],
        cwd=Path(__file__).resolve().parents[2],
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_setup_and_normal_tool_dispatch_without_browser_runtime():
    _fresh_python(
        """
        import asyncio
        import importlib.abc
        import sys
        from unittest.mock import Mock

        prefix = "AgentCrew.modules.browser_automation"
        allowed = {prefix + ".approval", prefix + ".file_transfers"}

        class NoBrowserRuntime(importlib.abc.MetaPathFinder):
            def find_spec(self, fullname, path=None, target=None):
                if (
                    fullname.startswith(prefix + ".") and fullname not in allowed
                    or fullname.split(".")[0] in {"PyChromeDevTools", "html_to_markdown"}
                ):
                    raise ModuleNotFoundError("Browser runtime unavailable: " + fullname)

        sys.meta_path.insert(0, NoBrowserRuntime())
        import AgentCrew.setup
        import AgentCrew.modules.browser_automation as browser
        from AgentCrew.modules.browser_automation import approval
        from AgentCrew.modules.browser_automation.file_transfers import CapturedProjectRoot
        from AgentCrew.modules.agents.local_agent import LocalAgent
        from AgentCrew.modules.events.hooks import HookRegistry
        from AgentCrew.modules.llm.base import BaseLLMService

        async def ordinary(value):
            return {"value": value}

        class Provider:
            execute_tool = BaseLLMService.execute_tool
            tool_handlers = {"ordinary": ordinary}

        agent = LocalAgent.__new__(LocalAgent)
        agent.name = "offline"
        agent.llm = Provider()
        agent._memory_coordinator = Mock()
        HookRegistry.get_instance().clear()
        result = asyncio.run(agent.execute_tool_call(
            {"id": "ordinary-call", "name": "ordinary", "input": {"value": "ok"}}
        ))
        assert result == {"value": "ok"}
        assert approval._call.get() is None
        assert approval._handler.get() is None
        assert approval._browser_approval_context.get() is None
        assert "BrowserAutomationService" not in vars(browser)
        assert all(
            name in allowed
            for name in sys.modules
            if name.startswith(prefix + ".")
        )
        """
    )


def test_lazy_public_browser_exports_preserve_imports_and_discovery():
    _fresh_python(
        """
        import sys
        import AgentCrew.modules.browser_automation as browser

        assert browser.__all__ == ["BrowserAutomationService"]
        assert "BrowserAutomationService" in dir(browser)
        assert "AgentCrew.modules.browser_automation.service" not in sys.modules
        try:
            browser.missing_export
        except AttributeError:
            pass
        else:
            raise AssertionError("Unknown browser export did not raise AttributeError")
        assert "AgentCrew.modules.browser_automation.service" not in sys.modules
        from AgentCrew.modules.browser_automation import BrowserAutomationService
        from AgentCrew.modules.browser_automation.service import BrowserAutomationService as direct

        assert browser.BrowserAutomationService is BrowserAutomationService is direct
        namespace = {}
        exec("from AgentCrew.modules.browser_automation import *", namespace)
        assert namespace["BrowserAutomationService"] is direct
        """
    )


@pytest.fixture
def request_runtime(monkeypatch):
    from AgentCrew.modules.events.hooks import HookRegistry

    registry = HookRegistry.get_instance()
    monkeypatch.setattr(registry, "_hooks", {})
    monkeypatch.setenv("AGENTCREW_DEFAULT_MAX_CONTEXT", "100")
    monkeypatch.setenv("AGENTCREW_CONTEXT_SHRINK_THRESHOLD", "1")
    return registry


def _request_agent(*, enabled=False, tokens=0):
    agent = _agent(enabled=enabled, tokens=tokens)
    agent._refresh_agent_skills = lambda: None
    agent._defer_tool_registration = False
    agent.llm.get_system_prompt = lambda: ""
    agent._context_manager = AgentContextManager(agent)
    agent._context_manager.enhance_messages = _noop_enhance_messages
    agent.pre_process_message = lambda messages: LocalAgent.pre_process_message(
        agent, messages
    )
    return agent


async def _consume_request(agent, history):
    seen = []

    @asynccontextmanager
    async def stream_context():
        async def chunks():
            for chunk in ():
                yield chunk

        yield chunks()

    async def stream(messages, **kwargs):
        assert kwargs == {"tools_enabled": True}
        seen.append(messages)
        return stream_context()

    agent.llm.stream_assistant_response = stream
    async for _ in LocalAgent._stream_messages(agent, history, None, None, {}):
        pass
    return seen


@pytest.mark.parametrize("enabled,tokens", [(False, 0), (True, 0), (True, 110)])
@pytest.mark.parametrize("unrelated_hook", [None, "tool.execute", "agent.process"])
def test_ordinary_requests_copy_history_once_without_post_hook_compaction(
    monkeypatch, request_runtime, enabled, tokens, unrelated_hook
):
    from AgentCrew.modules.agents import context_manager, local_agent
    from AgentCrew.modules.events.hooks import Hook
    from AgentCrew.modules.utils import VisionPreprocessingUtils

    if unrelated_hook:
        request_runtime.register(
            Hook(unrelated_hook, "after", lambda _ctx, result: result)
        )
    agent = _request_agent(enabled=enabled, tokens=tokens)
    history = _pair("ordinary", "call", "ordinary result")
    history.append({"role": "user", "content": [{"type": "text", "text": "continue"}]})
    original = copy.deepcopy(history)
    copied = []

    def deepcopy(value):
        copied.append(value)
        return copy.deepcopy(value)

    async def vision(messages, _llm):
        messages[-1]["content"][0]["text"] = "request-local vision processing"

    compact = Mock(wraps=context_manager._compact_browser_observations)
    monkeypatch.setattr(context_manager, "_compact_browser_observations", compact)
    post_compact = Mock(wraps=agent._context_manager.compact_browser_observations)
    monkeypatch.setattr(
        agent._context_manager, "compact_browser_observations", post_compact
    )
    monkeypatch.setattr(local_agent, "copy", SimpleNamespace(deepcopy=deepcopy))
    monkeypatch.setattr(VisionPreprocessingUtils, "preprocess_messages", vision)
    seen = asyncio.run(_consume_request(agent, history))
    assert len(copied) == 1 and copied[0] is history
    compact.assert_called_once()
    post_compact.assert_not_called()
    assert history == original
    assert len(seen) == 1 and seen[0] is not history
    assert seen[0][-1]["content"][0]["text"] == "request-local vision processing"


@pytest.mark.parametrize("stage", ["context.before", "context.after", "agent.before"])
@pytest.mark.parametrize("edit", ["replacement", "in_place", "nested"])
@pytest.mark.parametrize("enabled,tokens", [(False, 0), (True, 110)])
@pytest.mark.parametrize("inspection", ["available", "missing", "noncallable"])
def test_active_hooks_detach_source_references_and_recompact_in_place(
    monkeypatch, request_runtime, stage, edit, enabled, tokens, inspection
):
    from AgentCrew.modules.events.hooks import Hook, HookPoints, HookRegistry
    from AgentCrew.modules.utils import VisionPreprocessingUtils

    history = _pair("get_browser_content", "old", _observation("OLD"))
    history += _pair("get_browser_visual_context", "current", _observation("CURRENT"))
    history.append({"role": "user", "content": [_image("UNRELATED")]})
    original = copy.deepcopy(history)
    injected = _pair("get_browser_content", "hook", _observation("HOOK", image=False))
    injected_original = copy.deepcopy(injected)
    retained = []
    retained_original = []

    def modify(payload):
        messages = payload["messages"]
        if edit == "replacement":
            messages = history + injected
            payload["messages"] = messages
        elif edit == "in_place":
            messages[:] = history + injected
        else:
            current = next(
                msg for msg in messages if msg.get("tool_call_id") == "current"
            )
            current["content"] = history[1]["content"]
            messages.extend(injected)
        retained.append(messages)
        retained_original.append(copy.deepcopy(messages))
        return payload

    def after(_context, result):
        return modify(result)

    point = (
        HookPoints.AGENT_PROCESS
        if stage == "agent.before"
        else HookPoints.CONTEXT_BUILD
    )
    phase = "after" if stage == "context.after" else "before"
    request_runtime.register(Hook(point, phase, after if phase == "after" else modify))
    if inspection != "available":
        hooks = SimpleNamespace(
            run_before=request_runtime.run_before,
            run_after=request_runtime.run_after,
        )
        if inspection == "noncallable":
            hooks.get_hooks = None
        monkeypatch.setattr(HookRegistry, "get_instance", lambda: hooks)
    vision_seen = []

    async def vision(messages, _llm):
        vision_seen.append(copy.deepcopy(messages))
        for message in messages:
            if (
                message.get("tool_name") == "get_browser_visual_context"
                and len(message["content"]) > 1
            ):
                message["content"][1] = {
                    "type": "text",
                    "text": "[Browser visual grounding by offline/vision]\nOLD-DESCRIPTION",
                }

    monkeypatch.setattr(VisionPreprocessingUtils, "preprocess_messages", vision)
    agent = _request_agent(enabled=enabled, tokens=tokens)
    seen = asyncio.run(_consume_request(agent, history))
    assert history == original
    assert injected == injected_original
    assert retained == retained_original
    assert len(seen) == 1
    text = _encoded(seen[0])
    assert text.count("[UNIQUE]") == 1
    assert "[UNIQUE]HOOK[/UNIQUE]" in text
    assert all(
        value not in text for value in ("OLD-image", "CURRENT-image", "OLD-DESCRIPTION")
    )
    assert "UNRELATED" in text
    assert any(
        call.get("id") == "hook"
        for msg in seen[0]
        for call in msg.get("tool_calls", [])
    )
    assert (
        next(msg for msg in seen[0] if msg.get("tool_call_id") == "hook")["role"]
        == "tool"
    )
    if stage != "agent.before":
        assert "OLD-image" not in _encoded(vision_seen)
        assert "CURRENT-image" not in _encoded(vision_seen)


@pytest.mark.parametrize("error_type", [AttributeError, TypeError, RuntimeError])
def test_message_hook_inspection_errors_propagate(error_type):
    from AgentCrew.modules.agents.local_agent import _has_message_hooks

    def get_hooks(_point):
        raise error_type("hook inspection failed")

    with pytest.raises(error_type, match="hook inspection failed"):
        _has_message_hooks(
            SimpleNamespace(get_hooks=get_hooks), "context.build", "before"
        )


@pytest.mark.parametrize("stage", ["context.build", "agent.process"])
def test_cancelled_message_hooks_leave_source_history_unchanged(
    monkeypatch, request_runtime, stage
):
    from AgentCrew.modules.events.hooks import Hook
    from AgentCrew.modules.utils import VisionPreprocessingUtils

    def cancel(context):
        context["messages"][0]["content"][0]["text"] = "hook-local edit"

    request_runtime.register(Hook(stage, "before", cancel))
    history = [{"role": "user", "content": [{"type": "text", "text": "original"}]}]
    original = copy.deepcopy(history)

    async def vision(_messages, _llm):
        pass

    monkeypatch.setattr(VisionPreprocessingUtils, "preprocess_messages", vision)
    agent = _request_agent()
    assert asyncio.run(_consume_request(agent, history)) == []
    assert history == original
