"""Session-only /think_delegated command, resolver, and completion tests."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from prompt_toolkit.document import Document

from AgentCrew.modules.agents.local_agent import LocalAgent
from AgentCrew.modules.agents.manager import AgentManager
from AgentCrew.modules.chat.message.command_processor import CommandProcessor
from AgentCrew.modules.chat.message.commands.utility_commands import UtilityCommands
from AgentCrew.modules.console.completers import ChatCompleter
from AgentCrew.modules.console.constants import COMMAND_HELP_MESSAGES
from AgentCrew.modules.events import AppEvents
from AgentCrew.modules.gui.components.completers import (
    GuiChatCompleter,
    GuiCommandCompleter,
)
from AgentCrew.modules.llm.reasoning_selection import (
    DELEGATED_COMMAND_LEVELS,
    ReasoningSelection,
    ReasoningSource,
    apply_delegated_clone_reasoning,
    delegated_reasoning_candidates,
    source_live_reasoning_level,
)


class _RecordingBus:
    def __init__(self):
        self.events = []

    def emit_sync(self, event, **data):
        self.events.append((event, data))


class _ThinkService:
    def __init__(self, provider_name="openai", model="gpt-test"):
        self.provider_name = provider_name
        self.model = model
        self.calls = []
        self.reasoning_effort = None

    def set_think(self, value):
        self.calls.append((self.model, value))
        self.reasoning_effort = value
        return True

    async def close(self):
        return None


class _RejectingService(_ThinkService):
    def __init__(self, rejected):
        super().__init__()
        self.rejected = set(rejected)

    def set_think(self, value):
        if value in self.rejected:
            raise ValueError(f"unsupported {value}")
        return super().set_think(value)


@pytest.fixture
def manager():
    saved = AgentManager._instance
    AgentManager._instance = None
    instance = AgentManager()
    try:
        yield instance
    finally:
        AgentManager._instance = saved


def _local(name, *, effort=None, llm=None):
    agent = LocalAgent(name, name, llm, {}, [])
    agent.configured_reason_effort = effort
    return agent


def _handler(manager, agent=None):
    return SimpleNamespace(
        agent_manager=manager,
        agent=agent,
        bus=_RecordingBus(),
    )


def _messages(handler):
    return [data.get("message", "") for _event, data in handler.bus.events]


def test_command_routing_prefers_delegated_names():
    processor = CommandProcessor(SimpleNamespace())
    delegated = []
    think = []
    processor.utility_commands.handle_think_delegated = lambda text: delegated.append(
        text
    ) or SimpleNamespace(handled=True)
    processor.utility_commands.handle_think = lambda text: think.append(text) or (
        SimpleNamespace(handled=True)
    )

    asyncio.run(processor.process_command("/think_delegated high"))
    asyncio.run(processor.process_command("/think_delegate low Coder"))
    asyncio.run(processor.process_command("/THINK_DELEGATED"))
    asyncio.run(processor.process_command("/think high"))
    asyncio.run(processor.process_command("/think 8192"))

    assert delegated == [
        "/think_delegated high",
        "/think_delegate low Coder",
        "/THINK_DELEGATED",
    ]
    assert think == ["/think high", "/think 8192"]


def test_global_set_clears_per_agent_and_status_ignores_override(manager):
    source = _local("Source")
    source.reasoning_selection = ReasoningSelection("low", ReasoningSource.USER_SWITCH)
    coder = _local("Coder", effort="high")
    reviewer = _local("Code Reviewer")
    manager.register_agent(source)
    manager.register_agent(coder)
    manager.register_agent(reviewer)
    manager.current_agent = source
    handler = _handler(manager, source)
    commands = UtilityCommands(handler)

    commands.handle_think_delegated("/think_delegated xhigh Code Reviewer")
    commands.handle_think_delegated("/think_delegate medium")

    assert manager.delegated_reasoning_override == "medium"
    assert manager.delegated_reasoning_agent_overrides == {}
    commands.handle_think_delegated("/think_delegated")
    status = _messages(handler)[-1]
    assert "Global override: medium" in status
    assert "Per-agent overrides: none" in status
    resolved = status.split("Resolved default", 1)[1].split("Usage:", 1)[0]
    assert "Coder: high (agent config)" in resolved
    assert "Code Reviewer: low (source agent)" in resolved
    assert "xhigh" not in resolved


def test_per_agent_override_accepts_multiword_name_and_wins(manager):
    coder = _local("Code Reviewer", effort="high")
    manager.register_agent(coder)
    handler = _handler(manager)
    UtilityCommands(handler).handle_think_delegated(
        "/think_delegated low   Code Reviewer  "
    )
    manager.set_delegated_reasoning_global("medium")
    manager.set_delegated_reasoning_agent("Code Reviewer", "low")

    service = _ThinkService()
    selection = apply_delegated_clone_reasoning(
        service,
        agent_manager=manager,
        target_agent=coder,
        source_agent=None,
    )
    assert selection == ReasoningSelection("low", ReasoningSource.DELEGATED_AGENT)
    assert service.calls == [("gpt-test", "low")]


def test_rejects_minimal_numeric_unknown_and_nonlocal_agents(manager):
    cursor = SimpleNamespace(name="Cursor")
    manager.agents["Cursor"] = cursor
    handler = _handler(manager)
    commands = UtilityCommands(handler)

    commands.handle_think_delegated("/think_delegated minimal")
    commands.handle_think_delegated("/think_delegated 8192")
    commands.handle_think_delegated("/think_delegated High")
    commands.handle_think_delegated("/think_delegated low Missing")
    commands.handle_think_delegated("/think_delegated low Cursor")

    assert manager.delegated_reasoning_override is None
    assert manager.delegated_reasoning_agent_overrides == {}
    errors = [
        data["message"]
        for event, data in handler.bus.events
        if event == AppEvents.ERROR
    ]
    assert any("minimal" in message for message in errors)
    assert any("8192" in message for message in errors)
    assert any("High" in message for message in errors)
    assert any("Unknown agent 'Missing'" in message for message in errors)
    assert any("only to local agents" in message for message in errors)


def test_think_still_accepts_minimal_and_numeric_budget():
    service = _ThinkService()
    agent = SimpleNamespace(
        llm=service,
        reasoning_selection=None,
        ensure_reasoning_isolated=lambda: None,
        configure_think=lambda budget: service.calls.append(("budget", budget)),
    )
    handler = SimpleNamespace(agent=agent, bus=_RecordingBus())
    commands = UtilityCommands(handler)

    commands.handle_think("/think minimal")
    commands.handle_think("/think 8192")

    assert service.calls[0] == ("gpt-test", "minimal")
    assert ("budget", 8192) in service.calls
    assert AppEvents.ERROR not in [event for event, _data in handler.bus.events]


def test_deregister_removes_per_agent_override(manager):
    agent = _local("Coder")
    manager.register_agent(agent)
    manager.set_delegated_reasoning_agent("Coder", "high")
    manager.deregister_agent("Coder")
    assert "Coder" not in manager.delegated_reasoning_agent_overrides


def test_fallback_chain_and_source_live_rules():
    assert delegated_reasoning_candidates(
        per_agent_override="none",
        global_override="low",
        configured_reason_effort="medium",
        source_live_level="high",
        model_default_reasoning="xhigh",
    )[0] == ("none", ReasoningSource.DELEGATED_AGENT)
    assert delegated_reasoning_candidates(
        global_override="low",
        configured_reason_effort="medium",
        source_live_level="high",
        model_default_reasoning="xhigh",
    )[0] == ("low", ReasoningSource.DELEGATED_GLOBAL)
    assert delegated_reasoning_candidates(
        configured_reason_effort="medium",
        source_live_level="high",
        model_default_reasoning="xhigh",
    )[0] == ("medium", ReasoningSource.AGENT_CONFIG)
    assert delegated_reasoning_candidates(
        source_live_level="high",
        model_default_reasoning="xhigh",
    )[0] == ("high", ReasoningSource.SOURCE_AGENT)
    assert delegated_reasoning_candidates(model_default_reasoning="max")[0] == (
        "max",
        ReasoningSource.MODEL_DEFAULT,
    )
    assert delegated_reasoning_candidates(
        configured_reason_effort="8192",
        source_live_level="1024",
        model_default_reasoning=None,
    ) == []

    source = _local("Source", llm=_ThinkService())
    source.reasoning_selection = ReasoningSelection(
        "8192", ReasoningSource.USER_SWITCH
    )
    source.llm.reasoning_effort = "low"
    assert source_live_reasoning_level(source) is None

    source.reasoning_selection = None
    source.llm.reasoning_effort = "low"
    assert source_live_reasoning_level(source) == "low"
    source.llm.reasoning_effort = "8192"
    assert source_live_reasoning_level(source) is None
    assert source_live_reasoning_level(SimpleNamespace(name="Cursor")) is None


def test_rejected_override_continues_and_empty_chain_does_not_force_none(monkeypatch):
    warnings = []
    monkeypatch.setattr(
        "AgentCrew.modules.llm.reasoning_selection.logger.warning",
        lambda *args, **kwargs: warnings.append(args),
    )
    service = _RejectingService({"high", "8192"})
    manager = SimpleNamespace(
        delegated_reasoning_override="high",
        delegated_reasoning_agent_overrides={},
    )
    target = _local("Coder", effort="low")
    selection = apply_delegated_clone_reasoning(
        service,
        agent_manager=manager,
        target_agent=target,
        source_agent=None,
    )
    assert selection == ReasoningSelection("low", ReasoningSource.AGENT_CONFIG)
    assert service.reasoning_effort == "low"
    assert warnings

    empty = _ThinkService()
    assert (
        apply_delegated_clone_reasoning(
            empty,
            agent_manager=SimpleNamespace(
                delegated_reasoning_override=None,
                delegated_reasoning_agent_overrides={},
            ),
            target_agent=_local("Coder"),
            source_agent=None,
        )
        is None
    )
    assert empty.calls == []
    assert empty.reasoning_effort is None


def test_apply_uses_provider_adapter_for_anthropic_budget():
    service = _ThinkService(provider_name="claude", model="claude-sonnet")
    selection = apply_delegated_clone_reasoning(
        service,
        agent_manager=SimpleNamespace(
            delegated_reasoning_override="high",
            delegated_reasoning_agent_overrides={},
        ),
        target_agent=_local("Coder"),
        source_agent=None,
    )
    assert selection.level == "high"
    assert service.calls == [("claude-sonnet", "8192")]


def test_both_clone_call_sites_apply_after_model_assignment(manager, monkeypatch):
    calls = []

    def fake_apply(service, *, agent_manager, target_agent, source_agent):
        calls.append(
            {
                "model": service.model,
                "target": target_agent.name,
                "source": getattr(source_agent, "name", None),
                "manager": agent_manager,
            }
        )
        return ReasoningSelection("low", ReasoningSource.DELEGATED_GLOBAL)

    monkeypatch.setattr(
        "AgentCrew.modules.llm.reasoning_selection.apply_delegated_clone_reasoning",
        fake_apply,
    )
    fresh = _ThinkService(model=None)
    monkeypatch.setattr(
        "AgentCrew.modules.llm.model_registry.ModelRegistry.get_instance",
        staticmethod(lambda: SimpleNamespace(get_model=lambda _model_id: None)),
    )
    monkeypatch.setattr(
        "AgentCrew.modules.llm.service_manager.ServiceManager.get_instance",
        staticmethod(
            lambda: SimpleNamespace(
                initialize_standalone_service=lambda _name: fresh,
            )
        ),
    )
    monkeypatch.setattr(LocalAgent, "activate_async", AsyncMock(return_value=True))
    monkeypatch.setattr(LocalAgent, "deactivate_async", AsyncMock(return_value=True))
    monkeypatch.setattr(LocalAgent, "activate", lambda self: True)
    monkeypatch.setattr(LocalAgent, "deactivate", lambda self: None)

    created = []
    original_init = LocalAgent.__init__

    def record_init(self, *args, **kwargs):
        original_init(self, *args, **kwargs)
        created.append(self)

    monkeypatch.setattr(LocalAgent, "__init__", record_init)

    async def fake_loop(*_args, **_kwargs):
        return "done", SimpleNamespace()

    monkeypatch.setattr(
        "AgentCrew.modules.agents.agent_runner.run_agent_loop", fake_loop
    )
    monkeypatch.setattr(
        "AgentCrew.modules.agents.tools.delegate.run_agent_loop", fake_loop
    )

    source = _local("Source", llm=_ThinkService(model="parent"))
    target = _local(
        "Coder",
        llm=_ThinkService(provider_name="openai", model="target-model"),
    )
    target.tools = []
    target.temperature = None
    target.system_prompt = "prompt"
    manager.register_agent(source)
    manager.register_agent(target)
    manager.current_agent = source

    from AgentCrew.modules.agents.tools.delegate import get_delegate_tool_handler

    result = asyncio.run(
        get_delegate_tool_handler(manager)(
            target_agent="Coder", task_description="do it"
        )
    )
    assert result.startswith("## Result from Coder:")
    assert calls[0]["model"] == "target-model"
    assert calls[0]["source"] == "Source"
    assert calls[0]["manager"] is manager
    assert created[-1].reasoning_selection.level == "low"

    from AgentCrew.modules.agents.cursor_agent import CursorAgent, _delegate_to_local

    cursor = CursorAgent("Cursor", "edits", cwd=".")
    manager.register_agent(cursor)
    created.clear()
    asyncio.run(_delegate_to_local("Cursor", target, "task", "", cursor))
    assert calls[1]["model"] == "target-model"
    assert calls[1]["source"] == "Cursor"
    assert created[-1].reasoning_selection.level == "low"


def test_rejected_reasoning_does_not_fail_delegation(manager, monkeypatch):
    fresh = _RejectingService({"high", "8192"})
    monkeypatch.setattr(
        "AgentCrew.modules.llm.model_registry.ModelRegistry.get_instance",
        staticmethod(lambda: SimpleNamespace(get_model=lambda _model_id: None)),
    )
    monkeypatch.setattr(
        "AgentCrew.modules.llm.service_manager.ServiceManager.get_instance",
        staticmethod(
            lambda: SimpleNamespace(
                initialize_standalone_service=lambda _name: fresh,
            )
        ),
    )
    monkeypatch.setattr(LocalAgent, "activate_async", AsyncMock(return_value=True))
    monkeypatch.setattr(LocalAgent, "deactivate_async", AsyncMock(return_value=True))

    async def fake_loop(*_args, **_kwargs):
        return "still delegated", SimpleNamespace()

    monkeypatch.setattr(
        "AgentCrew.modules.agents.tools.delegate.run_agent_loop", fake_loop
    )
    source = _local("Source", llm=_ThinkService())
    target = _local("Coder", effort="low", llm=_ThinkService(model="target-model"))
    target.system_prompt = ""
    manager.register_agent(source)
    manager.register_agent(target)
    manager.current_agent = source
    manager.set_delegated_reasoning_global("high")

    from AgentCrew.modules.agents.tools.delegate import get_delegate_tool_handler

    result = asyncio.run(
        get_delegate_tool_handler(manager)(
            target_agent="Coder", task_description="continue"
        )
    )
    assert "still delegated" in result
    assert ("target-model", "low") in fresh.calls


def test_completion_prefix_order_and_levels(manager):
    coder = _local("Code Reviewer")
    cursor = SimpleNamespace(name="Cursor")
    manager.register_agent(coder)
    manager.agents["Cursor"] = cursor
    completer = ChatCompleter()
    gui = GuiChatCompleter()

    command_texts = [
        item.text for item in completer.get_command_completions(Document("/think"))
    ]
    assert command_texts.index("/think_delegated") < command_texts.index("/think")
    assert command_texts.index("/think_delegate") < command_texts.index("/think")
    gui_commands = GuiCommandCompleter().get_completions("/think")
    assert gui_commands.index("/think_delegated") < gui_commands.index("/think")

    levels = [
        item.text
        for item in completer.get_completions(Document("/think "), None)
    ]
    assert levels == list(DELEGATED_COMMAND_LEVELS)
    assert "minimal" not in levels
    assert gui.get_completions("/think_delegated h") == ["high"]
    assert gui.get_completions("/think_delegated high ") == ["Code Reviewer"]
    assert "Cursor" not in gui.get_completions("/think_delegate low ")
    agent_completions = list(
        completer.get_completions(Document("/think_delegated high C"), None)
    )
    assert [item.text for item in agent_completions] == ["Code Reviewer"]
    assert agent_completions[0].start_position == -1
    assert list(completer.get_completions(Document("/think_d"), None))
    assert all(
        not item.text.startswith("/think")
        or item.text.startswith("/think_delegate")
        for item in completer.get_completions(Document("/think_delegated high "), None)
    )


def test_help_mentions_delegated_command():
    text = "\n".join(COMMAND_HELP_MESSAGES)
    assert "/think_delegated" in text
    assert "/think_delegate" in text


@pytest.mark.parametrize("async_reload", [False, True])
def test_reload_stores_configured_effort_when_selection_forced(
    tmp_path, monkeypatch, async_reload, manager
):
    config = tmp_path / "agents.toml"
    config.write_text(
        """
[[agents]]
name = "Writer"
description = "writer"
tools = []
system_prompt = "hi"
reason_effort = "high"
""",
        encoding="utf-8",
    )
    monkeypatch.setenv("SW_AGENTS_CONFIG", str(config))
    forced = ReasoningSelection("low", ReasoningSource.USER_SWITCH)
    writer = _local("Writer")
    writer.reasoning_selection = forced
    manager.register_agent(writer)
    manager.current_agent = writer
    AgentManager._instance = manager

    from AgentCrew.modules.config.agents_config import AgentsConfig

    if async_reload:
        asyncio.run(AgentsConfig().reload_async())
    else:
        AgentsConfig().reload()

    assert writer.configured_reason_effort == "high"
    assert writer.reasoning_selection is forced

    config.write_text(
        """
[[agents]]
name = "Writer"
description = "writer"
tools = []
system_prompt = "hi"
""",
        encoding="utf-8",
    )
    if async_reload:
        asyncio.run(AgentsConfig().reload_async())
    else:
        AgentsConfig().reload()
    assert writer.configured_reason_effort is None


def test_reload_new_agent_stores_configured_effort(tmp_path, monkeypatch, manager):
    config = tmp_path / "agents.toml"
    config.write_text(
        """
[[agents]]
name = "NewAgent"
description = "new"
tools = []
system_prompt = "hi"
reason_effort = "medium"
""",
        encoding="utf-8",
    )
    monkeypatch.setenv("SW_AGENTS_CONFIG", str(config))
    keeper = _local("Keeper")
    keeper.reasoning_selection = ReasoningSelection("low", ReasoningSource.USER_SWITCH)
    manager.register_agent(keeper)
    manager.current_agent = keeper
    AgentManager._instance = manager

    from AgentCrew.modules.config.agents_config import AgentsConfig

    AgentsConfig().reload()
    created = manager.get_local_agent("NewAgent")
    assert created is not None
    assert created.configured_reason_effort == "medium"
