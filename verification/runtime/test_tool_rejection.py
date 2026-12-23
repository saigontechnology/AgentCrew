"""Offline hook rejection through real runner, A2A and ACP consumers."""

import asyncio
import importlib
import socket
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from AgentCrew.modules.a2a.tool_executor import ToolCallResult, ToolExecutor
from AgentCrew.modules.acp.session_state import AcpSessionState
from AgentCrew.modules.acp.turn_executor import TurnExecutor
from AgentCrew.modules.agents import agent_runner
from AgentCrew.modules.agents.agent_response_stream import AgentResponseStream
from AgentCrew.modules.agents.local_agent import LocalAgent
from AgentCrew.modules.agents.message_formatter import AgentMessageFormatter
from AgentCrew.modules.agents.tool_loop_guard import ToolLoopGuard
from AgentCrew.modules.agents.tool_result_summary import AgentToolResultCoordinator
from AgentCrew.modules.events.hooks import (
    CancelOperation,
    Hook,
    HookPhase,
    HookPoints,
    HookRegistry,
)
from AgentCrew.modules.llm.token_usage import TokenUsage

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(autouse=True)
def offline_worktree(monkeypatch, tmp_path):
    def reject(*args, **kwargs):
        raise AssertionError("Network access is forbidden")

    monkeypatch.setattr(socket.socket, "connect", reject)
    monkeypatch.setattr(socket.socket, "connect_ex", reject)
    monkeypatch.setattr(socket, "create_connection", reject)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))
    for name in (
        "agents.agent_runner",
        "agents.local_agent",
        "agents.message_formatter",
        "agents.tool_result_summary",
        "tools.parallel_executor",
        "a2a.tool_executor",
        "acp.turn_executor",
    ):
        module = importlib.import_module(f"AgentCrew.modules.{name}")
        assert Path(module.__file__).resolve() == (
            ROOT / "AgentCrew/modules" / (name.replace(".", "/") + ".py")
        )
    registry = object.__new__(HookRegistry)
    registry._initialized = True
    registry._hooks = {}
    registry._registration_counter = 0
    monkeypatch.setattr(HookRegistry, "_instance", registry)
    return registry


def tool(tool_id, name="read_file", **arguments):
    return {"id": tool_id, "name": name, "input": arguments}


@pytest.fixture
def agent():
    instance = object.__new__(LocalAgent)
    instance.name = "Offline agent"
    instance.history = []
    instance.services = {"tool_result_summary": SimpleNamespace(submit=Mock())}
    instance._memory_coordinator = Mock()
    instance._tool_result_coordinator = AgentToolResultCoordinator(
        instance, AgentMessageFormatter(instance)
    )
    instance.validate_tool_use = Mock(
        side_effect=lambda call: (
            "Invalid input" if call["input"].get("invalid") else None
        )
    )

    async def execute(name, arguments):
        if arguments.get("fail"):
            raise ValueError("ordinary failure")
        return "completed"

    instance.llm = SimpleNamespace(execute_tool=AsyncMock(side_effect=execute))
    instance.extract_last_user_message_for_memory = Mock(return_value="fixture")
    instance.store_memory_if_available = Mock()
    return instance


async def run_consumer(surface, agent, tools):
    if surface == "runner":
        rounds = iter([tools, []])

        def process_messages(history, callback, *, tools_enabled):
            round_tools = next(rounds)

            async def items(state):
                callback(round_tools, TokenUsage())
                yield ("" if round_tools else "finished", None, None)

            return AgentResponseStream(agent, lambda: None, items)

        agent.process_messages = process_messages
        response, _ = await agent_runner._run_agent_loop(
            agent,
            agent.history,
            tool_loop_guard=ToolLoopGuard(max_tool_rounds=10),
        )
        assert response == "finished"
        return None
    if surface == "a2a":
        store = SimpleNamespace(append_history=AsyncMock())
        executor = ToolExecutor(store, "offline", lambda: None)
        result = await executor.execute_tool_calls(
            agent,
            "task",
            "context",
            tools,
            agent.history,
            SimpleNamespace(),
            "owner",
            AsyncMock(return_value=asyncio.Event()),
        )
        assert result == ToolCallResult.CONTINUE
        return store
    comm = SimpleNamespace(
        send_tool_started=AsyncMock(), send_tool_completed=AsyncMock()
    )
    executor = TurnExecutor(comm, SimpleNamespace())
    state = AcpSessionState(cwd=str(ROOT), agent_name=agent.name, history=agent.history)
    await executor.execute_tools("session", state, agent, tools)
    return comm


@pytest.mark.asyncio
@pytest.mark.parametrize("surface", ["runner", "a2a", "acp"])
@pytest.mark.parametrize("hook_mode", ["return_none", "raise"])
async def test_hook_rejection_metadata_and_summary_skip_at_all_flushes(
    surface, hook_mode, agent, offline_worktree
):
    denied = []

    def before(context):
        if context["tool_id"].startswith("denied-"):
            denied.append(context["tool_id"])
            if hook_mode == "raise":
                raise CancelOperation("offline rejection")
            return None
        return context

    offline_worktree.register(Hook(HookPoints.TOOL_EXECUTE, HookPhase.BEFORE, before))
    tools = [
        tool("denied-validation-flush"),
        tool("invalid", invalid=True),
        tool("denied-barrier-flush"),
        tool("denied-sequential", "activate_skill"),
        tool("denied-final-flush"),
        tool("succeeded"),
        tool("failed", fail=True),
    ]
    consumer = await run_consumer(surface, agent, tools)
    messages = [message for message in agent.history if message["role"] == "tool"]
    assert [message["tool_call_id"] for message in messages] == [t["id"] for t in tools]
    rejected = [message for message in messages if message["tool_call_id"] in denied]
    assert len(rejected) == 4
    assert all(message.get("is_rejected") is True for message in rejected)
    assert all(
        message["content"] == "DENIED: ERROR: Tool execution cancelled by a hook"
        for message in rejected
    )
    ordinary = [
        message for message in messages if message["tool_call_id"] not in denied
    ]
    assert [message["content"] for message in ordinary] == [
        "ERROR: Invalid input",
        "completed",
        "ERROR: ordinary failure",
    ]
    assert all(not message.get("is_rejected", False) for message in ordinary)
    submitted = agent.services["tool_result_summary"].submit.call_args_list
    assert [call.kwargs["tool_call_id"] for call in submitted] == [
        "invalid",
        "succeeded",
        "failed",
    ]
    assert agent.llm.execute_tool.await_count == 2
    if surface == "a2a":
        assert [
            call.args[1] for call in consumer.append_history.await_args_list
        ] == messages
    elif surface == "acp":
        completed = consumer.send_tool_completed.await_args_list
        assert [call.args[1]["id"] for call in completed] == [t["id"] for t in tools]
        assert [call.args[3] for call in completed] == [True] * 5 + [False, True]


@pytest.mark.asyncio
@pytest.mark.parametrize("surface", ["runner", "a2a", "acp"])
async def test_sequential_barriers_wait_for_prior_batch(surface, agent):
    tools = [tool("before"), tool("barrier", "activate_skill"), tool("after")]
    events = []

    async def execute(call):
        events.append(("start", call["id"]))
        await asyncio.sleep(0)
        events.append(("end", call["id"]))
        return call["id"]

    agent.execute_tool_call = execute
    await run_consumer(surface, agent, tools)
    assert events == [
        ("start", "before"),
        ("end", "before"),
        ("start", "barrier"),
        ("end", "barrier"),
        ("start", "after"),
        ("end", "after"),
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("surface", ["runner", "a2a", "acp"])
async def test_task_cancellation_is_not_hook_rejection(surface, agent):
    async def cancel(call):
        raise asyncio.CancelledError()

    agent.execute_tool_call = cancel
    with pytest.raises(asyncio.CancelledError):
        await run_consumer(surface, agent, [tool("canceled")])
    assert not [message for message in agent.history if message["role"] == "tool"]
    agent.services["tool_result_summary"].submit.assert_not_called()
