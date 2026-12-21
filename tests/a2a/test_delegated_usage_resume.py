"""Delegated usage must survive an A2A ask pause and reach completion once."""

from __future__ import annotations

import pytest
from a2a.types.a2a_pb2 import TaskState, TaskStatusUpdateEvent

from AgentCrew.modules.a2a.agent_executor import (
    AgentCrewA2AExecutor,
    AnswerArtifactState,
    ToolCallResult,
)
from AgentCrew.modules.agents.agent_response_stream import AgentResponseStream
from AgentCrew.modules.agents.delegation_usage import record_delegated_usage
from AgentCrew.modules.llm.token_usage import TokenUsage

TASK_ID = "task-1"
OWNER = "default"
NAMESPACE = "Worker"
RESOURCES = (("file", "abc"),)


class _Ctx:
    call_context = None
    current_task = None
    task_id = TASK_ID
    context_id = "ctx-1"
    message = None


class _Queue:
    def __init__(self) -> None:
        self.events: list = []

    async def enqueue_event(self, event) -> None:
        self.events.append(event)


class _Store:
    def __init__(self) -> None:
        self.records: dict[tuple[str, str, str], dict] = {}

    def _key(
        self, task_id: str, owner: str, agent_namespace: str
    ) -> tuple[str, str, str]:
        return task_id, owner, agent_namespace

    async def save_pending_tools(
        self,
        task_id,
        ask_tool_use,
        remaining_tools,
        owner=OWNER,
        agent_namespace="",
        resources=(),
        delegated_tokens=0,
        delegated_cost=0.0,
    ) -> None:
        self.records[self._key(task_id, owner, agent_namespace)] = {
            "ask_tool_use": ask_tool_use,
            "remaining_tools": list(remaining_tools),
            "resources": resources,
            "delegated_tokens": delegated_tokens,
            "delegated_cost": delegated_cost,
        }

    async def get_pending_tools(self, task_id, owner=OWNER, agent_namespace=""):
        record = self.records.get(self._key(task_id, owner, agent_namespace))
        return None if record is None else dict(record)

    async def append_history(self, *args, **kwargs) -> None:
        return None

    async def clear_pending_tools(
        self, task_id, owner=OWNER, agent_namespace=""
    ) -> None:
        self.records.pop(self._key(task_id, owner, agent_namespace), None)


class _Agent:
    def __init__(self) -> None:
        self.name = NAMESPACE
        self.mode = "pause"
        self.parent_cost = 0.5

    def process_messages(self, history, callback=None, **kwargs):
        mode = self.mode

        async def iterator(_state):
            if mode == "must-not-loop":
                raise AssertionError("resumed loop ran while input was still required")
            if mode == "pause":
                callback(
                    [{"id": "d1", "name": "delegate", "input": {}}],
                    TokenUsage(input_tokens=5, output_tokens=6),
                )
                yield "working", "working", None
                return
            callback([], TokenUsage(input_tokens=5, output_tokens=6))
            record_delegated_usage(TokenUsage(input_tokens=2), 0.2)
            yield "final answer", "final answer", None

        return AgentResponseStream(
            agent=self,
            state_factory=lambda: None,
            iterator_factory=iterator,
        )

    def format_message(self, message_type, message_data):
        return None

    def extract_last_user_message_for_memory(self, messages):
        return ""

    def store_memory_if_available(self, *args, **kwargs) -> None:
        return None

    def calculate_usage_cost(self, input_tokens, output_tokens, cached_tokens=0):
        return self.parent_cost


def _completed_metadata(queue: _Queue) -> dict:
    completed = [
        event
        for event in queue.events
        if isinstance(event, TaskStatusUpdateEvent)
        and event.status.state == TaskState.TASK_STATE_COMPLETED
    ]
    assert len(completed) == 1
    return dict(completed[0].metadata)


@pytest.mark.asyncio
async def test_ask_pause_carries_delegated_rollup_into_completion(monkeypatch):
    store = _Store()
    agent = _Agent()
    executor = AgentCrewA2AExecutor(agent, store)
    queue = _Queue()
    context = _Ctx()

    async def pause_tools(*args, **kwargs):
        await store.save_pending_tools(
            TASK_ID,
            {"id": "ask-1", "name": "ask"},
            [{"name": "later"}],
            OWNER,
            NAMESPACE,
            resources=RESOURCES,
        )
        record_delegated_usage(
            TokenUsage(input_tokens=7, output_tokens=2, cached_tokens=1),
            1.5,
        )
        return ToolCallResult.INPUT_REQUIRED

    monkeypatch.setattr(executor, "_execute_tool_calls", pause_tools)
    returned = await executor._run_agent_loop(
        context,
        queue,
        TASK_ID,
        "ctx-1",
        [],
        AnswerArtifactState(f"answer_{TASK_ID}"),
    )
    paused = await store.get_pending_tools(TASK_ID, OWNER, NAMESPACE)
    assert paused["ask_tool_use"] == {"id": "ask-1", "name": "ask"}
    assert paused["remaining_tools"] == [{"name": "later"}]
    assert paused["resources"] == RESOURCES
    assert paused["delegated_tokens"] == 10
    assert paused["delegated_cost"] == pytest.approx(1.5)
    assert set(paused) == {
        "ask_tool_use",
        "remaining_tools",
        "resources",
        "delegated_tokens",
        "delegated_cost",
    }
    assert returned[1].delegated_tokens == 10
    assert returned[1].input_tokens == 5
    assert returned[1].output_tokens == 6

    async def remaining_then_ask(*args, **kwargs):
        await store.save_pending_tools(
            TASK_ID,
            {"id": "ask-2", "name": "ask"},
            [],
            OWNER,
            NAMESPACE,
            resources=RESOURCES,
        )
        record_delegated_usage(TokenUsage(output_tokens=4), 0.25)
        return ToolCallResult.INPUT_REQUIRED

    agent.mode = "must-not-loop"
    monkeypatch.setattr(executor, "_execute_tool_calls", remaining_then_ask)
    await executor._resume_from_input_required(
        context, queue, TASK_ID, "ctx-1", [], paused
    )
    summed = await store.get_pending_tools(TASK_ID, OWNER, NAMESPACE)
    assert summed["ask_tool_use"] == {"id": "ask-2", "name": "ask"}
    assert summed["remaining_tools"] == []
    assert summed["resources"] == RESOURCES
    assert summed["delegated_tokens"] == 14
    assert summed["delegated_cost"] == pytest.approx(1.75)

    seen = []
    original_loop = executor._run_agent_loop

    async def spy_loop(*args, **kwargs):
        seen.append(kwargs["token_usage"])
        return await original_loop(*args, **kwargs)

    async def remaining_delegate(*args, **kwargs):
        record_delegated_usage(TokenUsage(input_tokens=3), 0.1)
        return "done"

    agent.mode = "finish"
    monkeypatch.setattr(executor, "_execute_tool_calls", remaining_delegate)
    monkeypatch.setattr(executor, "_run_agent_loop", spy_loop)
    summed["remaining_tools"] = [{"name": "delegate-again"}]
    finish_queue = _Queue()
    await executor._resume_from_input_required(
        context, finish_queue, TASK_ID, "ctx-1", [], summed
    )

    assert len(seen) == 1
    assert seen[0].input_tokens == 0
    assert seen[0].output_tokens == 0
    assert seen[0].delegated_tokens == 17
    assert seen[0].delegated_cost == pytest.approx(1.85)
    metadata = _completed_metadata(finish_queue)
    assert metadata["input_tokens"] == 5
    assert metadata["output_tokens"] == 6
    assert metadata["total_tokens"] == 5 + 6 + 19
    assert metadata["cost"] == pytest.approx(0.5 + 2.05)

    empty = _Store()
    empty_executor = AgentCrewA2AExecutor(agent, empty)
    await empty_executor._persist_delegated_rollup(
        TASK_ID, OWNER, TokenUsage(delegated_tokens=9, delegated_cost=1)
    )
    assert empty.records == {}
