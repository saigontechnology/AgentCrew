"""Offline orchestration regressions for MessageHandler stream extraction."""

import asyncio
import copy
import socket
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from AgentCrew.modules.agents.delegation_usage import (
    drain_delegated_usage,
    record_delegated_usage,
)
from AgentCrew.modules.agents.local_agent import LocalAgent
from AgentCrew.modules.agents.tool_loop_guard import ToolLoopGuard
from AgentCrew.modules.chat.message import handler as handler_module
from AgentCrew.modules.chat.message.handler import MessageHandler
from AgentCrew.modules.chat.stream_session import StreamSession
from AgentCrew.modules.events import AppEvents
from AgentCrew.modules.events.hooks import HookPoints
from AgentCrew.modules.llm.token_usage import TokenUsage


class FakeStream:
    def __init__(self, steps=(), *, usage=None, tools=(), label="request"):
        self.steps = iter(steps)
        self.usage = usage or TokenUsage(input_tokens=3, output_tokens=2)
        self.tools = list(tools)
        self.label = label
        self.callback = None
        self.closed = False
        self.close_calls = 0

    def __aiter__(self):
        return self

    async def __anext__(self):
        try:
            item = next(self.steps)
        except StopIteration:
            self.closed = True
            self.callback(self.tools, self.usage)
            raise StopAsyncIteration from None
        if isinstance(item, BaseException):
            raise item
        return await item() if callable(item) else item

    async def aclose(self):
        self.close_calls += 1
        self.closed = True

    def format_assistant_message(self, response, thinking=None, tool_uses=None):
        message = {
            "role": "assistant",
            "content": response,
            "thinking": thinking,
            "_metadata": {"fixture_stream": self.label},
        }
        if tool_uses:
            message["tool_calls"] = list(tool_uses)
        return message


class FakeAgent(LocalAgent):
    def __init__(self, streams, name="fictional"):
        self.name = name
        self.history = [{"role": "user", "content": "fictional request"}]
        self.streams = iter(streams)
        self.requests = []
        self.record_conversation_usage = Mock()
        self.store_memory_if_available = Mock()

    def process_messages(self, messages, callback, *, tools_enabled=True):
        self.requests.append((copy.deepcopy(messages), tools_enabled))
        stream = next(self.streams)
        stream.callback = callback
        return stream

    def append_message(self, message):
        self.history.append(message)

    def is_streaming(self):
        return True

    def format_message(self, message_type, message_data):
        return {
            "role": "tool",
            "tool_call_id": message_data["tool_use"]["id"],
            "content": message_data["tool_result"],
            "is_error": message_data["is_error"],
        }


@pytest.fixture(autouse=True)
def isolated_runtime(monkeypatch, tmp_path):
    def reject(*args, **kwargs):
        raise AssertionError("Network access is forbidden in stream verification")

    monkeypatch.setattr(socket.socket, "connect", reject)
    monkeypatch.setattr(socket.socket, "connect_ex", reject)
    monkeypatch.setattr(socket, "create_connection", reject)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("AGENTCREW_CONFIG_PATH", str(tmp_path / "config.json"))
    monkeypatch.setenv("AGENTCREW_MAX_TOOL_ROUNDS", "20")
    expected = Path(__file__).resolve().parents[2] / "AgentCrew/modules/chat/message/handler.py"
    assert Path(handler_module.__file__).resolve() == expected


@pytest.fixture
def build_handler():
    def build(*streams):
        handler = object.__new__(MessageHandler)
        handler.agent = FakeAgent(streams)
        handler.agent_manager = SimpleNamespace(defered_transfer="")
        handler.streamline_messages = list(handler.agent.history)
        handler.current_user_input = handler.agent.history[0]
        handler.current_user_input_idx = 0
        handler.last_assisstant_response_idx = -1
        handler.current_conversation_id = "fictional-conversation"
        handler.persistent_service = Mock()
        handler._turn_usage_ledger = {}
        handler._turn_usage_committed = {}
        handler._pending_resource_attachments = []
        handler._stream_session_counter = 0
        handler._active_stream_session = None
        handler.stream_generator = None
        handler.voice_service = None
        handler.timeline = []

        def emit(event, **payload):
            handler.timeline.append((event, payload))

        async def after(point, *, result):
            handler.timeline.append((point, result))

        handler.bus = SimpleNamespace(emit=AsyncMock(side_effect=emit), emit_sync=emit)
        handler.hooks = SimpleNamespace(run_after=AsyncMock(side_effect=after))
        handler.conversation_manager = SimpleNamespace(store_conversation_turn=Mock())
        handler.tool_manager = SimpleNamespace(
            execute_tools_batch=AsyncMock(), reset_request_yolo_mode=Mock()
        )
        handler._yolo_mode_check = Mock()
        handler._finalize_current_turn = Mock(wraps=handler._finalize_current_turn)
        return handler

    return build


def events(handler):
    return [event for event, _ in handler.timeline]


def completions(handler):
    return [payload for event, payload in handler.timeline if event == HookPoints.RESPONSE_COMPLETE]


@pytest.mark.asyncio
async def test_success_preserves_thinking_event_order_and_usage(build_handler, monkeypatch):
    waits = []

    async def first_item(awaitable, *, timeout):
        waits.append(timeout)
        return await awaitable

    monkeypatch.setattr(handler_module.asyncio, "wait_for", first_item)
    stream = FakeStream([
        ("", None, ("plan ", "sig1")),
        ("", None, ("done", "sig2")),
        ("answer", "answer", None),
    ])
    handler = build_handler(stream)
    session = StreamSession(7)

    response, usage = await handler._run_stream_response(session)

    assert response == "answer"
    assert usage == TokenUsage(input_tokens=3, output_tokens=2, total_input_tokens=3)
    assert waits == [session.first_chunk_timeout]
    assert session.status == "completed" and session.finished.is_set()
    assert handler.stream_generator is None
    assert stream.closed and stream.close_calls == 0
    assert handler.streamline_messages[-1]["thinking"] == ("plan done", "sig1sig2")
    assert handler.streamline_messages[-1]["_metadata"] == {"fixture_stream": "request"}
    assert events(handler) == [
        AppEvents.THINKING_STARTED, AppEvents.THINKING_CHUNK,
        AppEvents.THINKING_CHUNK, AppEvents.THINKING_COMPLETED,
        AppEvents.RESPONSE_CHUNK, AppEvents.RESPONSE_COMPLETED,
        AppEvents.CONVERSATION_SAVED, HookPoints.RESPONSE_COMPLETE,
    ]
    handler._finalize_current_turn.assert_called_once_with(usage, store_memory=True)
    handler.agent.record_conversation_usage.assert_called_once_with(stream.usage)
    handler.agent.store_memory_if_available.assert_called_once()
    handler.conversation_manager.store_conversation_turn.assert_called_once()
    assert completions(handler) == [{"response": "answer", "memory_stored": True}]
    assert handler.persistent_service.store_conversation_metadata.call_args.args[1]["total_input_tokens"] == 3


@pytest.mark.asyncio
async def test_first_item_timeout_keeps_timeout_before_error(build_handler, monkeypatch):
    async def timeout(awaitable, *, timeout):
        assert timeout == 300.0
        awaitable.close()
        raise TimeoutError

    monkeypatch.setattr(handler_module.asyncio, "wait_for", timeout)
    handler = build_handler(FakeStream())
    session = StreamSession(8)

    response, usage = await handler._run_stream_response(session)

    assert response is None and usage == TokenUsage()
    assert session.status == "timed_out" and session.finished.is_set()
    assert not session.first_chunk_received
    assert events(handler) == [AppEvents.STREAM_OPEN_TIMEOUT, AppEvents.ERROR]
    assert handler.timeline[0][1] == {"session_id": 8, "timeout": 300.0}
    assert "Timed out waiting 300.0s" in handler.timeline[1][1]["message"]
    handler._finalize_current_turn.assert_not_called()
    handler.hooks.run_after.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("steps", [[], [("partial", "partial", None)]])
async def test_stream_error_does_not_finalize_or_save_partial(build_handler, steps):
    handler = build_handler(FakeStream([*steps, ValueError("fictional stream failure")]))
    session = StreamSession(9)

    response, usage = await handler._run_stream_response(session)

    assert response is None and usage == TokenUsage()
    assert session.status == "failed" and session.finished.is_set()
    assert len(handler.streamline_messages) == 1
    assert events(handler)[-1] == AppEvents.ERROR
    assert handler.timeline[-1][1]["message"] == "fictional stream failure"
    handler._finalize_current_turn.assert_not_called()
    handler.hooks.run_after.assert_not_awaited()
    handler.conversation_manager.store_conversation_turn.assert_called_once()


@pytest.mark.asyncio
async def test_cooperative_cancel_includes_current_thinking_chunk(build_handler):
    session = StreamSession(10)

    async def cancel_chunk():
        session.mark_cancel_requested()
        return "partial", "not displayed", ("tail", "sig2")

    stream = FakeStream([("", None, ("head ", "sig1")), cancel_chunk])
    handler = build_handler(stream)

    response, usage = await handler._run_stream_response(session)

    assert response == "partial" and session.status == "canceled"
    assert stream.close_calls == 1
    assert handler.streamline_messages[-1]["thinking"] == ("head tail", "sig1sig2")
    assert events(handler) == [
        AppEvents.THINKING_STARTED, AppEvents.THINKING_CHUNK,
        AppEvents.STREAMING_STOPPED, AppEvents.RESPONSE_COMPLETED,
        AppEvents.CONVERSATION_SAVED, HookPoints.RESPONSE_COMPLETE,
        AppEvents.STREAM_CANCELED,
    ]
    handler._finalize_current_turn.assert_called_once_with(usage, store_memory=False)
    handler.agent.store_memory_if_available.assert_not_called()
    assert completions(handler) == [{"response": "partial", "memory_stored": False}]


@pytest.mark.asyncio
async def test_public_stop_preserves_partial_and_clears_owned_session(build_handler):
    waiting = asyncio.Event()

    async def blocked_chunk():
        waiting.set()
        await asyncio.Event().wait()

    stream = FakeStream([("partial", "partial", ("plan", "sig")), blocked_chunk])
    handler = build_handler(stream)
    audio = SimpleNamespace(is_processing=False, clear_buffered_audio=Mock())
    handler.voice_service = SimpleNamespace(audio_handler=audio)
    task = asyncio.create_task(handler.get_assistant_response())
    await waiting.wait()
    session = handler._active_stream_session
    assert audio.is_processing and handler.has_active_stream()
    assert handler.request_stop_stream()
    assert not handler.request_stop_stream()

    response, usage = await task

    assert response == "partial" and session.status == "canceled"
    assert handler._active_stream_session is None and handler.stream_generator is None
    assert not handler.has_active_stream() and not audio.is_processing
    audio.clear_buffered_audio.assert_called_once()
    assert stream.close_calls == 1
    assert handler.streamline_messages[-1]["thinking"] == ("plan", "sig")
    assert events(handler)[-5:] == [
        AppEvents.STREAM_CANCEL_REQUESTED, AppEvents.RESPONSE_COMPLETED,
        AppEvents.CONVERSATION_SAVED, HookPoints.RESPONSE_COMPLETE,
        AppEvents.STREAM_CANCELED,
    ]
    handler._finalize_current_turn.assert_called_once_with(usage, store_memory=False)
    assert completions(handler) == [{"response": "partial", "memory_stored": False}]


@pytest.mark.asyncio
async def test_cancel_before_open_finalizes_once_without_partial(build_handler):
    handler = build_handler(FakeStream())
    session = StreamSession(11, cancel_requested=True)

    response, usage = await handler._run_stream_response(session)

    assert response == "" and session.status == "canceled"
    assert not handler.agent.requests and len(handler.streamline_messages) == 1
    handler._finalize_current_turn.assert_called_once_with(usage, store_memory=False)
    assert completions(handler) == [{"response": "", "memory_stored": False}]
    assert events(handler)[-1] == AppEvents.STREAM_CANCELED
    assert AppEvents.RESPONSE_COMPLETED not in events(handler)


@pytest.mark.asyncio
@pytest.mark.parametrize("cancel_tool", [False, True])
async def test_tool_continuation_and_cancel_drain_delegate_usage(build_handler, cancel_tool):
    tool = {"id": "fictional-tool", "name": "delegate", "input": {"task": "offline"}}
    first = FakeStream([("working", "working", None)], tools=[tool], label="first")
    final = FakeStream([("done", "done", None)], label="final")
    handler = build_handler(first, final)
    delegated = TokenUsage(input_tokens=11, output_tokens=7, cached_tokens=2)

    async def execute(tools, decision):
        assert tools == [tool] and not decision.discard_assistant
        record_delegated_usage(delegated, 0.25)
        if cancel_tool:
            raise asyncio.CancelledError
        handler._messages_append({"role": "tool", "tool_call_id": tool["id"], "content": "ok"})

    handler.tool_manager.execute_tools_batch.side_effect = execute
    session = StreamSession(12)

    response, usage = await handler._run_stream_response(session)

    assert response == ("working" if cancel_tool else "done")
    assert session.status == ("canceled" if cancel_tool else "completed")
    assert usage.delegated_tokens == 20 and usage.delegated_cost == 0.25
    assert usage.total_input_tokens == (3 if cancel_tool else 6)
    assert handler.agent.record_conversation_usage.call_count == (1 if cancel_tool else 2)
    handler._finalize_current_turn.assert_called_once_with(usage, store_memory=not cancel_tool)
    assert len(completions(handler)) == 1
    assert handler.streamline_messages[1]["_metadata"] == {"fixture_stream": "first"}
    result = handler.streamline_messages[2]
    assert result["tool_call_id"] == tool["id"]
    if cancel_tool:
        assert result["is_error"] and result["content"] == "Canceled before tool completion."
        assert first.close_calls == 1
    else:
        assert handler.streamline_messages[-1]["_metadata"] == {"fixture_stream": "final"}
        assert events(handler).index(AppEvents.UPDATE_TOKEN_USAGE) < events(handler).index(AppEvents.RESPONSE_COMPLETED)
    assert drain_delegated_usage(TokenUsage()) == TokenUsage()


@pytest.mark.asyncio
async def test_transfer_usage_belongs_to_request_agent(build_handler):
    tool = {"id": "transfer-id", "name": "transfer", "input": {"agent": "child"}}
    first = FakeStream([("handoff", "handoff", None)], tools=[tool], label="parent")
    final = FakeStream([("child answer", "child answer", None)], label="child")
    handler = build_handler(first)
    parent = handler.agent
    child = FakeAgent([final], name="child")

    async def transfer(*args):
        handler.agent = child

    handler.tool_manager.execute_tools_batch.side_effect = transfer
    response, _ = await handler._run_stream_response(StreamSession(13))

    assert response == "child answer"
    parent.record_conversation_usage.assert_called_once_with(first.usage)
    child.record_conversation_usage.assert_called_once_with(final.usage)
    assert set(handler._turn_usage_ledger) == {parent, child}
    assert "tool_calls" not in handler.streamline_messages[1]
    assert [message["_metadata"]["fixture_stream"] for message in handler.streamline_messages[1:]] == ["parent", "child"]
    assert len(completions(handler)) == 1


@pytest.mark.asyncio
async def test_deferred_continuation_resets_first_item_and_commits_usage_once(build_handler, monkeypatch):
    waits = []

    async def first_item(awaitable, *, timeout):
        waits.append(timeout)
        return await awaitable

    monkeypatch.setattr(handler_module.asyncio, "wait_for", first_item)
    first = FakeStream([("first", "first", None)], label="first")
    final = FakeStream([("final", "final", None)], label="final")
    handler = build_handler(first, final)
    handler.agent_manager.defered_transfer = "fictional follow-up"
    session = StreamSession(14)

    response, usage = await handler._run_stream_response(session)

    assert response == "final" and session.status == "completed"
    assert waits == [300.0, 300.0] and handler.agent_manager.defered_transfer == ""
    assert "<Post_Transfer_Action_Reminder>fictional follow-up" in handler.agent.requests[1][0][-1]["content"][0]["text"]
    assert usage.total_input_tokens == 6
    assert handler._finalize_current_turn.call_count == 2
    assert handler.agent.record_conversation_usage.call_count == 2
    handler.agent.store_memory_if_available.assert_called_once()
    handler.conversation_manager.store_conversation_turn.assert_called_once()
    assert completions(handler) == [
        {"response": "first", "memory_stored": True},
        {"response": "final", "memory_stored": True},
    ]


@pytest.mark.asyncio
async def test_empty_retries_remain_bounded_with_accumulated_usage(build_handler):
    streams = [FakeStream() for _ in range(MessageHandler.MAX_EMPTY_RESPONSE_RETRIES + 1)]
    handler = build_handler(*streams)

    response, usage = await handler._run_stream_response(StreamSession(15))

    assert response is None and usage.total_input_tokens == 3 * len(streams)
    assert len(handler.agent.requests) == len(streams)
    assert all(enabled for _, enabled in handler.agent.requests)
    assert len(handler._turn_usage_ledger[handler.agent]) == len(streams)
    assert "Max retry limit (5) reached" in handler.timeline[-1][1]["message"]
    handler._finalize_current_turn.assert_not_called()
    handler.hooks.run_after.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("answer", ["final answer", ""])
async def test_tool_guard_discard_and_single_tools_disabled_finalization(build_handler, answer):
    tool = {"id": "call", "name": "fictional-tool", "input": {}}
    first = FakeStream([("working", "working", None)], tools=[tool])
    discarded = FakeStream([("discard me", "discard me", None)], tools=[tool])
    final = FakeStream([(answer, answer, None)])
    handler = build_handler(first, discarded, final)
    handler.agent_manager.defered_transfer = "must not continue after guard"
    session = StreamSession(16)

    response, usage = await handler._run_stream_response(
        session, tool_loop_guard=ToolLoopGuard(max_tool_rounds=1)
    )

    assert response == (answer or None)
    assert session.status == ("completed" if answer else "failed")
    assert [enabled for _, enabled in handler.agent.requests] == [True, True, False]
    assert usage.total_input_tokens == 9
    handler.tool_manager.execute_tools_batch.assert_awaited_once()
    handler._finalize_current_turn.assert_called_once_with(usage, store_memory=bool(answer))
    assert handler.agent.record_conversation_usage.call_count == 3
    assert all(message.get("content") != "discard me" for message in handler.streamline_messages)
    assert all(stream.closed for stream in (first, discarded, final))
    assert len(completions(handler)) == (1 if answer else 0)
    if answer:
        assert handler.agent_manager.defered_transfer == ""
    else:
        assert events(handler)[-1] == AppEvents.ERROR
