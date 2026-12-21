"""Provider-free checks for binary history persistence and early A2A failures."""

from __future__ import annotations

import asyncio
import copy
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

from a2a.server.agent_execution.active_task import ActiveTask, EventConsumer
from a2a.server.agent_execution.context import RequestContext
from a2a.server.context import ServerCallContext
from a2a.server.tasks.task_manager import TaskManager
from a2a.types import (
    Artifact,
    Message,
    Part,
    Role,
    SendMessageRequest,
    Task,
    TaskState,
    TaskStatus,
    TaskStatusUpdateEvent,
)

from AgentCrew.modules.a2a.agent_executor import AgentCrewA2AExecutor
from AgentCrew.modules.a2a.attachment_processor import AttachmentProcessor
from AgentCrew.modules.a2a.session_store import (
    FileSessionStore,
    InMemoryAgentCrewTaskStore,
    InMemorySessionStore,
    RedisSessionStore,
    _decode_history,
    _encode_history,
)
from AgentCrew.modules.agents.tool_result_summary import current_inference_scope
from AgentCrew.modules.memory.base_service import _current_memory_session


class FakeRedis:
    """Keep Redis operations local and record expiry without opening sockets."""

    def __init__(self):
        self.values = {}
        self.expiries = {}

    async def get(self, key):
        return self.values.get(key)

    async def setex(self, key, ttl, value):
        self.values[key] = value
        self.expiries[key] = ttl

    async def delete(self, key):
        self.values.pop(key, None)


class RecordingQueue:
    def __init__(self, fail_initial=False):
        self.events = []
        self.fail_initial = fail_initial

    async def enqueue_event(self, event):
        if self.fail_initial:
            raise OSError("synthetic queue unavailable")
        self.events.append(copy.deepcopy(event))


def attachment_message():
    return {
        "role": "user",
        "content": [
            {"type": "text", "text": "Synthetic attachment check"},
            {
                "type": "file",
                "file_data": b'{"openapi":"3.0.3","info":{"title":"Fixture"}}',
                "file_name": "fixture.json",
                "mime_type": "application/json",
                "metadata": {"fixture": True},
            },
            {"type": "file", "file_data": b"\x00\xff\xfe", "file_name": "raw.bin"},
            {"type": "file", "file_data": b"", "file_name": "empty.bin"},
            {"type": "file", "file_data": "YWJj", "file_name": "literal.txt"},
            {"type": "image_url", "image_url": {"url": "data:image/png;base64,AA=="}},
            {"type": "file_uri", "uri": "file:///synthetic/not-opened"},
            {
                "type": "data",
                "data": {
                    "agentcrew_history_version": 1,
                    "history": [{"content": [{"type": "file", "file_data": "YWJj"}]}],
                    "binary_attachments": [[0, 0]],
                },
            },
        ],
        "_metadata": {"fixture": "preserved"},
    }


class HistoryCodecChecks(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory(prefix="agentcrew-history-")
        self.addCleanup(self.directory.cleanup)
        self.redis = FakeRedis()
        redis_store = RedisSessionStore()
        redis_store._redis = self.redis
        self.stores = [FileSessionStore(self.directory.name), redis_store]

    def read_payload(self, store):
        if isinstance(store, FileSessionStore):
            return json.loads(Path(store._history_path("context", "owner")).read_text())
        return json.loads(self.redis.values[store._hk("context", "owner")])

    def write_payload(self, store, payload):
        raw = json.dumps(payload)
        if isinstance(store, FileSessionStore):
            Path(store._history_path("context", "owner")).write_text(raw)
        else:
            self.redis.values[store._hk("context", "owner")] = raw

    async def test_binary_round_trip_append_and_no_mutation(self):
        for store in self.stores:
            with self.subTest(store=type(store).__name__):
                message = attachment_message()
                original = copy.deepcopy(message)
                await store.append_history("context", message, "owner")
                self.assertEqual(message, original)
                payload = self.read_payload(store)
                self.assertEqual(payload["agentcrew_history_version"], 1)
                self.assertEqual(payload["binary_attachments"], [[0, 1], [0, 2], [0, 3]])
                self.assertEqual(await store.get_history("context", "owner"), [original])
                for number in range(3):
                    await store.append_history("context", {"role": "user", "content": str(number)}, "owner")
                    loaded = await store.get_history("context", "owner")
                    self.assertEqual(loaded[0], original)
                    self.assertEqual(len(loaded), number + 2)
                await store.append_history("context", original, "owner")
                loaded = await store.get_history("context", "owner")
                self.assertEqual(loaded[-1], original)
                self.assertEqual(len(self.read_payload(store)["binary_attachments"]), 6)
                self.assertEqual(await store.get_history("context", "other-owner"), [])
        self.assertEqual(set(self.redis.expiries.values()), {3600})

    async def test_legacy_lists_and_base64_looking_data_stay_literal(self):
        legacy = [{"role": "user", "content": attachment_message()["content"][4:]}]
        legacy.append({"role": "assistant", "content": "YWJj"})
        for store in self.stores:
            with self.subTest(store=type(store).__name__):
                self.write_payload(store, legacy)
                self.assertEqual(await store.get_history("context", "owner"), legacy)
                await store.append_history("context", {"role": "user", "content": "next"}, "owner")
                self.assertIsInstance(self.read_payload(store), list)
                self.assertEqual((await store.get_history("context", "owner"))[:2], legacy)

    async def test_unknown_and_malformed_envelopes_fail_without_rewrite(self):
        valid = _encode_history([attachment_message()])
        corruptions = [
            {**valid, "agentcrew_history_version": 2},
            {**valid, "agentcrew_history_version": True},
            {**valid, "history": {}},
            {**valid, "binary_attachments": []},
            {**valid, "binary_attachments": [[-1, 1]]},
            {**valid, "binary_attachments": [[True, 1]]},
            {**valid, "binary_attachments": [[0, 100]]},
            {**valid, "binary_attachments": [[0, 1], [0, 1]]},
            {**valid, "binary_attachments": [[0, 0]]},
            {**valid, "extra": "unsupported"},
            {"unrecognized": "root"},
        ]
        for value in ("not base64!", "\u2603", 5, "AA===", "AB=="):
            payload = copy.deepcopy(valid)
            payload["history"][0]["content"][1]["file_data"] = value
            corruptions.append(payload)
        for store in self.stores:
            for payload in corruptions:
                with self.subTest(store=type(store).__name__, corruption=corruptions.index(payload)):
                    self.write_payload(store, payload)
                    with self.assertRaises(ValueError):
                        await store.get_history("context", "owner")
                    with self.assertRaises(ValueError):
                        await store.append_history("context", {"role": "user", "content": "next"}, "owner")
                    self.assertEqual(self.read_payload(store), payload)

    async def test_pending_state_and_memory_store_are_unchanged(self):
        for store in self.stores:
            await store.save_pending_tools("task", {"id": "ask"}, [], "owner", "agent")
            pending = await store.get_pending_tools("task", "owner", "agent")
            self.assertEqual(pending["ask_tool_use"], {"id": "ask"})
            self.assertNotIn("agentcrew_history_version", pending)
        memory = InMemorySessionStore()
        message = attachment_message()
        await memory.append_history("context", message)
        self.assertEqual(await memory.get_history("context"), [message])

    def test_encoding_and_decoding_do_not_mutate_their_inputs(self):
        history = [attachment_message()]
        original = copy.deepcopy(history)
        payload = _encode_history(history)
        self.assertEqual(history, original)
        persisted = copy.deepcopy(payload)
        self.assertEqual(_decode_history(payload), original)
        self.assertEqual(payload, persisted)

    async def test_failed_and_successful_preprocessing_remain_persistable(self):
        results = [None, {"type": "text", "text": "Converted fixture"}, {"type": "image_url", "image_url": {"url": "data:image/webp;base64,AA=="}}]
        for store in self.stores:
            for index, result in enumerate(results):
                processor = AttachmentProcessor()
                processor._process_raw_file_item = AsyncMock(return_value=result)
                original = attachment_message()["content"][1]
                message = {"role": "user", "content": [copy.deepcopy(original)]}
                with patch("AgentCrew.modules.a2a.attachment_processor.logger"):
                    processed = await processor.process_attachments(message)
                expected = original if result is None else result
                self.assertEqual(processed["content"], [expected])
                context = f"preprocessed-{index}"
                await store.append_history(context, processed)
                self.assertEqual(await store.get_history(context), [processed])


class TaskOrderingChecks(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.log_patch = patch("AgentCrew.modules.a2a.agent_executor.logger", Mock())
        self.log_patch.start()
        self.addCleanup(self.log_patch.stop)
        self.call_context = ServerCallContext(tenant="fixture-owner")
        self.store = SimpleNamespace(
            get_history=AsyncMock(return_value=[]),
            get_pending_tools=AsyncMock(return_value=None),
            append_history=AsyncMock(),
            clear_pending_tools=AsyncMock(),
        )
        self.agent = SimpleNamespace(name="fixture-agent", format_message=Mock(return_value={"role": "tool", "content": "fixture reply"}))
        self.executor = AgentCrewA2AExecutor(self.agent, self.store)
        self.executor._run_agent_loop = AsyncMock(return_value=None)
        self.executor._process_attachments = AsyncMock(side_effect=lambda message: message)

    def context(self, task=None):
        message = Message(message_id="fixture-message", role=Role.ROLE_USER, parts=[Part(text="fixture reply")])
        return RequestContext(
            call_context=self.call_context,
            request=SendMessageRequest(message=message),
            task_id="fixture-task",
            context_id="fixture-context",
            task=task,
        )

    def existing_task(self):
        return Task(
            id="fixture-task",
            context_id="fixture-context",
            status=TaskStatus(state=TaskState.TASK_STATE_INPUT_REQUIRED),
            artifacts=[Artifact(artifact_id="answer_fixture-task_turn_2", parts=[Part(text="Existing answer")])],
            history=[Message(message_id="earlier", role=Role.ROLE_AGENT, parts=[Part(text="Existing history")])],
        )

    async def consume(self, context, events):
        task_store = InMemoryAgentCrewTaskStore("fixture-agent")
        if context.current_task is not None:
            await task_store.save(context.current_task, self.call_context)
        manager = TaskManager(task_store, self.call_context, context.task_id, context.context_id, context.message)
        active = ActiveTask(self.executor, context.task_id, manager)
        consumer = EventConsumer(active)
        try:
            for event in events:
                await consumer._handle_task_event(event)
            return await task_store.get(context.task_id, self.call_context)
        finally:
            await active.aclose()

    async def test_each_early_failure_is_task_then_failed_and_sdk_accepts(self):
        for target in ("get_history", "get_pending_tools", "preprocess", "append_history"):
            with self.subTest(failure=target):
                failing = self.executor._process_attachments if target == "preprocess" else getattr(self.store, target)
                failing.side_effect = RuntimeError("synthetic early failure")
                context = self.context()
                queue = RecordingQueue()
                await self.executor.execute(context, queue)
                self.assertEqual(len(queue.events), 2)
                self.assertIsInstance(queue.events[0], Task)
                self.assertIsInstance(queue.events[1], TaskStatusUpdateEvent)
                for event in queue.events:
                    identity = event.id if isinstance(event, Task) else event.task_id
                    self.assertEqual(identity, "fixture-task")
                    self.assertEqual(event.context_id, "fixture-context")
                self.assertEqual(queue.events[1].status.state, TaskState.TASK_STATE_FAILED)
                stored = await self.consume(context, queue.events)
                self.assertEqual(stored.status.state, TaskState.TASK_STATE_FAILED)
                failing.side_effect = (lambda message: message) if target == "preprocess" else None
                self.assertEqual(self.executor._cancel_events, {})
                self.assertIsNone(current_inference_scope())
                self.assertIsNone(_current_memory_session.get())
        self.executor._run_agent_loop.assert_not_awaited()

    async def test_raw_attachment_fallback_persists_through_execute(self):
        with tempfile.TemporaryDirectory() as directory:
            store = FileSessionStore(directory)
            self.executor.session_store = store
            original = attachment_message()
            processor = AttachmentProcessor()
            processor._process_raw_file_item = AsyncMock(return_value=None)
            processor._process_file_uri_item = AsyncMock(return_value=None)
            self.executor._process_attachments = processor.process_attachments
            queue = RecordingQueue()
            with (
                patch.object(self.executor, "_convert_message_to_agent", return_value=original),
                patch("AgentCrew.modules.a2a.attachment_processor.logger"),
            ):
                await self.executor.execute(self.context(), queue)
            self.assertEqual(len(queue.events), 1)
            self.assertIsInstance(queue.events[0], Task)
            self.executor._run_agent_loop.assert_awaited_once()
            self.assertEqual(self.executor._run_agent_loop.call_args.args[4], [original])
            self.assertEqual(await store.get_history("fixture-context", "fixture-owner"), [original])

    async def test_existing_task_without_pending_is_not_replaced(self):
        task = self.existing_task()
        original = copy.deepcopy(task)
        context = self.context(task)
        queue = RecordingQueue()
        await self.executor.execute(context, queue)
        self.assertEqual(queue.events, [])
        self.assertEqual(task, original)
        state = self.executor._run_agent_loop.call_args.args[5]
        self.assertEqual(state.artifact_id, "answer_fixture-task")
        self.assertEqual(state.turn, 0)
        self.assertFalse(state.emitted)
        self.assertEqual(state.accumulated_text, "")

    async def test_pending_continuation_retains_snapshot_and_usage(self):
        self.store.get_pending_tools.return_value = {
            "ask_tool_use": {"id": "fixture-ask"},
            "remaining_tools": [],
            "resources": [],
            "delegated_tokens": 12,
            "delegated_cost": 0.25,
        }
        task = self.existing_task()
        original = copy.deepcopy(task)
        queue = RecordingQueue()
        await self.executor.execute(self.context(task), queue)
        self.assertEqual(queue.events, [])
        self.assertEqual(task, original)
        self.executor._process_attachments.assert_not_awaited()
        call = self.executor._run_agent_loop.call_args
        self.assertEqual(call.args[5].artifact_id, "answer_fixture-task_turn_2")
        self.assertEqual(call.kwargs["token_usage"].delegated_tokens, 12)
        self.assertEqual(call.kwargs["token_usage"].delegated_cost, 0.25)

    async def test_existing_task_read_failure_emits_only_valid_failed_status(self):
        task = self.existing_task()
        self.store.get_history.side_effect = RuntimeError("synthetic read failure")
        context = self.context(task)
        queue = RecordingQueue()
        await self.executor.execute(context, queue)
        self.assertEqual(len(queue.events), 1)
        self.assertIsInstance(queue.events[0], TaskStatusUpdateEvent)
        stored = await self.consume(context, queue.events)
        self.assertEqual(stored.status.state, TaskState.TASK_STATE_FAILED)
        self.assertEqual(stored.artifacts, task.artifacts)
        self.assertEqual(stored.history, task.history)

    async def test_initial_enqueue_failure_propagates_without_status(self):
        queue = RecordingQueue(fail_initial=True)
        with self.assertRaisesRegex(OSError, "synthetic queue unavailable"):
            await self.executor.execute(self.context(), queue)
        self.assertEqual(queue.events, [])
        self.store.get_history.assert_not_awaited()
        self.store.get_pending_tools.assert_not_awaited()
        self.assertEqual(self.executor._cancel_events, {})
        self.assertIsNone(current_inference_scope())
        self.assertIsNone(_current_memory_session.get())

    async def test_cancellation_during_initial_storage_does_not_emit_failed(self):
        self.store.get_history.side_effect = asyncio.CancelledError()
        queue = RecordingQueue()
        with self.assertRaises(asyncio.CancelledError):
            await self.executor.execute(self.context(), queue)
        self.assertEqual(len(queue.events), 1)
        self.assertIsInstance(queue.events[0], Task)
        self.assertEqual(self.executor._cancel_events, {})
        self.assertIsNone(current_inference_scope())
        self.assertIsNone(_current_memory_session.get())


if __name__ == "__main__":
    unittest.main()
