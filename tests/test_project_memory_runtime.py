"""Offline project/agent memory runtime regressions with fictional evidence."""

import asyncio
import socket
from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from AgentCrew.modules.agents import agent_runner
from AgentCrew.modules.agents.memory_coordinator import AgentMemoryCoordinator
from AgentCrew.modules.memory.base_service import (
    bind_memory_session,
    reset_memory_session,
)
from AgentCrew.modules.memory.memory_record_builder import BuiltMemoryRecord
from AgentCrew.modules.memory.memory_worker import MemoryWorker
from AgentCrew.modules.memory.sqlite_service import SQLiteMemoryService


@pytest.fixture(autouse=True)
def isolated_runtime(tmp_path, monkeypatch):
    def deny_network(*args, **kwargs):
        raise AssertionError("Network is forbidden in memory runtime tests")

    monkeypatch.setattr(socket.socket, "connect", deny_network)
    monkeypatch.setattr(socket, "create_connection", deny_network)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("MEMORYDB_PATH", str(tmp_path / "unused-memory"))
    monkeypatch.setenv("AGENTCREW_CONFIG_PATH", str(tmp_path / "config.json"))
    monkeypatch.setenv("AGENTCREW_ADAPTIVE_PATH", str(tmp_path / "adaptive.json"))
    monkeypatch.chdir(tmp_path)


@contextmanager
def memory_service(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    service = SQLiteMemoryService(path)
    service._worker.stop()
    try:
        yield service
    finally:
        service.shutdown()


async def store(service, agent, session, text):
    service.store_conversation(text, ["Fictional answer"], agent, session_id=session)
    operation = service._worker._conversation_queue.get_nowait()
    await service._worker._store_conversation_internal(operation)
    service._worker._conversation_queue.task_done()
    record = service._repository.active_session_record(session, agent)
    assert record is not None
    return record


@pytest.mark.parametrize(
    "memory_path,expected",
    [(None, False), ("", False), ("/fictional/project/memory", True)],
)
def test_job_memory_activation(memory_path, expected, monkeypatch):
    from AgentCrew.app import AgentCrewApplication
    from AgentCrew.setup import ApplicationSetup

    observed = []
    monkeypatch.setattr(
        ApplicationSetup,
        "resolve_runtime_model",
        lambda *args: SimpleNamespace(provider="fake"),
    )

    def setup_services(self, runtime, **kwargs):
        observed.append(kwargs["need_memory"])
        raise RuntimeError("offline setup boundary")

    monkeypatch.setattr(ApplicationSetup, "setup_services", setup_services)
    with pytest.raises(RuntimeError, match="offline setup boundary"):
        AgentCrewApplication(False).run_job("Fictional task", memory_path=memory_path)
    assert observed == [expected]


@pytest.mark.asyncio
@pytest.mark.parametrize("session", ["shared", ""])
async def test_real_sqlite_worker_agent_and_project_isolation(tmp_path, session):
    with (
        memory_service(tmp_path / "project-a" / "memory.db") as first,
        memory_service(tmp_path / "project-b" / "memory.db") as second,
    ):
        first.session_id = "unrelated-interactive-default"
        second.session_id = "unrelated-interactive-default"
        seen = []

        async def extract(operation, previous):
            seen.append((operation["agent_name"], previous))
            text = operation["user_message"]
            return BuiltMemoryRecord(
                {},
                f"<MEMORY><HEAD>{text}</HEAD><SUMMARY>{text}</SUMMARY></MEMORY>",
                text,
                1796600000.0,
            )

        first._worker._builder.build = AsyncMock(side_effect=extract)
        second._worker._builder.build = AsyncMock(side_effect=extract)
        first._worker._consolidate_related_memories = AsyncMock()
        second._worker._consolidate_related_memories = AsyncMock()
        alpha = await store(first, "Alpha", session, "Fictional alpha sapphire")
        beta = await store(first, "Beta", session, "Fictional beta amber")
        project_beta = await store(second, "Alpha", session, "Fictional project b onyx")
        await store(first, "Alpha", session, "Fictional alpha revised")
        assert seen[:3] == [("Alpha", ""), ("Beta", ""), ("Alpha", "")]
        assert seen[3] == ("Alpha", alpha.document)
        assert first._worker._store_count_by_session == {
            ("Alpha", session): 2,
            ("Beta", session): 1,
        }
        assert first._worker._consolidate_related_memories.await_count == 2
        assert second._worker._consolidate_related_memories.await_count == 1
        first.clear_conversation_context()
        first.load_conversation_context(session, "Beta")
        first.load_conversation_context(session, "Alpha")
        assert (
            first._worker.current_conversation_context[("Beta", session)]
            == beta.document
        )
        assert (
            "alpha revised"
            in first._worker.current_conversation_context[("Alpha", session)]
        )
        assert (
            first._repository.get_record(project_beta.id, "Alpha").document
            != project_beta.document
        )
        assert second._repository.get_record(beta.id, "Beta") is None
        assert first.list_memory_headers(agent_name="Beta")[0].startswith(beta.header)
        retrieved = first.retrieve_memory("amber", agent_name="Beta")
        assert "beta amber" in retrieved and "alpha" not in retrieved
        assert "beta amber" not in second.retrieve_memory("amber", agent_name="Beta")
        token = bind_memory_session(session)
        try:
            if session:
                assert first.list_memory_headers(agent_name="Beta") == []
        finally:
            reset_memory_session(token)
        result = first.forget_ids([beta.id], "Alpha")
        assert result["count"] == 0
        assert first._repository.get_record(beta.id, "Beta") is not None
        result = first.forget_ids([beta.id], "Beta")
        assert result["count"] == 1
        assert ("Beta", session) not in first._worker.current_conversation_context
        assert ("Alpha", session) in first._worker.current_conversation_context
        assert second._repository.get_record(project_beta.id, "Alpha") is not None
        first.delete_by_conversation_id(session)
        assert not first._worker.current_conversation_context
        assert not first._worker._store_count_by_session


@pytest.mark.asyncio
@pytest.mark.parametrize("session", ["shared", ""])
async def test_consolidation_context_is_agent_and_session_scoped(session):
    persistence = SimpleNamespace(
        consolidation_candidates=lambda *args: [
            {"id": "old", "document": "Fictional old"}
        ],
        apply_consolidation=lambda *args: None,
    )
    worker = MemoryWorker(persistence=persistence)
    worker.current_conversation_context[("Alpha", session)] = "Fictional alpha"
    merged = "<MEMORY><HEAD>Fictional beta merged</HEAD><RESOURCES /></MEMORY>"
    worker._merge_with_candidates = AsyncMock(return_value=(merged, []))
    built = BuiltMemoryRecord({}, "Fictional beta", None, 1796600000.0)
    await worker._consolidate_related_memories(
        {"agent_name": "Beta", "session_id": session}, built, "beta-id"
    )
    assert worker.current_conversation_context == {
        ("Alpha", session): "Fictional alpha",
        ("Beta", session): merged,
    }


@pytest.mark.asyncio
async def test_runner_sessions_are_concurrent_nested_and_task_local(
    tmp_path, monkeypatch
):
    with memory_service(tmp_path / "project" / "memory.db") as service:
        service.session_id = "interactive-default"
        observed = []

        async def fake_loop(agent, history, **kwargs):
            current = service.session_id
            await asyncio.sleep(0)
            assert service.session_id == current
            assert (
                service._memory_query(
                    "fictional", None, None, agent.name
                ).current_session_id
                == current
            )
            coordinator = AgentMemoryCoordinator(agent)
            coordinator.store_memory_if_available(
                "Fictional task", [], "Fictional result"
            )
            operation = service._worker._conversation_queue.get_nowait()
            service._worker._conversation_queue.task_done()
            assert operation["session_id"] == current
            assert operation["agent_name"] == agent.name
            observed.append((agent.name, current))
            if agent.name == "Parent":
                await agent_runner.run_agent_loop(
                    SimpleNamespace(name="Child", services={"memory": service}), []
                )
                assert service.session_id == current
            return "done", None

        monkeypatch.setattr(agent_runner, "_run_agent_loop", fake_loop)
        parent_token = bind_memory_session("explicit-a2a-context")
        try:
            await asyncio.gather(
                *(
                    agent_runner.run_agent_loop(
                        SimpleNamespace(name=name, services={"memory": service}), []
                    )
                    for name in ("Parent", "Sibling")
                )
            )
            assert service.session_id == "explicit-a2a-context"
        finally:
            reset_memory_session(parent_token)
        assert len({session for _, session in observed}) == 3
        assert service.session_id == "interactive-default"
        assert service._session_id == "interactive-default"


@pytest.mark.asyncio
async def test_runner_memory_session_resets_on_error(tmp_path, monkeypatch):
    with memory_service(tmp_path / "memory.db") as service:
        service.session_id = "default"

        async def fail(*args, **kwargs):
            assert service.session_id == "explicit-native-scope"
            raise RuntimeError("fictional failure")

        monkeypatch.setattr(agent_runner, "_run_agent_loop", fail)
        with pytest.raises(RuntimeError, match="fictional failure"):
            await agent_runner.run_agent_loop(
                SimpleNamespace(), [], scope_id="explicit-native-scope"
            )
        assert service.session_id == "default"


@pytest.mark.asyncio
async def test_a2a_preserves_explicit_context_without_owner_identity(
    tmp_path, monkeypatch
):
    from AgentCrew.modules.a2a.agent_executor import AgentCrewA2AExecutor

    with memory_service(tmp_path / "memory.db") as service:
        executor = AgentCrewA2AExecutor(
            SimpleNamespace(name="Alpha"),
            SimpleNamespace(
                get_history=AsyncMock(return_value=[]),
                get_pending_tools=AsyncMock(return_value=None),
            ),
        )
        executor._convert_message_to_agent = lambda context: None
        observed = []

        async def run(*args):
            observed.append(service.session_id)

        executor._run_agent_loop = run
        context = SimpleNamespace(
            task_id="fictional-task", context_id="explicit-context", call_context=None
        )
        await executor.execute(context, SimpleNamespace(enqueue_event=AsyncMock()))
        assert observed == ["explicit-context"]
        assert service.session_id == ""
