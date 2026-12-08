"""Offline explicit-ID lifecycle checks using fictional temporary SQLite only."""

from __future__ import annotations

import json
import socket
from dataclasses import replace
from datetime import date
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest

from AgentCrew.modules.memory.action_trace import ActionEvent, ActionTrace
from AgentCrew.modules.memory.base_service import BaseMemoryService
from AgentCrew.modules.memory.chroma_service import ChromaMemoryService
from AgentCrew.modules.memory.memory_worker import MemoryWorker
from AgentCrew.modules.memory.provenance import MAX_MEMORY_FAMILY_SCAN_RECORDS
from AgentCrew.modules.memory.sqlite_repository import (
    SQLiteMemoryError,
    SQLiteMemoryRepository,
)
from AgentCrew.modules.memory.sqlite_service import SQLiteMemoryService
from AgentCrew.modules.memory.tool import (
    MemoryToolContext,
    get_memory_retrieve_tool_handler,
)
from AgentCrew.modules.memory.types import MemoryQuery, MemoryRecord

AGENT = "FictionAgent"
STAMP = 1767312000


def record(key, session="previous", **kwargs):
    document = (
        f"<MEMORY><HEAD>Fiction widget {key}</HEAD>"
        f"<CONVERSATION_NOTES><NOTE>Original detail {key}</NOTE>"
        "</CONVERSATION_NOTES></MEMORY>"
    )
    return MemoryRecord(key, AGENT, session, document, STAMP, STAMP, **kwargs)


def query(*ids, **kwargs):
    return MemoryQuery(
        "unrelated lexical terms", AGENT, "current", memory_ids=ids, **kwargs
    )


def trace(label):
    event = ActionEvent(
        action_id=f"action-{label}",
        event_index=0,
        batch=1,
        ordinal=0,
        agent_name=AGENT,
        kind="tool",
        tool_name="fictional_tool",
        tool_call_id=f"call-{label}",
        status="succeeded",
        started_at=1.0,
        completed_at=2.0,
        duration_ms=1000.0,
        result_summary=f"summary-{label}",
        summary_provenance="model_reported",
        summary_availability="ready",
    )
    return ActionTrace(f"turn-{label}", f"job:{label}", AGENT, 1.0, 2.0, (event,), 1, 1)


@pytest.fixture(autouse=True)
def offline(monkeypatch, tmp_path):
    def deny(*args, **kwargs):
        raise AssertionError("Network is not allowed in lifecycle verification")

    monkeypatch.setattr(socket, "create_connection", deny)
    monkeypatch.setattr(socket, "getaddrinfo", deny)
    monkeypatch.setattr(socket.socket, "connect", deny)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("MEMORYDB_PATH", str(tmp_path / "memory"))
    monkeypatch.setenv("AGENTCREW_PERSISTENCE_DIR", str(tmp_path / "persistents"))
    monkeypatch.setattr(MemoryWorker, "start", lambda self: None)


@pytest.fixture
def service(tmp_path):
    value = SQLiteMemoryService(tmp_path / "fiction.sqlite3")
    value.session_id = "current"
    yield value
    value.shutdown()


def consolidate(service, parent_session="parent-session", root_session=None):
    repo = service._repository
    repo.upsert_record(record("source"))
    repo.upsert_record(record("parent", parent_session))
    repo.apply_consolidation("parent", AGENT, None, ["source"])
    if root_session is not None:
        repo.upsert_record(record("root", root_session))
        repo.apply_consolidation("root", AGENT, None, ["parent"])
    return repo


def test_discover_consolidate_hydrate_original(service):
    repo = service._repository
    original = record("source")
    repo.upsert_record(original)
    discovery = service.search_structured(
        MemoryQuery("Fiction widget", AGENT, "current")
    )
    assert [hit.memory_id for hit in discovery.hits] == ["source"]
    before = service.select_memories(query("source"), "full")[0]
    repo.upsert_record(record("parent", "other"))
    repo.apply_consolidation("parent", AGENT, None, ["source"])
    after = service.select_memories(query("source"), "full")[0]
    assert after.availability == "available"
    assert after.document == original.document
    assert after.hit.memory_id == "source"
    assert after.hit.citation == before.hit.citation
    assert after.lifecycle == "superseded"
    assert after.superseded_by == after.consolidated_memory_id == "parent"
    assert "Original detail parent" not in after.document
    assert (
        service.select_memories(query("parent"), "full")[0].document != after.document
    )


def test_discovery_still_excludes_superseded_and_current(service):
    repo = consolidate(service, parent_session="current")
    repo.upsert_record(record("independent", "other"))
    hits = service.search_structured(
        MemoryQuery("Fiction widget", AGENT, "current")
    ).hits
    assert [hit.memory_id for hit in hits] == ["independent"]
    assert not repo.candidates(query("source"), (), "").candidates
    assert not repo.candidates(query("parent"), (), "").candidates


@pytest.mark.parametrize("detail", ["summary", "evidence", "full"])
@pytest.mark.asyncio
async def test_current_replacement_flags_and_mode_boundaries(service, detail):
    consolidate(service, parent_session="current")
    handler = get_memory_retrieve_tool_handler(MemoryToolContext(AGENT, service))
    output = await handler(
        query="unrelated lexical terms", memory_ids=["source"], detail=detail
    )
    assert '"lifecycle": "superseded"' in output
    assert '"superseded_by": "parent"' in output
    assert '"superseded_by_current_session": true' in output
    assert '"replacement_content_availability": "current_session_excluded"' in output
    assert '"consolidated_record_availability": "current_session_excluded"' in output
    assert "Use the current conversation" in output
    assert "Original detail parent" not in output
    assert ("Record: <MEMORY>" in output) == (detail == "full")
    assert ("ActionTrace:" in output) == (detail != "summary")
    assert "memory:parent#" not in output


@pytest.mark.parametrize(
    "parent_current,root_current", [(True, False), (False, True), (False, False)]
)
def test_multi_hop_flags_are_independent(service, parent_current, root_current):
    consolidate(
        service,
        "current" if parent_current else "intermediate-session",
        "current" if root_current else "final-session",
    )
    item = service.select_memories(query("source"), "full")[0]
    assert item.superseded_by == "parent"
    assert item.consolidated_memory_id == "root"
    assert item.superseded_by_current_session is parent_current
    assert item.consolidated_memory_current_session is root_current
    assert item.replacement_content_availability == (
        "current_session_excluded" if parent_current else "not_requested"
    )
    assert item.consolidated_record_availability == (
        "current_session_excluded" if root_current else "not_requested"
    )
    assert "Original detail source" in item.document
    assert "Original detail root" not in item.document


@pytest.mark.parametrize("superseded", [False, True])
@pytest.mark.parametrize("detail", ["summary", "evidence", "full"])
def test_current_source_content_excluded(service, superseded, detail):
    repo = service._repository
    repo.upsert_record(record("current-source", "current"))
    if superseded:
        repo.upsert_record(record("parent", "other"))
        repo.apply_consolidation("parent", AGENT, None, ["current-source"])
    item = service.select_memories(query("current-source"), detail)[0]
    assert item.availability == "current_session_excluded"
    assert item.hit is item.document is item.action_trace is None


@pytest.mark.parametrize(
    "damage",
    ["missing", "deleted", "wrong-agent", "cycle", "conflict", "cross-agent-parent"],
)
def test_invalid_families_are_private_and_fail_closed(service, damage):
    repo = consolidate(service)
    if damage == "missing":
        repo.delete_record("parent", AGENT)
    elif damage == "deleted":
        with repo._transaction(write=True) as connection:
            connection.execute(
                "UPDATE memory_record SET status='deleted' WHERE id='parent'"
            )
    elif damage == "wrong-agent":
        repo.upsert_record(replace(record("private"), agent_name="OtherAgent"))
    elif damage == "cycle":
        with repo._transaction(write=True) as connection:
            connection.execute(
                "UPDATE memory_record SET status='superseded',superseded_by='source' WHERE id='parent'"
            )
    elif damage == "conflict":
        repo.upsert_record(
            record(
                "other-parent",
                metadata={
                    "provenance_version": 1,
                    "consolidated_from_json": '["source"]',
                },
            )
        )
    else:
        repo.upsert_record(replace(record("private-parent"), agent_name="OtherAgent"))
        with repo._transaction(write=True) as connection:
            connection.execute(
                "UPDATE memory_record SET superseded_by='private-parent' WHERE id='source'"
            )
    selected = "private" if damage == "wrong-agent" else "source"
    item = service.select_memories(query(selected), "full")[0]
    assert item.availability == "unavailable"
    assert (
        item.hit
        is item.document
        is item.superseded_by
        is item.consolidated_memory_id
        is None
    )
    missing = service.select_memories(query("nonexistent"), "full")[0]
    assert replace(item, memory_id="nonexistent") == missing


@pytest.mark.parametrize("seed", ["source", "parent"])
def test_forgetting_does_not_resurrect_historical_copies(service, seed):
    consolidate(service)
    assert service.forget_ids([seed], AGENT)["count"] == 2
    assert all(
        item.availability == "unavailable"
        for item in service.select_memories(query("source", "parent"), "full")
    )


@pytest.mark.parametrize(
    "filters",
    [
        {"from_date": date(2026, 1, 3)},
        {"to_date": date(2026, 1, 1)},
        {"as_of": 5},
    ],
)
def test_source_date_and_validity_scope(service, filters):
    repo = consolidate(service)
    source = repo.get_record("source", AGENT)
    repo.upsert_record(replace(source, valid_from=10, valid_to=20))
    item = service.select_memories(query("source", **filters), "full")[0]
    assert item.availability == "source_scope_excluded"
    assert item.document is item.hit is None
    assert service.select_memories(query("source", as_of=15), "full")[0].document


@pytest.mark.asyncio
async def test_mixed_selection_reports_every_id_without_reranking(service, monkeypatch):
    consolidate(service, parent_session="current")
    service.llm_service = SimpleNamespace(
        process_message=AsyncMock(side_effect=AssertionError("LLM"))
    )
    monkeypatch.setenv("MEMORY_RERANK_ENABLED", "true")
    handler = get_memory_retrieve_tool_handler(MemoryToolContext(AGENT, service))
    with patch.object(
        service, "search_structured", side_effect=AssertionError("search")
    ):
        output = await handler(
            query="entirely unrelated query",
            detail="full",
            limit=3,
            memory_ids=["source", "parent", "nonexistent", "beyond-limit"],
        )
    for key in ["source", "parent", "nonexistent", "beyond-limit"]:
        assert f"Memory ID: {key}" in output
    assert "Availability: current_session_excluded" in output
    assert "Availability: unavailable" in output
    assert "Availability: limit_exceeded" in output
    assert "Try broader phrases" not in output
    service.llm_service.process_message.assert_not_called()


def test_trace_summaries_are_source_only(service):
    repo = service._repository
    repo.persist_turn(record("source"), "op-source", trace("historical-source"))
    repo.persist_turn(
        record("parent", "current"), "op-parent", trace("protected-current")
    )
    repo.apply_consolidation("parent", AGENT, None, ["source"])
    item = service.select_memories(query("source"), "full")[0]
    encoded = json.dumps(item.action_trace)
    assert "summary-historical-source" in encoded
    assert "protected-current" not in encoded
    assert {episode["memory_id"] for episode in item.action_trace["episodes"]} == {
        "source"
    }
    assert len(repo.get_action_traces(["source"], AGENT)["source"]["episodes"]) == 2


def test_trace_failure_does_not_discard_document(service):
    service._repository.upsert_record(record("source"))
    with patch.object(
        service._repository,
        "_read_action_traces",
        side_effect=SQLiteMemoryError("fictional"),
    ):
        item = service.select_memories(query("source"), "full")[0]
    assert item.document == record("source").document
    assert item.action_trace["availability"] == "unavailable"


def test_selection_is_readonly_and_snapshot_consistent(service):
    repo = consolidate(service)
    original = repo._family_snapshot
    writer = SQLiteMemoryRepository(repo.path)
    connections = []

    def concurrent_write(connection, agent):
        assert connection.execute("PRAGMA query_only").fetchone()[0] == 1
        connections.append(connection)
        index = original(connection, agent)
        writer.delete_memory_families(agent_name=AGENT, memory_ids=["parent"])
        return index

    with patch.object(repo, "_family_snapshot", side_effect=concurrent_write):
        item = service.select_memories(query("source"), "full")[0]
    assert len(connections) == 1
    assert item.document == record("source").document
    assert item.superseded_by == "parent"
    assert (
        service.select_memories(query("source"), "full")[0].availability
        == "unavailable"
    )


def test_family_scan_is_bounded(service, monkeypatch):
    repo = consolidate(service)
    assert MAX_MEMORY_FAMILY_SCAN_RECORDS > 1
    monkeypatch.setattr(
        "AgentCrew.modules.memory.provenance.MAX_MEMORY_FAMILY_SCAN_RECORDS", 1
    )
    assert (
        service.select_memories(query("source"), "full")[0].availability
        == "unavailable"
    )
    assert repo.get_record("source", AGENT).document == record("source").document


@pytest.mark.parametrize("detail", ["summary", "evidence", "full"])
def test_historical_resources_stay_source_scoped(service, detail):
    repo = service._repository
    for key, session in [("source", "previous"), ("parent", "current")]:
        source = record(key, session)
        document = source.document.replace(
            "</MEMORY>",
            f'<RESOURCES><RESOURCE uri="https://example.invalid/{key}" '
            f'name="{key}"/></RESOURCES></MEMORY>',
        )
        repo.upsert_record(replace(source, document=document))
    repo.apply_consolidation("parent", AGENT, None, ["source"])
    with patch.object(
        repo, "_read_action_traces", wraps=repo._read_action_traces
    ) as hydrate:
        item = service.select_memories(query("source"), detail)[0]
    assert [entry.uri for entry in item.hit.resources] == (
        [] if detail == "summary" else ["https://example.invalid/source"]
    )
    assert hydrate.call_count == (0 if detail == "summary" else 1)
    assert "https://example.invalid/parent" not in (item.document or "")


@pytest.mark.parametrize("key", ["opaque:#canonical-id", " memory:literal#source "])
def test_canonical_ids_are_opaque_and_citations_are_not_selectors(service, key):
    service._repository.upsert_record(record(key))
    item = service.select_memories(query(key), "full")[0]
    assert item.memory_id == item.hit.memory_id == key
    assert item.document == record(key).document
    assert (
        service.select_memories(query(item.hit.citation), "full")[0].availability
        == "unavailable"
    )


def test_source_without_units_can_still_be_hydrated(service):
    repo = service._repository
    repo.upsert_record(record("source"))
    with repo._transaction(write=True) as connection:
        connection.execute("DELETE FROM retrieval_unit WHERE memory_id='source'")
    item = service.select_memories(query("source"), "full")[0]
    assert item.document == record("source").document
    assert item.hit.citation.startswith("memory:source#")


@pytest.mark.asyncio
async def test_optional_capability_preserves_chroma_active_lookup(service):
    from verification.memory.verify_lossless_consolidation import OfflineCollection

    legacy = ChromaMemoryService.__new__(ChromaMemoryService)
    collection = OfflineCollection()
    collection.rows["legacy-source"] = {
        "document": "Fictional legacy full content",
        "metadata": {"agent": AGENT, "session_id": "previous", "date": STAMP},
        "embedding": [],
    }
    legacy._initialize_collection = lambda: collection
    legacy._worker = SimpleNamespace(stop=lambda: None)
    legacy.session_id = "current"
    assert legacy.select_memories(query("legacy-source"), "full") is None
    assert legacy.select_memories.__func__ is BaseMemoryService.select_memories
    handler = get_memory_retrieve_tool_handler(MemoryToolContext(AGENT, legacy))
    result = await handler(
        query="Fictional legacy", memory_ids=["legacy-source"], detail="full"
    )
    assert "Fictional legacy full content" in result
    assert "Memory ID: legacy-source" in result
