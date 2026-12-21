"""Default SQLite/FTS5 memory backend, including derived memopad collection."""

from __future__ import annotations

import os
import uuid
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import TYPE_CHECKING, Any

from loguru import logger

from . import provenance
from .action_trace import ActionTrace, ActionTraceCollector
from .base_service import BaseMemoryService
from .memory_record_builder import BuiltMemoryRecord, build_consolidation_query
from .memory_worker import MemoryWorker
from .retrieval import MemorySearchCoordinator, _words, format_search_result
from .sqlite_repository import SQLiteMemoryRepository
from .types import MemoryQuery, MemoryRecord, MemorySearchResult, MemorySelection

if TYPE_CHECKING:
    from AgentCrew.modules.llm.base import BaseLLMService

SQLITE_MEMORY_WORKER_THREAD_NAME = "SQLiteMemoryWorker"
FORGET_TOPIC_MATCH_LIMIT = 100
CONSOLIDATION_CANDIDATE_LIMIT = 5
CONSOLIDATION_MIN_OVERLAP = 0.35


def fts_or_expression(text: str, max_tokens: int = 12) -> str:
    """Quote lexical tokens for a bounded OR FTS5 match expression."""
    tokens = []
    for token in text.split():
        if token.strip():
            tokens.append('"' + token.strip().replace('"', '""') + '"')
        if len(tokens) >= max_tokens:
            break
    return " OR ".join(tokens)


class SQLiteMemoryPersistence:
    """SQLite storage adapter: canonical writes and lexical candidates (MEM-502/507)."""

    def __init__(self, repository: SQLiteMemoryRepository):
        self._repository = repository

    def readiness_error(self) -> str | None:
        return None

    def _record_id(self, operation_data: dict[str, Any]) -> str:
        return f"{operation_data['session_id']}_{operation_data['agent_name']}"

    def persist(self, operation_data: dict[str, Any], built: BuiltMemoryRecord) -> str:
        memory_record = MemoryRecord(
            id=self._record_id(operation_data),
            agent_name=operation_data["agent_name"],
            session_id=operation_data["session_id"],
            document=built.document,
            created_at=built.timestamp,
            updated_at=built.timestamp,
            metadata={
                "timestamp": operation_data.get("timestamp"),
                "cwd": operation_data.get("cwd"),
            },
            cwd=operation_data.get("cwd"),
            header=built.header,
        )
        memory_id = self._repository.persist_turn(
            memory_record,
            operation_data["operation_id"],
            operation_data.get("action_trace"),
        )
        try:
            candidates = getattr(built, "memopad_candidates", ())
            if candidates:
                from .project_identity import resolve_project_identity

                project = resolve_project_identity(
                    operation_data.get("cwd") or os.getcwd()
                )
                self._repository.collect_memopad(
                    memory_id,
                    operation_data["agent_name"],
                    project,
                    list(candidates),
                )
        except Exception:
            logger.warning(
                "Memopad projection failed (non-fatal; canonical memory stored)"
            )
        return memory_id

    def consolidation_candidates(
        self,
        operation_data: dict[str, Any],
        built: BuiltMemoryRecord,
        memory_id: str,
    ) -> list[dict[str, Any]]:
        query_text = build_consolidation_query(built.memory_data)
        expression = fts_or_expression(query_text)
        candidates = self._repository.consolidation_candidates(
            memory_id,
            operation_data["agent_name"],
            expression,
            CONSOLIDATION_CANDIDATE_LIMIT,
        )
        query_words = _words(query_text)
        if not query_words:
            return []
        gated = []
        for candidate in candidates:
            if candidate.get("source") == "exact":
                gated.append(candidate)
                continue
            evidence_words = _words(
                f"{candidate.get('header') or ''} {candidate.get('evidence') or ''}"
            )
            overlap = len(query_words & evidence_words) / len(query_words)
            if overlap >= CONSOLIDATION_MIN_OVERLAP:
                gated.append(candidate)
        return gated[:CONSOLIDATION_CANDIDATE_LIMIT]

    def apply_consolidation(
        self,
        operation_data: dict[str, Any],
        built: BuiltMemoryRecord,
        memory_id: str,
        merged_document: str | None,
        ids_to_supersede: list[str],
    ):
        self._repository.apply_consolidation(
            memory_id, operation_data["agent_name"], merged_document, ids_to_supersede
        )


class SQLiteMemoryService(BaseMemoryService):
    """SQLite/FTS5 memory service fulfilling the full BaseMemoryService contract."""

    supports_action_trace = True

    def __init__(
        self,
        db_path: str | Path,
        llm_service: BaseLLMService | None = None,
    ):
        self.db_path = Path(db_path)
        self.llm_service = llm_service
        self._repository = SQLiteMemoryRepository(self.db_path)
        self._coordinator = MemorySearchCoordinator(self._repository)
        self._persistence = SQLiteMemoryPersistence(self._repository)
        self._worker: MemoryWorker = MemoryWorker(
            llm_service=self.llm_service,
            persistence=self._persistence,
            thread_name=SQLITE_MEMORY_WORKER_THREAD_NAME,
        )
        self._worker.start()
        self.action_trace_collector: ActionTraceCollector | None = None
        self.trace_storage_receipts: dict[str, dict[str, str]] = {}

    def enable_action_trace(self, hooks: Any) -> None:
        """Application-owned SQLite-only wiring; construction alone registers nothing."""
        from AgentCrew.modules.agents import tool_result_summary
        from AgentCrew.modules.tools import parallel_executor

        if self.action_trace_collector is not None:
            return
        if tool_result_summary._trace_collector is not None:
            raise RuntimeError("ActionTrace already belongs to another memory service")
        collector = ActionTraceCollector(hooks)
        collector.register()
        self.action_trace_collector = collector
        tool_result_summary._trace_collector = collector
        parallel_executor._trace_collector = collector

    def store_conversation(
        self,
        user_message: str,
        assistant_messages: list[str],
        agent_name: str = "None",
        session_id: str | None = None,
        *,
        action_trace: ActionTrace | None = None,
    ) -> list[str]:
        from .resources import snapshot_resources

        collector = getattr(self, "action_trace_collector", None)
        if action_trace is None and collector is not None:
            collector.complete(agent_name)
            action_trace = collector.snapshot(agent_name)
        operation_id = str(uuid.uuid4())
        operation_data = {
            "type": "store_conversation",
            "resources": snapshot_resources(),
            "operation_id": operation_id,
            "user_message": user_message,
            "assistant_messages": assistant_messages,
            "agent_name": agent_name,
            "session_id": self.session_id if session_id is None else session_id,
            "timestamp": datetime.now(UTC).isoformat(),
            "cwd": os.getcwd(),
        }
        receipt = {"operation_id": operation_id, "status": "queued"}
        if action_trace is not None:
            operation_data["action_trace"] = action_trace
            operation_data["storage_receipt"] = receipt
            if len(self.trace_storage_receipts) >= 32:
                del self.trace_storage_receipts[next(iter(self.trace_storage_receipts))]
            self.trace_storage_receipts[action_trace.turn_id] = receipt
        if self._worker.queue_store(operation_data):
            return [operation_id]
        receipt["status"] = "queue_rejected"
        return []

    def get_action_traces(
        self, memory_ids: list[str], agent_name: str = "None"
    ) -> dict[str, dict]:
        return self._repository.get_action_traces(memory_ids, agent_name)

    def get_memopad_stats(
        self, agent_name: str | None = None, project_key: str | None = None
    ) -> dict[str, Any]:
        """Local read-only inspection, never part of retrieval or context injection."""
        return self._repository.memopad_stats(agent_name, project_key)

    def clear_conversation_context(self):
        self._worker.clear_context()

    def load_conversation_context(self, session_id: str, agent_name: str = "None"):
        record = self._repository.active_session_record(session_id, agent_name)
        if record is not None:
            self._worker.current_conversation_context[(agent_name, session_id)] = (
                record.document
            )

    def _memory_query(
        self,
        keywords: str,
        from_date: int | None,
        to_date: int | None,
        agent_name: str,
    ) -> MemoryQuery:
        parsed_from = (
            datetime.fromtimestamp(from_date, tz=UTC).date() if from_date else None
        )
        parsed_to = datetime.fromtimestamp(to_date, tz=UTC).date() if to_date else None
        return MemoryQuery(
            query=keywords,
            agent_name=agent_name,
            current_session_id=self.session_id or "unsessioned",
            from_date=parsed_from,
            to_date=parsed_to,
        )

    def retrieve_memory(
        self,
        keywords: str,
        from_date: int | None = None,
        to_date: int | None = None,
        agent_name: str = "None",
    ) -> str:
        result = self._coordinator.search(
            self._memory_query(keywords, from_date, to_date, agent_name)
        )
        if not result.hits:
            return "No relevant memories found."
        return format_search_result(result)

    def search_structured(self, query: MemoryQuery) -> MemorySearchResult:
        return self._coordinator.search(query)

    def select_memories(
        self, query: MemoryQuery, detail: str
    ) -> tuple[MemorySelection, ...]:
        """Read explicitly selected historical sources without substituting roots."""
        return self._repository.select_memories(query, detail)

    def get_memory_documents(
        self,
        memory_ids: list[str],
        agent_name: str = "None",
    ) -> dict[str, str]:
        """Expand already-selected hits directly; search remains the eligibility gate."""
        return self._repository.get_memory_documents(memory_ids, agent_name)

    def list_memory_headers(
        self,
        from_date: int | None = None,
        to_date: int | None = None,
        agent_name: str = "None",
    ) -> list[str]:
        exclude = self.session_id if self.session_id.strip() else None
        return self._repository.list_headers(
            agent_name, exclude, from_ts=from_date, to_ts=to_date
        )

    def cleanup_old_memories(self, months: int = 1) -> int:
        cutoff = datetime.now(UTC) - timedelta(days=30 * months)
        removed = self._repository.delete_memory_families(cutoff_ts=cutoff.timestamp())
        if removed:
            self.clear_conversation_context()
        logger.info(
            f"SQLite retention removed {removed} memories older than {months} month(s)"
        )
        return removed

    def get_agent_memory_corpus(
        self,
        agent_name: str,
        max_items: int = 100,
        exclude_session_id: str | None = None,
    ) -> list[dict[str, Any]]:
        if not agent_name.strip() or max_items <= 0:
            return []
        exclude = exclude_session_id or self.session_id or None
        records = self._repository.agent_records(agent_name, max_items, exclude)
        corpus = []
        for record in records:
            corpus.append(
                {
                    "id": record.id,
                    "document": record.document,
                    "metadata": {
                        "date": record.created_at,
                        "timestamp": record.metadata.get("timestamp"),
                        "session_id": record.session_id,
                        "agent": record.agent_name,
                        "type": "conversation",
                        "cwd": record.cwd,
                        "header": record.header,
                        "evolved_at": record.evolved_at,
                    },
                }
            )
        return corpus

    def mark_memories_evolved(
        self,
        memory_ids: list[str],
        agent_name: str,
    ) -> int:
        marked = self._repository.mark_active_roots_evolved(
            memory_ids, agent_name, datetime.now(UTC).isoformat()
        )
        logger.info(
            f"Marked {marked}/{len(memory_ids)} memories as evolved for {agent_name}"
        )
        return marked

    def forget_topic(
        self,
        topic: str,
        from_date: int | None = None,
        to_date: int | None = None,
        agent_name: str = "None",
    ) -> dict[str, Any]:
        try:
            removed = self._repository.delete_memory_families(
                fts_expression=fts_or_expression(topic),
                agent_name=agent_name,
                from_ts=from_date,
                to_ts=to_date,
                topic_seed_limit=FORGET_TOPIC_MATCH_LIMIT,
            )
            if removed == 0:
                return {
                    "success": False,
                    "message": f"No memories found related to '{topic}'",
                    "count": 0,
                }
            self._worker.clear_context(agent_name=agent_name)
            return {
                "success": True,
                "message": f"Successfully removed {removed} memory chunks related to '{topic}'",
                "count": removed,
            }
        except Exception as e:
            return {
                "success": False,
                "message": f"Error forgetting topic: {e!s}",
                "count": 0,
            }

    def forget_ids(self, ids: list[str], agent_name: str = "None") -> dict[str, Any]:
        try:
            removed = self._repository.delete_memory_families(
                memory_ids=list(ids), agent_name=agent_name
            )
        except provenance.MemoryFamilyError:
            return {
                "success": False,
                "message": "Unsafe memory family deletion refused",
                "count": 0,
            }
        if removed:
            self._worker.clear_context(agent_name=agent_name)
        return {
            "success": True,
            "message": f"Successfully removed {removed} memory chunks from {agent_name}",
            "count": removed,
        }

    def delete_by_conversation_id(self, conversation_id: str) -> dict[str, Any]:
        try:
            removed = self._repository.delete_memory_families(
                session_id=conversation_id
            )
            if removed:
                self.clear_conversation_context()
            if removed == 0:
                return {
                    "success": True,
                    "message": f"No memories found for conversation {conversation_id}",
                    "count": 0,
                }
            logger.info(
                f"Deleted {removed} memories for conversation {conversation_id}"
            )
            return {
                "success": True,
                "message": f"Successfully removed {removed} memories for conversation {conversation_id}",
                "count": removed,
            }
        except Exception as e:
            logger.error(
                f"Error deleting memories for conversation {conversation_id}: {e}"
            )
            return {
                "success": False,
                "message": f"Error deleting memories: {e!s}",
                "count": 0,
            }

    def shutdown(self):
        logger.info("Shutting down SQLite memory service...")
        self._worker.stop()
        collector = getattr(self, "action_trace_collector", None)
        if collector is not None:
            from AgentCrew.modules.agents import tool_result_summary
            from AgentCrew.modules.tools import parallel_executor

            collector.close()
            if tool_result_summary._trace_collector is collector:
                tool_result_summary._trace_collector = None
            if parallel_executor._trace_collector is collector:
                parallel_executor._trace_collector = None
        logger.info("SQLite memory service shutdown complete")

    def __del__(self):
        try:
            self.shutdown()
        except Exception:  # noqa: S110 - best-effort cleanup in __del__
            pass
