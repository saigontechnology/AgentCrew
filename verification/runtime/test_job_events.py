"""Offline JSONL job contract, with no providers, credentials or user state."""

import asyncio
import importlib
import json
import socket
import stat
from contextlib import contextmanager
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

import pytest
from click.testing import CliRunner

from AgentCrew.modules.agents import agent_runner
from AgentCrew.modules.agents.agent_response_stream import AgentResponseStream
from AgentCrew.modules.agents.job_events import (
    OMITTED,
    AssistantTextFilter,
    JobEventWriter,
)
from AgentCrew.modules.agents.local_agent import LocalAgent
from AgentCrew.modules.agents.tool_loop_guard import ToolLoopGuard
from AgentCrew.modules.events.hooks import CancelOperation
from AgentCrew.modules.llm.token_usage import TokenUsage

with patch("socket.has_ipv6", False):
    from AgentCrew.app import AgentCrewApplication


ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(autouse=True)
def offline(monkeypatch, tmp_path):
    def reject(*args, **kwargs):
        raise AssertionError("No network in job event verification")

    monkeypatch.setattr(socket.socket, "connect", reject)
    monkeypatch.setattr(socket.socket, "connect_ex", reject)
    monkeypatch.setattr(socket, "create_connection", reject)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))
    monkeypatch.setenv("AGENTCREW_DISABLE_GUI", "true")
    assert (
        Path(agent_runner.__file__).resolve()
        == ROOT / "AgentCrew/modules/agents/agent_runner.py"
    )
    monkeypatch.setattr(
        agent_runner, "ToolLoopGuard", lambda: ToolLoopGuard(max_tool_rounds=10)
    )


def read_events(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def call(identifier, name="read_file", **arguments):
    return {"id": identifier, "name": name, "input": arguments}


def make_agent(rounds, execute=None):
    agent = object.__new__(LocalAgent)
    agent.name = "offline"
    agent.history = []
    agent.llm = SimpleNamespace(provider_name="offline", model="offline")
    agent.validate_tool_use = Mock(
        side_effect=lambda tool: (
            "Invalid input" if tool["input"].get("invalid") else None
        )
    )
    agent.execute_tool_call = AsyncMock(
        side_effect=execute or (lambda tool: {"text": tool["id"]})
    )
    agent.extract_last_user_message_for_memory = Mock(return_value="fixture")
    agent.store_memory_if_available = Mock()
    agent.set_custom_system_prompt = Mock()

    def format_message(kind, data):
        if "tool_use" in data:
            return {
                "role": "tool",
                "tool_call_id": data["tool_use"]["id"],
                "content": data["tool_result"],
                "is_error": data.get("is_error", False),
                "is_rejected": data.get("is_rejected", False),
            }
        return {
            "role": "assistant",
            "content": data.get("message", ""),
            "tool_uses": data.get("tool_uses", []),
        }

    agent.format_message = format_message
    iterator = iter(rounds)

    def process_messages(history, callback, *, tools_enabled):
        tools, chunks = next(iterator)

        async def items(state):
            callback(tools, TokenUsage(input_tokens=2, output_tokens=3))
            text = ""
            for chunk in chunks:
                text += chunk
                yield text, chunk, ("PRIVATE_THINKING", "PRIVATE_SIGNATURE")

        return AgentResponseStream(
            agent, lambda: {"encrypted_content": "PRIVATE_STATE"}, items
        )

    agent.process_messages = process_messages
    return agent


async def run(agent, writer=None, **kwargs):
    return await agent_runner._run_agent_loop(
        agent,
        agent.history,
        event_callback=writer,
        tool_loop_guard=ToolLoopGuard(max_tool_rounds=10),
        **kwargs,
    )


def test_writer_private_fresh_flush_close_and_safe_fields(tmp_path):
    path = tmp_path / "events.jsonl"
    writer = JobEventWriter(str(path))
    writer("job.started", {"agent": "offline"})
    assert read_events(path)[0]["type"] == "job.started"
    assert stat.S_IMODE(path.stat().st_mode) == 0o600
    writer("job.completed", {"attempt": 1})
    writer.close()
    writer.close()
    writer("job.failed", {})
    events = read_events(path)
    assert [e["seq"] for e in events] == [1, 2]
    assert all(e["v"] == 1 and e["timestamp"].endswith("+00:00") for e in events)
    assert path.read_bytes().endswith(b"\n")
    assert path.exists()


@pytest.mark.parametrize(
    "destination", ["existing", "symlink", "directory", "missing-parent", "fifo"]
)
def test_writer_never_overwrites_unsafe_destinations(destination, tmp_path):
    target = tmp_path / "target"
    target.write_text("unchanged")
    path = tmp_path / "events"
    if destination == "existing":
        path.write_text("original")
    elif destination == "symlink":
        path.symlink_to(target)
    elif destination == "directory":
        path.mkdir()
    elif destination == "fifo":
        import os

        os.mkfifo(path)
    else:
        path = path / "events"
    writer = JobEventWriter(str(path))
    writer("job.started", {})
    writer.close()
    assert target.read_text() == "unchanged"
    if destination == "existing":
        assert path.read_text() == "original"


def test_usage_collision_resolved_before_creation(tmp_path):
    path = tmp_path / "same"
    alias = tmp_path / "alias"
    alias.symlink_to(path)
    with pytest.raises(ValueError, match="different files"):
        JobEventWriter(str(path), str(alias))
    assert not path.exists()


def test_write_and_close_errors_disable_stream_without_payload_diagnostics(
    tmp_path, monkeypatch
):
    writer = JobEventWriter(str(tmp_path / "events"))
    original = writer._file
    broken = Mock()
    broken.write.side_effect = OSError("DO_NOT_LOG")
    broken.close.side_effect = OSError("DO_NOT_LOG")
    writer._file = broken
    logs = Mock()
    monkeypatch.setattr("AgentCrew.modules.agents.job_events.logger.warning", logs)
    writer("assistant.delta", {"text": "DO_NOT_LOG"})
    writer("job.completed", {})
    writer.close()
    original.close()
    assert broken.write.call_count == 1
    assert "DO_NOT_LOG" not in str(logs.call_args_list)


def test_full_structured_text_redaction_binary_browser_and_opaque_values(tmp_path):
    class Opaque:
        def __str__(self):
            raise AssertionError("Opaque values must not be stringified")

    path = tmp_path / "events"
    writer = JobEventWriter(str(path))
    long_text = "Readable full text. " * 5000
    writer(
        "tool.call",
        {
            "name": "read_file",
            "call_id": "one",
            "input": {
                "password": "HIDDEN_PASSWORD",
                "nested": {"api_key": "HIDDEN_KEY"},
                "text": "Authorization: Bearer HIDDEN_BEARER",
                "data": {"text": long_text},
            },
        },
    )
    writer(
        "tool.result",
        {
            "name": "read_file",
            "call_id": "one",
            "result": [
                {
                    "type": "text",
                    "text": json.dumps(
                        {"access_token": "HIDDEN_TOKEN", "text": long_text}
                    ),
                },
                {"type": "image", "source": {"data": "HIDDEN_IMAGE"}},
                b"HIDDEN_BYTES",
                Opaque(),
                {
                    "blob_base64": "HIDDEN_BASE64",
                    "_metadata": {"provider_state": "HIDDEN_STATE"},
                },
            ],
        },
    )
    writer(
        "tool.call",
        {
            "name": "perform_browser_keyboard_action",
            "input": {"text": "HIDDEN_BROWSER", "action": "input_text"},
        },
    )
    writer(
        "tool.result",
        {"name": "get_browser_content", "result": {"text": "HIDDEN_PAGE"}},
    )
    writer("tool.result", {"name": "plugin_browser_private", "result": "HIDDEN_PLUGIN"})
    writer.close()
    raw = path.read_text()
    assert "HIDDEN_" not in raw
    events = read_events(path)
    assert events[0]["input"]["data"]["text"] == long_text
    assert json.loads(events[1]["result"][0]["text"])["text"] == long_text
    assert events[1]["result"][1:4] == [OMITTED] * 3
    assert events[3]["result"] == OMITTED


@pytest.mark.asyncio
async def test_parallel_result_is_live_before_batch_exit_but_history_stays_ordered(
    tmp_path,
):
    path = tmp_path / "events"
    writer = JobEventWriter(str(path))
    slow_started = asyncio.Event()
    slow_release = asyncio.Event()
    fast_done = asyncio.Event()

    async def execute(tool):
        if tool["id"] == "slow":
            slow_started.set()
            await slow_release.wait()
        else:
            await slow_started.wait()
            fast_done.set()
        return tool["id"]

    agent = make_agent(
        [([call("slow"), call("fast")], ["Inspect", " now"]), ([], ["Done"])], execute
    )
    progress = AsyncMock()
    task = asyncio.create_task(run(agent, writer, progress_callback=progress))
    try:
        await asyncio.wait_for(fast_done.wait(), 2)
        await asyncio.sleep(0)
        events = read_events(path)
        assert not task.done()
        assert [
            (e["call_id"], e["result"]) for e in events if e["type"] == "tool.result"
        ] == [("fast", "fast")]
        slow_release.set()
        response, usage = await asyncio.wait_for(task, 2)
    finally:
        slow_release.set()
        if not task.done():
            task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        writer.close()
    assert response == "Done"
    assert usage.total_input_tokens == 4
    assert [m["tool_call_id"] for m in agent.history if m["role"] == "tool"] == [
        "slow",
        "fast",
    ]
    events = read_events(path)
    assert (
        "".join(e["text"] for e in events if e["type"] == "assistant.delta")
        == "Inspect nowDone"
    )
    assert "PRIVATE_" not in path.read_text()
    assert any(
        c.args == ("thinking", "PRIVATE_THINKING") for c in progress.await_args_list
    )
    assert [e["type"] for e in events if e["type"].startswith("round.")] == [
        "round.started",
        "round.completed",
    ] * 2
    assert all(e["duration_ms"] >= 0 for e in events if e["type"] == "tool.result")


@pytest.mark.asyncio
async def test_disabled_observer_preserves_response_history_usage_and_validation():
    tools = [
        call("a"),
        call("invalid", invalid=True),
        call("barrier", "activate_skill"),
    ]
    records = []
    for enabled in (False, True):
        agent = make_agent([(tools, ["Checking"]), ([], ["Done"])])
        events = []
        result, usage = await run(
            agent,
            (lambda kind, fields, events=events: events.append((kind, fields)))
            if enabled
            else None,
        )
        assert agent.validate_tool_use.call_count == 3
        assert agent.execute_tool_call.await_count == 2
        records.append((result, asdict(usage), agent.history))
    assert records[0] == records[1]


@pytest.mark.asyncio
async def test_paired_validation_hook_error_guard_and_barriers(tmp_path):
    order = []

    async def execute(tool):
        order.append(tool["id"])
        if tool["input"].get("reject"):
            raise CancelOperation("RAW_EXCEPTION_SECRET")
        if tool["input"].get("fail"):
            raise RuntimeError("RAW_EXCEPTION_SECRET")
        return "ok"

    tools = [
        call("parallel-reject", reject=True),
        call("invalid", invalid=True),
        call("sequential-reject", "activate_skill", reject=True),
        call("parallel-fail", fail=True),
        call("sequential-fail", "ask", fail=True),
        call("success"),
    ]
    agent = make_agent([(tools, ["Checking"]), ([], ["Done"])], execute)
    path = tmp_path / "events"
    writer = JobEventWriter(str(path))
    await run(agent, writer)
    writer.close()
    events = read_events(path)
    results = [e for e in events if e["type"] == "tool.result"]
    assert [e["status"] for e in results] == [
        "rejected",
        "validation_error",
        "rejected",
        "error",
        "error",
        "success",
    ]
    assert "RAW_EXCEPTION_SECRET" not in path.read_text()
    assert agent.validate_tool_use.call_count == len(tools)
    assert order == [t["id"] for t in tools if t["id"] != "invalid"]
    for tool in tools:
        assert [e["type"] for e in events if e.get("call_id") == tool["id"]] == [
            "tool.call",
            "tool.result",
        ]


@pytest.mark.asyncio
async def test_guard_omitted_calls_are_paired_and_not_executed():
    repeated = [([call(str(i))], ["Checking"]) for i in range(5)]
    agent = make_agent(repeated + [([], ["Done"])])
    events = []
    with pytest.raises(RuntimeError):
        await run(
            agent,
            lambda kind, fields, events=events: events.append({"type": kind, **fields}),
        )
    assert agent.execute_tool_call.await_count == 2
    assert agent.validate_tool_use.call_count == 2
    results = [e for e in events if e["type"] == "tool.result"]
    assert [e["status"] for e in results] == [
        "success",
        "success",
        "guard_rejected",
        "guard_rejected",
        "guard_rejected",
    ]
    assert len([e for e in events if e["type"] == "round.started"]) == len(
        [e for e in events if e["type"] == "round.completed"]
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("name", ["read_file", "activate_skill"])
async def test_tool_cancellation_pairs_and_propagates(name):
    async def execute(tool):
        raise asyncio.CancelledError()

    agent = make_agent([([call("cancel", name)], ["Checking"])], execute)
    events = []
    with pytest.raises(asyncio.CancelledError):
        await run(
            agent,
            lambda kind, fields, events=events: events.append({"type": kind, **fields}),
        )
    assert [e["status"] for e in events if e["type"] == "tool.result"] == ["cancelled"]
    assert events[-1] == {"type": "round.completed", "round": 1, "status": "cancelled"}
    assert not any(m["role"] == "tool" for m in agent.history)


@pytest.mark.asyncio
async def test_empty_response_retry_and_exhaustion_events():
    for rounds, fails in (([([], []), ([], ["Done"])], False), ([([], [])] * 6, True)):
        agent = make_agent(rounds)
        events = []
        task = run(
            agent,
            lambda kind, fields, events=events: events.append({"type": kind, **fields}),
        )
        if fails:
            with pytest.raises(RuntimeError, match="empty response"):
                await task
        else:
            assert (await task)[0] == "Done"
        retries = [e for e in events if e["type"] == "job.retry"]
        assert len(retries) == (5 if fails else 1)
        assert all(
            e["scope"] == "request" and e["reason"] == "empty_response" for e in retries
        )
        assert len([e for e in events if e["type"] == "round.started"]) == len(rounds)
        assert len([e for e in events if e["type"] == "round.completed"]) == len(rounds)


def make_app(agent, validations=None):
    @contextmanager
    def host():
        with asyncio.Runner() as runner:
            yield runner

    setup = SimpleNamespace(
        resolve_runtime_model=Mock(
            return_value=SimpleNamespace(provider="offline", model_id="offline")
        ),
        setup_services=Mock(return_value={}),
        setup_agents=Mock(),
    )
    return SimpleNamespace(
        _host_lifecycle=host,
        setup=setup,
        agent_manager=SimpleNamespace(
            get_local_agent=Mock(return_value=agent),
            select_agent_async=AsyncMock(return_value=True),
        ),
        _parse_output_schema=Mock(return_value=("schema prompt", {"type": "object"})),
        _validate_response_against_schema=Mock(side_effect=validations),
        _clean_json_response=lambda response: AgentCrewApplication._clean_json_response(
            None, response
        ),
    )


@pytest.mark.parametrize("enabled", [False, True])
def test_actual_job_schema_retries_usage_isolation_and_lifetime(
    tmp_path, monkeypatch, enabled
):
    from AgentCrew.modules.llm.model_registry import ModelRegistry

    monkeypatch.setattr(ModelRegistry, "get_model_capabilities", Mock(return_value=[]))
    agent = make_agent([([], ["invalid"]), ([], ['{"ok":true}'])])
    app = make_app(agent, [(False, "Please retry"), (True, None)])
    events_path = tmp_path / "events"
    usage_path = tmp_path / "usage.json"
    result = AgentCrewApplication.run_job(
        app,
        "fixture",
        agent="offline",
        events_file=str(events_path) if enabled else None,
        token_usage_file=str(usage_path),
        output_schema="schema",
    )
    assert result == '{"ok":true}'
    assert "job." not in usage_path.read_text()
    assert "input_tokens" in usage_path.read_text()
    assert app._validate_response_against_schema.call_count == 2
    assert "job." not in json.dumps(agent.history)
    if enabled:
        events = read_events(events_path)
        assert events[0]["type"] == "job.started"
        assert events[-1] == {**events[-1], "type": "job.completed", "attempt": 2}
        assert events[-1]["schema_valid"] is True
        assert [
            (e["scope"], e["reason"], e["attempt"], e["next_attempt"])
            for e in events
            if e["type"] == "job.retry"
        ] == [("schema", "schema_validation", 1, 2)]
        assert [
            (e["attempt"], e["round"]) for e in events if e["type"] == "round.started"
        ] == [(1, 1), (2, 1)]
        assert events_path.exists()
    else:
        assert not events_path.exists()


@pytest.mark.parametrize(
    "error", [RuntimeError("RAW_SECRET"), asyncio.CancelledError()]
)
def test_job_failure_closes_without_unlink_or_exception_payload(tmp_path, error):
    agent = make_agent([])
    app = make_app(agent)
    app.setup.resolve_runtime_model.side_effect = error
    path = tmp_path / "events"
    with pytest.raises(type(error)):
        AgentCrewApplication.run_job(
            app, "fixture", agent="offline", events_file=str(path)
        )
    events = read_events(path)
    assert [e["type"] for e in events] == ["job.started", "job.failed"]
    assert events[-1]["status"] == (
        "cancelled" if isinstance(error, asyncio.CancelledError) else "error"
    )
    assert "RAW_SECRET" not in path.read_text()


@pytest.mark.parametrize("module_name", ["AgentCrew.main", "AgentCrew.main_docker"])
@pytest.mark.parametrize("enabled", [False, True])
def test_cli_parity_forwarding_and_clean_output(
    module_name, enabled, monkeypatch, tmp_path
):
    module = importlib.import_module(module_name)
    app = SimpleNamespace(run_job=Mock(return_value='{"final":true}'))
    monkeypatch.setattr("AgentCrew.app.AgentCrewApplication", Mock(return_value=app))
    arguments = ["fixture"]
    path = str(tmp_path / "events")
    if enabled:
        arguments = ["--events-file", path, *arguments]
    result = CliRunner().invoke(module.job, arguments)
    assert result.exit_code == 0, result.output
    assert result.stdout == '{"final":true}\n'
    assert result.stderr == ""
    assert app.run_job.call_args.kwargs["events_file"] == (path if enabled else None)


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", ["error", "cancelled", "timeout"])
async def test_interrupted_assistant_stream_closes_and_pairs_round(failure):
    agent = make_agent([])
    closed = asyncio.Event()

    async def items(state):
        try:
            if failure == "timeout":
                await asyncio.Event().wait()
            yield "Visible", "Visible", ("PRIVATE_THINKING", "PRIVATE_SIGNATURE")
            if failure == "cancelled":
                raise asyncio.CancelledError()
            raise RuntimeError("RAW_STREAM_SECRET")
        finally:
            closed.set()

    agent.process_messages = lambda *args, **kwargs: AgentResponseStream(
        agent, lambda: None, items
    )
    events = []
    exception = {
        "error": RuntimeError,
        "cancelled": asyncio.CancelledError,
        "timeout": TimeoutError,
    }[failure]
    with pytest.raises(exception):
        await run(
            agent,
            lambda kind, fields: events.append({"type": kind, **fields}),
            first_response_timeout=0.01,
        )
    assert closed.is_set()
    completed = [event for event in events if event["type"] == "assistant.completed"]
    assert completed == [
        {
            "type": "assistant.completed",
            "round": 1,
            "status": "cancelled" if failure == "cancelled" else "error",
        }
    ]
    assert events[-1]["type"] == "round.completed"
    assert "PRIVATE_" not in json.dumps(events)
    assert "RAW_STREAM_SECRET" not in json.dumps(events)


def test_schema_exhaustion_preserves_return_and_reports_not_valid(
    tmp_path, monkeypatch
):
    from AgentCrew.modules.llm.model_registry import ModelRegistry

    monkeypatch.setattr(ModelRegistry, "get_model_capabilities", Mock(return_value=[]))
    agent = make_agent([([], ["invalid"])] * 4)
    app = make_app(agent, [(False, "retry")] * 4)
    path = tmp_path / "events"
    result = AgentCrewApplication.run_job(
        app, "fixture", agent="offline", events_file=str(path), output_schema="schema"
    )
    assert result == "invalid"
    events = read_events(path)
    assert events[-1]["type"] == "job.completed"
    assert events[-1]["schema_valid"] is False
    assert events[-1]["attempt"] == 4
    assert len([e for e in events if e["type"] == "job.retry"]) == 3


@pytest.mark.parametrize("unavailable", ["existing", "write"])
def test_actual_job_result_is_unaffected_by_unavailable_event_output(
    tmp_path, monkeypatch, unavailable
):
    agent = make_agent([([], ["Done"])])
    app = make_app(agent)
    path = tmp_path / "events"
    if unavailable == "existing":
        path.write_text("do not overwrite")
    else:

        def broken_write(event_type, fields):
            raise OSError("RAW_WRITE_SECRET")

        monkeypatch.setattr(
            "AgentCrew.modules.agents.job_events._safe_fields", broken_write
        )
    assert (
        AgentCrewApplication.run_job(
            app, "fixture", agent="offline", events_file=str(path)
        )
        == "Done"
    )
    assert path.read_text() == ("do not overwrite" if unavailable == "existing" else "")


@pytest.mark.asyncio
async def test_observer_exception_does_not_change_job_loop():
    agent = make_agent([([call("tool")], ["Check"]), ([], ["Done"])])

    def broken_observer(event_type, fields):
        raise RuntimeError("PRIVATE_OBSERVER_DETAIL")

    assert (await run(agent, broken_observer))[0] == "Done"
    assert agent.execute_tool_call.await_count == 1


@pytest.mark.parametrize("module_name", ["AgentCrew.main", "AgentCrew.main_docker"])
def test_cli_failure_output_contract(module_name, monkeypatch, tmp_path):
    module = importlib.import_module(module_name)
    app = SimpleNamespace(run_job=Mock(side_effect=RuntimeError("offline failure")))
    monkeypatch.setattr("AgentCrew.app.AgentCrewApplication", Mock(return_value=app))
    result = CliRunner().invoke(
        module.job, ["--events-file", str(tmp_path / "events"), "fixture"]
    )
    assert result.exit_code == 1
    assert result.stdout == ""
    assert result.stderr == "❌ Error: offline failure\n"


def test_nested_browser_history_and_prefixed_credentials_are_private(tmp_path):
    path = tmp_path / "events"
    writer = JobEventWriter(str(path))
    identifier = "call_" + "x" * 200
    writer(
        "tool.call",
        {
            "call_id": identifier,
            "name": "parallel",
            "input": {
                "tool_uses": [
                    {
                        "recipient_name": "functions.perform_browser_keyboard_action",
                        "parameters": {"text": "HIDDEN_BROWSER_INPUT"},
                    }
                ],
                "text": 'CLIENT_SECRET="HIDDEN_CLIENT" AWS_ACCESS_KEY_ID=HIDDEN_ACCESS',
                "access_key_id": "HIDDEN_KEY",
            },
        },
    )
    writer(
        "tool.result",
        {
            "call_id": identifier,
            "name": "parallel",
            "result": {
                "history": [{"content": "HIDDEN_HISTORY"}],
                "messages": [{"text": "HIDDEN_MESSAGES"}],
                "text": "database=postgres://user:HIDDEN_DATABASE@example.invalid/db",
            },
        },
    )
    writer.close()
    assert "HIDDEN_" not in path.read_text()
    events = read_events(path)
    assert all(event["call_id"] == identifier for event in events)
    assert events[0]["input"]["tool_uses"] == [OMITTED]


@pytest.mark.parametrize(
    "block_type",
    [
        "reasoning",
        "thinking",
        "redacted_thinking",
        "reasoning_content",
        "analysis_text",
    ],
)
def test_typed_private_blocks_are_omitted_from_file_without_losing_visible_neighbors(
    tmp_path, block_type
):
    path = tmp_path / "events"
    writer = JobEventWriter(str(path))
    private = {
        "type": block_type,
        "text": "PRIVATE_BLOCK_TEXT",
        "content": [{"text": "PRIVATE_BLOCK_CONTENT"}],
    }
    visible = {"type": "text", "text": "Neighboring visible text."}
    payload = {
        "blocks": [visible, [private, visible]],
        "encoded": json.dumps([private, visible]),
    }
    for event_type, key in (("tool.call", "input"), ("tool.result", "result")):
        writer(event_type, {"name": "read_file", key: payload})
    writer.close()
    assert "PRIVATE_BLOCK" not in path.read_text()
    for event in read_events(path):
        value = event.get("input", event.get("result"))
        assert value["blocks"] == [visible, [OMITTED, visible]]
        assert json.loads(value["encoded"]) == [OMITTED, visible]


def test_ordinary_data_labels_and_token_counts_survive_file_redaction(tmp_path):
    path = tmp_path / "events"
    writer = JobEventWriter(str(path))
    ordinary = (
        "metadata:ready data:ready input_tokens=12 max_tokens:64 reasoning_tokens=4 "
        "total_input_tokens=9 billed_input_tokens=10 billed_output_tokens=11 "
        "billed_cached_tokens=12 billed_cache_creation_tokens=13"
    )
    payload = {
        "input_tokens": 12,
        "max_tokens": 64,
        "reasoning_tokens": 4,
        "total_input_tokens": 9,
        "billed_input_tokens": 10,
        "billed_output_tokens": 11,
        "billed_cached_tokens": 12,
        "billed_cache_creation_tokens": 13,
        "token_usage": {"total_tokens": 80},
        "text": ordinary,
        "token": "PRIVATE_TOKEN",
        "access_token": "PRIVATE_ACCESS_TOKEN",
        "api_key": "PRIVATE_KEY",
    }
    writer("tool.result", {"name": "read_file", "result": payload})
    writer.close()
    assert "PRIVATE_" not in path.read_text()
    value = read_events(path)[0]["result"]
    assert value == {
        **payload,
        "token": "[REDACTED]",
        "access_token": "[REDACTED]",
        "api_key": "[REDACTED]",
    }


@pytest.mark.parametrize(
    "text, expected",
    [
        (
            "Visible Authorization: Bearer SPLIT_VALUE\nAfter.",
            "Visible Authorization: [REDACTED]\nAfter.",
        ),
        ("Visible Bearer SPLIT_VALUE after.", "Visible Bearer [REDACTED] after."),
        ("Visible api_key=SPLIT_VALUE after.", "Visible api_key=[REDACTED] after."),
        (
            "Visible https://SPLIT_USER:SPLIT_VALUE@example.invalid/path after.",
            "Visible https://[REDACTED]@example.invalid/path after.",
        ),
        (
            "Visible postgres://SPLIT_USER:SPLIT_VALUE@example.invalid/db after.",
            "Visible postgres://[REDACTED]@example.invalid/db after.",
        ),
        (
            "Visible -----BEGIN PRIVATE KEY-----\nSPLIT_VALUE\n-----END PRIVATE KEY----- after.",
            "Visible " + OMITTED + " after.",
        ),
        (
            "Visible -----BEGIN RSA PRIVATE KEY-----\nSPLIT_VALUE\n-----END RSA PRIVATE KEY----- after.",
            "Visible " + OMITTED + " after.",
        ),
        (
            "Visible private_key: -----BEGIN PRIVATE KEY-----\nSPLIT_VALUE\n-----END PRIVATE KEY----- after.",
            "Visible private_key: [REDACTED] after.",
        ),
        (
            "Visible PRIVATE_KEY=-----BEGIN PRIVATE KEY-----\nSPLIT_VALUE\n-----END PRIVATE KEY----- after.",
            "Visible PRIVATE_KEY=[REDACTED] after.",
        ),
        (
            "Visible private_key: -----BEGIN PRIVATE KEY-----\nSPLIT_VALUE\n-----END PRIVATE KEY-----\nThen -----BEGIN PRIVATE KEY-----\nSPLIT_VALUE\n-----END PRIVATE KEY----- after.",
            "Visible private_key: [REDACTED]\nThen " + OMITTED + " after.",
        ),
        (
            "Visible https://example.invalid:8443/path?q=ready after.",
            "Visible https://example.invalid:8443/path?q=ready after.",
        ),
        (
            "total_input_tokens=9 billed_input_tokens=10 billed_output_tokens=11 billed_cached_tokens=12 billed_cache_creation_tokens=13",
            "total_input_tokens=9 billed_input_tokens=10 billed_output_tokens=11 billed_cached_tokens=12 billed_cache_creation_tokens=13",
        ),
        (
            "Visible data:text/plain;base64,SPLIT_VALUE after.",
            "Visible " + OMITTED + " after.",
        ),
        (
            "metadata:ready data:ready max_tokens=42",
            "metadata:ready data:ready max_tokens=42",
        ),
    ],
)
def test_every_marker_split_is_safe_in_actual_jsonl(tmp_path, text, expected):
    for split in range(len(text) + 1):
        path = tmp_path / f"events-{split}"
        writer = JobEventWriter(str(path))
        text_filter = AssistantTextFilter()
        for chunk in (text[:split], text[split:]):
            safe = text_filter.feed(chunk)
            if safe:
                writer("assistant.delta", {"round": 1, "text": safe})
            assert "SPLIT_VALUE" not in path.read_text()
        tail = text_filter.finish()
        if tail:
            writer("assistant.delta", {"round": 1, "text": tail})
        writer.close()
        reconstructed = "".join(event["text"] for event in read_events(path))
        assert reconstructed == expected


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "sensitive_chunks",
    [
        ["Auth", "orization: Bea", "rer ", "PRIVATE_FIRST", "PRIVATE_SECOND", "\n"],
        ["Be", "arer ", "PRIVATE_FIRST", "PRIVATE_SECOND", "\n"],
        ["api_", "key", "=", "PRIVATE_FIRST", "PRIVATE_SECOND", "\n"],
        [
            "da",
            "ta:",
            "text/plain;base",
            "64,",
            "PRIVATE_FIRST",
            "PRIVATE_SECOND",
            "\n",
        ],
        [
            "private_key: -----BEGIN PRIVATE KEY-----\nPRIVATE_FIRST\nPRIVATE_SECOND\n-----END PRIVATE KEY-----\n"
        ],
        [
            "private_",
            "key: -----BE",
            "GIN ",
            "PRIVATE KEY-----\n",
            "PRIVATE_FIRST\n",
            "PRIVATE_SECOND\n",
            "-----END PRIVATE KEY-----\n",
        ],
        list(
            "private_key: -----BEGIN PRIVATE KEY-----\nPRIVATE_FIRST\nPRIVATE_SECOND\n-----END PRIVATE KEY-----\n"
        ),
        [
            "PRIVATE_KEY=-----BEGIN PRIVATE KEY-----\nPRIVATE_FIRST\nPRIVATE_SECOND\n-----END PRIVATE KEY-----\n"
        ],
        [
            "PRIVATE_KEY",
            "=-----BE",
            "GIN ",
            "PRIVATE KEY-----\n",
            "PRIVATE_FIRST\n",
            "PRIVATE_SECOND\n",
            "-----END PRIVATE KEY-----\n",
        ],
        list(
            "PRIVATE_KEY=-----BEGIN PRIVATE KEY-----\nPRIVATE_FIRST\nPRIVATE_SECOND\n-----END PRIVATE KEY-----\n"
        ),
        list("Authorization: Bearer PRIVATE_FIRSTPRIVATE_SECOND\n"),
        list("data:text/plain;base64,PRIVATE_FIRSTPRIVATE_SECOND\n"),
        [
            "https://fixture-user:",
            "PRIVATE_FIRST",
            "PRIVATE_SECOND",
            "@example.invalid/path\n",
        ],
        list("https://fixture-user:PRIVATE_FIRSTPRIVATE_SECOND@example.invalid/path\n"),
        [
            "-----BEGIN PRIVATE KEY-----\n",
            "PRIVATE_FIRST",
            "PRIVATE_SECOND\n",
            "-----END PRIVATE KEY-----\n",
        ],
        list(
            "-----BEGIN PRIVATE KEY-----\nPRIVATE_FIRSTPRIVATE_SECOND\n-----END PRIVATE KEY-----\n"
        ),
    ],
)
async def test_stream_filter_is_live_and_never_writes_credential_fragments(
    tmp_path, sensitive_chunks
):
    path = tmp_path / "events"
    writer = JobEventWriter(str(path))
    agent = make_agent([])
    pending = asyncio.Event()
    release = asyncio.Event()
    chunks = ["Benign text is live.\n", *sensitive_chunks, "Safe tail "]

    async def items(state):
        agent_callback([], TokenUsage())
        response = ""
        for chunk in chunks:
            response += chunk
            yield response, chunk, None
            raw = path.read_text()
            assert "PRIVATE_FIRST" not in raw and "PRIVATE_SECOND" not in raw
            assert "fixture-user" not in raw
        pending.set()
        await release.wait()

    def process_messages(history, callback, *, tools_enabled):
        nonlocal agent_callback
        agent_callback = callback
        return AgentResponseStream(agent, lambda: None, items)

    agent_callback = None
    agent.process_messages = process_messages
    progress = AsyncMock()
    task = asyncio.create_task(run(agent, writer, progress_callback=progress))
    pending_task = asyncio.create_task(pending.wait())
    try:
        done, _pending = await asyncio.wait(
            (task, pending_task), timeout=2, return_when=asyncio.FIRST_COMPLETED
        )
        if task in done:
            await task
        assert pending_task in done
        live = read_events(path)
        assert not task.done()
        assert not any(e["type"] == "assistant.completed" for e in live)
        text = "".join(e["text"] for e in live if e["type"] == "assistant.delta")
        sensitive = "".join(sensitive_chunks)
        if sensitive.startswith("private_key:"):
            safe_middle = "private_key: [REDACTED]\n"
        elif sensitive.startswith("PRIVATE_KEY="):
            safe_middle = "PRIVATE_KEY=[REDACTED]\n"
        elif sensitive.startswith("Authorization"):
            safe_middle = "Authorization: [REDACTED]\n"
        elif sensitive.startswith("Bearer"):
            safe_middle = "Bearer [REDACTED]\n"
        elif sensitive.startswith("api_key"):
            safe_middle = "api_key=[REDACTED]\n"
        elif sensitive.startswith("https"):
            safe_middle = "https://[REDACTED]@example.invalid/path\n"
        elif sensitive.startswith("-----BEGIN"):
            safe_middle = OMITTED + "\n"
        else:
            safe_middle = OMITTED + "\n"
        assert text == "Benign text is live.\n" + safe_middle + "Safe tail "
        release.set()
        response, _usage = await asyncio.wait_for(task, 2)
    finally:
        release.set()
        if not task.done():
            task.cancel()
        pending_task.cancel()
        await asyncio.gather(task, pending_task, return_exceptions=True)
        writer.close()
    assert response == "".join(chunks)
    assert [c.args for c in progress.await_args_list] == [
        ("response", chunk) for chunk in chunks
    ]
    assert (
        "PRIVATE_FIRST" not in path.read_text()
        and "PRIVATE_SECOND" not in path.read_text()
    )
    assert read_events(path)[-1]["type"] == "round.completed"


@pytest.mark.asyncio
async def test_filter_flushes_safe_tails_and_resets_between_tool_rounds(tmp_path):
    path = tmp_path / "events"
    writer = JobEventWriter(str(path))
    agent = make_agent(
        [
            ([call("tool")], ["Safe start\nAuthorization: Bearer PRIVATE_ROUND"]),
            ([], ["Next round metadata:ready data:ready"]),
        ]
    )
    response, _usage = await run(agent, writer)
    writer.close()
    assert response == "Next round metadata:ready data:ready"
    assert "PRIVATE_ROUND" not in path.read_text()
    events = read_events(path)
    second = [e for e in events if e.get("round") == 2]
    assert (
        "".join(e["text"] for e in second if e["type"] == "assistant.delta") == response
    )
    assert second[-2]["type"] == "assistant.completed"
    assert second[-3]["type"] == "assistant.delta"
    assert second[-3]["text"] == "data:ready"


@pytest.mark.asyncio
@pytest.mark.parametrize("cancelled", [False, True])
async def test_interruption_flushes_safe_pending_text_without_carry_contamination(
    tmp_path, cancelled
):
    path = tmp_path / "events"
    writer = JobEventWriter(str(path))
    agent = make_agent([])

    async def items(state):
        yield "Visible trailingword", "Visible trailingword", None
        if cancelled:
            raise asyncio.CancelledError()
        raise RuntimeError("PRIVATE_ERROR")

    agent.process_messages = lambda *args, **kwargs: AgentResponseStream(
        agent, lambda: None, items
    )
    with pytest.raises(asyncio.CancelledError if cancelled else RuntimeError):
        await run(agent, writer)
    events = read_events(path)
    assert (
        "".join(e["text"] for e in events if e["type"] == "assistant.delta")
        == "Visible trailingword"
    )
    assert events[-2]["type"] == "assistant.completed"
    assert events[-3]["text"] == "trailingword"
    next_agent = make_agent([([], ["Clean data:ready"])])
    await run(next_agent, writer, event_round=2)
    writer.close()
    assert (
        "".join(
            e["text"]
            for e in read_events(path)
            if e["type"] == "assistant.delta" and e["round"] == 2
        )
        == "Clean data:ready"
    )


def test_filter_carry_is_bounded_and_safe_text_does_not_wait_for_completion(tmp_path):
    path = tmp_path / "events"
    writer = JobEventWriter(str(path))
    text_filter = AssistantTextFilter()
    for _ in range(30):
        safe = text_filter.feed("safe ordinary text. " * 100)
        writer("assistant.delta", {"text": safe})
        assert len(text_filter._pending) <= text_filter.MAX_PENDING
    assert "safe ordinary text. " * 100 in path.read_text()
    for _ in range(20):
        safe = text_filter.feed("x" * 1000)
        if safe:
            writer("assistant.delta", {"text": safe})
        assert len(text_filter._pending) <= text_filter.MAX_PENDING
    for opening, closing in (
        ("https://fixture-user:", "@example.invalid/path safe after "),
        ("-----BEGIN PRIVATE KEY-----\n", "\n-----END PRIVATE KEY----- safe after "),
        (
            "private_key: -----BEGIN PRIVATE KEY-----\n",
            "\n-----END PRIVATE KEY----- safe after ",
        ),
        (
            "PRIVATE_KEY=-----BEGIN PRIVATE KEY-----\n",
            "\n-----END PRIVATE KEY----- safe after ",
        ),
    ):
        text_filter = AssistantTextFilter()
        writer("assistant.delta", {"text": text_filter.feed(opening)})
        for _ in range(20):
            safe = text_filter.feed("PRIVATE_BOUNDED_FIXTURE" * 100)
            if safe:
                writer("assistant.delta", {"text": safe})
            assert len(text_filter._pending) <= text_filter.MAX_PENDING
            assert "PRIVATE_BOUNDED_FIXTURE" not in path.read_text()
        writer(
            "assistant.delta",
            {"text": text_filter.feed(closing) + text_filter.finish()},
        )
    assert "fixture-user" not in path.read_text()
    assert "safe after " in path.read_text()
    writer.close()


def test_empty_schema_reports_null_without_changing_skipped_validation(
    tmp_path, monkeypatch
):
    from AgentCrew.modules.llm.model_registry import ModelRegistry

    monkeypatch.setattr(ModelRegistry, "get_model_capabilities", Mock(return_value=[]))
    agent = make_agent([([], ['  {"unvalidated":true}  '])])
    app = make_app(agent)
    app._parse_output_schema.return_value = ("empty schema", {})
    path = tmp_path / "events"
    response = AgentCrewApplication.run_job(
        app, "fixture", agent="offline", events_file=str(path), output_schema="{}"
    )
    assert response == '{"unvalidated":true}'
    app._validate_response_against_schema.assert_not_called()
    assert read_events(path)[-1]["schema_valid"] is None


def test_scheme_prefixed_labeled_values_do_not_release_the_credential(tmp_path):
    text = "Before access_token=Bearer PRIVATE_VALUE after."
    for split in range(len(text) + 1):
        path = tmp_path / f"events-{split}"
        writer = JobEventWriter(str(path))
        text_filter = AssistantTextFilter()
        for chunk in (text[:split], text[split:]):
            writer("assistant.delta", {"text": text_filter.feed(chunk)})
            assert "PRIVATE_VALUE" not in path.read_text()
        writer("assistant.delta", {"text": text_filter.finish()})
        writer.close()
        assert (
            "".join(e["text"] for e in read_events(path))
            == "Before access_token=[REDACTED] after."
        )


def test_schema_retry_does_not_inherit_sensitive_stream_state(tmp_path, monkeypatch):
    from AgentCrew.modules.llm.model_registry import ModelRegistry

    monkeypatch.setattr(ModelRegistry, "get_model_capabilities", Mock(return_value=[]))
    agent = make_agent(
        [([], ["Authorization: Bearer ", "PRIVATE_SCHEMA"]), ([], ['{"ok":true}'])]
    )
    app = make_app(agent, [(False, "retry"), (True, None)])
    path = tmp_path / "events"
    response = AgentCrewApplication.run_job(
        app, "fixture", agent="offline", events_file=str(path), output_schema="schema"
    )
    assert response == '{"ok":true}'
    assert "PRIVATE_SCHEMA" not in path.read_text()
    events = read_events(path)
    assert events[-1]["schema_valid"] is True
    assert (
        "".join(
            e["text"]
            for e in events
            if e["type"] == "assistant.delta" and e["attempt"] == 2
        )
        == response
    )


@pytest.mark.asyncio
async def test_failed_sensitive_round_does_not_suppress_next_independent_round(
    tmp_path,
):
    path = tmp_path / "events"
    writer = JobEventWriter(str(path))
    agent = make_agent([])

    async def items(state):
        yield (
            "Authorization: Bearer PRIVATE_FAILURE",
            "Authorization: Bearer PRIVATE_FAILURE",
            None,
        )
        raise RuntimeError("PRIVATE_ERROR")

    agent.process_messages = lambda *args, **kwargs: AgentResponseStream(
        agent, lambda: None, items
    )
    with pytest.raises(RuntimeError):
        await run(agent, writer)
    next_agent = make_agent([([], ["Visible next round."])])
    await run(next_agent, writer, event_round=2)
    writer.close()
    assert "PRIVATE_" not in path.read_text()
    assert (
        "".join(
            e["text"]
            for e in read_events(path)
            if e["type"] == "assistant.delta" and e["round"] == 2
        )
        == "Visible next round."
    )


@pytest.mark.asyncio
async def test_empty_response_retry_starts_with_fresh_filter_and_flushes_safe_text(
    tmp_path,
):
    path = tmp_path / "events"
    writer = JobEventWriter(str(path))
    agent = make_agent([([], []), ([], ["After empty metadata:ready data:ready"])])
    response, _usage = await run(agent, writer)
    writer.close()
    events = read_events(path)
    assert [(e["scope"], e["reason"]) for e in events if e["type"] == "job.retry"] == [
        ("request", "empty_response")
    ]
    assert (
        "".join(
            e["text"]
            for e in events
            if e["type"] == "assistant.delta" and e["round"] == 2
        )
        == response
    )
    assert response == "After empty metadata:ready data:ready"


@pytest.mark.asyncio
@pytest.mark.parametrize("ending", ["finish", "error", "cancelled"])
@pytest.mark.parametrize(
    "sensitive, expected",
    [
        ("https://fixture-user:PRIVATE_INTERRUPTED", "https://" + OMITTED),
        ("https://fixture-user:PRIVATE_INTERRUPTED@", "https://[REDACTED]@"),
        ("-----BEGIN PRIVATE KEY-----\nPRIVATE_INTERRUPTED\n", OMITTED),
        (
            "private_key: -----BEGIN PRIVATE KEY-----\nPRIVATE_INTERRUPTED\n",
            "private_key: [REDACTED]",
        ),
        (
            "PRIVATE_KEY=-----BEGIN PRIVATE KEY-----\nPRIVATE_INTERRUPTED\n",
            "PRIVATE_KEY=[REDACTED]",
        ),
    ],
)
async def test_remaining_formats_never_flush_private_contents_on_interruption(
    tmp_path, ending, sensitive, expected
):
    path = tmp_path / "events"
    writer = JobEventWriter(str(path))
    agent = make_agent([])
    chunks = ["Visible safe prefix.\n", *list(sensitive)]
    progress = AsyncMock()

    async def items(state):
        response = ""
        for chunk in chunks:
            response += chunk
            yield response, chunk, None
        if ending == "error":
            raise RuntimeError("offline synthetic failure")
        if ending == "cancelled":
            raise asyncio.CancelledError()

    agent.process_messages = lambda *args, **kwargs: AgentResponseStream(
        agent, lambda: None, items
    )
    try:
        if ending == "finish":
            response, _usage = await run(agent, writer, progress_callback=progress)
            assert response == "".join(chunks)
        else:
            with pytest.raises(
                RuntimeError if ending == "error" else asyncio.CancelledError
            ):
                await run(agent, writer, progress_callback=progress)
        first_round = read_events(path)
        raw = path.read_text()
        assert "PRIVATE_INTERRUPTED" not in raw and "fixture-user" not in raw
        assert (
            "".join(e["text"] for e in first_round if e["type"] == "assistant.delta")
            == "Visible safe prefix.\n" + expected
        )
        assert [c.args for c in progress.await_args_list] == [
            ("response", chunk) for chunk in chunks
        ]
        next_agent = make_agent([([], ["Next https://example.invalid/path is safe."])])
        await run(next_agent, writer, event_round=2)
        assert (
            "".join(
                e["text"]
                for e in read_events(path)
                if e["type"] == "assistant.delta" and e["round"] == 2
            )
            == "Next https://example.invalid/path is safe."
        )
    finally:
        writer.close()


@pytest.mark.parametrize(
    "text",
    [
        "See https://example.invalid/path?q=ready#section then continue.",
        "https://example.invalid",
        "https://example.invalid:8443",
        "http://[::1]:8080/path then continue.",
        "prefix urn:example metadata:ready data:ready suffix",
        "-----BEGIN CERTIFICATE-----\nPUBLIC_FIXTURE\n-----END CERTIFICATE----- next.",
    ],
)
def test_safe_urls_and_public_marker_neighbors_survive_character_chunks(tmp_path, text):
    path = tmp_path / "events"
    writer = JobEventWriter(str(path))
    text_filter = AssistantTextFilter()
    try:
        for char in text:
            safe = text_filter.feed(char)
            if safe:
                writer("assistant.delta", {"text": safe})
        writer("assistant.delta", {"text": text_filter.finish()})
        assert "".join(e["text"] for e in read_events(path)) == text
    finally:
        writer.close()


@pytest.mark.parametrize(
    "event_type, field", [("tool.call", "input"), ("tool.result", "result")]
)
@pytest.mark.parametrize("closed", [False, True])
def test_private_blocks_in_nested_tool_text_end_at_marker_or_text_end(
    tmp_path, event_type, field, closed
):
    path = tmp_path / "events"
    writer = JobEventWriter(str(path))
    text = "Safe within text.\n-----BEGIN RSA PRIVATE KEY-----\nNOT_KEY_FIRST\nNOT_KEY_SECOND\n"
    if closed:
        text += "-----END RSA PRIVATE KEY-----\nSafe after closing."
    blocks = [
        {"type": "text", "text": "Safe neighboring block before."},
        {"type": "text", "text": text},
        {"type": "text", "text": "Safe neighboring block after."},
    ]
    payload = {"content": blocks, "encoded": json.dumps(blocks)}
    try:
        writer(
            event_type, {"name": "read_file", "call_id": "synthetic", field: payload}
        )
        raw = path.read_text()
        assert "NOT_KEY_FIRST" not in raw and "NOT_KEY_SECOND" not in raw
        event = read_events(path)[0]
        assert event["v"] == 1
        expected_text = (
            "Safe within text.\n"
            + OMITTED
            + ("\nSafe after closing." if closed else "")
        )
        expected_blocks = [
            blocks[0],
            {"type": "text", "text": expected_text},
            blocks[2],
        ]
        assert event[field]["content"] == expected_blocks
        assert json.loads(event[field]["encoded"]) == expected_blocks
    finally:
        writer.close()
