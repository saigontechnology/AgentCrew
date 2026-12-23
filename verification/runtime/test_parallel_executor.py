"""Deterministic offline regressions for the shared parallel tool scheduler."""

import asyncio
import socket
from contextvars import ContextVar
from pathlib import Path

import pytest

from AgentCrew.modules.events.hooks import CancelOperation
from AgentCrew.modules.memory.action_trace import ActionTraceCollector
from AgentCrew.modules.tools import parallel_executor as parallel

HELPERS = (
    parallel.execute_tools_in_parallel,
    parallel.execute_tool_tasks_in_parallel,
)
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
    assert Path(parallel.__file__).resolve() == (
        ROOT / "AgentCrew/modules/tools/parallel_executor.py"
    )
    monkeypatch.setattr(parallel, "_trace_collector", None)


@pytest.fixture
def trace_collector(monkeypatch, offline_worktree):
    collector = ActionTraceCollector(hooks=None)
    token = collector.bind("offline-trace")
    monkeypatch.setattr(parallel, "_trace_collector", collector)
    try:
        yield collector
    finally:
        collector.reset(token)


def calls(count, name="read_file"):
    return [{"id": str(index), "name": name, "input": {}} for index in range(count)]


async def run_batch(helper, tools, execute):
    if helper is parallel.execute_tools_in_parallel:
        return await helper(tools, execute)

    async def execute_result(tool):
        return parallel.ToolResult(tool, await execute(tool))

    return await helper(tools, execute_result)


class GatedCalls:
    def __init__(self, tools):
        self.gates = {tool["id"]: asyncio.Event() for tool in tools}
        self.started = []
        self.finished = []
        self.tasks = {}
        self.active = 0
        self.delegates = 0
        self.peak = 0
        self.delegate_peak = 0
        self.changed = asyncio.Event()

    async def execute(self, tool):
        tool_id = tool["id"]
        self.started.append(tool_id)
        self.tasks[tool_id] = asyncio.current_task()
        self.active += 1
        self.delegates += tool["name"] == "delegate"
        self.peak = max(self.peak, self.active)
        self.delegate_peak = max(self.delegate_peak, self.delegates)
        self.changed.set()
        try:
            await self.gates[tool_id].wait()
            return tool_id
        finally:
            await asyncio.sleep(0)
            self.active -= 1
            self.delegates -= tool["name"] == "delegate"
            self.finished.append(tool_id)

    async def wait_started(self, count):
        async with asyncio.timeout(2):
            while len(self.started) < count:
                self.changed.clear()
                await self.changed.wait()

    def release_all(self):
        for gate in self.gates.values():
            gate.set()


@pytest.mark.asyncio
@pytest.mark.parametrize("helper", HELPERS)
@pytest.mark.parametrize(("name", "limit"), [("read_file", 8), ("delegate", 4)])
@pytest.mark.parametrize("traced", [False, True])
async def test_bounds_execution_and_task_creation(
    helper, name, limit, traced, trace_collector, monkeypatch
):
    if not traced:
        monkeypatch.setattr(parallel, "_trace_collector", None)
    tools = calls(24, name)
    gated = GatedCalls(tools)
    existing_tasks = asyncio.all_tasks()
    batch = asyncio.create_task(run_batch(helper, tools, gated.execute))
    try:
        await gated.wait_started(limit)
        assert len(gated.started) == limit
        assert len(asyncio.all_tasks() - existing_tasks) == limit + 1
    finally:
        gated.release_all()
        results = await batch
    assert gated.peak == limit
    assert gated.delegate_peak == (limit if name == "delegate" else 0)
    assert [result.result for result in results] == [tool["id"] for tool in tools]


@pytest.mark.asyncio
@pytest.mark.parametrize("helper", HELPERS)
async def test_delegate_backlog_does_not_block_ordinary_calls(helper):
    tools = calls(12, "delegate") + [
        {"id": str(index), "name": "read_file", "input": {}} for index in range(12, 20)
    ]
    gated = GatedCalls(tools)
    batch = asyncio.create_task(run_batch(helper, tools, gated.execute))
    try:
        await gated.wait_started(8)
        assert gated.started == ["0", "1", "2", "3", "12", "13", "14", "15"]
        gated.gates["12"].set()
        await gated.wait_started(9)
        assert gated.started[-1] == "16"
        assert "4" not in gated.started
    finally:
        gated.release_all()
        results = await batch
    assert gated.peak == 8
    assert gated.delegate_peak == 4
    assert [result.tool_use for result in results] == tools


@pytest.mark.asyncio
@pytest.mark.parametrize("helper", HELPERS)
async def test_rolling_refill_preserves_order_and_fresh_task_context(helper):
    tools = calls(18)
    gated = GatedCalls(tools)
    context = ContextVar("parallel_test_context", default="parent")
    seen = []

    async def execute(tool):
        seen.append(context.get())
        context.set(tool["id"])
        value = await gated.execute(tool)
        assert context.get() == tool["id"]
        return value

    batch = asyncio.create_task(run_batch(helper, tools, execute))
    try:
        await gated.wait_started(8)
        gated.gates["7"].set()
        await gated.wait_started(9)
        assert gated.started[-1] == "8"
        assert "0" not in gated.finished
        gated.gates["8"].set()
        await gated.wait_started(10)
        assert gated.started[-1] == "9"
    finally:
        gated.release_all()
        results = await batch
    assert [result.result for result in results] == [str(index) for index in range(18)]
    assert seen == ["parent"] * len(tools)
    assert len(set(gated.tasks.values())) == len(tools)
    assert context.get() == "parent"


@pytest.mark.asyncio
@pytest.mark.parametrize("helper", HELPERS)
@pytest.mark.parametrize("traced", [False, True])
async def test_empty_and_single_item_stay_in_caller_task(
    helper, traced, trace_collector, monkeypatch
):
    collector = trace_collector if traced else None
    monkeypatch.setattr(parallel, "_trace_collector", collector)
    caller = asyncio.current_task()
    context = ContextVar("single_tool_context", default="parent")

    async def execute(tool):
        assert asyncio.current_task() is caller
        if collector is not None:
            assert collector._position.get() == (2, 0)
        context.set("single")
        return "ok"

    assert await run_batch(helper, [], execute) == []
    results = await run_batch(helper, calls(1), execute)
    assert results[0].result == "ok"
    assert context.get() == "single"
    if collector is not None:
        assert collector._turn.get().batch == 2
        assert collector._position.get() is None


@pytest.mark.asyncio
@pytest.mark.parametrize("helper", HELPERS)
async def test_trace_ordinals_survive_rolling_and_delegate_reordering(
    helper, trace_collector
):
    collector = trace_collector
    tools = calls(12, "delegate") + [
        {"id": str(index), "name": "read_file", "input": {}} for index in range(12, 20)
    ]
    positions = {}

    async def execute(tool):
        positions[tool["id"]] = collector._position.get()
        await asyncio.sleep(0)
        assert collector._position.get() == positions[tool["id"]]
        return tool["id"]

    await run_batch(helper, tools, execute)
    assert positions == {str(index): (1, index) for index in range(len(tools))}
    assert collector._position.get() is None
    assert collector._turn.get().batch == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("helper", HELPERS)
@pytest.mark.parametrize("source", ["parent", "child", "fatal"])
@pytest.mark.parametrize("traced", [False, True])
async def test_cancellation_or_fatal_error_drains_children_without_starting_queue(
    helper, source, traced, trace_collector, monkeypatch
):
    if not traced:
        monkeypatch.setattr(parallel, "_trace_collector", None)

    class FatalError(BaseException):
        pass

    tools = calls(24)
    gated = GatedCalls(tools)

    async def execute(tool):
        await gated.execute(tool)
        if source == "fatal" and tool["id"] == "0":
            raise FatalError("sentinel")
        return tool["id"]

    batch = asyncio.create_task(run_batch(helper, tools, execute))
    try:
        await gated.wait_started(8)
        if source == "parent":
            batch.cancel()
        elif source == "child":
            gated.tasks["0"].cancel()
        else:
            gated.gates["0"].set()
        expected = FatalError if source == "fatal" else asyncio.CancelledError
        with pytest.raises(expected):
            async with asyncio.timeout(2):
                await batch
        assert gated.started == [str(index) for index in range(8)]
        assert sorted(gated.finished) == sorted(gated.started)
        assert all(task.done() for task in gated.tasks.values())
        assert gated.active == 0
    finally:
        gated.release_all()
        batch.cancel()
        await asyncio.gather(batch, return_exceptions=True)


@pytest.mark.asyncio
async def test_result_executor_exception_propagates_and_drains():
    tools = calls(24)
    gated = GatedCalls(tools)
    error = RuntimeError("executor failed")

    async def execute(tool):
        await gated.execute(tool)
        if tool["id"] == "0":
            raise error
        return parallel.ToolResult(tool, tool["id"])

    batch = asyncio.create_task(parallel.execute_tool_tasks_in_parallel(tools, execute))
    try:
        await gated.wait_started(8)
        gated.gates["0"].set()
        with pytest.raises(RuntimeError) as caught:
            await batch
        assert caught.value is error
        assert len(gated.started) == 8
        assert len(gated.finished) == 8
        assert all(task.done() for task in gated.tasks.values())
    finally:
        gated.release_all()
        batch.cancel()
        await asyncio.gather(batch, return_exceptions=True)


@pytest.mark.asyncio
async def test_simultaneous_success_and_error_do_not_refill_queue(monkeypatch):
    tools = calls(24)
    gated = GatedCalls(tools)
    error = RuntimeError("simultaneous executor failure")
    loop = asyncio.get_running_loop()
    unhandled = []
    previous_handler = loop.get_exception_handler()
    loop.set_exception_handler(lambda loop, context: unhandled.append(context))
    original_wait = asyncio.wait
    observed_done = []

    async def observe_wait(tasks, **kwargs):
        done, pending = await original_wait(tasks, **kwargs)
        observed_done.append(done)
        return done, pending

    monkeypatch.setattr(parallel.asyncio, "wait", observe_wait)

    async def execute(tool):
        await gated.execute(tool)
        if tool["id"] == "1":
            raise error
        return parallel.ToolResult(tool, tool["id"])

    existing_tasks = asyncio.all_tasks()
    batch = asyncio.create_task(parallel.execute_tool_tasks_in_parallel(tools, execute))
    try:
        await gated.wait_started(8)
        gated.gates["0"].set()
        gated.gates["1"].set()
        with pytest.raises(RuntimeError) as caught:
            async with asyncio.timeout(2):
                await batch
        assert caught.value is error
        assert {gated.tasks["0"], gated.tasks["1"]}.issubset(observed_done[0])
        assert gated.started == [str(index) for index in range(8)]
        assert sorted(gated.finished) == sorted(gated.started)
        assert all(task.done() for task in gated.tasks.values())
        assert not (asyncio.all_tasks() - existing_tasks)
        assert not unhandled
    finally:
        gated.release_all()
        batch.cancel()
        await asyncio.gather(batch, return_exceptions=True)
        loop.set_exception_handler(previous_handler)


@pytest.mark.asyncio
async def test_error_results_are_preserved_without_aborting_independent_calls():
    tools = calls(24)
    expected = [
        parallel.ToolResult(
            tool,
            tool["id"],
            is_error=index == 0,
            is_rejected=index == 0,
            was_executed=index != 0,
            resolved_name="resolved",
            resolved_input={"index": index},
        )
        for index, tool in enumerate(tools)
    ]
    executed = []

    async def execute(tool):
        executed.append(tool["id"])
        await asyncio.sleep(0)
        return expected[int(tool["id"])]

    results = await parallel.execute_tool_tasks_in_parallel(tools, execute)
    assert executed == [tool["id"] for tool in tools]
    assert all(
        actual is original for actual, original in zip(results, expected, strict=True)
    )


@pytest.mark.asyncio
async def test_safe_executor_classifies_errors_and_hook_rejection():
    tools = calls(3)

    async def execute(tool):
        if tool["id"] == "0":
            raise CancelOperation()
        if tool["id"] == "1":
            raise ValueError("invalid")
        return "ok"

    rejected, failed, succeeded = await parallel.execute_tools_in_parallel(
        tools, execute
    )
    assert rejected.is_error and rejected.is_rejected and not rejected.was_executed
    assert rejected.result == "Tool execution cancelled by a hook"
    assert failed.is_error and not failed.is_rejected and failed.was_executed
    assert failed.result == "invalid"
    assert not succeeded.is_error and succeeded.result == "ok"


@pytest.mark.asyncio
@pytest.mark.parametrize("helper", HELPERS)
async def test_nested_batches_have_no_shared_permits(helper):
    async def execute(tool):
        if tool["input"].get("nested"):
            return tool["id"]
        nested = calls(6, "delegate")
        for call in nested:
            call["input"]["nested"] = True
        results = await run_batch(helper, nested, execute)
        return len(results)

    async with asyncio.timeout(2):
        results = await run_batch(helper, calls(8, "delegate"), execute)
    assert [result.result for result in results] == [6] * 8
