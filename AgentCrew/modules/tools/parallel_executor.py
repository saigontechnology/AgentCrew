import asyncio
from collections import deque
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any

from AgentCrew.modules.events.hooks import CancelOperation

_trace_collector: Any = None

MAX_PARALLEL_TOOLS = 8
MAX_PARALLEL_DELEGATES = 4


SEQUENTIAL_TOOLS = frozenset(
    {
        "transfer",
        "ask",
        "create_worktree",
        "close_worktree",
        "list_worktree",
        "activate_skill",
        "craft_skill",
        "chain_browser_actions",
        "list_browser_targets",
        "open_browser_target",
        "connect_browser_target",
        "close_browser_target",
        "open_browser_url",
        "perform_browser_mouse_action",
        "get_browser_visual_context",
        "perform_browser_visual_action",
        "get_browser_content",
        "perform_browser_keyboard_action",
        "get_browser_elements_by_text",
        "refresh_browser_content",
        "execute_browser_script",
        "view_browser_console_log",
        "view_browser_network_log",
        "manage_browser_downloads",
        "upload_browser_file",
        "handle_browser_dialog",
        "get_browser_element_xpath",
    }
)
SEQUENTIAL_PREFIXES = ("browser_",)


def is_sequential_tool(tool_name: str) -> bool:
    if tool_name in SEQUENTIAL_TOOLS:
        return True
    return any(tool_name.startswith(prefix) for prefix in SEQUENTIAL_PREFIXES)


@dataclass
class ToolResult:
    tool_use: dict[str, Any]
    result: Any
    is_error: bool = False
    is_rejected: bool = False
    was_executed: bool = True
    resolved_name: str | None = None
    resolved_input: dict[str, Any] | None = None

    def to_message_data(self) -> dict[str, Any]:
        """Preserve execution classification at message-formatting boundaries."""
        return {
            "tool_use": self.tool_use,
            "tool_result": self.result,
            "is_error": self.is_error,
            "is_rejected": self.is_rejected,
        }


async def execute_tools_in_parallel(
    tool_uses: list[dict[str, Any]],
    executor: Callable[[dict], Awaitable[Any]],
) -> list[ToolResult]:
    async def execute(tool_use: dict[str, Any]) -> ToolResult:
        return await _safe_execute(executor, tool_use)

    return await _execute_tool_batch(tool_uses, execute)


async def execute_tool_tasks_in_parallel(
    tool_uses: list[dict[str, Any]],
    executor: Callable[[dict[str, Any]], Awaitable[ToolResult]],
) -> list[ToolResult]:
    return await _execute_tool_batch(tool_uses, executor)


async def _execute_tool_batch(
    tool_uses: list[dict[str, Any]],
    executor: Callable[[dict[str, Any]], Awaitable[ToolResult]],
) -> list[ToolResult]:
    """Roll a bounded, batch-local window with a separate delegate allowance."""
    collector = _trace_collector
    batch = collector.next_batch() if collector is not None else None

    async def execute(tool_use: dict[str, Any], ordinal: int) -> ToolResult:
        if collector is not None:
            return await collector.execute_in_batch(executor, tool_use, batch, ordinal)
        return await executor(tool_use)

    if len(tool_uses) == 1:
        return [await execute(tool_uses[0], 0)]

    ordinary: deque[tuple[int, dict[str, Any]]] = deque()
    delegates: deque[tuple[int, dict[str, Any]]] = deque()
    for ordinal, tool_use in enumerate(tool_uses):
        queue = delegates if tool_use.get("name") == "delegate" else ordinary
        queue.append((ordinal, tool_use))

    in_flight: dict[asyncio.Task[ToolResult], tuple[int, bool]] = {}
    results: dict[int, ToolResult] = {}
    active_delegates = 0
    try:
        while ordinary or delegates or in_flight:
            while len(in_flight) < MAX_PARALLEL_TOOLS:
                delegate_ready = (
                    bool(delegates) and active_delegates < MAX_PARALLEL_DELEGATES
                )
                if delegate_ready and (not ordinary or delegates[0][0] < ordinary[0][0]):
                    ordinal, tool_use = delegates.popleft()
                    is_delegate = True
                elif ordinary:
                    ordinal, tool_use = ordinary.popleft()
                    is_delegate = False
                else:
                    break
                task = asyncio.create_task(execute(tool_use, ordinal))
                in_flight[task] = (ordinal, is_delegate)
                active_delegates += is_delegate

            done, _ = await asyncio.wait(in_flight, return_when=asyncio.FIRST_COMPLETED)
            for task in done:
                ordinal, _ = in_flight[task]
                results[ordinal] = task.result()
            for task in done:
                _, is_delegate = in_flight.pop(task)
                active_delegates -= is_delegate
    finally:
        for task in in_flight:
            task.cancel()
        if in_flight:
            await asyncio.gather(*in_flight, return_exceptions=True)

    return [results[ordinal] for ordinal in range(len(tool_uses))]


async def _safe_execute(
    executor: Callable[[dict], Awaitable[Any]],
    tool_use: dict[str, Any],
) -> ToolResult:
    try:
        result = await executor(tool_use)
        return ToolResult(tool_use=tool_use, result=result, is_error=False)
    except CancelOperation:
        return ToolResult(
            tool_use=tool_use,
            result="Tool execution cancelled by a hook",
            is_error=True,
            is_rejected=True,
            was_executed=False,
        )
    except Exception as e:
        return ToolResult(tool_use=tool_use, result=str(e), is_error=True)
