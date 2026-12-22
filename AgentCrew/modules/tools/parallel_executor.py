import asyncio
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any

from AgentCrew.modules.events.hooks import CancelOperation

_trace_collector: Any = None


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


async def execute_tools_in_parallel(
    tool_uses: list[dict[str, Any]],
    executor: Callable[[dict], Awaitable[Any]],
) -> list[ToolResult]:
    if _trace_collector is not None:
        collector = _trace_collector
        batch = collector.next_batch()
        executions = [
            collector.execute_in_batch(
                lambda tool: _safe_execute(executor, tool), tool, batch, ordinal
            )
            for ordinal, tool in enumerate(tool_uses)
        ]
        if len(executions) == 1:
            return [await executions[0]]
        return list(await asyncio.gather(*executions))
    if len(tool_uses) == 1:
        return [await _safe_execute(executor, tool_uses[0])]

    tasks = [_safe_execute(executor, tu) for tu in tool_uses]
    return list(await asyncio.gather(*tasks))


async def execute_tool_tasks_in_parallel(
    tool_uses: list[dict[str, Any]],
    executor: Callable[[dict[str, Any]], Awaitable[ToolResult]],
) -> list[ToolResult]:
    if _trace_collector is not None:
        collector = _trace_collector
        batch = collector.next_batch()
        executions = [
            collector.execute_in_batch(executor, tool, batch, ordinal)
            for ordinal, tool in enumerate(tool_uses)
        ]
        if len(executions) == 1:
            return [await executions[0]]
        return list(await asyncio.gather(*executions))
    if len(tool_uses) == 1:
        return [await executor(tool_uses[0])]

    return list(await asyncio.gather(*(executor(tool_use) for tool_use in tool_uses)))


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
