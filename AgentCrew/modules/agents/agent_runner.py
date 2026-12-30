import asyncio
import sys
import uuid
from collections.abc import Awaitable, Callable
from time import perf_counter
from typing import Any, Literal

from loguru import logger

from AgentCrew.modules.agents.base import MessageType
from AgentCrew.modules.agents.job_events import (
    AssistantTextFilter,
    EventCallback,
    emit_event,
)
from AgentCrew.modules.agents.local_agent import LocalAgent
from AgentCrew.modules.agents.tool_loop_guard import (
    ToolLoopGuard,
)
from AgentCrew.modules.events.hooks import CancelOperation
from AgentCrew.modules.llm.token_usage import TokenUsage
from AgentCrew.modules.tools.parallel_executor import (
    execute_tools_in_parallel,
    is_sequential_tool,
)

ProgressKind = Literal["thinking", "response", "tool"]
ProgressCallback = Callable[[ProgressKind, str], Awaitable[None]]

STREAM_CLOSE_TIMEOUT_SECONDS = 0.5
"""Maximum time allowed for closing a delegate's response stream."""

FIRST_RESPONSE_TIMEOUT_SECONDS = 300
MAX_EMPTY_RESPONSE_RETRIES = 5


async def _close_stream(stream, primary_error: BaseException | None) -> None:
    close_task = asyncio.create_task(stream.aclose())

    def report_late_failure(task: asyncio.Task) -> None:
        if not task.cancelled():
            error = task.exception()
            if error is not None:
                logger.warning("Delegate stream close failed after timeout: {}", error)

    try:
        done, _ = await asyncio.wait({close_task}, timeout=STREAM_CLOSE_TIMEOUT_SECONDS)
        if not done:
            raise TimeoutError(
                f"Delegate stream close exceeded {STREAM_CLOSE_TIMEOUT_SECONDS}s"
            )
        await close_task
    except BaseException as error:
        if not close_task.done():
            close_task.add_done_callback(report_late_failure)
            close_task.cancel()
        if primary_error is None:
            raise
        logger.warning(
            "Delegate stream close failed during {}: {}",
            type(primary_error).__name__,
            error,
        )


async def _run_agent_loop(
    agent: LocalAgent,
    history: list[dict[str, Any]],
    *,
    prior_token_usage: TokenUsage | None = None,
    request_usage_callback: Callable[[TokenUsage], None] | None = None,
    progress_callback: ProgressCallback | None = None,
    first_response_timeout: float = FIRST_RESPONSE_TIMEOUT_SECONDS,
    empty_response_retries: int = 0,
    tool_loop_guard: ToolLoopGuard | None = None,
    event_callback: EventCallback | None = None,
    event_round: int = 1,
) -> tuple[str, TokenUsage]:
    """Run a full agent loop, returning the final response and merged usage.

    Args:
        agent: The agent to execute the loop for.
        history: The conversation history for the loop.
        prior_token_usage: Usage merged from earlier segments of the same loop.
        request_usage_callback: Optional hook invoked with each raw completed
            LLM request's TokenUsage before it is merged into the returned
            control-flow usage. Used by local-agent delegation to attribute
            consumption to the registered target agent.
        progress_callback: Optional async callback for incremental delegate output.
        first_response_timeout: Seconds to wait for the first item of each stream.
        empty_response_retries: Consecutive empty responses already retried.
    """
    round_completed = False

    def complete_round(status: str) -> None:
        nonlocal round_completed
        if event_callback is not None and not round_completed:
            round_completed = True
            emit_event(
                event_callback, "round.completed", round=event_round, status=status
            )

    def call_event(tool_use) -> None:
        emit_event(
            event_callback,
            "tool.call",
            round=event_round,
            call_id=tool_use.get("id", ""),
            name=tool_use.get("name", ""),
            input=tool_use.get("input", tool_use.get("arguments", {})),
        )

    def result_event(tool_use, status, result, duration_ms=0.0) -> None:
        emit_event(
            event_callback,
            "tool.result",
            round=event_round,
            call_id=tool_use.get("id", ""),
            name=tool_use.get("name", ""),
            status=status,
            result=result,
            duration_ms=duration_ms,
        )

    def rejected_call(tool_use, status, result) -> None:
        if event_callback is not None:
            call_event(tool_use)
            result_event(tool_use, status, result)

    async def observed_execute(tool_use):
        call_event(tool_use)
        started = perf_counter()
        status = "success"
        event_result = "Tool execution failed; exception details omitted"
        try:
            result = await agent.execute_tool_call(tool_use)
            event_result = result
            return result
        except CancelOperation:
            status = "rejected"
            event_result = "Tool execution cancelled by a hook"
            raise
        except asyncio.CancelledError:
            status = "cancelled"
            event_result = "Tool execution cancelled"
            raise
        except BaseException:
            status = "error"
            raise
        finally:
            result_event(
                tool_use, status, event_result, (perf_counter() - started) * 1000
            )

    if event_callback is not None:
        emit_event(event_callback, "round.started", round=event_round)
    try:
        tool_loop_guard = tool_loop_guard or ToolLoopGuard()
        current_response = ""
        thinking_content = ""
        thinking_signature = ""
        tool_uses: list[dict[str, Any]] = []

        token_usage = prior_token_usage or TokenUsage()

        def process_result(_tool_uses, _token_usage):
            nonlocal tool_uses, token_usage
            tool_uses = _tool_uses
            token_usage = token_usage.merge(_token_usage)
            if request_usage_callback is not None:
                request_usage_callback(_token_usage)

        tools_enabled = tool_loop_guard.start_request()
        stream = agent.process_messages(
            tool_loop_guard.request_history(history),
            callback=process_result,
            tools_enabled=tools_enabled,
        )

        text_filter = AssistantTextFilter() if event_callback is not None else None
        try:
            iterator = aiter(stream)
            try:
                first_item = await asyncio.wait_for(
                    anext(iterator), timeout=first_response_timeout
                )
            except TimeoutError as error:
                raise TimeoutError(
                    f"Agent response stream yielded no first item within {first_response_timeout}s"
                ) from error
            except StopAsyncIteration:
                first_item = None

            while first_item is not None:
                response_message, chunk_text, thinking_chunk = first_item
                if response_message:
                    current_response = response_message
                if chunk_text and text_filter is not None:
                    safe_text = text_filter.feed(chunk_text)
                    if safe_text:
                        emit_event(
                            event_callback,
                            "assistant.delta",
                            round=event_round,
                            text=safe_text,
                        )
                if chunk_text and progress_callback is not None:
                    await progress_callback("response", chunk_text)
                if thinking_chunk:
                    think_text_chunk, signature = thinking_chunk
                    if think_text_chunk:
                        thinking_content += think_text_chunk
                        if progress_callback is not None:
                            await progress_callback("thinking", think_text_chunk)
                    if signature:
                        thinking_signature += signature
                try:
                    first_item = await anext(iterator)
                except StopAsyncIteration:
                    break
        finally:
            stream_error = sys.exc_info()[1]
            try:
                await _close_stream(stream, stream_error)
            finally:
                stream_error = stream_error or sys.exc_info()[1]
                if text_filter is not None:
                    pending_text = text_filter.finish()
                    if pending_text:
                        emit_event(
                            event_callback,
                            "assistant.delta",
                            round=event_round,
                            text=pending_text,
                        )
                if event_callback is not None:
                    emit_event(
                        event_callback,
                        "assistant.completed",
                        round=event_round,
                        status="cancelled"
                        if isinstance(stream_error, asyncio.CancelledError)
                        else "error"
                        if stream_error
                        else "completed",
                    )
        tool_loop_guard.acknowledge_response()
        try:
            tool_loop_guard.validate_response(current_response, tool_uses)
        except Exception:
            for tool_use in tool_uses:
                rejected_call(
                    tool_use,
                    "guard_rejected",
                    "Tool loop protection rejected this call",
                )
            raise
        thinking_data = (
            (thinking_content, thinking_signature) if thinking_content else None
        )

        def append_assistant_message(assistant_message: dict[str, Any] | None) -> None:
            """Append a finalized assistant message to history."""
            if assistant_message:
                history.append(assistant_message)

        if not tool_uses:
            tool_loop_guard.check_round([])
            assistant_message = stream.format_assistant_message(
                current_response, thinking=thinking_data
            )
            append_assistant_message(assistant_message)

            user_message = agent.extract_last_user_message_for_memory(history)
            agent.store_memory_if_available(user_message, history, current_response)
            if current_response.strip() == "":
                if empty_response_retries >= MAX_EMPTY_RESPONSE_RETRIES:
                    raise RuntimeError(
                        f"Agent returned an empty response after {MAX_EMPTY_RESPONSE_RETRIES} retries"
                    )
                complete_round("retry")
                if event_callback is not None:
                    emit_event(
                        event_callback,
                        "job.retry",
                        round=event_round,
                        next_round=event_round + 1,
                        reason="empty_response",
                        scope="request",
                        retry=empty_response_retries + 1,
                    )
                return await _run_agent_loop(
                    agent,
                    history,
                    prior_token_usage=token_usage,
                    request_usage_callback=request_usage_callback,
                    progress_callback=progress_callback,
                    first_response_timeout=first_response_timeout,
                    empty_response_retries=empty_response_retries + 1,
                    tool_loop_guard=tool_loop_guard,
                    event_callback=event_callback,
                    event_round=event_round + 1,
                )
            return current_response, token_usage

        tool_round = tool_loop_guard.check_round(tool_uses)
        if tool_round.discard_assistant:
            for tool_use in tool_uses:
                rejected_call(
                    tool_use,
                    "guard_rejected",
                    "Tool loop protection rejected this call",
                )
        tool_uses, tool_round = tool_round.omit_blocked_calls(tool_uses)
        if not tool_round.discard_assistant:
            assistant_message = stream.format_assistant_message(
                current_response, thinking=thinking_data, tool_uses=tool_uses
            )
            append_assistant_message(assistant_message)

        parallel_buffer: list[dict[str, Any]] = []

        async def flush_parallel() -> None:
            if not parallel_buffer:
                return
            results = await execute_tools_in_parallel(
                parallel_buffer,
                observed_execute
                if event_callback is not None
                else agent.execute_tool_call,
            )
            for result in results:
                message = agent.format_message(
                    MessageType.ToolResult, result.to_message_data()
                )
                if message:
                    history.append(message)
            parallel_buffer.clear()

        for index, tool_use in enumerate(tool_uses):
            if progress_callback is not None:
                await progress_callback("tool", tool_use["name"])
            # --- Validate each tool exactly once before dispatch --------------
            error_text = tool_round.errors[index] or agent.validate_tool_use(tool_use)
            if error_text is not None:
                await flush_parallel()
                rejected_call(tool_use, "validation_error", error_text)
                error_msg = agent.format_message(
                    MessageType.ToolResult,
                    {
                        "tool_use": tool_use,
                        "tool_result": error_text,
                        "is_error": True,
                    },
                )
                if error_msg:
                    history.append(error_msg)
                continue

            if is_sequential_tool(tool_use["name"]):
                await flush_parallel()

                try:
                    tool_result = await (
                        observed_execute(tool_use)
                        if event_callback is not None
                        else agent.execute_tool_call(tool_use)
                    )
                except CancelOperation:
                    cancelled_msg = agent.format_message(
                        MessageType.ToolResult,
                        {
                            "tool_use": tool_use,
                            "tool_result": "Tool execution cancelled by a hook",
                            "is_error": True,
                            "is_rejected": True,
                        },
                    )
                    if cancelled_msg:
                        history.append(cancelled_msg)
                    continue
                except Exception as e:
                    tool_result = str(e)
                    error_msg = agent.format_message(
                        MessageType.ToolResult,
                        {
                            "tool_use": tool_use,
                            "tool_result": tool_result,
                            "is_error": True,
                        },
                    )
                    if error_msg:
                        history.append(error_msg)
                    continue

                result_msg = agent.format_message(
                    MessageType.ToolResult,
                    {"tool_use": tool_use, "tool_result": tool_result},
                )
                if result_msg:
                    history.append(result_msg)
            else:
                parallel_buffer.append(tool_use)

        await flush_parallel()

        tool_round.raise_if_terminal()
        complete_round("completed")
        return await _run_agent_loop(
            agent,
            history,
            prior_token_usage=token_usage,
            request_usage_callback=request_usage_callback,
            progress_callback=progress_callback,
            first_response_timeout=first_response_timeout,
            tool_loop_guard=tool_loop_guard,
            event_callback=event_callback,
            event_round=event_round + 1,
        )
    finally:
        error = sys.exc_info()[1]
        complete_round(
            "cancelled"
            if isinstance(error, asyncio.CancelledError)
            else "error"
            if error
            else "completed"
        )


async def run_agent_loop(
    agent: LocalAgent,
    history: list[dict[str, Any]],
    *,
    prior_token_usage: TokenUsage | None = None,
    request_usage_callback: Callable[[TokenUsage], None] | None = None,
    progress_callback: ProgressCallback | None = None,
    scope_id: str | None = None,
    first_response_timeout: float = FIRST_RESPONSE_TIMEOUT_SECONDS,
    event_callback: EventCallback | None = None,
) -> tuple[str, TokenUsage]:
    from AgentCrew.modules.agents.tool_result_summary import (
        bind_inference_scope,
        reset_inference_scope,
    )
    from AgentCrew.modules.memory.base_service import (
        bind_memory_session,
        reset_memory_session,
    )

    run_scope = scope_id or f"job:{uuid.uuid4()}"
    token = bind_inference_scope(run_scope)
    memory_token = bind_memory_session(run_scope)
    try:
        return await _run_agent_loop(
            agent,
            history,
            prior_token_usage=prior_token_usage,
            request_usage_callback=request_usage_callback,
            progress_callback=progress_callback,
            first_response_timeout=first_response_timeout,
            tool_loop_guard=ToolLoopGuard(),
            event_callback=event_callback,
        )
    finally:
        reset_memory_session(memory_token)
        reset_inference_scope(token)
