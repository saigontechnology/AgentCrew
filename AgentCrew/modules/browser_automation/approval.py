"""Host-owned, task-scoped browser consent; never a tool argument.

The interactive host binds an original call. LocalAgent explicitly claims that
invocation before hooks and issues a one-use capability at post-hook dispatch.
Only the matching LLM dispatch exposes request_once to the trusted handler and
its same-task helpers. Child tasks and nested registered calls have no consent.
Handlers must revalidate the prepared operation immediately before dispatch.
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import Awaitable, Callable, Iterator
from contextlib import contextmanager, suppress
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Any

from AgentCrew.modules.events.hooks import CancelOperation
from AgentCrew.modules.llm.base import _browser_approval_context

CONSENT_TOOLS = frozenset(
    {"upload_browser_file", "handle_browser_dialog", "manage_browser_downloads"}
)
_HANDLER_ACTIVE = object()


@dataclass(frozen=True)
class BrowserApprovalRequest:
    """UI-only prompt with redacted repr and a single-use decision callback."""

    tool_name: str
    details_text: str = field(repr=False)
    respond: Callable[[str], None] = field(repr=False)
    is_pending: Callable[[], bool] = field(repr=False)


def _snapshot(value: Any) -> str | None:
    def is_json(item: Any) -> bool:
        if type(item) is dict:
            return all(type(key) is str and is_json(val) for key, val in item.items())
        if type(item) is list:
            return all(is_json(val) for val in item)
        return type(item) in (str, int, float, bool, type(None))

    try:
        if not is_json(value):
            return None
        return json.dumps(value, sort_keys=True, ensure_ascii=True, allow_nan=False)
    except (TypeError, ValueError, OverflowError, RecursionError):
        return None


@dataclass(repr=False)
class _Invocation:
    agent: Any
    llm: Any
    task: asyncio.Task
    tool_use: dict
    snapshot: str | None
    agent_name: str
    callback: Callable[[str, dict], Awaitable[bool]]
    is_current: Callable[[], bool]
    active: bool = True
    claimed: bool = False

    def valid(self) -> bool:
        try:
            return (
                self.active
                and asyncio.current_task() is self.task
                and not self.task.cancelling()
                and self.agent.llm is self.llm
                and self.agent.name == self.agent_name
                and self.snapshot is not None
                and _snapshot(self.tool_use) == self.snapshot
                and self.is_current() is True
            )
        except Exception:
            return False


@dataclass(repr=False)
class _ToolCall:
    owner: _Invocation | None
    active: bool = True
    dispatched: bool = False

    @contextmanager
    def dispatch(self, tool_name: str, tool_input: dict) -> Iterator[None]:
        """Issue one host capability only for the unchanged post-hook call."""
        capability = None
        if self.owner is not None:
            owner = self.owner
            if (
                not self.active
                or self.dispatched
                or not owner.valid()
                or tool_name != owner.tool_use.get("name")
                or tool_name not in CONSENT_TOOLS
                or type(tool_input) is not dict
                or _snapshot(tool_input) != _snapshot(owner.tool_use.get("input"))
            ):
                raise CancelOperation(
                    "Browser invocation changed or no longer matches its host."
                )
            self.dispatched = True
            capability = _HostCapability(
                execution=self,
                tool_name=tool_name,
                tool_input=tool_input,
                input_snapshot=_snapshot(tool_input),
                handler=getattr(owner.llm, "tool_handlers", {}).get(tool_name),
            )
        token = _browser_approval_context.set(capability)
        handler_token = _handler.set(None)
        try:
            yield
        finally:
            if capability is not None:
                capability.active = False
                capability.tool_input = {}
                capability.input_snapshot = None
            _handler.reset(handler_token)
            _browser_approval_context.reset(token)


@dataclass(repr=False)
class _HostCapability:
    execution: _ToolCall
    tool_name: str
    tool_input: dict
    input_snapshot: str | None
    handler: Callable | None
    active: bool = True
    used: bool = False
    consumed: bool = False

    def valid(self) -> bool:
        owner = self.execution.owner
        return (
            self.active
            and self.execution.active
            and _call.get() is self.execution
            and owner is not None
            and owner.valid()
            and self.input_snapshot is not None
            and _snapshot(self.tool_input) == self.input_snapshot
            and getattr(owner.llm, "tool_handlers", {}).get(self.tool_name)
            is self.handler
        )


_interactive: ContextVar[_Invocation | None] = ContextVar(
    "browser_interactive_invocation", default=None
)
_call: ContextVar[_ToolCall | None] = ContextVar("browser_tool_call", default=None)
_handler: ContextVar[_HostCapability | None] = ContextVar(
    "browser_handler_approval", default=None
)


@contextmanager
def bind_interactive(
    agent: Any,
    tool_use: dict,
    callback: Callable[[str, dict], Awaitable[bool]],
    is_current: Callable[[], bool],
) -> Iterator[None]:
    """Bind host consent to one original call, never a nested execution."""
    owner = None
    if (
        _interactive.get() is None
        and _call.get() is None
        and _browser_approval_context.get() is None
    ):
        owner = _Invocation(
            agent=agent,
            llm=getattr(agent, "llm", None),
            task=asyncio.current_task(),
            tool_use=tool_use,
            snapshot=_snapshot(tool_use),
            agent_name=agent.name,
            callback=callback,
            is_current=is_current,
        )
    token = _interactive.set(owner)
    handler_token = _handler.set(None)
    try:
        yield
    finally:
        if owner is not None:
            owner.active = False
            owner.tool_use = {}
            owner.snapshot = None
        _handler.reset(handler_token)
        _interactive.reset(token)


@contextmanager
def bind_tool_call(agent: Any, tool_use: dict) -> Iterator[_ToolCall]:
    """Claim the exact LocalAgent invocation before running any hooks."""
    owner = _interactive.get()
    if owner is not None:
        if (
            owner.claimed
            or owner.agent is not agent
            or owner.tool_use is not tool_use
            or not owner.valid()
        ):
            owner = None
        else:
            owner.claimed = True
    execution = _ToolCall(owner)
    token = _interactive.set(None)
    call_token = _call.set(execution)
    capability_token = _browser_approval_context.set(None)
    handler_token = _handler.set(None)
    try:
        yield execution
    finally:
        execution.active = False
        _handler.reset(handler_token)
        _browser_approval_context.reset(capability_token)
        _call.reset(call_token)
        _interactive.reset(token)


async def execute_with_approval(
    llm: Any, tool_name: str, tool_input: dict, handler: Callable
) -> Any:
    """Consume a dispatch capability and isolate nested registered handlers."""
    capability = _browser_approval_context.get()
    approval = None
    if isinstance(capability, _HostCapability):
        used = capability.used
        capability.used = True
        if (
            used
            or not capability.valid()
            or capability.execution.owner.llm is not llm
            or capability.tool_name != tool_name
            or capability.tool_input is not tool_input
            or capability.handler is not handler
        ):
            capability.active = False
            raise CancelOperation(
                "Browser dispatch does not match its host capability."
            )
        approval = capability
    token = _browser_approval_context.set(_HANDLER_ACTIVE)
    handler_token = _handler.set(approval)
    try:
        return await handler(**tool_input)
    finally:
        _handler.reset(handler_token)
        _browser_approval_context.reset(token)


def _discard_result(task: asyncio.Task) -> None:
    with suppress(Exception, asyncio.CancelledError):
        task.result()


def can_request_once(tool_name: str) -> bool:
    """Check live handler/host capability before preparation without consuming it."""
    approval = _handler.get()
    return (
        approval is not None
        and not approval.consumed
        and tool_name == approval.tool_name
        and approval.valid()
    )


async def request_once(tool_name: str, details: dict) -> bool:
    """Ask once for prepared details in the bound handler's owning task.

    Only explicit True from the live host is accepted. Details are copied for
    UI use, never logged or persisted. This does not authorize other tasks,
    registered calls, retries, or subsequent operations in this invocation.
    """
    if not can_request_once(tool_name):
        return False
    approval = _handler.get()
    approval.consumed = True
    if type(details) is not dict or not details:
        return False
    prepared = _snapshot(details)
    if prepared is None:
        return False
    pending = asyncio.create_task(
        approval.execution.owner.callback(tool_name, json.loads(prepared))
    )
    pending.add_done_callback(_discard_result)
    try:
        async with asyncio.timeout(120):
            while not pending.done():
                if not approval.valid() or _snapshot(details) != prepared:
                    return False
                await asyncio.wait({pending}, timeout=0.1)
            return (
                pending.result() is True
                and approval.valid()
                and _snapshot(details) == prepared
            )
    except asyncio.CancelledError:
        if asyncio.current_task().cancelling():
            raise
        return False
    except Exception:
        return False
    finally:
        if not pending.done():
            pending.cancel()
            await asyncio.wait({pending}, timeout=0.1)
