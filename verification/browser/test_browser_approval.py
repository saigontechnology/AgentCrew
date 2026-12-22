"""Offline verification of mandatory browser consent and real interactive wiring."""

from __future__ import annotations

import asyncio
import copy
import gc
import io
import json
import threading
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from loguru import logger
from rich.console import Console

from AgentCrew.modules.agents.local_agent import LocalAgent
from AgentCrew.modules.browser_automation import approval
from AgentCrew.modules.browser_automation.approval import request_once
from AgentCrew.modules.chat.message.tool_manager import ToolManager
from AgentCrew.modules.console.confirmation_handler import ConfirmationHandler
from AgentCrew.modules.console.console_ui import ConsoleUI
from AgentCrew.modules.events import EventBus
from AgentCrew.modules.events.hooks import (
    CancelOperation,
    Hook,
    HookPoints,
    HookRegistry,
)
from AgentCrew.modules.llm.base import BaseLLMService

UPLOAD = "upload_browser_file"
DIALOG = "handle_browser_dialog"
DOWNLOAD = "manage_browser_downloads"
DETAILS = {
    "files": ["approved/project-report.txt"],
    "origin": "https://example.test",
    "target_id": "tab-1",
    "element": "input-9",
    "private_marker": "NEVER-LOG-THIS-PREPARED-DETAIL",
}


class DispatchLLM:
    execute_tool = BaseLLMService.execute_tool

    def __init__(self, handlers):
        self.tool_handlers = handlers


class Approver:
    def __init__(self, action="allow_once", on_request=None):
        self.action = action
        self.on_request = on_request
        self.requests = []

    def prompt(self, request):
        self.requests.append(request)
        if self.on_request:
            self.on_request(request)
        request.respond(self.action)


@pytest.fixture(autouse=True)
def isolated_runtime(monkeypatch):
    monkeypatch.setattr(EventBus, "_instance", EventBus())
    registry = HookRegistry.get_instance()
    monkeypatch.setattr(registry, "_hooks", {})
    monkeypatch.setattr(
        ToolManager, "_load_persistent_auto_approved_tools", lambda _: set()
    )
    yield
    assert approval._interactive.get() is None
    assert approval._call.get() is None
    assert approval._handler.get() is None
    assert approval._browser_approval_context.get() is None


def _agent(handlers, *, name="interactive", llm=None):
    agent = object.__new__(LocalAgent)
    agent.name = name
    agent.llm = llm or DispatchLLM(handlers)
    agent._memory_coordinator = Mock()
    agent._tool_result_coordinator = SimpleNamespace(
        format_message=lambda kind, data: {"role": "tool", **data}
    )
    agent._tool_registrar = SimpleNamespace(
        get_tool_definition=lambda name: (
            {"name": name, "input_schema": {"type": "object"}}
            if name in agent.llm.tool_handlers
            else None
        )
    )
    return agent


def _manager(handlers, ui=None, *, llm=None):
    messages = []
    mh = SimpleNamespace(
        agent=_agent(handlers, llm=llm),
        current_conversation_id="conversation-1",
        _active_stream_session=None,
        _messages_append=messages.append,
    )
    manager = ToolManager(mh)
    mh.tool_manager = manager
    mh.resolve_tool_confirmation = manager.resolve_tool_confirmation
    if ui is not None:
        manager.set_browser_approver(ui.prompt)
    return manager, messages


def _call(name=UPLOAD, **params):
    return {"id": "invocation-1", "name": name, "input": params}


async def _sensitive(**params):
    return await request_once(UPLOAD, copy.deepcopy(DETAILS))


def _execute(manager, tool_use=None):
    return asyncio.run(manager._execute_approved_tool(tool_use or _call()))


@pytest.mark.parametrize("name", [UPLOAD, DIALOG, DOWNLOAD])
@pytest.mark.parametrize("batch", [False, True])
@pytest.mark.parametrize("auto", [False, True])
def test_real_interactive_wiring_prompts_once_after_hooks(name, batch, auto):
    order = []
    details = (
        DETAILS
        if name == UPLOAD
        else {
            "origin": "https://example.test",
            "target_id": "tab-1",
            "generation": "dialog-3",
            "message": "Confirm <untrusted> operation?",
            "response": "dismiss",
        }
        if name == DIALOG
        else {
            "action": "cancel",
            "target_id": "tab-1",
            "download_id": "download-1",
            "state": "in_progress",
        }
    )

    async def handler(**params):
        order.append("handler")
        return await request_once(name, copy.deepcopy(details))

    def before(context):
        order.append("before")
        return context

    ui = Approver(on_request=lambda _: order.append("human"))
    manager, messages = _manager({name: handler}, ui)
    manager.yolo_mode = auto
    manager.session_overrided_yolo_mode = auto
    manager._request_yolo_mode.set(auto)
    manager._auto_approved_tools = {name} if auto else set()
    manager._wait_for_tool_confirmation = Mock(
        side_effect=AssertionError("double prompt")
    )
    HookRegistry.get_instance().register(
        Hook(HookPoints.TOOL_EXECUTE, "before", before)
    )
    tool = _call(name, **({"action": "cancel"} if name == DOWNLOAD else {}))
    if batch:
        asyncio.run(manager.execute_tools_batch([tool]))
    else:
        asyncio.run(manager.execute_tool(tool))
    assert order == ["before", "handler", "human"]
    assert messages[-1]["tool_result"] is True
    assert len(ui.requests) == 1
    assert json.loads(ui.requests[0].details_text) == details
    assert not ui.requests[0].is_pending()
    assert manager._auto_approved_tools == ({name} if auto else set())
    assert manager.get_effective_yolo_mode() is auto
    assert details.get("origin", details.get("download_id")) not in repr(ui.requests[0])


@pytest.mark.parametrize(
    "action",
    ["deny", "approve", "approve_all", "enable_yolo", "always", "", None, True, {}],
)
def test_only_explicit_allow_once_is_accepted(action):
    ui = Approver(action)
    manager, _ = _manager({UPLOAD: _sensitive}, ui)
    assert _execute(manager).result is False
    assert len(ui.requests) == 1
    assert manager._auto_approved_tools == set()
    assert not manager.get_effective_yolo_mode()


def test_no_approver_and_dead_approver_deny_without_generic_prompt():
    manager, _ = _manager({UPLOAD: _sensitive})
    manager.yolo_mode = True
    manager._auto_approved_tools.add(UPLOAD)
    assert _execute(manager).result is False
    ui = Approver()
    manager.set_browser_approver(ui.prompt)
    del ui
    gc.collect()
    assert _execute(manager).result is False


def test_direct_noninteractive_and_forged_arguments_are_denied():
    llm = DispatchLLM({UPLOAD: _sensitive})
    forged = {"approved": True, "allow_once": True, "approval": "allow_once"}
    assert asyncio.run(llm.execute_tool(UPLOAD, forged)) is False
    assert asyncio.run(request_once(UPLOAD, DETAILS)) is False


@pytest.mark.parametrize(
    "change",
    [
        "name",
        "ordinary",
        "input",
        "original",
        "llm",
        "agent",
        "cancel",
        "id",
        "agent_name",
    ],
)
def test_before_hook_changes_never_reuse_original_interactive_binding(change):
    ui = Approver()
    ordinary = Mock(side_effect=AssertionError("changed tool dispatched"))
    manager, _ = _manager(
        {UPLOAD: _sensitive, DIALOG: _sensitive, "ordinary": ordinary}, ui
    )

    def before(context):
        if change == "name":
            context["tool_name"] = DIALOG
        elif change == "ordinary":
            context["tool_name"] = "ordinary"
        elif change == "input":
            context["tool_input"] = {"files": ["changed.txt"]}
        elif change == "original":
            tool["input"]["changed"] = True
        elif change == "llm":
            manager.message_handler.agent.llm = DispatchLLM({UPLOAD: _sensitive})
        elif change == "agent":
            manager.message_handler.agent = _agent({UPLOAD: _sensitive}, name="other")
        elif change == "cancel":
            return None
        elif change == "id":
            tool["id"] = "different-invocation"
        elif change == "agent_name":
            manager.message_handler.agent.name = "renamed"
        return context

    HookRegistry.get_instance().register(
        Hook(HookPoints.TOOL_EXECUTE, "before", before)
    )
    tool = _call()
    result = _execute(manager, tool)
    assert result.result is False or result.is_rejected
    assert ui.requests == []


@pytest.mark.parametrize("through_agent", [False, True])
def test_reentrant_hook_with_shared_llm_cannot_reach_host(through_agent):
    ui = Approver()
    manager, _ = _manager({UPLOAD: _sensitive}, ui)
    agent = manager.message_handler.agent
    other = _agent({}, name="delegate", llm=agent.llm)
    nested = []
    inside = False

    async def before(context):
        nonlocal inside
        if not inside:
            inside = True
            nested.append(
                await other.execute_tool_call(_call())
                if through_agent
                else await agent.llm.execute_tool(UPLOAD, {})
            )
            inside = False
        return context

    HookRegistry.get_instance().register(
        Hook(HookPoints.TOOL_EXECUTE, "before", before)
    )
    assert _execute(manager).result is True
    assert nested == [False]
    assert len(ui.requests) == 1


def test_same_task_helper_uses_once_but_registered_nested_calls_and_tasks_do_not():
    results = []
    ui = Approver()
    manager = None

    async def helper():
        return await request_once(UPLOAD, DETAILS)

    async def handler(**params):
        if params.get("nested"):
            return await request_once(UPLOAD, DETAILS)
        results.append(await asyncio.create_task(request_once(UPLOAD, DETAILS)))
        results.append(
            await manager.message_handler.agent.llm.execute_tool(
                UPLOAD, {"nested": True}
            )
        )
        results.append(
            await manager.message_handler.agent.llm.execute_tool("ordinary", {})
        )
        results.append(await request_once(DIALOG, DETAILS))
        results.append(await helper())
        results.append(await handler(nested=True))
        results.append(await request_once(UPLOAD, {**DETAILS, "element": "other"}))
        return "finished"

    manager, _ = _manager({UPLOAD: handler, "ordinary": _sensitive}, ui)
    assert _execute(manager).result == "finished"
    assert results == [False, False, False, False, True, False, False]
    assert len(ui.requests) == 1
    assert approval._interactive.get() is None
    assert approval._handler.get() is None


@pytest.mark.parametrize("outer", [UPLOAD, "relay"])
@pytest.mark.parametrize("spawn", [False, True])
def test_reentrant_tool_manager_cannot_create_fresh_interactive_scope(outer, spawn):
    ui = Approver()
    manager = None
    nested_results = []

    async def handler(**params):
        if params.get("nested"):
            return await request_once(UPLOAD, DETAILS)
        nested = manager._execute_approved_tool(_call(UPLOAD, nested=True))
        result = await asyncio.create_task(nested) if spawn else await nested
        nested_results.append(result.result)
        return await request_once(UPLOAD, DETAILS)

    manager, _ = _manager({UPLOAD: handler, "relay": handler}, ui)
    assert _execute(manager, _call(outer)).result is (outer == UPLOAD)
    assert nested_results == [False]
    assert len(ui.requests) == (1 if outer == UPLOAD else 0)


def test_ordinary_relay_cannot_borrow_interactive_host():
    ui = Approver()
    manager = None

    async def relay(**params):
        return await manager.message_handler.agent.execute_tool_call(_call())

    manager, _ = _manager({"relay": relay, UPLOAD: _sensitive}, ui)
    manager.yolo_mode = True
    assert _execute(manager, _call("relay")).result is False
    assert ui.requests == []


def test_authorization_does_not_inspect_python_frames():
    source = Path(approval.__file__).read_text()
    for mechanism in (
        "_getframe",
        "currentframe",
        "inspect.stack",
        "cr_frame",
        "f_back",
        "f_locals",
    ):
        assert mechanism not in source


@pytest.mark.parametrize("synchronous", [False, True])
def test_registered_wrappers_share_the_one_use_handler_scope(synchronous):
    async def async_wrapper(**params):
        return await _sensitive(**params)

    def sync_wrapper(**params):
        return _sensitive(**params)

    ui = Approver()
    manager, _ = _manager({UPLOAD: sync_wrapper if synchronous else async_wrapper}, ui)
    assert _execute(manager).result is True
    assert len(ui.requests) == 1


@pytest.mark.parametrize(
    "change",
    [
        "arguments",
        "details",
        "agent",
        "conversation",
        "teardown",
        "llm",
        "handler",
        "session",
    ],
)
def test_pending_prompt_is_invalidated_and_late_allow_is_ignored(change):
    async def run():
        prompted = asyncio.Event()
        loop = asyncio.get_running_loop()
        prepared = copy.deepcopy(DETAILS)

        async def handler(**params):
            return await request_once(UPLOAD, prepared)

        manager, _ = _manager({UPLOAD: handler})
        tool = _call()
        held = []

        def hold(request):
            held.append(request)
            loop.call_soon_threadsafe(prompted.set)

        class HoldingUI:
            def prompt(self, request):
                hold(request)

        holder = HoldingUI()
        manager.set_browser_approver(holder.prompt)
        task = asyncio.create_task(manager._execute_approved_tool(tool))
        await asyncio.wait_for(prompted.wait(), 1)
        if change == "arguments":
            tool["input"]["changed"] = True
        elif change == "details":
            prepared["element"] = "different"
        elif change == "agent":
            manager.message_handler.agent = _agent({UPLOAD: handler})
        elif change == "conversation":
            manager.message_handler.current_conversation_id = "another"
        elif change == "llm":
            manager.message_handler.agent.llm = DispatchLLM({UPLOAD: handler})
        elif change == "handler":
            manager.message_handler.agent.llm.tool_handlers[UPLOAD] = _sensitive
        elif change == "session":
            manager.message_handler._active_stream_session = SimpleNamespace(
                cancel_requested=True
            )
        else:
            manager.set_browser_approver(None)
        result = await asyncio.wait_for(task, 1)
        assert result.result is False
        assert not held[0].is_pending()
        held[0].respond("allow_once")
        await asyncio.sleep(0)
        assert approval._interactive.get() is None
        assert approval._handler.get() is None

    asyncio.run(run())


def test_cancellation_clears_scope_and_ignores_late_ui_response():
    async def run():
        ready = asyncio.Event()
        loop = asyncio.get_running_loop()
        requests = []

        class HoldingUI:
            def prompt(self, request):
                requests.append(request)
                loop.call_soon_threadsafe(ready.set)

        ui = HoldingUI()
        manager, _ = _manager({UPLOAD: _sensitive}, ui)
        task = asyncio.create_task(manager._execute_approved_tool(_call()))
        await asyncio.wait_for(ready.wait(), 1)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert not requests[0].is_pending()
        requests[0].respond("allow_once")
        manager.set_browser_approver(None)
        assert (await manager._execute_approved_tool(_call())).result is False

    asyncio.run(run())


def test_approver_exception_details_never_enter_logs():
    captured = []
    sink = logger.add(captured.append, format="{message}", diagnose=True)
    try:

        def fail(request):
            raise RuntimeError(request.details_text)

        ui = Approver(on_request=fail)
        manager, messages = _manager({UPLOAD: _sensitive}, ui)
        assert _execute(manager).result is False
        assert DETAILS["private_marker"] not in "".join(str(line) for line in captured)
        assert DETAILS["private_marker"] not in repr(messages)
    finally:
        logger.remove(sink)


def test_dialog_inspection_and_ordinary_tool_approval_remain_independent():
    ui = Approver()

    async def inspect_dialog(**params):
        return "inspection only"

    manager, messages = _manager(
        {DIALOG: inspect_dialog, "ordinary": inspect_dialog}, ui
    )
    asyncio.run(manager.execute_tool(_call(DIALOG, action="inspect")))
    assert ui.requests == []
    manager._wait_for_tool_confirmation = Mock()

    async def generic(tool):
        return {"action": "approve_all"}

    manager._wait_for_tool_confirmation = generic
    asyncio.run(manager.execute_tool(_call("ordinary")))
    assert manager._auto_approved_tools == {"ordinary"}
    assert messages[-1]["tool_result"] == "inspection only"
    assert ui.requests == []


@pytest.mark.parametrize(
    "choice,allowed", [("Allow once", True), ("Deny", False), (None, False)]
)
def test_real_console_entry_handler_offers_only_two_choices(choice, allowed):
    output = io.StringIO()
    input_handler = SimpleNamespace(
        _stop_input_thread=Mock(return_value=True),
        _start_input_thread=Mock(),
        get_choice_input=Mock(return_value=choice),
    )
    host = SimpleNamespace(
        console=Console(file=output),
        input_handler=input_handler,
        start_loading_animation=Mock(),
        ui_effects=SimpleNamespace(stop_loading_animation=Mock()),
    )
    host.confirmation_handler = ConfirmationHandler(host)

    class ConsoleHost:
        _on_browser_approval = ConsoleUI._on_browser_approval

    surface = ConsoleHost()
    surface.ui_effects = host.ui_effects
    surface.confirmation_handler = host.confirmation_handler
    manager, _ = _manager({UPLOAD: _sensitive})
    manager.set_browser_approver(surface._on_browser_approval)
    assert _execute(manager).result is allowed
    assert input_handler.get_choice_input.call_args.args[1] == ["Deny", "Allow once"]
    assert callable(input_handler.get_choice_input.call_args.kwargs["is_active"])
    assert "approved/project-report.txt" in output.getvalue()
    input_handler._start_input_thread.assert_called_once()


@pytest.mark.parametrize(
    "clicked,allowed", [("Allow once", True), ("Deny", False), (None, False)]
)
def test_real_gui_queue_entry_handler_plain_text_and_two_choices(
    monkeypatch, clicked, allowed
):
    from AgentCrew.modules.gui.components import tool_handlers
    from AgentCrew.modules.gui.qt_ui import ChatWindow

    instances = []

    class MessageBox:
        Icon = tool_handlers.QMessageBox.Icon
        ButtonRole = tool_handlers.QMessageBox.ButtonRole

        def __init__(self, parent):
            self.buttons = {}
            self.format = None
            instances.append(self)

        def __getattr__(self, name):
            return Mock()

        def setTextFormat(self, value):
            self.format = value

        def addButton(self, text, role):
            self.buttons[text] = object()
            return self.buttons[text]

        def clickedButton(self):
            return self.buttons.get(clicked)

    monkeypatch.setattr(tool_handlers, "QMessageBox", MessageBox)
    monkeypatch.setattr(tool_handlers, "QTimer", lambda parent: Mock())
    handler = object.__new__(tool_handlers.ToolEventHandler)
    handler.chat_window = SimpleNamespace()

    class GUIHost:
        _on_browser_approval = ChatWindow._on_browser_approval

        def _queue_ui(self, callback, value):
            callback(value)

    surface = GUIHost()
    surface.tool_event_handler = handler
    manager, _ = _manager({UPLOAD: _sensitive})
    manager.set_browser_approver(surface._on_browser_approval)
    assert _execute(manager).result is allowed
    assert list(instances[0].buttons) == ["Allow once", "Deny"]
    assert instances[0].format == tool_handlers.Qt.TextFormat.PlainText


def test_expiry_uses_bounded_deadline_and_rejects_late_response(monkeypatch):
    async def run():
        requests = []
        original_timeout = asyncio.timeout
        deadlines = []

        def quick_timeout(seconds):
            deadlines.append(seconds)
            return original_timeout(0.01)

        class HoldingUI:
            def prompt(self, request):
                requests.append(request)

        monkeypatch.setattr(approval.asyncio, "timeout", quick_timeout)
        ui = HoldingUI()
        manager, _ = _manager({UPLOAD: _sensitive}, ui)
        result = await manager._execute_approved_tool(_call())
        assert result.result is False
        assert deadlines == [120]
        assert len(requests) == 1
        assert not requests[0].is_pending()
        requests[0].respond("allow_once")
        await asyncio.sleep(0)

    asyncio.run(run())


def test_before_after_hooks_and_inherited_dispatch_tasks_have_no_approval():
    ui = Approver()
    manager, _ = _manager({UPLOAD: _sensitive}, ui)
    results = []

    async def before(context):
        results.append(await request_once(UPLOAD, DETAILS))
        results.append(
            await asyncio.create_task(
                manager.message_handler.agent.llm.execute_tool(UPLOAD, {})
            )
        )
        return context

    async def after(context, result):
        results.append(await request_once(UPLOAD, DETAILS))
        return result

    registry = HookRegistry.get_instance()
    registry.register(Hook(HookPoints.TOOL_EXECUTE, "before", before))
    registry.register(Hook(HookPoints.TOOL_EXECUTE, "after", after))
    assert _execute(manager).result is True
    assert results == [False, False, False]
    assert len(ui.requests) == 1


@pytest.mark.parametrize("action", ["allow_once", "deny"])
def test_two_sensitive_operations_require_independent_prompts(action):
    ui = Approver(action)
    manager, messages = _manager({UPLOAD: _sensitive}, ui)
    manager.yolo_mode = True
    first = _call()
    second = {**_call(), "id": "invocation-2"}
    asyncio.run(manager.execute_tools_batch([first, second]))
    assert len(ui.requests) == 2
    assert [msg["tool_result"] for msg in messages] == [action == "allow_once"] * 2
    ui.requests[0].respond("allow_once")
    assert not ui.requests[1].is_pending()


def test_retained_capability_is_revoked_and_releases_argument_snapshots():
    retained = []

    async def handler(**params):
        retained.append(approval._handler.get())
        return await request_once(UPLOAD, DETAILS)

    ui = Approver()
    manager, _ = _manager({UPLOAD: handler}, ui)
    assert _execute(manager).result is True
    assert not retained[0].active
    assert not retained[0].execution.active
    assert not retained[0].execution.owner.active
    assert retained[0].used
    assert retained[0].consumed
    assert retained[0].tool_input == {}
    assert retained[0].input_snapshot is None
    assert retained[0].execution.owner.tool_use == {}
    assert retained[0].execution.owner.snapshot is None


def test_console_choice_expiry_dismisses_and_default_path_is_unchanged(monkeypatch):
    from prompt_toolkit.shortcuts.choice_input import ChoiceInput

    from AgentCrew.modules.console.input_handler import InputHandler

    class Application:
        is_running = True
        is_done = False

        def __init__(self):
            self.result = None
            self.background = None
            self.pre_runs = []

        def exit(self, *, result):
            self.result = result
            self.is_done = True

        def create_background_task(self, coro):
            self.background = asyncio.create_task(coro)

        def run(self, pre_run=None):
            self.pre_runs.append(pre_run)
            if pre_run is None:
                return "ordinary choice"

            async def run():
                pre_run()
                await self.background
                return self.result

            return asyncio.run(run())

    app = Application()
    monkeypatch.setattr(ChoiceInput, "_create_application", lambda self: app)
    handler = object.__new__(InputHandler)
    assert (
        handler.get_choice_input(
            "Consent?", ["Deny", "Allow once"], is_active=lambda: False
        )
        == ""
    )
    assert app.is_done
    assert handler.get_choice_input("Ordinary?", ["yes", "no"]) == "ordinary choice"
    assert app.pre_runs[-1] is None


def test_console_shutdown_does_not_restart_input():
    from threading import Event

    closing = Event()
    input_handler = SimpleNamespace(
        _stop_input_thread=Mock(return_value=True),
        _start_input_thread=Mock(),
        get_choice_input=Mock(side_effect=lambda *args, **kwargs: closing.set()),
    )
    host = SimpleNamespace(
        console=Console(file=io.StringIO()),
        input_handler=input_handler,
        start_loading_animation=Mock(),
        _closing=closing,
    )
    responses = []
    request = approval.BrowserApprovalRequest(
        UPLOAD, "plain", responses.append, lambda: True
    )
    ConfirmationHandler(host).display_browser_approval_request(request)
    assert responses == ["deny"]
    input_handler._start_input_thread.assert_not_called()
    host.start_loading_animation.assert_not_called()


def test_gui_timer_dismisses_expired_prompt(monkeypatch):
    from AgentCrew.modules.gui.components import tool_handlers

    calls = []
    pending = True

    class MessageBox:
        Icon = tool_handlers.QMessageBox.Icon
        ButtonRole = tool_handlers.QMessageBox.ButtonRole

        def __init__(self, parent):
            self.rejected = False

        def __getattr__(self, name):
            return Mock()

        def exec(self):
            nonlocal pending
            pending = False
            timer.callback()
            assert self.rejected

        def reject(self):
            self.rejected = True

        def clickedButton(self):
            return None

    class Timer:
        def __init__(self):
            self.callback = None
            self.timeout = SimpleNamespace(connect=self.connect)
            self.stop = Mock()

        def connect(self, callback):
            self.callback = callback

        def start(self, milliseconds):
            assert milliseconds == 100

    timer = Timer()
    monkeypatch.setattr(tool_handlers, "QMessageBox", MessageBox)
    monkeypatch.setattr(tool_handlers, "QTimer", lambda parent: timer)
    handler = object.__new__(tool_handlers.ToolEventHandler)
    handler.chat_window = SimpleNamespace()
    request = approval.BrowserApprovalRequest(
        UPLOAD, "plain", calls.append, lambda: pending
    )
    handler.handle_browser_approval_required(request)
    assert calls == ["deny"]
    timer.stop.assert_called_once()


@pytest.mark.parametrize("provider", ["anthropic", "openai", "responses", "google"])
@pytest.mark.parametrize("wrapper", ["direct", "async", "sync"])
def test_real_provider_registration_supports_handlers_wrappers_and_nested_dispatch(
    provider, wrapper
):
    import importlib

    module, class_name = {
        "anthropic": ("AgentCrew.modules.anthropic.service", "AnthropicService"),
        "openai": ("AgentCrew.modules.openai.service", "OpenAIService"),
        "responses": (
            "AgentCrew.modules.openai.response_service",
            "OpenAIResponseService",
        ),
        "google": ("AgentCrew.modules.google.native_service", "GoogleAINativeService"),
    }[provider]
    service_type = getattr(importlib.import_module(module), class_name)
    llm = object.__new__(service_type)
    llm.tools = []
    llm.tool_handlers = {}
    llm.tool_definitions = []
    nested = []

    async def handler(**params):
        if params.get("nested"):
            return await request_once(UPLOAD, DETAILS)
        nested.append(await llm.execute_tool(UPLOAD, {"nested": True}))
        nested.append(await llm.execute_tool("ordinary", {}))
        allowed = await request_once(UPLOAD, copy.deepcopy(DETAILS))
        nested.append(await request_once(UPLOAD, DETAILS))
        return allowed

    async def async_wrapper(**params):
        return await handler(**params)

    def sync_wrapper(**params):
        return handler(**params)

    registered = {"direct": handler, "async": async_wrapper, "sync": sync_wrapper}[
        wrapper
    ]
    for name, function in ((UPLOAD, registered), ("ordinary", _sensitive)):
        definition = {
            "type": "function",
            "function": {
                "name": name,
                "description": "Offline approval verification",
                "parameters": {"type": "object", "properties": {}},
            },
        }
        llm.register_tool(definition, function)
        assert llm.tool_handlers[name] is function
    assert service_type.execute_tool is BaseLLMService.execute_tool
    ui = Approver()
    manager, _ = _manager({}, ui, llm=llm)
    assert _execute(manager).result is True
    assert nested == [False, False, False]
    assert len(ui.requests) == 1
    assert asyncio.run(llm.execute_tool(UPLOAD, {"nested": True})) is False


def test_dispatch_capability_cannot_skip_agent_entry_repeat_or_outlive_its_scope():
    async def run():
        agent = _agent({UPLOAD: _sensitive})
        tool = _call()
        prompted = []

        async def human(name, details):
            prompted.append((name, details))
            return True

        with approval.bind_interactive(agent, tool, human, lambda: True):
            assert await agent.llm.execute_tool(UPLOAD, {}) is False
            with approval.bind_tool_call(agent, tool) as execution:
                assert await request_once(UPLOAD, DETAILS) is False
                with execution.dispatch(UPLOAD, tool["input"]):
                    retained = approval._browser_approval_context.get()
                    assert await agent.llm.execute_tool(UPLOAD, tool["input"]) is True
                    with pytest.raises(CancelOperation):
                        await agent.llm.execute_tool(UPLOAD, tool["input"])
                with (
                    pytest.raises(CancelOperation),
                    execution.dispatch(UPLOAD, tool["input"]),
                ):
                    pytest.fail("reused dispatch entered")
            with (
                approval.bind_tool_call(agent, tool) as repeated,
                repeated.dispatch(UPLOAD, tool["input"]),
            ):
                assert await agent.llm.execute_tool(UPLOAD, tool["input"]) is False
        token = approval._browser_approval_context.set(retained)
        try:
            with pytest.raises(CancelOperation):
                await agent.llm.execute_tool(UPLOAD, tool["input"])
        finally:
            approval._browser_approval_context.reset(token)
        assert len(prompted) == 1

    asyncio.run(run())


@pytest.mark.parametrize("change", ["llm", "name", "input", "input_copy"])
def test_capability_only_matches_the_exact_final_llm_dispatch(change):
    async def run():
        agent = _agent({UPLOAD: _sensitive, DIALOG: _sensitive})
        other = DispatchLLM({UPLOAD: _sensitive})
        human = Mock(side_effect=AssertionError("mismatched dispatch prompted"))
        tool = _call()
        with (
            approval.bind_interactive(agent, tool, human, lambda: True),
            approval.bind_tool_call(agent, tool) as execution,
            execution.dispatch(UPLOAD, tool["input"]),
        ):
            llm = other if change == "llm" else agent.llm
            name = DIALOG if change == "name" else UPLOAD
            params = (
                {"changed": True}
                if change == "input"
                else {}
                if change == "input_copy"
                else tool["input"]
            )
            with pytest.raises(CancelOperation):
                await llm.execute_tool(name, params)
            with pytest.raises(CancelOperation):
                await agent.llm.execute_tool(UPLOAD, tool["input"])
        human.assert_not_called()

    asyncio.run(run())


@pytest.mark.parametrize("spawn", [False, True])
def test_reentrant_same_agent_same_original_call_cannot_claim_before_hook_scope(spawn):
    ui = Approver()
    manager, _ = _manager({UPLOAD: _sensitive}, ui)
    tool = _call()
    entered = False
    nested = []

    async def before(context):
        nonlocal entered
        if not entered:
            entered = True
            invocation = manager.message_handler.agent.execute_tool_call(tool)
            nested.append(
                await asyncio.create_task(invocation) if spawn else await invocation
            )
        return context

    HookRegistry.get_instance().register(
        Hook(HookPoints.TOOL_EXECUTE, "before", before)
    )
    assert _execute(manager, tool).result is True
    assert nested == [False]
    assert len(ui.requests) == 1


@pytest.mark.parametrize("rewrite", [False, True])
def test_ordinary_calls_preserve_hooks_and_do_not_gain_browser_consent(rewrite):
    seen = []
    ui = Approver()

    async def ordinary(**params):
        seen.append(params)
        return "ordinary result"

    manager, _ = _manager({"ordinary": ordinary, UPLOAD: _sensitive}, ui)

    async def before(context):
        if rewrite:
            context["tool_name"] = UPLOAD
        else:
            context["tool_input"] = {"changed": True}
        return context

    HookRegistry.get_instance().register(
        Hook(HookPoints.TOOL_EXECUTE, "before", before)
    )
    result = _execute(manager, _call("ordinary", original=True))
    assert result.result == (False if rewrite else "ordinary result")
    assert seen == ([] if rewrite else [{"changed": True}])
    assert ui.requests == []


@pytest.mark.parametrize(
    "data", [(1, 2), {1: "coerced key"}, float("inf"), float("nan"), {"set"}]
)
def test_non_json_tool_arguments_do_not_receive_host_consent(data):
    ui = Approver()
    manager, _ = _manager({UPLOAD: _sensitive}, ui)
    assert _execute(manager, _call(data=data)).result is False
    assert ui.requests == []


@pytest.mark.parametrize(
    "details",
    [{}, {"value": (1, 2)}, {1: "key"}, {"value": float("nan")}, ["not a dict"]],
)
def test_invalid_prepared_details_consume_the_request_without_prompting(details):
    async def handler(**params):
        return [
            await request_once(UPLOAD, details),
            await request_once(UPLOAD, DETAILS),
        ]

    ui = Approver()
    manager, _ = _manager({UPLOAD: handler}, ui)
    assert _execute(manager).result == [False, False]
    assert ui.requests == []


def test_direct_noninteractive_handler_and_agent_have_no_host_scope():
    assert asyncio.run(_sensitive()) is False
    agent = _agent({UPLOAD: _sensitive})
    assert asyncio.run(agent.execute_tool_call(_call())) is False


@pytest.mark.parametrize("name", [UPLOAD, DIALOG])
@pytest.mark.parametrize("action", ["allow_once", "deny", None])
def test_production_advanced_handlers_dispatch_only_the_approved_prepared_operation(
    name, action
):
    from AgentCrew.modules.browser_automation import advanced_tools

    order = []
    operation = SimpleNamespace(
        details=copy.deepcopy(DETAILS), cancelled=threading.Event()
    )

    def prepare(*args):
        order.append("prepared")
        return operation

    def dispatch(prepared):
        assert prepared is operation
        order.append("dispatched")
        return {"success": True}

    service = SimpleNamespace(
        prepare_browser_upload=Mock(side_effect=prepare),
        upload_browser_file=Mock(side_effect=dispatch),
        discard_browser_upload=Mock(),
        prepare_browser_dialog=Mock(side_effect=prepare),
        handle_browser_dialog=Mock(side_effect=dispatch),
    )
    handler = (
        advanced_tools.get_upload_browser_file_tool_handler(service)
        if name == UPLOAD
        else advanced_tools.get_handle_browser_dialog_tool_handler(service)
    )
    params = (
        {"element_uuid": "input-9", "files": ["approved/project-report.txt"]}
        if name == UPLOAD
        else {"action": "dismiss", "dialog_id": "dialog-3"}
    )
    ui = (
        Approver(action, on_request=lambda _: order.append("human"))
        if action is not None
        else None
    )
    manager, _ = _manager({name: handler}, ui)
    result = _execute(manager, _call(name, **params))
    if action == "allow_once":
        assert json.loads(result.result) == {"success": True}
        assert order == ["prepared", "human", "dispatched"]
    else:
        assert result.is_error
        assert "One-time interactive human approval is required" in result.result
        assert order == (
            ["prepared", "human"] if ui else [] if name == UPLOAD else ["prepared"]
        )
        service.upload_browser_file.assert_not_called()
        service.handle_browser_dialog.assert_not_called()
    if name == UPLOAD:
        if ui is None:
            service.prepare_browser_upload.assert_not_called()
            service.discard_browser_upload.assert_not_called()
        else:
            service.discard_browser_upload.assert_called_once_with(operation)
    if ui is not None:
        assert len(ui.requests) == 1
        assert json.loads(ui.requests[0].details_text) == operation.details
    if name == DIALOG:
        assert operation.cancelled.is_set()


def test_non_awaitable_sync_handler_is_not_silently_coerced():
    ui = Approver()
    manager, _ = _manager({UPLOAD: lambda **params: True}, ui)
    assert _execute(manager).is_error
    assert ui.requests == []


def test_successful_consent_does_not_yield_after_final_validity_check(monkeypatch):
    original_wait = asyncio.wait

    async def checked_wait(tasks, **kwargs):
        assert not all(task.done() for task in tasks), "post-approval yield"
        return await original_wait(tasks, **kwargs)

    monkeypatch.setattr(approval.asyncio, "wait", checked_wait)
    ui = Approver()
    manager, _ = _manager({UPLOAD: _sensitive}, ui)
    assert _execute(manager).result is True


def test_cancelled_host_callback_is_denial_not_caller_cancellation():
    async def cancel(name, details):
        raise asyncio.CancelledError

    ui = Approver()
    manager, _ = _manager({UPLOAD: _sensitive}, ui)
    manager._request_browser_approval = cancel
    assert _execute(manager).result is False


def test_timeout_cleanup_does_not_wait_forever_for_callback_cancellation(monkeypatch):
    async def run():
        release = asyncio.Event()
        callbacks = []
        original_timeout = asyncio.timeout

        async def stubborn(name, details):
            callbacks.append(asyncio.current_task())
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                await release.wait()
            return True

        monkeypatch.setattr(
            approval.asyncio, "timeout", lambda seconds: original_timeout(0.01)
        )
        ui = Approver()
        manager, _ = _manager({UPLOAD: _sensitive}, ui)
        manager._request_browser_approval = stubborn
        task = asyncio.create_task(manager._execute_approved_tool(_call()))
        try:
            done, _ = await asyncio.wait({task}, timeout=0.5)
            assert task in done
            assert task.result().result is False
        finally:
            release.set()
            await asyncio.gather(*callbacks, return_exceptions=True)
            await task

    asyncio.run(run())
