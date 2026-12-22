"""Offline advanced-tool integration through real registration and host consent."""

from __future__ import annotations

import asyncio
import copy
import inspect
import json
import socket
import subprocess
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from AgentCrew.modules.agents.local_agent import LocalAgent
from AgentCrew.modules.agents.tool_registrar import AgentToolRegistrar
from AgentCrew.modules.browser_automation import (
    advanced_service,
    advanced_tools,
    downloads,
)
from AgentCrew.modules.browser_automation import service as browser
from AgentCrew.modules.browser_automation.element_identity import CheckedFileInput
from AgentCrew.modules.browser_automation.file_transfers import TransferError
from AgentCrew.modules.browser_automation.targets import BrowserPageSession
from AgentCrew.modules.chat.message.tool_manager import ToolManager
from AgentCrew.modules.events import EventBus
from AgentCrew.modules.events.hooks import Hook, HookPoints, HookRegistry
from AgentCrew.modules.llm.base import BaseLLMService
from verification.browser.test_browser_events import (
    _eventually,
    _opening,
    live_browser_events,
)
from verification.browser.test_browser_events import running as running_events

__all__ = ["live_browser_events", "running_events"]

UPLOAD = "upload_browser_file"
DIALOG = "handle_browser_dialog"
NAMES = {UPLOAD, DIALOG, "manage_browser_downloads", "view_browser_network_log"}


class FakeProvider:
    execute_tool = BaseLLMService.execute_tool

    def __init__(self):
        self.tool_handlers = {}
        self.definitions = {}

    def register_tool(self, definition, handler):
        from AgentCrew.modules.tools.utils import extract_tool_name

        name = extract_tool_name(definition)
        self.definitions[name] = definition
        self.tool_handlers[name] = handler


class Approver:
    def __init__(self, action="allow_once", change=None):
        self.action = action
        self.change = change
        self.requests = []

    def prompt(self, request):
        self.requests.append(request)
        if self.change:
            self.change()
        request.respond(self.action)


class Listener:
    def __init__(self):
        self.snapshot = {
            "dialog_id": "dialog-1",
            "type": "prompt",
            "origin": "https://destination.test",
            "message": "Exact native <question>",
        }
        self.responded = []

    def pending_dialog(self):
        if self.snapshot is None:
            return None
        return {
            **self.snapshot,
            "message": "[Dialog message redacted]",
        }

    def dialog_approval_details(self, dialog_id):
        if self.snapshot and self.snapshot["dialog_id"] == dialog_id:
            return copy.deepcopy(self.snapshot)
        return None

    def respond_dialog(self, dialog_id, action, prompt_text=None):
        self.responded.append((dialog_id, action, prompt_text))
        self.snapshot = None
        return {"success": True}

    def get_network_logs(self, **kwargs):
        return [{"method": "GET", "status": 200, "resource_type": "Fetch"}]

    def start(self, remote_tab=None):
        self.remote_tab = remote_tab

    def stop(self):
        pass


@pytest.fixture(autouse=True)
def offline(monkeypatch, request):
    monkeypatch.delenv("AGENTCREW_BROWSER_CDP_URL", raising=False)
    monkeypatch.delenv("AGENTCREW_DOCKER", raising=False)
    monkeypatch.setattr(EventBus, "_instance", EventBus())
    monkeypatch.setattr(HookRegistry.get_instance(), "_hooks", {})
    monkeypatch.setattr(
        ToolManager, "_load_persistent_auto_approved_tools", lambda _: set()
    )
    if "live_browser_events" in request.fixturenames:
        return
    for owner, name in (
        (socket.socket, "connect"),
        (socket, "create_connection"),
        (subprocess, "Popen"),
    ):
        monkeypatch.setattr(
            owner, name, Mock(side_effect=AssertionError("Offline only"))
        )
    monkeypatch.setattr(browser, "ChromeManager", Mock())
    monkeypatch.setattr(browser, "ConsoleListener", Mock())
    monkeypatch.setattr(browser.requests, "get", Mock())
    monkeypatch.setattr(browser.requests, "put", Mock())
    monkeypatch.setattr(browser, "connect_remote_tab", Mock())


@pytest.fixture
def service(monkeypatch, tmp_path):
    (tmp_path / "approved.txt").write_text("safe fixture")
    svc = browser.BrowserAutomationService(project_root=tmp_path)
    process = SimpleNamespace(pid=4321, poll=lambda: None)
    svc.chrome_manager.chrome_process = process
    first = _session("page-1")
    active = _session("page-2")
    svc._registry.add(first)
    svc._registry.add(active)
    svc._activate(active)
    state = {
        "node": 17,
        "document": 10,
        "multiple": False,
        "accept": ".txt",
        "origin": "https://destination.test",
        "selection": True,
        "stale": False,
    }
    interface = first.chrome_interface
    attached = {}
    connection = Mock()

    def transfer_command(method, params=None, session_id=None):
        params = params or {}
        if method == "SystemInfo.getProcessInfo":
            return {"processInfo": [{"type": "browser", "id": 4321}]}
        if method == "Target.getTargetInfo":
            target_id = params.get("targetId") or attached[session_id]
            return {"targetInfo": {"targetId": target_id, "type": "page"}}
        if method == "Target.attachToTarget":
            attached["transfer-session"] = params["targetId"]
            return {"sessionId": "transfer-session"}
        if method == "Target.detachFromTarget":
            attached.pop(params["sessionId"])
        if method == "DOM.setFileInputFiles":
            assert attached[session_id] == first.target_id
            return svc._cdp_result(interface.DOM.setFileInputFiles(**params))
        return {}

    connection.command.side_effect = transfer_command
    monkeypatch.setattr(downloads, "_LocalCDPConnection", Mock(return_value=connection))
    interface.Page.getFrameTree.side_effect = lambda: {
        "result": {
            "frameTree": {
                "frame": {
                    "id": "frame-1",
                    "url": state["origin"] + "/upload",
                    "loaderId": "loader-1",
                    "securityOrigin": state["origin"],
                }
            }
        }
    }
    interface.DOM.describeNode.side_effect = lambda **kw: {
        "result": {
            "node": {
                "nodeName": "INPUT",
                "backendNodeId": state["node"],
                "attributes": ["type", "file", "accept", state["accept"]],
            }
        }
    }
    interface.DOM.setFileInputFiles.return_value = {"result": {}}
    interface.DOM.resolveNode.return_value = {
        "result": {"object": {"objectId": "native-node"}}
    }

    def call_function(**kwargs):
        if kwargs["functionDeclaration"] == "function(){ return this.files; }":
            return {"result": {"result": {"objectId": "native-files"}}}
        return {"result": {"result": {"value": state["selection"]}}}

    interface.Runtime.callFunctionOn.side_effect = call_function

    @contextmanager
    def checked(element_uuid, target_id=None):
        assert svc._advanced.session(target_id) is first
        if state["stale"] or element_uuid != "input-1":
            raise ValueError("stale native reference")
        yield CheckedFileInput(
            interface,
            first.target_id,
            state["document"],
            state["node"],
            state["multiple"],
            state["accept"],
            element_uuid,
            "frame-1",
        )

    monkeypatch.setattr(svc, "checked_file_input", checked)
    monkeypatch.setattr(
        svc,
        "resolve_file_input",
        lambda *args: {
            "success": True,
            "backend_node_id": state["node"],
            "multiple": state["multiple"],
            "accept": state["accept"],
        },
    )
    yield svc, first, active, state, tmp_path
    svc.cleanup()


def _session(target_id):
    interface = Mock()
    interface.Target.getTargetInfo.return_value = {
        "result": {"targetInfo": {"targetId": target_id, "type": "page"}}
    }
    return BrowserPageSession(
        target_id,
        {"id": target_id, "type": "page"},
        f"ws://localhost:9222/devtools/page/{target_id}",
        True,
        chrome_interface=interface,
        console_listener=Listener(),
        connected=True,
    )


def _manager(service, ui=None, *, all_browser=False):
    agent = object.__new__(LocalAgent)
    agent.name = "interactive-fixture"
    agent.llm = FakeProvider()
    agent.excluded_tools = []
    agent.tool_definitions = {}
    agent.tool_prompts = []
    agent._memory_coordinator = Mock()
    agent._tool_result_coordinator = SimpleNamespace(
        format_message=lambda kind, data: {"role": "tool", **data}
    )
    agent._tool_registrar = AgentToolRegistrar(agent)
    if all_browser:
        from AgentCrew.modules.browser_automation.tool import register

        register(service, agent)
    else:
        advanced_tools.register(service, agent)
    for definition, factory, instance in agent.tool_definitions.values():
        agent.llm.register_tool(definition(), factory(instance))
    messages = []
    host = SimpleNamespace(
        agent=agent,
        current_conversation_id="fixture-conversation",
        _active_stream_session=None,
        _messages_append=messages.append,
    )
    manager = ToolManager(host)
    if ui is not None:
        manager.set_browser_approver(ui.prompt)
    return manager


def _tool(name=UPLOAD, **args):
    return {"id": "call-1", "name": name, "input": args}


def _upload(**args):
    return _tool(
        element_uuid="input-1", files=["approved.txt"], target_id="page-1", **args
    )


def _execute(manager, tool):
    return asyncio.run(manager._execute_approved_tool(tool))


def test_real_browser_registration_exposes_all_async_schemas(service):
    svc, *_ = service
    manager = _manager(svc, all_browser=True)
    provider = manager.message_handler.agent.llm
    assert NAMES <= provider.definitions.keys()
    assert all(
        inspect.iscoroutinefunction(provider.tool_handlers[name]) for name in NAMES
    )
    for name in NAMES:
        schema = provider.definitions[name]["function"]["parameters"]
        assert schema["additionalProperties"] is False
        assert "target_id" in schema["properties"]
        assert "consent" not in schema["properties"]
    assert (
        provider.definitions["open_browser_target"]["function"]["parameters"][
            "properties"
        ]["isolated_downloads"]["default"]
        is False
    )


def test_approved_upload_is_exact_target_bound_and_staging_is_retained(
    service, monkeypatch, tmp_path
):
    svc, target, active, state, _root = service
    other = tmp_path / "changed-cwd"
    other.mkdir()
    monkeypatch.chdir(other)
    ui = Approver()
    result = _execute(_manager(svc, ui), _upload())
    assert not result.is_error, result.result
    payload = json.loads(result.result)
    assert payload == {
        "success": True,
        "target_id": "page-1",
        "selected_count": 1,
        "verified": True,
        "submitted": False,
    }
    assert "approved.txt" not in result.result
    target.chrome_interface.DOM.setFileInputFiles.assert_called_once()
    assert svc._active_session is active
    assert len(ui.requests) == 1
    details = json.loads(ui.requests[0].details_text)
    assert details["destination_origin"] == "https://destination.test"
    assert details["files"] == [{"relative_path": "approved.txt", "size_bytes": 12}]
    paths = target.chrome_interface.DOM.setFileInputFiles.call_args.kwargs["files"]
    assert Path(paths[0]).read_text() == "safe fixture"
    assert len(target.staged_uploads) == 1
    state["selection"] = False
    svc._advanced.reap_uploads(target)
    assert not target.staged_uploads
    assert not Path(paths[0]).exists()


@pytest.mark.parametrize("approval", [None, "deny_once", "allow_always"])
def test_unavailable_or_non_once_consent_stages_nothing(service, monkeypatch, approval):
    svc, target, *_ = service
    ui = Approver(approval) if approval else None
    prep = svc._advanced._uploads()
    stage = Mock(wraps=prep.stage)
    monkeypatch.setattr(prep, "stage", stage)
    manager = _manager(svc, ui)
    manager.yolo_mode = True
    manager.session_overrided_yolo_mode = True
    manager._auto_approved_tools = NAMES
    result = _execute(manager, _upload())
    assert result.is_error
    stage.assert_not_called()
    target.chrome_interface.DOM.setFileInputFiles.assert_not_called()
    assert not prep._plans


@pytest.mark.parametrize(
    "field,value",
    [
        ("node", 18),
        ("document", 11),
        ("origin", "https://changed.test"),
        ("accept", ""),
        ("multiple", True),
        ("stale", True),
    ],
)
def test_upload_revalidates_native_identity_after_human_approval(service, field, value):
    svc, target, active, state, _ = service
    ui = Approver(change=lambda: state.update({field: value}))
    result = _execute(_manager(svc, ui), _upload())
    assert result.is_error
    target.chrome_interface.DOM.setFileInputFiles.assert_not_called()
    assert svc._active_session is active
    assert not target.staged_uploads


def test_upload_changed_file_fails_after_approval_without_selection(service):
    svc, target, _, _, root = service
    ui = Approver(change=lambda: (root / "approved.txt").write_text("changed"))
    result = _execute(_manager(svc, ui), _upload())
    assert result.is_error
    target.chrome_interface.DOM.setFileInputFiles.assert_not_called()
    assert not target.staged_uploads


def test_upload_target_replacement_fails_after_approval(service):
    svc, target, *_ = service
    ui = Approver(change=lambda: svc._registry.add(_session(target.target_id)))
    result = _execute(_manager(svc, ui), _upload())
    assert result.is_error
    target.chrome_interface.DOM.setFileInputFiles.assert_not_called()


def test_modified_tool_args_during_confirmation_fail_closed(service):
    svc, target, *_ = service
    tool = _upload()
    ui = Approver(change=lambda: tool["input"]["files"].append("unapproved.txt"))
    result = _execute(_manager(svc, ui), tool)
    assert result.is_error
    target.chrome_interface.DOM.setFileInputFiles.assert_not_called()


def test_before_hook_cannot_substitute_upload_args(service):
    svc, target, *_ = service
    ui = Approver()
    manager = _manager(svc, ui)

    def replace(context):
        context["tool_input"]["target_id"] = "page-2"
        return context

    HookRegistry.get_instance().register(
        Hook(HookPoints.TOOL_EXECUTE, "before", replace)
    )
    result = _execute(manager, _upload())
    assert result.is_error or result.is_rejected
    target.chrome_interface.DOM.setFileInputFiles.assert_not_called()
    assert not ui.requests


def test_direct_or_nested_handler_has_no_host_consent(service):
    svc, target, *_ = service
    manager = _manager(svc, Approver())
    handler = manager.message_handler.agent.llm.tool_handlers[UPLOAD]
    with pytest.raises(RuntimeError, match="interactive human approval"):
        asyncio.run(handler(**_upload()["input"]))
    target.chrome_interface.DOM.setFileInputFiles.assert_not_called()


@pytest.mark.parametrize(
    "extra",
    [
        {"consent": True},
        {"origin": "https://forged.test"},
        {"backend_node_id": 17},
        {"document_id": 10},
    ],
)
def test_model_identity_and_consent_fields_are_rejected_by_real_schema(service, extra):
    svc, target, *_ = service
    manager = _manager(svc, Approver())
    tool = _upload(**extra)
    result = manager._validate_tool_use(tool)
    assert result is not None and result.is_error
    target.chrome_interface.DOM.setFileInputFiles.assert_not_called()


def test_dialog_inspect_is_read_only_even_when_page_cdp_is_blocked(service):
    svc, target, active, *_ = service
    target.chrome_interface.Page.getFrameTree.side_effect = AssertionError(
        "blocked by dialog"
    )
    ui = Approver()
    result = _execute(_manager(svc, ui), _tool(DIALOG, target_id="page-1"))
    assert not result.is_error, result.result
    assert "Exact native" not in result.result
    assert "Exact default" not in result.result
    assert not ui.requests and not target.console_listener.responded
    assert svc._active_session is active
    target.chrome_interface.Page.getFrameTree.assert_not_called()


def test_dialog_exact_native_text_and_prompt_response_are_only_in_human_confirmation(
    service,
):
    svc, target, active, *_ = service
    ui = Approver()
    result = _execute(
        _manager(svc, ui),
        _tool(
            DIALOG,
            action="prompt",
            dialog_id="dialog-1",
            prompt_text="Exact response",
            target_id="page-1",
        ),
    )
    assert not result.is_error, result.result
    details = json.loads(ui.requests[0].details_text)
    assert details["message"] == "Exact native <question>"
    assert "default_prompt" not in details
    assert "generation" not in details
    assert details["prompt_response"] == "Exact response"
    assert "Exact" not in result.result
    assert target.console_listener.responded == [
        ("dialog-1", "prompt", "Exact response")
    ]
    assert svc._active_session is active
    target.chrome_interface.Page.getFrameTree.assert_not_called()


@pytest.mark.parametrize("change", ["dialog_id", "message", "type", "origin", "closed"])
def test_dialog_changes_after_consent_never_dispatch(service, change):
    svc, target, *_ = service

    def changed():
        if change == "closed":
            target.console_listener.snapshot = None
        else:
            target.console_listener.snapshot[change] = "changed"

    ui = Approver(change=changed)
    result = _execute(
        _manager(svc, ui),
        _tool(DIALOG, action="dismiss", dialog_id="dialog-1", target_id="page-1"),
    )
    assert result.is_error
    assert not target.console_listener.responded


def test_dialog_missing_exact_details_fails_closed(service):
    svc, target, *_ = service
    target.console_listener.snapshot.pop("message")
    ui = Approver()
    result = _execute(
        _manager(svc, ui),
        _tool(DIALOG, action="dismiss", dialog_id="dialog-1", target_id="page-1"),
    )
    assert result.is_error
    assert not ui.requests
    assert not target.console_listener.responded


@pytest.mark.parametrize(
    "method,args",
    [
        ("view_browser_network_log", ()),
        ("inspect_browser_dialog", ()),
        ("manage_browser_downloads", ()),
        ("prepare_browser_upload", ("input-1", ["approved.txt"])),
    ],
)
def test_unowned_or_missing_target_refused_before_connection(
    service, monkeypatch, method, args
):
    svc, *_ = service
    connection = Mock(side_effect=AssertionError("must not connect"))
    monkeypatch.setattr(svc, "_ensure_session_connected", connection)
    with pytest.raises(TransferError, match="unknown|owned"):
        getattr(svc, method)(*args, target_id="unowned")
    svc._activate(None)
    with pytest.raises(TransferError, match="owned"):
        getattr(svc, method)(*args)
    connection.assert_not_called()


def test_network_is_target_specific_and_keeps_active_alias(service):
    svc, target, active, *_ = service
    result = _execute(
        _manager(svc), _tool("view_browser_network_log", target_id=target.target_id)
    )
    assert not result.is_error, result.result
    assert json.loads(result.result)["logs"][0]["resource_type"] == "Fetch"
    assert svc._active_session is active


@pytest.mark.parametrize("ownership", ["missing", "exited", "bad-pid"])
def test_upload_requires_live_concrete_local_process_before_connection(
    service, monkeypatch, ownership
):
    svc, target, *_ = service
    if ownership == "missing":
        svc.chrome_manager.chrome_process = None
    elif ownership == "exited":
        svc.chrome_manager.chrome_process.poll = lambda: 0
    else:
        svc.chrome_manager.chrome_process.pid = True
    ui = Approver()
    result = _execute(_manager(svc, ui), _upload())
    assert result.is_error
    downloads._LocalCDPConnection.assert_not_called()
    target.chrome_interface.DOM.setFileInputFiles.assert_not_called()
    assert not target.staged_uploads


@pytest.mark.parametrize("mismatch", ["pid", "root-target", "page-target"])
def test_upload_verifies_process_and_both_target_connections_before_reading_files(
    service, monkeypatch, mismatch
):
    svc, target, *_ = service
    connection = downloads._LocalCDPConnection.return_value
    command = connection.command.side_effect

    def mismatched(method, params=None, session_id=None):
        if method == "SystemInfo.getProcessInfo" and mismatch == "pid":
            return {"processInfo": [{"type": "browser", "id": 9999}]}
        if method == "Target.getTargetInfo" and mismatch == "root-target":
            return {"targetInfo": {"targetId": "unrelated", "type": "page"}}
        return command(method, params, session_id)

    connection.command.side_effect = mismatched
    if mismatch == "page-target":
        target.chrome_interface.Target.getTargetInfo.return_value = {
            "result": {"targetInfo": {"targetId": "unrelated", "type": "page"}}
        }
    digest = Mock(side_effect=AssertionError("Unverified targets must not read files"))
    monkeypatch.setattr(
        "AgentCrew.modules.browser_automation.file_transfers._read_digest", digest
    )
    ui = Approver()
    result = _execute(_manager(svc, ui), _upload())
    assert result.is_error and not ui.requests
    downloads._LocalCDPConnection.assert_called_once()
    digest.assert_not_called()
    target.chrome_interface.DOM.setFileInputFiles.assert_not_called()
    assert not target.staged_uploads


@pytest.mark.parametrize("change", ["missing", "same-pid-replacement", "exit"])
def test_upload_process_changes_during_human_consent_never_select(service, change):
    svc, target, *_ = service
    process = svc.chrome_manager.chrome_process

    def replace():
        if change == "missing":
            svc.chrome_manager.chrome_process = None
        elif change == "same-pid-replacement":
            svc.chrome_manager.chrome_process = SimpleNamespace(
                pid=process.pid, poll=lambda: None
            )
        else:
            process.poll = lambda: 0

    ui = Approver(change=replace)
    result = _execute(_manager(svc, ui), _upload())
    assert len(ui.requests) == 1
    assert result.is_error
    target.chrome_interface.DOM.setFileInputFiles.assert_not_called()
    assert not target.staged_uploads


def test_upload_process_exit_after_staging_releases_unsent_bytes(service, monkeypatch):
    svc, target, *_ = service
    process = svc.chrome_manager.chrome_process
    paths = []

    def lose_process_after_staging():
        preparation = svc._advanced._preparation
        stage = preparation.stage

        def staged(*args, **kwargs):
            prepared = stage(*args, **kwargs)
            paths.extend(prepared.paths_for(prepared.plan.control))
            process.poll = lambda: 0
            return prepared

        monkeypatch.setattr(preparation, "stage", staged)

    ui = Approver(change=lose_process_after_staging)
    result = _execute(_manager(svc, ui), _upload())
    assert len(ui.requests) == 1 and result.is_error
    target.chrome_interface.DOM.setFileInputFiles.assert_not_called()
    assert not target.staged_uploads
    assert paths and all(not Path(path).exists() for path in paths)


def test_remote_transfers_and_isolation_fail_before_connection(service, monkeypatch):
    svc, *_ = service
    svc._cdp_url = "http://remote:9222"
    connection = Mock(side_effect=AssertionError("must not connect"))
    monkeypatch.setattr(svc, "_ensure_browser_for_open", connection)
    monkeypatch.setattr(svc, "_ensure_session_connected", connection)
    for method, args in (
        (svc.prepare_browser_upload, ("input-1", ["approved.txt"])),
        (svc.manage_browser_downloads, ()),
    ):
        with pytest.raises(TransferError, match="Remote"):
            method(*args, target_id="page-1")
    assert not svc.open_target(isolated_downloads=True)["success"]
    connection.assert_not_called()
    browser.requests.put.assert_not_called()


def _isolation(service, monkeypatch, *, attached=True):
    svc, *_ = service
    manager = Mock()
    manager.is_disposed.return_value = True
    manager.open_target.return_value = {
        "target_id": "isolated-1",
        "browser_context_id": "context-1",
        "websocket_url": "ws://localhost:9222/devtools/page/isolated-1",
    }
    factory = Mock(return_value=manager)
    monkeypatch.setattr(advanced_service, "IsolatedDownloadManager", factory)
    interface = Mock()
    interface.Target.getTargetInfo.return_value = {
        "result": {
            "targetInfo": {
                "targetId": "isolated-1",
                "type": "page",
                "browserContextId": "context-1" if attached else "wrong-context",
            }
        }
    }
    monkeypatch.setattr(svc, "_new_interface", lambda: interface)
    monkeypatch.setattr(svc, "_enable_chrome_domains", lambda *a: None)
    return manager, interface


def test_isolated_target_is_attach_verified_without_changing_active(
    service, monkeypatch
):
    svc, _, active, *_ = service
    manager, _interface = _isolation(service, monkeypatch)
    result = svc.open_target(
        "https://destination.test", activate=False, isolated_downloads=True
    )
    assert result["success"] and result["isolated_downloads"]
    assert svc._active_session is active
    assert svc._registry.get("isolated-1").isolated_downloads
    manager.open_target.assert_called_once_with(
        "https://destination.test", isolated_downloads=True
    )
    browser.requests.put.assert_not_called()
    svc.close_target("isolated-1")
    manager.close_target.assert_called_once_with("isolated-1")
    browser.requests.get.assert_not_called()


def test_isolation_attach_failure_disposes_context_without_default_fallback(
    service, monkeypatch
):
    svc, _, active, *_ = service
    manager, _interface = _isolation(service, monkeypatch, attached=False)
    result = svc.open_target(isolated_downloads=True)
    assert not result["success"]
    assert svc._registry.get("isolated-1") is None
    assert svc._active_session is active
    manager.close_target.assert_called_once_with("isolated-1")
    browser.requests.put.assert_not_called()


def test_isolation_requires_owned_local_browser(service, monkeypatch):
    svc, *_ = service
    svc.chrome_manager.chrome_process = None
    manager = Mock()
    monkeypatch.setattr(advanced_service, "IsolatedDownloadManager", manager)
    result = svc.open_target(isolated_downloads=True)
    assert not result["success"]
    manager.assert_not_called()
    browser.requests.put.assert_not_called()


def test_download_management_is_explicit_bounded_and_target_scoped(service):
    svc, target, active, *_ = service
    with pytest.raises(TransferError, match="isolated_downloads"):
        svc.manage_browser_downloads(target_id=target.target_id)
    target.isolated_downloads = True
    manager = Mock()
    svc._advanced._downloads = manager
    manager.list.return_value = []
    manager.wait.return_value = {"download_id": "download-1", "timed_out": True}
    assert svc.manage_browser_downloads(target_id=target.target_id)["downloads"] == []
    assert svc.manage_browser_downloads("wait", "download-1", 20, target.target_id)[
        "timed_out"
    ]
    manager.wait.assert_called_once_with(target.target_id, "download-1", timeout=0.02)
    with pytest.raises(TransferError, match="timeout_ms"):
        svc.manage_browser_downloads("wait", "download-1", 30001, target.target_id)
    assert svc._active_session is active


def test_staged_files_released_on_document_invalidation_and_shutdown_errors(service):
    svc, target, *_ = service
    ui = Approver()
    result = _execute(_manager(svc, ui), _upload())
    assert not result.is_error, result.result
    paths = target.chrome_interface.DOM.setFileInputFiles.call_args.kwargs["files"]
    svc._operation_session = target
    svc._invalidate_target_state(document=True, target_id=target.target_id)
    svc._operation_session = None
    assert not target.staged_uploads and not Path(paths[0]).exists()
    ui = Approver()
    result = _execute(_manager(svc, ui), _upload())
    assert not result.is_error, result.result
    paths = target.chrome_interface.DOM.setFileInputFiles.call_args.kwargs["files"]
    svc._advanced._downloads = Mock()
    svc._advanced._downloads.close.side_effect = RuntimeError("dispose failed")
    target.chrome_interface.close.side_effect = RuntimeError("socket failed")
    svc.cleanup()
    assert not Path(paths[0]).exists()
    assert not svc._registry.sessions


def test_uncertain_selection_retains_staging_until_close(service):
    svc, target, _, state, _ = service
    state["selection"] = False
    ui = Approver()
    result = _execute(_manager(svc, ui), _upload())
    assert result.is_error
    paths = target.chrome_interface.DOM.setFileInputFiles.call_args.kwargs["files"]
    assert Path(paths[0]).exists() and target.staged_uploads
    svc.close_target(target.target_id)
    assert not Path(paths[0]).exists()


def test_confirmation_does_not_hold_service_lock(service):
    svc, *_ = service
    acquired = []

    def check_lock():
        held = svc._advanced._operations.acquire(blocking=False)
        acquired.append(held)
        if held:
            svc._advanced._operations.release()

    ui = Approver(change=check_lock)
    result = _execute(_manager(svc, ui), _upload())
    assert not result.is_error, result.result
    assert acquired == [True]


def test_expired_consent_never_stages_or_dispatches(service, monkeypatch):
    from AgentCrew.modules.browser_automation import approval

    svc, target, *_ = service
    real_timeout = asyncio.timeout
    monkeypatch.setattr(approval.asyncio, "timeout", lambda _: real_timeout(0.02))

    class HoldingUI:
        def prompt(self, request):
            self.request = request

    ui = HoldingUI()
    result = _execute(_manager(svc, ui), _upload())
    assert result.is_error
    assert not ui.request.is_pending()
    ui.request.respond("allow_once")
    target.chrome_interface.DOM.setFileInputFiles.assert_not_called()
    assert not svc._advanced._uploads()._plans


@pytest.mark.parametrize("phase", ["preparation", "staging"])
def test_cancelled_worker_never_selects_and_releases_preparation(
    service, monkeypatch, phase
):
    import threading

    svc, target, *_ = service
    entered, release, finished = threading.Event(), threading.Event(), threading.Event()
    ui = Approver()
    manager = _manager(svc, ui)
    if phase == "preparation":
        original = svc.prepare_browser_upload

        def prepare(*args):
            operation = original(*args)
            entered.set()
            assert release.wait(2)
            return operation

        monkeypatch.setattr(svc, "prepare_browser_upload", prepare)
        discard = svc.discard_browser_upload

        def discarded(operation):
            discard(operation)
            finished.set()

        monkeypatch.setattr(svc, "discard_browser_upload", discarded)
    else:
        preparation = svc._advanced._uploads()
        original = preparation.stage

        def stage(*args, **kwargs):
            staged = original(*args, **kwargs)
            entered.set()
            assert release.wait(2)
            return staged

        monkeypatch.setattr(preparation, "stage", stage)
        upload = svc.upload_browser_file

        def uploading(operation):
            try:
                return upload(operation)
            finally:
                finished.set()

        monkeypatch.setattr(svc, "upload_browser_file", uploading)

    async def run():
        task = asyncio.create_task(manager._execute_approved_tool(_upload()))
        try:
            assert await asyncio.to_thread(entered.wait, 1)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
        finally:
            release.set()
        assert await asyncio.to_thread(finished.wait, 1)

    asyncio.run(run())
    target.chrome_interface.DOM.setFileInputFiles.assert_not_called()
    assert not target.staged_uploads
    assert not svc._advanced._uploads()._plans


def test_download_wait_does_not_block_async_loop(service):
    import threading

    svc, target, *_ = service
    target.isolated_downloads = True
    entered, release = threading.Event(), threading.Event()

    def wait(*args, **kwargs):
        entered.set()
        assert release.wait(1)
        return {"state": "completed"}

    svc._advanced._downloads = Mock()
    svc._advanced._downloads.wait.side_effect = wait
    handler = advanced_tools.get_manage_browser_downloads_tool_handler(svc)

    async def run():
        task = asyncio.create_task(handler("wait", "download-1", 1000, "page-1"))
        try:
            assert await asyncio.to_thread(entered.wait, 1)
            await asyncio.sleep(0)
            assert not task.done()
        finally:
            release.set()
        assert json.loads(await asyncio.wait_for(task, 1))["state"] == "completed"

    asyncio.run(run())


@pytest.mark.parametrize("disposed", [False, True])
def test_isolated_close_failure_never_shuts_down_other_targets(
    service, monkeypatch, disposed
):
    svc, _, active, *_ = service
    manager, _ = _isolation(service, monkeypatch)
    assert svc.open_target(activate=False, isolated_downloads=True)["success"]
    manager.is_disposed.return_value = disposed
    manager.close_target.side_effect = RuntimeError("/secret/target/disposal")
    assert svc.close_target("isolated-1")["success"]
    manager.close.assert_not_called()
    assert svc._registry.get("isolated-1") is None
    assert svc._active_session is active
    if disposed:
        browser.requests.get.assert_not_called()
    else:
        assert browser.requests.get.call_args.args[0].endswith("/json/close/isolated-1")


@pytest.mark.parametrize("failure", ["disposal", "filesystem"])
def test_real_manager_cleanup_failure_preserves_second_isolated_service_target(
    service, monkeypatch, tmp_path, failure
):
    from verification.browser.test_browser_transfers import FakeCDP, begin

    svc, *_ = service
    monkeypatch.setattr("tempfile.tempdir", str(tmp_path))
    monkeypatch.setattr(FakeCDP, "instances", [])
    monkeypatch.setattr(FakeCDP, "failure", None)
    monkeypatch.setattr(FakeCDP, "wrong_context", False)
    monkeypatch.setattr(downloads, "_LocalCDPConnection", FakeCDP)
    process = svc.chrome_manager.chrome_process
    manager = downloads.IsolatedDownloadManager(
        owned_process=process, current_process=lambda: process
    )
    svc._advanced._downloads = manager
    sessions = []
    for _ in range(2):
        opened = manager.open_target(isolated_downloads=True)
        session = _session(opened["target_id"])
        session.isolated_downloads = True
        svc._registry.add(session)
        sessions.append(session)
    first, second = sessions
    svc._activate(second)
    connection = manager._connection
    close = Mock(wraps=manager.close)
    monkeypatch.setattr(manager, "close", close)
    first_page = manager._pages[first.target_id]
    command = connection.command
    remove = downloads._remove_private_directory

    def refused(method, params=None, session_id=None):
        if method == "Target.disposeBrowserContext" and params == {
            "browserContextId": first_page.context_id
        }:
            raise TransferError("/secret/disposal")
        return command(method, params, session_id)

    def unavailable(path, *args):
        if path == first_page.directory:
            raise OSError("/secret/directory")
        return remove(path, *args)

    with monkeypatch.context() as broken:
        if failure == "disposal":
            broken.setattr(connection, "command", refused)
        else:
            broken.setattr(downloads, "_remove_private_directory", unavailable)
        assert svc.close_target(first.target_id)["success"]
        close.assert_not_called()
        assert not connection.closed and not manager._disconnected
        assert svc._registry.get(second.target_id) is second and second.connected
        assert svc.active_target_id == second.target_id
        guid = begin(connection, frame="main-2")
        assert svc.manage_browser_downloads(target_id=second.target_id)["downloads"][0][
            "state"
        ] == "in_progress"
        assert svc.manage_browser_downloads("cancel", guid, target_id=second.target_id)[
            "state"
        ] == "canceled"
        if failure == "filesystem":
            browser.requests.get.assert_not_called()
        else:
            assert browser.requests.get.call_args.args[0].endswith(
                f"/json/close/{first.target_id}"
            )
    svc.cleanup()
    assert first_page.disposed and first_page.directory_fd == -1
    assert not first_page.directory.exists()


def test_iframe_document_replacement_releases_retained_upload(service):
    svc, target, *_ = service
    ui = Approver()
    result = _execute(_manager(svc, ui), _upload())
    assert not result.is_error, result.result
    paths = target.chrome_interface.DOM.setFileInputFiles.call_args.kwargs["files"]
    target.chrome_interface.Page.getFrameTree.side_effect = lambda: {
        "result": {
            "frameTree": {"frame": {"id": "frame-1", "loaderId": "replacement-loader"}}
        }
    }
    target.chrome_interface.Runtime.callFunctionOn.side_effect = RuntimeError(
        "old context gone"
    )
    svc._advanced.reap_uploads(target)
    assert not target.staged_uploads
    assert not Path(paths[0]).exists()


def test_upload_revalidates_again_after_staging_before_single_dispatch(
    service, monkeypatch
):
    svc, target, _, state, _ = service
    preparation = svc._advanced._uploads()
    stage = preparation.stage
    staged_paths = []

    def changed_during_staging(*args, **kwargs):
        staged = stage(*args, **kwargs)
        staged_paths.extend(staged.paths_for(args[0].control))
        state["node"] = 18
        return staged

    monkeypatch.setattr(preparation, "stage", changed_during_staging)
    ui = Approver()
    result = _execute(_manager(svc, ui), _upload())
    assert result.is_error
    target.chrome_interface.DOM.setFileInputFiles.assert_not_called()
    assert not target.staged_uploads
    assert staged_paths and all(not Path(path).exists() for path in staged_paths)


@pytest.mark.parametrize("action", ["allow_once", "deny"])
def test_real_listener_snapshot_with_registered_handler_and_host_consent(
    service, running_events, action
):
    svc, *_ = service
    listener, transport = running_events
    target = _session(listener._target_identity[0])
    target.console_listener = listener
    svc._registry.add(target)
    transport.on_dialog = lambda message: transport.emit(
        {"id": message["id"], "result": {}}
    )
    transport.emit(_opening("prompt", message="Exact host-only message"))
    pending = _eventually(listener.pending_dialog)
    ui = Approver(action)
    manager = _manager(svc, ui)
    result = _execute(
        manager,
        _tool(
            DIALOG,
            action="prompt",
            dialog_id=pending["dialog_id"],
            prompt_text="",
            target_id=target.target_id,
        ),
    )
    assert result.is_error is (action == "deny")
    details = json.loads(ui.requests[0].details_text)
    assert details["message"] == "Exact host-only message"
    assert details["dialog_id"] == pending["dialog_id"]
    assert not {"default_prompt", "defaultPrompt", "generation"} & details.keys()
    assert "Exact host-only message" not in repr(result)
    sent = [m for m in transport.sent if m["method"] == "Page.handleJavaScriptDialog"]
    assert len(sent) == (1 if action == "allow_once" else 0)
    if sent:
        assert sent[0]["params"] == {"accept": True, "promptText": ""}
        assert listener.pending_dialog() is None
    else:
        assert listener.pending_dialog() == pending


@pytest.mark.parametrize("origin", ["http://127.0.0.1:8080", "https://verified.test"])
def test_dialog_verified_http_origins_are_allowed(service, origin):
    svc, target, *_ = service
    target.console_listener.snapshot["origin"] = origin
    operation = svc.prepare_browser_dialog("dismiss", "dialog-1", target_id="page-1")
    assert operation.snapshot["origin"] == origin


@pytest.mark.parametrize(
    "origin", ["opaque", "file:///tmp/synthetic", "data:text/plain,x"]
)
def test_dialog_unverified_origins_are_refused(service, origin):
    svc, target, *_ = service
    target.console_listener.snapshot["origin"] = origin
    with pytest.raises(TransferError, match="HTTP"):
        svc.prepare_browser_dialog("dismiss", "dialog-1", target_id="page-1")


@pytest.mark.parametrize("change", ["listener", "target"])
def test_dialog_target_and_listener_replacement_fail_closed(service, change):
    svc, target, *_ = service

    def changed():
        if change == "listener":
            target.console_listener = Listener()
        else:
            svc._registry.add(_session(target.target_id))

    original = target.console_listener
    ui = Approver(change=changed)
    result = _execute(
        _manager(svc, ui),
        _tool(DIALOG, action="dismiss", dialog_id="dialog-1", target_id="page-1"),
    )
    assert result.is_error
    assert not original.responded
    assert not target.console_listener.responded


@pytest.mark.parametrize(
    "action,text", [("accept", None), ("prompt", None), ("prompt", "\n")]
)
def test_prompt_default_submission_is_refused_before_consent(service, action, text):
    svc, target, *_ = service
    ui = Approver()
    result = _execute(
        _manager(svc, ui),
        _tool(
            DIALOG,
            action=action,
            prompt_text=text,
            dialog_id="dialog-1",
            target_id="page-1",
        ),
    )
    assert result.is_error
    assert not ui.requests
    assert not target.console_listener.responded


@pytest.mark.parametrize("global_limit", [False, True])
def test_uncertain_sends_are_retained_and_capacity_refuses_before_more_staging(
    service, monkeypatch, global_limit
):
    svc, target, active, state, _ = service
    target.chrome_interface.DOM.setFileInputFiles.side_effect = RuntimeError(
        "uncertain synthetic send"
    )
    assert advanced_service.MAX_RETAINED_UPLOADS_PER_SESSION == 8
    assert advanced_service.MAX_RETAINED_UPLOADS_TOTAL == 32
    if global_limit:
        for index, count in enumerate((8, 8, 8, 7)):
            peer = active if index == 0 else _session(f"peer-{index}")
            svc._registry.add(peer)
            control = advanced_service.VerifiedFileControl(
                peer.target_id, "frame-2", 10, 19, ".txt", False
            )
            for _ in range(count):
                peer.staged_uploads.append(
                    {
                        "prepared": Mock(),
                        "control": control,
                        "frame_loader": "loader-2",
                        "interface": Mock(),
                        "node": None,
                        "selection": None,
                    }
                )
    preparation = svc._advanced._uploads()
    stage = Mock(wraps=preparation.stage)
    monkeypatch.setattr(preparation, "stage", stage)
    allowed = 1 if global_limit else 8
    retained = []
    for _ in range(allowed):
        ui = Approver()
        result = _execute(_manager(svc, ui), _upload())
        assert result.is_error
        retained.append(
            target.chrome_interface.DOM.setFileInputFiles.call_args.kwargs["files"][0]
        )
    assert len(target.staged_uploads) == allowed
    assert all(Path(path).exists() for path in retained)
    ui = Approver()
    result = _execute(_manager(svc, ui), _upload())
    assert result.is_error and "limit" in result.result
    assert not ui.requests
    assert stage.call_count == allowed
    assert target.chrome_interface.DOM.setFileInputFiles.call_count == allowed
    assert not preparation._plans
    state["selection"] = False
    svc._advanced.reap_uploads(target)
    assert not target.staged_uploads
    assert all(not Path(path).exists() for path in retained)
    svc._advanced._check_upload_capacity(target)


def test_cancel_before_selection_releases_pinned_native_handle_and_staging(
    service, monkeypatch
):
    svc, target, *_ = service
    operation = svc.prepare_browser_upload("input-1", ["approved.txt"], "page-1")
    pin = svc._advanced._retain_upload_node
    staged_paths = []
    stage = operation.preparation.stage

    def staged(*args, **kwargs):
        prepared = stage(*args, **kwargs)
        staged_paths.extend(prepared.paths_for(operation.plan.control))
        return prepared

    def cancel_after_pin(record):
        pin(record)
        operation.cancelled.set()

    monkeypatch.setattr(operation.preparation, "stage", staged)
    monkeypatch.setattr(svc._advanced, "_retain_upload_node", cancel_after_pin)
    with pytest.raises(TransferError, match="canceled before selection"):
        svc.upload_browser_file(operation)
    target.chrome_interface.DOM.setFileInputFiles.assert_not_called()
    target.chrome_interface.Runtime.releaseObject.assert_called_once_with(
        objectId="native-node"
    )
    assert not target.staged_uploads
    assert staged_paths and all(not Path(path).exists() for path in staged_paths)


@pytest.fixture
def live_service(live_browser_events, tmp_path):
    live = live_browser_events
    (tmp_path / "approved.txt").write_text("synthetic upload only")
    svc = browser.BrowserAutomationService(debug_port=live.port, project_root=tmp_path)
    svc.chrome_manager.chrome_process = live.process
    try:
        target = svc._attach_created_page(live.tab, activate=True)
        target.console_listener.stop()
        target.console_listener = live.listener
        yield svc, target, live
    finally:
        svc._reset_browser_state(cleanup_chrome=False)


class LoopbackApprover(Approver):
    def __init__(self, target, live, action="allow_once", change=None):
        super().__init__(action, change)
        self.target_id = target.target_id
        self.origin = live.origin

    def prompt(self, request):
        details = json.loads(request.details_text)
        assert details["target_id"] == self.target_id
        assert details.get("origin", details.get("destination_origin")) == self.origin
        assert self.origin.startswith("http://127.0.0.1:")
        super().prompt(request)


def _live_dialog(live, expression):
    assert live.evaluate(
        f"setTimeout(() => {{ window.fixtureDialogResult = {expression}; }}, 50); true"
    )
    return _eventually(live.listener.pending_dialog)


def test_live_registered_dialog_handler_human_only_denial_prompt_and_ack(live_service):
    from loguru import logger

    svc, target, live = live_service
    secret_default = "SYNTHETIC-DEFAULT-NOT-FOR-MODEL"
    message = "Synthetic exact host-only <question>"
    captured = []
    sink = logger.add(captured.append, format="{message}")
    try:
        pending = _live_dialog(
            live, f"prompt({json.dumps(message)}, {json.dumps(secret_default)})"
        )
        ui = LoopbackApprover(target, live, "deny")
        manager = _manager(svc, ui)
        inspect_result = _execute(manager, _tool(DIALOG, target_id=target.target_id))
        assert message not in inspect_result.result
        params = {
            "action": "prompt",
            "dialog_id": pending["dialog_id"],
            "prompt_text": "",
            "target_id": target.target_id,
        }
        denied = _execute(manager, _tool(DIALOG, **params))
        assert denied.is_error
        assert live.listener.pending_dialog() == pending
        assert not [item for item in live.trace if item[0] == "sent"]
        implicit = _execute(
            manager,
            _tool(
                DIALOG,
                action="accept",
                dialog_id=pending["dialog_id"],
                target_id=target.target_id,
            ),
        )
        assert implicit.is_error and len(ui.requests) == 1
        ui.action = "allow_once"
        asyncio.run(manager.execute_tool(_tool(DIALOG, **params)))
        messages = manager.message_handler._messages_append.__self__
        assert len(messages) == 1
        assert json.loads(messages[-1]["tool_result"])["success"] is True
        assert json.loads(ui.requests[-1].details_text)["message"] == message
        assert secret_default not in ui.requests[-1].details_text
        assert live.evaluate("window.fixtureDialogResult") == ""
        sent = [item[1] for item in live.trace if item[0] == "sent"]
        assert len(sent) == 1
        assert ("ack", sent[0], True) in live.trace
        repeated = _execute(manager, _tool(DIALOG, **params))
        assert repeated.is_error and len(ui.requests) == 2
        assert len([item for item in live.trace if item[0] == "sent"]) == 1
        assert message not in repr(messages)
        assert secret_default not in repr(messages)
        assert message not in repr(inspect_result)
        assert secret_default not in "".join(captured)
        assert message not in "".join(captured)
    finally:
        logger.remove(sink)


def test_live_dialog_replacement_during_consent_never_uses_stale_generation(
    live_service,
):
    svc, target, live = live_service
    live.command("Page.enable")
    pending = _live_dialog(live, "confirm('Synthetic first')")

    def replace():
        live.command("Page.handleJavaScriptDialog", {"accept": False})
        _eventually(lambda: live.listener.pending_dialog() is None)
        replacement = _live_dialog(live, "confirm('Synthetic replacement')")
        assert replacement["dialog_id"] != pending["dialog_id"]

    ui = LoopbackApprover(target, live, change=replace)
    result = _execute(
        _manager(svc, ui),
        _tool(
            DIALOG,
            action="accept",
            dialog_id=pending["dialog_id"],
            target_id=target.target_id,
        ),
    )
    assert result.is_error
    replacement = live.listener.pending_dialog()
    assert replacement is not None and replacement["dialog_id"] != pending["dialog_id"]
    assert not [item for item in live.trace if item[0] == "sent"]
    ui = LoopbackApprover(target, live)
    dismiss = _execute(
        _manager(svc, ui),
        _tool(
            DIALOG,
            action="dismiss",
            dialog_id=replacement["dialog_id"],
            target_id=target.target_id,
        ),
    )
    assert not dismiss.is_error, dismiss.result
    assert live.evaluate("window.fixtureDialogResult") is False
    sent = [item[1] for item in live.trace if item[0] == "sent"]
    assert len(sent) == 1 and ("ack", sent[0], True) in live.trace


@pytest.mark.parametrize("cleanup", ["cleared", "detached", "navigation", "close"])
def test_live_upload_selection_retained_then_safely_released(live_service, cleanup):
    svc, target, live = live_service
    observed = svc.get_page_content(mode="interactive", target_id=target.target_id)
    assert observed["success"], observed
    rows = observed["rows"]
    control = next(row for row in rows if row.get("type") == "file")
    ui = LoopbackApprover(target, live)
    result = _execute(
        _manager(svc, ui),
        _tool(
            UPLOAD,
            element_uuid=control["uuid"],
            files=["approved.txt"],
            target_id=target.target_id,
        ),
    )
    assert not result.is_error, result.result
    assert json.loads(result.result)["verified"] is True
    assert len(target.staged_uploads) == 1
    record = target.staged_uploads[0]
    paths = record["prepared"].paths_for(record["control"])
    assert all(Path(path).exists() for path in paths)
    assert (
        live.evaluate(
            "window.originalFiles = document.querySelector('#upload').files; originalFiles.length"
        )
        == 1
    )
    svc._advanced.reap_uploads(target)
    assert target.staged_uploads == [record]
    assert all(Path(path).exists() for path in paths)
    if cleanup == "cleared":
        assert live.evaluate(
            "document.querySelector('#upload').value = ''; document.querySelector('#upload').files === originalFiles && originalFiles.length === 0"
        )
    elif cleanup == "detached":
        assert live.evaluate("document.querySelector('#upload').remove(); true")
    elif cleanup == "navigation":
        live.command("Page.navigate", {"url": live.origin + "/fixture?replacement"})
        _eventually(
            lambda: live.evaluate(
                "location.search === '?replacement' && document.readyState === 'complete'"
            )
        )
    else:
        assert svc.close_target(target.target_id)["success"]
    svc._advanced.reap_uploads(target)
    assert not target.staged_uploads
    assert all(not Path(path).exists() for path in paths)
