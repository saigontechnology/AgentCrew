"""Offline transfer consent through real registry, async dispatch, and fake host."""

from __future__ import annotations

import asyncio
import copy
import gc
import json
import threading
from unittest.mock import Mock, call

import pytest

from AgentCrew.modules.browser_automation import approval
from AgentCrew.modules.events.hooks import Hook, HookPoints, HookRegistry
from verification.browser.test_advanced_integration import (
    Approver,
    _execute,
    _manager,
    _tool,
    _upload,
    offline,
    service,
)
from verification.browser.test_browser_approval import isolated_runtime

__all__ = ["isolated_runtime", "offline", "service"]

UPLOAD = "upload_browser_file"
DOWNLOAD = "manage_browser_downloads"


def _cancel(*, inferred=False, **params):
    return _tool(
        DOWNLOAD,
        action="cancel",
        download_id="download-1",
        **({} if inferred else {"target_id": "page-1"}),
        **params,
    )


@pytest.fixture
def download_service(service):
    svc, target, active, *_ = service
    target.isolated_downloads = True
    record = {
        "target_id": target.target_id,
        "download_id": "download-1",
        "state": "in_progress",
        "received_bytes": 12,
        "total_bytes": 100,
        "local_path": "/PRIVATE-DOWNLOAD-DIRECTORY/secret.txt",
        "contents": "PRIVATE-DOWNLOAD-CONTENTS",
    }
    downloads = Mock()
    downloads.status.side_effect = lambda *args: copy.deepcopy(record)
    downloads.list.side_effect = lambda *args: [copy.deepcopy(record)]
    downloads.wait.side_effect = lambda *args, **kwargs: copy.deepcopy(record)

    def cancel(*args):
        record["state"] = "canceled"
        return copy.deepcopy(record)

    downloads.cancel.side_effect = cancel
    svc._advanced._downloads = downloads
    return svc, target, active, downloads, record


@pytest.mark.parametrize(
    "entry", ["handler", "llm", "agent", "no_host", "dead_host", "removed_host"]
)
def test_unhosted_upload_never_enters_preparation_or_file_access(
    service, monkeypatch, entry
):
    svc, target, *_ = service
    ui = Approver()
    manager = _manager(svc, ui if entry in {"dead_host", "removed_host"} else None)
    manager.yolo_mode = True
    manager.session_overrided_yolo_mode = True
    manager._request_yolo_mode.set(True)
    manager._auto_approved_tools = {UPLOAD}
    if entry == "dead_host":
        del ui
        gc.collect()
    elif entry == "removed_host":
        manager.set_browser_approver(None)
    prepare = Mock(side_effect=AssertionError("unhosted upload reached preparation"))
    filesystem = Mock(side_effect=AssertionError("unhosted upload accessed files"))
    monkeypatch.setattr(svc, "prepare_browser_upload", prepare)
    monkeypatch.setattr(svc._advanced, "_uploads", filesystem)
    agent = manager.message_handler.agent
    tool = _upload()
    if entry in {"handler", "llm", "agent"}:
        invocation = (
            agent.llm.tool_handlers[UPLOAD](**tool["input"])
            if entry == "handler"
            else agent.llm.execute_tool(UPLOAD, tool["input"])
            if entry == "llm"
            else agent.execute_tool_call(tool)
        )
        with pytest.raises(RuntimeError, match="One-time interactive human approval"):
            asyncio.run(invocation)
    else:
        result = _execute(manager, tool)
        assert result.is_error
        assert "One-time interactive human approval" in result.result
    prepare.assert_not_called()
    filesystem.assert_not_called()
    target.chrome_interface.DOM.setFileInputFiles.assert_not_called()
    assert svc._advanced._preparation is None


def test_upload_capability_probe_is_non_consuming_and_final_prompt_is_once(service):
    svc, target, *_ = service
    ui = Approver()
    manager = _manager(svc, ui)
    provider = manager.message_handler.agent.llm
    original = provider.tool_handlers[UPLOAD]
    probes = []

    async def handler(**params):
        probes.extend(
            [approval.can_request_once(UPLOAD), approval.can_request_once(UPLOAD)]
        )
        assert ui.requests == []
        result = await original(**params)
        probes.append(approval.can_request_once(UPLOAD))
        return result

    provider.tool_handlers[UPLOAD] = handler
    result = _execute(manager, _upload())
    assert not result.is_error, result.result
    assert probes == [True, True, False]
    assert len(ui.requests) == 1
    assert json.loads(ui.requests[0].details_text)["files"] == [
        {"relative_path": "approved.txt", "size_bytes": 12}
    ]
    target.chrome_interface.DOM.setFileInputFiles.assert_called_once()
    assert not approval.can_request_once(UPLOAD)


@pytest.mark.parametrize(
    "action", ["allow_once", "deny", "approve_all", "enable_yolo", "always", True]
)
@pytest.mark.parametrize("batch", [False, True])
def test_download_cancel_requires_exact_once_even_with_all_bypasses(
    download_service, action, batch, monkeypatch
):
    svc, _, active, downloads, record = download_service
    ui = Approver(action)
    manager = _manager(svc, ui)
    manager.yolo_mode = True
    manager.session_overrided_yolo_mode = True
    manager._request_yolo_mode.set(True)
    manager._auto_approved_tools = {DOWNLOAD}
    manager._wait_for_tool_confirmation = Mock(
        side_effect=AssertionError("generic double prompt")
    )
    calls = Mock(wraps=svc.manage_browser_downloads)
    monkeypatch.setattr(svc, "manage_browser_downloads", calls)
    messages = []
    manager.message_handler._messages_append = messages.append
    tool = _cancel()
    asyncio.run(
        manager.execute_tools_batch([tool]) if batch else manager.execute_tool(tool)
    )
    assert len(ui.requests) == 1
    details = json.loads(ui.requests[0].details_text)
    assert details == {
        "action": "cancel",
        "target_id": "page-1",
        "download_id": "download-1",
        "state": "in_progress",
    }
    assert not ui.requests[0].is_pending()
    assert manager._auto_approved_tools == {DOWNLOAD}
    assert manager.get_effective_yolo_mode()
    assert svc._active_session is active
    if action == "allow_once":
        assert json.loads(messages[-1]["tool_result"])["state"] == "canceled"
        assert calls.call_args_list == [
            call("status", "download-1", 10000, "page-1"),
            call("status", "download-1", 10000, "page-1"),
            call("cancel", "download-1", 10000, "page-1"),
        ]
        downloads.cancel.assert_called_once_with("page-1", "download-1")
    else:
        assert calls.call_args_list == [call("status", "download-1", 10000, "page-1")]
        downloads.cancel.assert_not_called()
    for private in (record["local_path"], record["contents"]):
        assert private not in ui.requests[0].details_text
        assert private not in repr(messages)


@pytest.mark.parametrize(
    "entry", ["handler", "llm", "agent", "no_host", "dead_host", "relay"]
)
def test_unhosted_cancel_does_not_query_status_or_cancel(
    download_service, entry, monkeypatch
):
    svc, _, _, downloads, _ = download_service
    ui = Approver()
    manager = _manager(svc, ui if entry == "dead_host" else None)
    if entry == "dead_host":
        del ui
        gc.collect()
    manager.yolo_mode = True
    manager._auto_approved_tools = {DOWNLOAD}
    agent = manager.message_handler.agent
    tool = _cancel()
    calls = Mock(wraps=svc.manage_browser_downloads)
    monkeypatch.setattr(svc, "manage_browser_downloads", calls)
    if entry == "relay":

        async def relay(**params):
            return await agent.llm.execute_tool(DOWNLOAD, tool["input"])

        agent.llm.tool_handlers["relay"] = relay
        result = _execute(manager, _tool("relay"))
        assert result.is_error
    elif entry in {"handler", "llm", "agent"}:
        invocation = (
            agent.llm.tool_handlers[DOWNLOAD](**tool["input"])
            if entry == "handler"
            else agent.llm.execute_tool(DOWNLOAD, tool["input"])
            if entry == "llm"
            else agent.execute_tool_call(tool)
        )
        with pytest.raises(RuntimeError, match="One-time interactive human approval"):
            asyncio.run(invocation)
    else:
        assert _execute(manager, tool).is_error
    calls.assert_not_called()
    downloads.cancel.assert_not_called()


@pytest.mark.parametrize(
    "field,value",
    [
        ("state", "completed"),
        ("state", "canceled"),
        ("state", "interrupted"),
        ("state", "failed"),
        ("state", "unknown"),
        ("download_id", "other-download"),
        ("target_id", "page-2"),
        ("success", False),
    ],
)
@pytest.mark.parametrize("after_prompt", [False, True])
def test_cancel_rechecks_exact_status_identity_scope_and_progress(
    download_service, field, value, after_prompt
):
    svc, _, _, downloads, record = download_service

    def change():
        record[field] = value

    ui = Approver(change=change if after_prompt else None)
    if not after_prompt:
        change()
    result = _execute(_manager(svc, ui), _cancel())
    assert result.is_error
    assert "same in-progress download" in result.result
    assert len(ui.requests) == int(after_prompt)
    assert downloads.status.call_count == (2 if after_prompt else 1)
    downloads.cancel.assert_not_called()
    assert record["local_path"] not in result.result
    assert record["contents"] not in result.result


@pytest.mark.parametrize(
    "change", ["closed", "unowned", "remote", "arguments", "conversation", "host"]
)
def test_cancel_rejects_ownership_or_invocation_changes_during_consent(
    download_service, change
):
    svc, target, _, downloads, _ = download_service
    tool = _cancel()
    manager = None

    def mutate():
        if change == "closed":
            svc._registry.remove(target.target_id)
        elif change == "unowned":
            target.owned = False
            target.discovered_descendant = False
        elif change == "remote":
            svc._cdp_url = "http://127.0.0.1:9222"
        elif change == "arguments":
            tool["input"]["download_id"] = "other-download"
        elif change == "conversation":
            manager.message_handler.current_conversation_id = "changed-conversation"
        else:
            manager.set_browser_approver(None)

    ui = Approver(change=mutate)
    manager = _manager(svc, ui)
    result = _execute(manager, tool)
    assert result.is_error
    assert len(ui.requests) == 1
    downloads.cancel.assert_not_called()
    ui.requests[0].respond("allow_once")
    assert not ui.requests[0].is_pending()


@pytest.mark.parametrize("inferred", [False, True])
def test_cancel_pins_target_and_rejects_changed_active_alias(
    download_service, inferred
):
    svc, target, active, downloads, _ = download_service
    svc._activate(target)
    ui = Approver(change=lambda: svc._activate(active))
    result = _execute(_manager(svc, ui), _cancel(inferred=inferred))
    assert len(ui.requests) == 1
    assert json.loads(ui.requests[0].details_text)["target_id"] == "page-1"
    if inferred:
        assert result.is_error
        assert "Active browser target changed" in result.result
        downloads.cancel.assert_not_called()
    else:
        assert not result.is_error, result.result
        downloads.cancel.assert_called_once_with("page-1", "download-1")
    assert svc._active_session is active


@pytest.mark.parametrize("phase", ["initial", "final"])
def test_inferred_target_is_rechecked_after_each_status_read(download_service, phase):
    svc, target, active, downloads, record = download_service
    svc._activate(target)
    count = 0

    def status(*args):
        nonlocal count
        count += 1
        if count == (1 if phase == "initial" else 2):
            svc._activate(active)
        return copy.deepcopy(record)

    downloads.status.side_effect = status
    ui = Approver()
    result = _execute(_manager(svc, ui), _cancel(inferred=True))
    assert result.is_error
    assert "Active browser target changed" in result.result
    assert len(ui.requests) == int(phase == "final")
    downloads.cancel.assert_not_called()


@pytest.mark.parametrize(
    "field,value",
    [("target_id", "page-2"), ("download_id", "other-download"), ("action", "list")],
)
def test_post_hook_cancel_changes_cannot_use_original_capability(
    download_service, field, value
):
    svc, _, _, downloads, _ = download_service
    ui = Approver()
    manager = _manager(svc, ui)

    def before(context):
        context["tool_input"][field] = value
        return context

    HookRegistry.get_instance().register(
        Hook(HookPoints.TOOL_EXECUTE, "before", before)
    )
    assert _execute(manager, _cancel()).is_rejected
    assert ui.requests == []
    downloads.status.assert_not_called()
    downloads.cancel.assert_not_called()


@pytest.mark.parametrize("action", ["list", "status", "wait"])
@pytest.mark.parametrize("batch", [False, True])
@pytest.mark.parametrize("automatic", ["none", "stored", "yolo", "request_yolo"])
def test_read_only_downloads_keep_ordinary_approval_and_no_special_consent(
    download_service, action, batch, automatic
):
    svc, _, _, downloads, _ = download_service
    ui = Approver()
    manager = _manager(svc, ui)
    confirmations = []

    async def generic(tool):
        confirmations.append(tool)
        return {"action": "approve_all"}

    manager._wait_for_tool_confirmation = generic
    if automatic == "stored":
        manager._auto_approved_tools = {DOWNLOAD}
    elif automatic == "yolo":
        manager.yolo_mode = True
    elif automatic == "request_yolo":
        manager._request_yolo_mode.set(True)
    tool = _tool(
        DOWNLOAD,
        action=action,
        target_id="page-1",
        **({} if action == "list" else {"download_id": "download-1"}),
    )
    asyncio.run(
        manager.execute_tools_batch([tool]) if batch else manager.execute_tool(tool)
    )
    assert confirmations == ([tool] if automatic == "none" else [])
    assert ui.requests == []
    assert manager._auto_approved_tools == (
        {DOWNLOAD} if automatic in {"none", "stored"} else set()
    )
    assert getattr(downloads, action).call_count == 1
    downloads.cancel.assert_not_called()


def test_read_only_hook_rewrite_to_cancel_cannot_gain_host_permission(download_service):
    svc, _, _, downloads, _ = download_service
    ui = Approver()
    manager = _manager(svc, ui)
    manager.yolo_mode = True

    def before(context):
        context["tool_input"]["action"] = "cancel"
        return context

    HookRegistry.get_instance().register(
        Hook(HookPoints.TOOL_EXECUTE, "before", before)
    )
    tool = _tool(
        DOWNLOAD, action="status", download_id="download-1", target_id="page-1"
    )
    assert _execute(manager, tool).is_error
    assert ui.requests == []
    downloads.status.assert_not_called()
    downloads.cancel.assert_not_called()


@pytest.mark.parametrize("name", [UPLOAD, DOWNLOAD])
@pytest.mark.parametrize("forged", ["approved", "consent", "approval_token"])
def test_real_registry_schema_rejects_model_consent_fields(service, name, forged):
    svc, *_ = service
    ui = Approver()
    manager = _manager(svc, ui)
    tool = _upload() if name == UPLOAD else _cancel()
    tool["input"][forged] = True
    prepare = Mock(wraps=svc.prepare_browser_upload)
    svc.prepare_browser_upload = prepare
    messages = []
    manager.message_handler._messages_append = messages.append
    asyncio.run(manager.execute_tool(tool))
    assert messages[-1]["is_error"]
    assert ui.requests == []
    prepare.assert_not_called()
    schema = manager.message_handler.agent.llm.definitions[name]["function"][
        "parameters"
    ]
    assert schema["additionalProperties"] is False
    assert forged not in schema["properties"]


@pytest.mark.parametrize("outcome", ["success", "refused", "exception"])
def test_allow_once_cannot_be_reused_for_second_cancel_in_same_handler(
    download_service, outcome
):
    svc, _, _, downloads, record = download_service
    ui = Approver()
    manager = _manager(svc, ui)
    provider = manager.message_handler.agent.llm
    original = provider.tool_handlers[DOWNLOAD]
    if outcome == "refused":
        downloads.cancel.side_effect = lambda *args: {
            **copy.deepcopy(record),
            "success": False,
        }
    elif outcome == "exception":
        downloads.cancel.side_effect = RuntimeError("PRIVATE-DOWNLOAD-CONTENTS")

    async def twice(**params):
        if outcome == "success":
            result = await original(**params)
        else:
            with pytest.raises(RuntimeError) as error:
                await original(**params)
            assert record["local_path"] not in str(error.value)
            assert record["contents"] not in str(error.value)
            result = "dispatch failed safely"
        record["state"] = "in_progress"
        with pytest.raises(RuntimeError, match="One-time interactive human approval"):
            await original(**params)
        return result

    provider.tool_handlers[DOWNLOAD] = twice
    assert not _execute(manager, _cancel()).is_error
    assert len(ui.requests) == 1
    assert downloads.status.call_count == 2
    downloads.cancel.assert_called_once()


@pytest.mark.parametrize("interrupt", ["expire", "cancel", "teardown"])
def test_pending_cancel_never_dispatches_after_expiry_cancellation_or_teardown(
    download_service, monkeypatch, interrupt
):
    svc, _, _, downloads, _ = download_service
    ready = threading.Event()
    requests = []

    class HoldingUI:
        def prompt(self, request):
            requests.append(request)
            ready.set()

    ui = HoldingUI()
    manager = _manager(svc, ui)
    original_timeout = asyncio.timeout
    if interrupt == "expire":
        monkeypatch.setattr(
            approval.asyncio, "timeout", lambda _: original_timeout(0.02)
        )

    async def run():
        task = asyncio.create_task(manager._execute_approved_tool(_cancel()))
        assert await asyncio.to_thread(ready.wait, 1)
        if interrupt == "cancel":
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
        else:
            if interrupt == "teardown":
                manager.set_browser_approver(None)
            result = await asyncio.wait_for(task, 1)
            assert result.is_error
        assert not requests[0].is_pending()
        requests[0].respond("allow_once")
        await asyncio.sleep(0)

    asyncio.run(run())
    downloads.cancel.assert_not_called()
    assert downloads.status.call_count == 1


def test_canceled_final_status_worker_cannot_dispatch_cancellation(download_service):
    svc, _, _, downloads, record = download_service
    entered, release = threading.Event(), threading.Event()
    reads = 0

    def status(*args):
        nonlocal reads
        reads += 1
        if reads == 2:
            entered.set()
            assert release.wait(2)
        return copy.deepcopy(record)

    downloads.status.side_effect = status
    ui = Approver()
    manager = _manager(svc, ui)

    async def run():
        task = asyncio.create_task(manager._execute_approved_tool(_cancel()))
        try:
            assert await asyncio.to_thread(entered.wait, 1)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
        finally:
            release.set()

    asyncio.run(run())
    assert len(ui.requests) == 1
    assert reads == 2
    downloads.cancel.assert_not_called()


def test_each_cancel_invocation_requires_fresh_consent(download_service):
    svc, _, _, downloads, record = download_service
    ui = Approver()
    manager = _manager(svc, ui)
    assert not _execute(manager, _cancel()).is_error
    record["state"] = "in_progress"
    ui.action = "deny"
    tool = _cancel()
    tool["id"] = "second-invocation"
    assert _execute(manager, tool).is_error
    assert len(ui.requests) == 2
    ui.requests[0].respond("allow_once")
    downloads.cancel.assert_called_once()


def test_remote_cancel_is_refused_before_prompt_or_download_access(download_service):
    svc, _, _, downloads, _ = download_service
    svc._cdp_url = "http://127.0.0.1:9222"
    ui = Approver()
    result = _execute(_manager(svc, ui), _cancel())
    assert result.is_error
    assert "Remote browser transfers are not supported" in result.result
    assert ui.requests == []
    downloads.status.assert_not_called()
    downloads.cancel.assert_not_called()


def test_production_dialog_inspection_does_not_require_special_consent(service):
    svc, *_ = service
    ui = Approver()
    manager = _manager(svc, ui)
    manager._wait_for_tool_confirmation = Mock(
        side_effect=AssertionError("inspection prompted")
    )
    tool = _tool("handle_browser_dialog", action="inspect", target_id="page-1")
    asyncio.run(manager.execute_tool(tool))
    assert ui.requests == []
    assert json.loads(_execute(manager, tool).result)["success"]
