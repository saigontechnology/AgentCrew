"""Offline transfer security/lifecycle checks. Only temporary fixture files are used."""

import json
import os
import queue
import socket
import threading
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import ClassVar
from unittest.mock import Mock
from uuid import uuid4

import pytest
import websocket

from AgentCrew.modules.browser_automation import downloads
from AgentCrew.modules.browser_automation.file_transfers import (
    CapturedProjectRoot,
    TransferError,
    UploadPlan,
    UploadPreparation,
    VerifiedFileControl,
)


@pytest.fixture(autouse=True)
def offline(monkeypatch, tmp_path):
    monkeypatch.setattr(
        socket, "create_connection", Mock(side_effect=AssertionError("Offline only"))
    )
    monkeypatch.setattr(
        socket.socket, "connect", Mock(side_effect=AssertionError("Offline only"))
    )
    monkeypatch.setattr(
        downloads.requests, "get", Mock(side_effect=AssertionError("Offline only"))
    )
    monkeypatch.setattr(
        downloads.websocket,
        "create_connection",
        Mock(side_effect=AssertionError("Offline only")),
    )
    monkeypatch.setattr("tempfile.tempdir", str(tmp_path))


@pytest.fixture
def project(tmp_path):
    root = tmp_path / "project"
    root.mkdir()
    (root / "report.txt").write_bytes(b"approved report")
    (root / "picture.png").write_bytes(b"image fixture")
    return root


@pytest.fixture
def control():
    return VerifiedFileControl("target", "frame", 17, 23, accept=".txt")


def test_upload_approval_staging_lifetime(project, control):
    preparer = UploadPreparation(project)
    plan = preparer.prepare(["report.txt"], control)
    assert plan.files[0].size == 15
    staged = preparer.stage(plan, consent=True, control=control)
    paths = staged.paths_for(control)
    assert Path(paths[0]).name == "report.txt"
    assert Path(paths[0]).read_bytes() == b"approved report"
    assert Path(paths[0]) != project / "report.txt"
    assert Path(paths[0]).stat().st_mode & 0o777 == 0o400
    assert Path(paths[0]).parent.stat().st_mode & 0o777 == 0o700
    (project / "report.txt").write_bytes(b"changed original")
    assert staged.paths_for(control) == paths
    assert Path(paths[0]).read_bytes() == b"approved report"
    staged.close()
    staged.close()
    assert not Path(paths[0]).exists()
    assert not Path(paths[0]).parent.parent.exists()
    with pytest.raises(TransferError):
        staged.paths_for(control)
    with pytest.raises(TransferError):
        preparer.stage(plan, consent=True, control=control)


@pytest.mark.parametrize(
    "path",
    [
        "../outside.txt",
        "/etc/passwd",
        "./report.txt",
        "dir/../report.txt",
        "dir//file.txt",
        "report.txt/",
        "",
        "C:\\data\\file.txt",
        "a\\report.txt",
        "report.txt\x00",
        "report.txt\n",
        "dir/./report.txt",
    ],
)
def test_upload_rejects_noncanonical_paths(project, control, path):
    with pytest.raises(TransferError):
        UploadPreparation(project).prepare([path], control)


@pytest.mark.parametrize(
    "kind", ["file_symlink", "parent_symlink", "directory", "hardlink", "fifo"]
)
def test_upload_rejects_nonregular_and_aliases(project, control, kind):
    if kind == "file_symlink":
        (project / "alias.txt").symlink_to(project / "report.txt")
        path = "alias.txt"
    elif kind == "parent_symlink":
        (project / "alias").symlink_to(project, target_is_directory=True)
        path = "alias/report.txt"
    elif kind == "directory":
        (project / "folder.txt").mkdir()
        path = "folder.txt"
    elif kind == "hardlink":
        os.link(project / "report.txt", project / "alias.txt")
        path = "alias.txt"
    else:
        os.mkfifo(project / "pipe.txt")
        path = "pipe.txt"
    with pytest.raises(TransferError):
        UploadPreparation(project).prepare([path], control)


def test_upload_captured_root_ignores_cwd_and_rejects_root_replacement(
    project, control, monkeypatch
):
    preparer = UploadPreparation(project)
    monkeypatch.chdir(project.parent)
    plan = preparer.prepare(["report.txt"], control)
    project.rename(project.with_name("old-project"))
    project.mkdir()
    (project / "report.txt").write_bytes(b"approved report")
    with pytest.raises(TransferError, match="identity changed"):
        preparer.stage(plan, consent=True, control=control)


@pytest.mark.parametrize("change", ["bytes", "replace", "symlink"])
def test_upload_rechecks_original_identity_after_approval(project, control, change):
    preparer = UploadPreparation(project)
    plan = preparer.prepare(["report.txt"], control)
    if change == "bytes":
        (project / "report.txt").write_bytes(b"unapproved file")
    else:
        (project / "report.txt").unlink()
        if change == "replace":
            (project / "report.txt").write_bytes(b"approved report")
        else:
            (project / "report.txt").symlink_to(project / "picture.png")
    with pytest.raises(TransferError):
        preparer.stage(plan, consent=True, control=control)
    assert not list(project.parent.glob("agentcrew-upload-*"))


def test_upload_rechecks_staged_bytes_and_control(project, control):
    preparer = UploadPreparation(project)
    plan = preparer.prepare(["report.txt"], control)
    staged = preparer.stage(plan, consent=True, control=control)
    try:
        path = Path(staged.paths_for(control)[0])
        with pytest.raises(TransferError):
            staged.paths_for(replace(control, document_id=18))
        with pytest.raises(TransferError):
            staged.paths_for(replace(control, accept=".txt,.png"))
        with pytest.raises(TransferError):
            staged.paths_for(control, remote=True)
        path.chmod(0o600)
        path.write_bytes(b"unapproved file")
        with pytest.raises(TransferError):
            staged.paths_for(control)
    finally:
        staged.close()


@pytest.mark.parametrize("consent", [False, None, 1, "true"])
def test_upload_host_approval_is_explicit_and_once(project, control, consent):
    preparer = UploadPreparation(project)
    plan = preparer.prepare(["report.txt"], control)
    with pytest.raises(TransferError):
        preparer.stage(plan, consent=consent, control=control)
    with pytest.raises(TransferError):
        preparer.stage(plan, consent=True, control=control)
    assert not list(project.parent.glob("agentcrew-upload-*"))


def test_upload_forged_or_other_preparer_plan_denied(project, control):
    preparer = UploadPreparation(project)
    other = UploadPreparation(project)
    plan = preparer.prepare(["report.txt"], control)
    for forged in (UploadPlan(plan.control, plan.files), plan):
        with pytest.raises(TransferError):
            other.stage(forged, consent=True, control=control)
    preparer.discard(plan)
    with pytest.raises(TransferError):
        preparer.stage(plan, consent=True, control=control)


@pytest.mark.parametrize(
    "accept,filename,allowed",
    [
        (".txt", "report.txt", True),
        (".TXT", "report.txt", True),
        ("text/plain", "report.txt", True),
        ("text/pl", "report.txt", False),
        ("image/*", "picture.png", True),
        ("image/png", "picture.png", True),
        ("image/png", "report.txt", False),
        (".png,.txt", "report.txt", True),
        (".xt", "report.txt", False),
        ("*/*", "report.txt", False),
        (".txt,invalid", "report.txt", False),
        ("", "report.txt", True),
    ],
)
def test_upload_exact_accept(project, control, accept, filename, allowed):
    preparer = UploadPreparation(project)
    current = replace(control, accept=accept)
    if allowed:
        preparer.discard(preparer.prepare([filename], current))
    else:
        with pytest.raises(TransferError):
            preparer.prepare([filename], current)


def test_upload_multiple_limits_duplicates_and_metadata(project, control):
    preparer = UploadPreparation(project, max_file_bytes=16, max_total_bytes=20)
    both = replace(control, accept=".txt,.png", multiple=True)
    for paths, metadata in (
        (["report.txt", "picture.png"], control),
        (["report.txt", "picture.png"], both),
        (["report.txt", "report.txt"], both),
        ([], both),
        (["report.txt"], replace(control, input_type="text")),
        (["report.txt"], replace(control, enabled=False)),
        (["report.txt"], replace(control, connected=False)),
        (["report.txt"], replace(control, backend_node_id=True)),
    ):
        with pytest.raises(TransferError):
            preparer.prepare(paths, metadata)
    with pytest.raises(TransferError):
        UploadPreparation(project, max_file_bytes=3).prepare(["report.txt"], control)
    allowed = UploadPreparation(project).prepare(["report.txt", "picture.png"], both)
    assert len(allowed.files) == 2


@pytest.mark.parametrize("replacement", ["directory", "symlink"])
def test_upload_launch_root_replacement_before_first_preparation_is_refused(
    project, control, replacement, monkeypatch
):
    captured = CapturedProjectRoot.capture(project)
    old = project.with_name("old-project")
    project.rename(old)
    if replacement == "symlink":
        project.symlink_to(old, target_is_directory=True)
    else:
        project.mkdir()
        os.link(old / "report.txt", project / "report.txt")
    digest = Mock(side_effect=AssertionError("Replaced roots must not be read"))
    monkeypatch.setattr(
        "AgentCrew.modules.browser_automation.file_transfers._read_digest", digest
    )
    with pytest.raises(TransferError):
        UploadPreparation(captured).prepare(["report.txt"], control)
    digest.assert_not_called()
    assert not list(project.parent.glob("agentcrew-upload-*"))


def test_upload_unavailable_root_is_not_recaptured(project, monkeypatch):
    from AgentCrew.modules.browser_automation import file_transfers

    with monkeypatch.context() as unsupported:
        unsupported.setattr(
            file_transfers,
            "_safe_filesystem",
            Mock(side_effect=TransferError("Unsupported")),
        )
        captured = CapturedProjectRoot.capture(project)
    assert captured.identity is None
    with pytest.raises(TransferError, match="unavailable"):
        UploadPreparation(captured)


def test_upload_remote_and_noncanonical_root_denied(project):
    with pytest.raises(TransferError):
        UploadPreparation(project, remote=True)
    with pytest.raises(TransferError):
        UploadPreparation(".")
    alias = project.parent / "alias"
    alias.symlink_to(project, target_is_directory=True)
    with pytest.raises(TransferError):
        UploadPreparation(alias)


class FakeCDP:
    instances: ClassVar[list] = []
    failure = None
    wrong_context = False
    browser_pid = 4321

    def __init__(self, port, on_event, on_disconnect):
        self.port = port
        self.on_event = on_event
        self.on_disconnect = on_disconnect
        self.commands = []
        self.closed = False
        self.counter = 0
        self.attaches = 0
        self.sessions = {}
        self.instances.append(self)

    def command(self, method, params=None, session_id=None):
        self.commands.append((method, params or {}, session_id))
        if method == self.failure:
            raise TransferError("Synthetic command failure")
        if method == "SystemInfo.getProcessInfo":
            return {"processInfo": [{"type": "browser", "id": self.browser_pid}]}
        if method == "Target.createBrowserContext":
            self.counter += 1
            return {"browserContextId": f"context-{self.counter}"}
        if method == "Target.createTarget":
            return {"targetId": f"target-{self.counter}"}
        if method == "Target.getTargetInfo":
            target_id = params.get("targetId") if params else self.sessions[session_id]
            number = target_id.split("-")[-1]
            return {
                "targetInfo": {
                    "targetId": target_id,
                    "type": "page",
                    "browserContextId": "default"
                    if self.wrong_context
                    else f"context-{number}",
                }
            }
        if method == "Target.attachToTarget":
            self.attaches += 1
            attached = f"session-{self.attaches}"
            self.sessions[attached] = params["targetId"]
            return {"sessionId": attached}
        if method == "Target.detachFromTarget":
            self.sessions.pop(params["sessionId"])
        if method == "Page.getFrameTree":
            return {"frameTree": {"frame": {"id": f"main-{self.counter}"}}}
        return {}

    def emit(self, method, params, session_id=None):
        message = {"method": method, "params": params}
        if session_id is not None:
            message["sessionId"] = session_id
        try:
            self.on_event(message)
        except TransferError:
            self.close()

    def close(self):
        if not self.closed:
            self.closed = True
            self.on_disconnect()


@pytest.fixture
def manager(monkeypatch):
    FakeCDP.instances = []
    FakeCDP.failure = None
    FakeCDP.wrong_context = False
    FakeCDP.browser_pid = 4321
    monkeypatch.setattr(downloads, "_LocalCDPConnection", FakeCDP)
    process = SimpleNamespace(pid=4321, poll=lambda: None)
    instance = downloads.IsolatedDownloadManager(
        owned_process=process, current_process=lambda: process
    )
    yield instance
    instance.close()


def opened(manager):
    result = manager.open_target("https://fixture.invalid/", isolated_downloads=True)
    return result, FakeCDP.instances[-1]


def begin(connection, frame="main-1", guid=None):
    guid = guid or str(uuid4())
    connection.emit(
        "Browser.downloadWillBegin",
        {
            "guid": guid,
            "frameId": frame,
            "suggestedFilename": "../../private.txt",
            "url": "https://unrelated.invalid/private",
        },
    )
    return guid


def progress(connection, guid, state="completed", size=3, **extra):
    connection.emit(
        "Browser.downloadProgress",
        {
            "guid": guid,
            "state": state,
            "receivedBytes": size,
            "totalBytes": size,
            **extra,
        },
    )


def test_download_only_explicit_optin_local_context_and_page(manager):
    with pytest.raises(TransferError):
        manager.open_target()
    assert not FakeCDP.instances
    with pytest.raises(TransferError):
        downloads.IsolatedDownloadManager(remote=True)
    result, connection = opened(manager)
    assert result["target_id"] == "target-1"
    assert result["browser_context_id"] == "context-1"
    methods = [item[0] for item in connection.commands]
    assert methods == [
        "SystemInfo.getProcessInfo",
        "Target.createBrowserContext",
        "Browser.setDownloadBehavior",
        "Target.createTarget",
        "Target.getTargetInfo",
        "Target.attachToTarget",
        "Page.enable",
        "Page.getFrameTree",
        "Browser.setDownloadBehavior",
        "Page.navigate",
    ]
    assert connection.commands[1][1] == {"disposeOnDetach": True}
    behavior = connection.commands[-2][1]
    assert behavior["behavior"] == "allowAndName"
    assert behavior["eventsEnabled"] is True
    assert behavior["browserContextId"] == "context-1"
    assert Path(behavior["downloadPath"]).stat().st_mode & 0o777 == 0o700
    manager.close()
    assert connection.closed
    for method, params, _session in connection.commands:
        assert method != "Browser.close"
        assert not any(token in method for token in ("Cookie", "Storage", "Permission"))
        if method in {"Browser.setDownloadBehavior", "Target.disposeBrowserContext"}:
            assert params["browserContextId"] == "context-1"
        if method == "Browser.setDownloadBehavior":
            assert params["eventsEnabled"] is True


@pytest.mark.parametrize(
    "failure",
    [
        "Target.createBrowserContext",
        "Browser.setDownloadBehavior",
        "Target.createTarget",
        "Target.getTargetInfo",
        "Target.attachToTarget",
        "Page.enable",
        "Page.getFrameTree",
    ],
)
def test_download_isolation_failure_has_no_fallback(
    manager, monkeypatch, failure, tmp_path
):
    monkeypatch.setattr(FakeCDP, "failure", failure)
    with pytest.raises(TransferError, match="could not be established"):
        manager.open_target(isolated_downloads=True)
    assert manager._pages == {}
    assert not list(tmp_path.glob("agentcrew-download-*"))
    connection = FakeCDP.instances[-1]
    assert not any(
        method == "Page.setDownloadBehavior" for method, _, _ in connection.commands
    )
    if failure != "Target.createBrowserContext":
        assert any(
            method == "Target.disposeBrowserContext"
            for method, _, _ in connection.commands
        )


def test_download_rechecks_same_socket_immediately_before_every_context(manager):
    _first, connection = opened(manager)
    _second, reused = opened(manager)
    assert reused is connection and len(FakeCDP.instances) == 1
    methods = [item[0] for item in connection.commands]
    creates = [
        index
        for index, method in enumerate(methods)
        if method == "Target.createBrowserContext"
    ]
    assert len(creates) == 2
    assert all(methods[index - 1] == "SystemInfo.getProcessInfo" for index in creates)


@pytest.mark.parametrize("change", ["missing", "exited", "replaced", "bad-pid"])
def test_download_requires_current_live_host_process_before_connecting(manager, change):
    process = manager._owned_process
    if change == "missing":
        manager._owned_process = None
    elif change == "exited":
        process.poll = lambda: 0
    elif change == "bad-pid":
        process.pid = True
    else:
        manager._current_process = lambda: SimpleNamespace(
            pid=process.pid, poll=lambda: None
        )
    with pytest.raises(TransferError):
        manager.open_target(isolated_downloads=True)
    assert not FakeCDP.instances


def test_recreated_transfer_connection_rechecks_pid_before_private_mutation(
    manager, monkeypatch
):
    opened(manager)
    process = manager._owned_process
    manager.close()
    monkeypatch.setattr(FakeCDP, "browser_pid", process.pid + 1)
    replacement = downloads.IsolatedDownloadManager(
        owned_process=process, current_process=lambda: process
    )
    try:
        with pytest.raises(TransferError):
            replacement.open_target(isolated_downloads=True)
        assert len(FakeCDP.instances) == 2
        assert [item[0] for item in FakeCDP.instances[-1].commands] == [
            "SystemInfo.getProcessInfo"
        ]
        assert FakeCDP.instances[-1].closed
    finally:
        replacement.close()


@pytest.mark.parametrize("failure", ["none", "body", "detach"])
def test_flattened_transfer_sessions_release_only_the_temporary_attachment(
    manager, monkeypatch, failure
):
    result, connection = opened(manager)
    if failure == "detach":
        monkeypatch.setattr(FakeCDP, "failure", "Target.detachFromTarget")
    try:
        with manager.checked_target(result["target_id"]) as (verified, session):
            assert verified is connection
            assert session != manager._pages[result["target_id"]].session_id
            if failure == "body":
                raise TransferError("Synthetic refusal")
    except TransferError:
        assert failure == "body"
    assert connection.commands[-1][0] == "Target.detachFromTarget"
    assert not connection.closed
    assert bool(manager._pending_sessions) is (failure == "detach")
    assert all(
        method not in {"Browser.close", "Target.closeTarget"}
        for method, _, _ in connection.commands
    )


def test_failed_temporary_detaches_are_bounded_and_leave_other_targets_usable(
    manager, monkeypatch
):
    first, connection = opened(manager)
    second, _ = opened(manager)
    monkeypatch.setattr(downloads, "_MAX_PENDING_SESSIONS", 2)
    with monkeypatch.context() as refusal:
        refusal.setattr(FakeCDP, "failure", "Target.detachFromTarget")
        for target in (first, second):
            with manager.checked_target(target["target_id"]) as (verified, session_id):
                verified.command("Runtime.evaluate", {"expression": "1 + 1"}, session_id)
        assert len(manager._pending_sessions) == 2
        assert all(item is connection for item in manager._pending_sessions.values())
        attaches = connection.attaches
        with (
            pytest.raises(TransferError, match="cleanup limit"),
            manager.checked_target(second["target_id"]),
        ):
            pytest.fail("Unresolved attachments must not be evicted")
        assert connection.attaches == attaches
        guid = begin(connection, frame="main-2")
        assert manager.cancel(second["target_id"], guid)["state"] == "canceled"
        assert not connection.closed
        assert all(page.active for page in manager._pages.values())
    with manager.checked_target(second["target_id"]):
        assert not manager._pending_sessions
    assert sum(method == "Runtime.evaluate" for method, _, _ in connection.commands) == 2


def test_download_context_verification_is_required(manager, monkeypatch):
    monkeypatch.setattr(FakeCDP, "wrong_context", True)
    with pytest.raises(TransferError):
        manager.open_target(isolated_downloads=True)
    assert manager._pages == {}


def test_download_unknown_events_and_cross_target_access_are_private(manager):
    result, connection = opened(manager)
    unknown = begin(connection, frame="personal-frame")
    progress(connection, unknown, filePath="/unrelated/private.txt")
    assert manager.list(result["target_id"]) == []
    own = begin(connection)
    other = manager.open_target(isolated_downloads=True)
    assert manager.list(other["target_id"]) == []
    with pytest.raises(TransferError):
        manager.status(other["target_id"], own)
    with pytest.raises(TransferError):
        manager.cancel(other["target_id"], own)
    with pytest.raises(TransferError):
        manager.list("attached-personal-page")
    for bad in ("../other", "/etc/passwd", "not-a-guid"):
        begin(connection, guid=bad)
    snapshot = manager.list(result["target_id"])
    assert len(snapshot) == 1
    assert "private" not in json.dumps(snapshot)
    assert "local_path" not in snapshot[0]


def test_download_confirmed_frames_and_detach_filter(manager):
    result, connection = opened(manager)
    connection.emit(
        "Page.frameAttached",
        {"frameId": "foreign", "parentFrameId": "main-1"},
        "other-session",
    )
    begin(connection, frame="foreign")
    assert manager.list(result["target_id"]) == []
    connection.emit(
        "Page.frameAttached",
        {"frameId": "child", "parentFrameId": "main-1"},
        "session-1",
    )
    known = begin(connection, frame="child")
    assert manager.status(result["target_id"], known)["state"] == "in_progress"
    connection.emit(
        "Page.frameAttached",
        {"frameId": "grandchild", "parentFrameId": "child"},
        "session-1",
    )
    connection.emit("Page.frameDetached", {"frameId": "child"}, "session-1")
    begin(connection, frame="grandchild")
    assert len(manager.list(result["target_id"])) == 1
    connection.emit("Page.frameNavigated", {"frame": {"id": "main-1"}}, "session-1")
    begin(connection, frame="child")
    assert len(manager.list(result["target_id"])) == 1


def test_download_local_completion_retained_after_dispose(manager):
    result, connection = opened(manager)
    guid = begin(connection)
    page = manager._pages[result["target_id"]]
    (page.directory / guid).write_bytes(b"abc")
    (page.directory / "unrelated-staged").write_bytes(b"do not expose")
    progress(connection, guid, filePath="/ignored/path")
    snapshot = manager.wait(result["target_id"], guid, timeout=0)
    assert snapshot["state"] == "completed"
    assert snapshot["local_path"] == str(page.directory / guid)
    manager.close_target(result["target_id"])
    manager.close_target(result["target_id"])
    manager.close()
    assert Path(snapshot["local_path"]).read_bytes() == b"abc"
    assert not (page.directory / "unrelated-staged").exists()
    assert manager.status(result["target_id"], guid)["state"] == "completed"


@pytest.mark.parametrize("failure", ["disposal", "filesystem"])
def test_download_target_cleanup_errors_preserve_other_isolated_targets(
    manager, monkeypatch, failure
):
    first, connection = opened(manager)
    second, _ = opened(manager)
    first_page = manager._pages[first["target_id"]]
    first_download = begin(connection, frame="main-1")
    second_download = begin(connection, frame="main-2")
    command = connection.command
    remove = downloads._remove_private_directory

    def refused(method, params=None, session_id=None):
        if method == "Target.disposeBrowserContext" and params == {
            "browserContextId": first_page.context_id
        }:
            raise TransferError("/secret/context/detail")
        return command(method, params, session_id)

    def unavailable(path, *args):
        if path == first_page.directory:
            raise PermissionError("/secret/filesystem/detail")
        return remove(path, *args)

    with monkeypatch.context() as broken:
        if failure == "disposal":
            broken.setattr(connection, "command", refused)
        else:
            broken.setattr(downloads, "_remove_private_directory", unavailable)
        with pytest.raises(TransferError) as caught:
            manager.close_target(first["target_id"])
        assert "secret" not in str(caught.value)
        assert manager.is_disposed(first["target_id"]) is (failure == "filesystem")
        assert not first_page.active and first_page.directory_fd >= 0
        assert manager.status(first["target_id"], first_download)["state"] == "failed"
        assert not connection.closed and not manager._disconnected
        assert manager._pages[second["target_id"]].active
        assert manager.status(second["target_id"], second_download)["state"] == "in_progress"
        assert manager.cancel(second["target_id"], second_download)["state"] == "canceled"
    disposals = sum(
        method == "Target.disposeBrowserContext"
        for method, _, _ in connection.commands
    )
    manager.close_target(first["target_id"])
    assert manager.is_disposed(first["target_id"])
    assert first_page.directory_fd == -1 and not first_page.directory.exists()
    assert sum(
        method == "Target.disposeBrowserContext"
        for method, _, _ in connection.commands
    ) == disposals + (failure == "disposal")
    assert manager._pages[second["target_id"]].active and not connection.closed


def test_failed_open_disposal_stays_bounded_without_closing_other_contexts(
    manager, monkeypatch
):
    first, connection = opened(manager)
    manager._max_targets = 2
    command = connection.command

    def refused(method, params=None, session_id=None):
        if method == "Target.createTarget" or (
            method == "Target.disposeBrowserContext"
            and params == {"browserContextId": "context-2"}
        ):
            raise RuntimeError("/secret/rollback/detail")
        return command(method, params, session_id)

    with monkeypatch.context() as broken:
        broken.setattr(connection, "command", refused)
        with pytest.raises(TransferError, match="could not be established") as caught:
            manager.open_target(isolated_downloads=True)
        assert "secret" not in str(caught.value)
        assert len(manager._pending_pages) == 1
        pending = manager._pending_pages[0]
        assert pending.context_id == "context-2" and not pending.disposed
        assert pending.directory_fd >= 0
        with pytest.raises(TransferError, match="target limit"):
            manager.open_target(isolated_downloads=True)
        assert manager._pages[first["target_id"]].active and not connection.closed
        with manager.checked_target(first["target_id"]):
            pass
    manager.close()
    assert pending.disposed and pending.directory_fd == -1
    assert not pending.directory.exists() and connection.closed


def test_disconnect_cleanup_error_does_not_skip_other_target_directories(
    manager, monkeypatch
):
    first, connection = opened(manager)
    second, _ = opened(manager)
    first_page = manager._pages[first["target_id"]]
    second_page = manager._pages[second["target_id"]]
    remove = downloads._remove_private_directory

    def unavailable(path, *args):
        if path == first_page.directory:
            raise PermissionError("/secret/directory")
        return remove(path, *args)

    with monkeypatch.context() as broken:
        broken.setattr(downloads, "_remove_private_directory", unavailable)
        connection.close()
        assert manager._disconnected
        assert manager.is_disposed(first["target_id"])
        assert manager.is_disposed(second["target_id"])
        assert second_page.directory_fd == -1 and not second_page.directory.exists()
        assert first_page.directory_fd >= 0
    manager.close()
    assert first_page.directory_fd == -1 and not first_page.directory.exists()


@pytest.mark.parametrize(
    "kind", ["missing", "symlink", "size", "hardlink", "directory"]
)
def test_download_requires_verified_local_regular_completion(manager, tmp_path, kind):
    result, connection = opened(manager)
    guid = begin(connection)
    page = manager._pages[result["target_id"]]
    path = page.directory / guid
    outside = tmp_path / "outside"
    outside.write_bytes(b"abc")
    if kind == "symlink":
        path.symlink_to(outside)
    elif kind == "size":
        path.write_bytes(b"wrong size")
    elif kind == "hardlink":
        os.link(outside, path)
    elif kind == "directory":
        path.mkdir()
    progress(connection, guid)
    snapshot = manager.status(result["target_id"], guid)
    assert snapshot["state"] == "failed"
    assert "local_path" not in snapshot
    assert outside.read_bytes() == b"abc"


def test_download_completed_path_is_rechecked(manager, tmp_path):
    result, connection = opened(manager)
    guid = begin(connection)
    page = manager._pages[result["target_id"]]
    path = page.directory / guid
    path.write_bytes(b"abc")
    progress(connection, guid)
    assert manager.status(result["target_id"], guid)["state"] == "completed"
    path.unlink()
    path.symlink_to(tmp_path / "not-ours")
    snapshot = manager.status(result["target_id"], guid)
    assert snapshot["state"] == "failed"
    assert "local_path" not in snapshot


def test_download_wait_cancel_late_events_and_target_close(manager):
    result, connection = opened(manager)
    guid = begin(connection)
    assert manager.wait(result["target_id"], guid, timeout=0)["timed_out"]
    for timeout in (31, -1, True, 10**1000, float("nan"), float("inf"), "10"):
        with pytest.raises(TransferError):
            manager.wait(result["target_id"], guid, timeout=timeout)
    assert manager.cancel(result["target_id"], guid)["state"] == "canceled"
    assert connection.commands[-1] == (
        "Browser.cancelDownload",
        {
            "guid": guid,
            "browserContextId": "context-1",
        },
        None,
    )
    progress(connection, guid)
    assert manager.status(result["target_id"], guid)["state"] == "canceled"
    pending = begin(connection)
    manager.close_target(result["target_id"])
    assert manager.wait(result["target_id"], pending, timeout=0)["state"] == "failed"
    assert not manager._pages[result["target_id"]].directory.exists()


def test_download_cancel_requires_the_original_still_live_process(manager):
    result, connection = opened(manager)
    guid = begin(connection)
    manager._owned_process.poll = lambda: 0
    with pytest.raises(TransferError, match="live local browser"):
        manager.cancel(result["target_id"], guid)
    assert not any(
        method == "Browser.cancelDownload" for method, _, _ in connection.commands
    )


def test_download_wait_is_notified_by_disconnect(manager):
    result, connection = opened(manager)
    guid = begin(connection)
    started = threading.Event()
    output = []

    def waiter():
        started.set()
        output.append(manager.wait(result["target_id"], guid, timeout=2))

    thread = threading.Thread(target=waiter)
    thread.start()
    assert started.wait(1)
    connection.close()
    thread.join(timeout=1)
    assert not thread.is_alive()
    assert output[0]["state"] == "failed"
    with pytest.raises(TransferError):
        manager.open_target(isolated_downloads=True)


def test_download_registry_is_bounded_and_fails_closed(manager):
    manager._max_downloads = 1
    result, connection = opened(manager)
    first = begin(connection)
    begin(connection)
    assert len(manager.list(result["target_id"])) == 1
    assert connection.closed
    assert manager.status(result["target_id"], first)["state"] == "failed"


def test_download_target_detach_ends_only_own_target(manager):
    result, connection = opened(manager)
    guid = begin(connection)
    connection.emit("Target.detachedFromTarget", {"sessionId": "personal-session"})
    assert manager.status(result["target_id"], guid)["state"] == "in_progress"
    connection.emit("Target.detachedFromTarget", {"sessionId": "session-1"})
    assert manager.status(result["target_id"], guid)["state"] == "failed"
    begin(connection)
    assert len(manager.list(result["target_id"])) == 1


@pytest.mark.parametrize(
    "address",
    [
        "ws://remote.invalid:9222/devtools/browser/test",
        "ws://127.0.0.1:9333/devtools/browser/test",
        "ws://127.0.0.1:9222/devtools/page/personal",
        "ws://user@127.0.0.1:9222/devtools/browser/test",
        "ws://127.0.0.1:9222/devtools/browser/test?token=hidden",
        "wss://127.0.0.1:9222/devtools/browser/test",
    ],
)
def test_browser_socket_rejects_untrusted_discovery(monkeypatch, address):
    monkeypatch.setattr(
        downloads.requests,
        "get",
        Mock(
            return_value=Mock(
                status_code=200,
                json=Mock(return_value={"webSocketDebuggerUrl": address}),
            )
        ),
    )
    disconnect = Mock()
    with pytest.raises(TransferError):
        downloads._LocalCDPConnection(9222, Mock(), disconnect)
    downloads.websocket.create_connection.assert_not_called()


def test_browser_socket_routes_responses_and_events_and_closes_only_itself(monkeypatch):
    incoming = queue.Queue()
    received = []
    stopped = Mock()

    class Socket:
        def __init__(self):
            self.closed = False

        def settimeout(self, value):
            pass

        def send(self, raw):
            command = json.loads(raw)
            assert command["method"] == "Target.createBrowserContext"
            incoming.put(
                json.dumps(
                    {
                        "method": "Browser.downloadProgress",
                        "params": {"guid": "foreign"},
                    }
                )
            )
            incoming.put(
                json.dumps(
                    {"id": command["id"], "result": {"browserContextId": "ours"}}
                )
            )

        def recv(self):
            try:
                return incoming.get(timeout=0.05)
            except queue.Empty:
                raise websocket.WebSocketTimeoutException from None

        def close(self):
            self.closed = True
            incoming.put("")

    connection_socket = Socket()
    monkeypatch.setattr(
        downloads.requests,
        "get",
        Mock(
            return_value=Mock(
                status_code=200,
                json=Mock(
                    return_value={
                        "webSocketDebuggerUrl": "ws://127.0.0.1:9222/devtools/browser/owned",
                    }
                ),
            )
        ),
    )
    monkeypatch.setattr(
        downloads.websocket, "create_connection", Mock(return_value=connection_socket)
    )
    connection = downloads._LocalCDPConnection(9222, received.append, stopped)
    try:
        assert connection.command(
            "Target.createBrowserContext", {"disposeOnDetach": True}
        ) == {
            "browserContextId": "ours",
        }
        assert len(received) == 1
        assert connection._pending == {}
    finally:
        connection.close()
    assert connection_socket.closed
    stopped.assert_called_once()
    downloads.requests.get.assert_called_once_with(
        "http://127.0.0.1:9222/json/version",
        timeout=5.0,
        allow_redirects=False,
        proxies={"http": "", "https": ""},
    )
    downloads.websocket.create_connection.assert_called_once_with(
        "ws://127.0.0.1:9222/devtools/browser/owned",
        timeout=5.0,
        suppress_origin=True,
        http_no_proxy=["*"],
    )


def test_upload_change_during_staging_never_returns_paths(
    project, control, monkeypatch
):
    from AgentCrew.modules.browser_automation import file_transfers

    preparer = UploadPreparation(project)
    plan = preparer.prepare(["report.txt"], control)
    real_digest = file_transfers._read_digest

    def changed_during_copy(descriptor, limit, output=None):
        digest = real_digest(descriptor, limit, output)
        if output is not None:
            (project / "report.txt").write_bytes(b"unapproved file")
        return digest

    monkeypatch.setattr(file_transfers, "_read_digest", changed_during_copy)
    with pytest.raises(TransferError, match="changed after approval"):
        preparer.stage(plan, consent=True, control=control)
    assert not list(project.parent.glob("agentcrew-upload-*"))


def test_upload_staged_symlink_is_denied_and_cleanup_does_not_follow(project, control):
    preparer = UploadPreparation(project)
    staged = preparer.stage(
        preparer.prepare(["report.txt"], control), consent=True, control=control
    )
    path = Path(staged.paths_for(control)[0])
    path.unlink()
    path.symlink_to(project / "report.txt")
    try:
        with pytest.raises(TransferError):
            staged.paths_for(control)
    finally:
        staged.close()
    assert (project / "report.txt").read_bytes() == b"approved report"
    assert not path.parent.parent.exists()


def test_upload_pending_approvals_are_bounded(project, control):
    preparer = UploadPreparation(project)
    plans = [preparer.prepare(["report.txt"], control) for _ in range(16)]
    with pytest.raises(TransferError, match="pending upload approvals"):
        preparer.prepare(["report.txt"], control)
    preparer.discard(plans.pop())
    preparer.discard(preparer.prepare(["report.txt"], control))
    for plan in plans:
        preparer.discard(plan)


def test_private_directory_failure_is_sanitized(manager, monkeypatch):
    from AgentCrew.modules.browser_automation import file_transfers

    monkeypatch.setattr(
        file_transfers.tempfile,
        "mkdtemp",
        Mock(side_effect=PermissionError("private path must not be exposed")),
    )
    with pytest.raises(TransferError) as caught:
        manager.open_target(isolated_downloads=True)
    assert str(caught.value) == "Private transfer staging is unavailable"


def test_download_disconnect_cleans_partial_and_retains_complete(manager):
    result, connection = opened(manager)
    complete = begin(connection)
    partial = begin(connection)
    page = manager._pages[result["target_id"]]
    (page.directory / complete).write_bytes(b"abc")
    (page.directory / f"{partial}.crdownload").write_bytes(b"partial")
    progress(connection, complete)
    connection.close()
    assert (page.directory / complete).read_bytes() == b"abc"
    assert not (page.directory / f"{partial}.crdownload").exists()
    assert manager.status(result["target_id"], partial)["state"] == "failed"
    assert manager.status(result["target_id"], complete)["state"] == "completed"
    assert page.directory_fd == -1


def test_download_cleanup_nested_unverified_entries_cannot_follow_symlinks(
    manager, tmp_path
):
    result, _connection = opened(manager)
    page = manager._pages[result["target_id"]]
    neighbor = tmp_path / "neighbor.txt"
    neighbor.write_bytes(b"untouched")
    nested = page.directory / "unverified-directory"
    nested.mkdir()
    (nested / "link").symlink_to(neighbor)
    (nested / "incomplete").write_bytes(b"staged")
    manager.close_target(result["target_id"])
    assert neighbor.read_bytes() == b"untouched"
    assert not page.directory.exists()


def test_download_frame_registry_is_bounded_and_fail_closed(manager, monkeypatch):
    monkeypatch.setattr(downloads, "_MAX_FRAMES", 2)
    result, connection = opened(manager)
    guid = begin(connection)
    connection.emit(
        "Page.frameAttached",
        {
            "frameId": "child",
            "parentFrameId": "main-1",
        },
        "session-1",
    )
    connection.emit(
        "Page.frameAttached",
        {
            "frameId": "overflow",
            "parentFrameId": "main-1",
        },
        "session-1",
    )
    assert connection.closed
    assert manager.status(result["target_id"], guid)["state"] == "failed"
    assert not manager._pages[result["target_id"]].directory.exists()


def test_download_initial_frame_tree_requires_confirmed_parentage():
    valid = {
        "frame": {"id": "main"},
        "childFrames": [
            {
                "frame": {"id": "child", "parentId": "main"},
            }
        ],
    }
    assert downloads.IsolatedDownloadManager._frame_tree(valid) == {
        "main": None,
        "child": "main",
    }
    valid["childFrames"][0]["frame"]["parentId"] = "unrelated"
    with pytest.raises(TransferError):
        downloads.IsolatedDownloadManager._frame_tree(valid)


@pytest.mark.parametrize(
    "state,received,total",
    [
        ("completed", float("nan"), 3),
        ("completed", 3, True),
        ("completed", -1, 3),
        ("unknown", 3, 3),
        ("completed", 3.5, 3),
    ],
)
def test_download_unverifiable_progress_never_returns_path(
    manager, state, received, total
):
    result, connection = opened(manager)
    guid = begin(connection)
    progress(connection, guid, state=state, size=received, totalBytes=total)
    snapshot = manager.wait(result["target_id"], guid, timeout=0)
    assert snapshot["state"] == "failed"
    assert "local_path" not in snapshot


@pytest.mark.parametrize("failure", ["timeout", "protocol", "close"])
def test_browser_command_failure_is_bounded_and_sanitized(monkeypatch, failure):
    incoming = queue.Queue()
    disconnected = Mock()

    class Socket:
        def settimeout(self, value):
            pass

        def send(self, raw):
            if failure in {"protocol", "close"}:
                command = json.loads(raw)
                incoming.put(
                    json.dumps(
                        {
                            "id": command["id"],
                            "error": {"message": "/secret/server/path"},
                        }
                    )
                )

        def recv(self):
            try:
                return incoming.get(timeout=0.01)
            except queue.Empty:
                raise websocket.WebSocketTimeoutException from None

        def close(self):
            if failure == "close":
                raise RuntimeError("Private socket detail must not be exposed")
            incoming.put("")

    monkeypatch.setattr(downloads, "_COMMAND_TIMEOUT", 0.03)
    monkeypatch.setattr(
        downloads.requests,
        "get",
        Mock(
            return_value=Mock(
                status_code=200,
                json=Mock(
                    return_value={
                        "webSocketDebuggerUrl": "ws://127.0.0.1:9222/devtools/browser/owned",
                    }
                ),
            )
        ),
    )
    monkeypatch.setattr(
        downloads.websocket, "create_connection", Mock(return_value=Socket())
    )
    connection = downloads._LocalCDPConnection(9222, Mock(), disconnected)
    try:
        with pytest.raises(TransferError) as caught:
            connection.command("Target.createBrowserContext")
        assert "secret" not in str(caught.value)
        assert connection._pending == {}
    finally:
        connection.close()
    disconnected.assert_called_once()


@pytest.mark.parametrize(
    "field,value",
    [
        ("target_id", "other-target"),
        ("frame_id", "other-frame"),
        ("document_id", 18),
        ("backend_node_id", 24),
        ("accept", ".txt,.png"),
        ("multiple", True),
    ],
)
def test_upload_changed_control_cannot_reuse_approval(project, control, field, value):
    preparer = UploadPreparation(project)
    plan = preparer.prepare(["report.txt"], control)
    with pytest.raises(TransferError, match="One-time host approval"):
        preparer.stage(plan, consent=True, control=replace(control, **{field: value}))
    with pytest.raises(TransferError):
        preparer.stage(plan, consent=True, control=control)
    assert not list(project.parent.glob("agentcrew-upload-*"))


def test_download_invalid_url_and_ids_are_safe_refusals(manager):
    with pytest.raises(TransferError):
        manager.open_target("http://[invalid", isolated_downloads=True)
    assert not FakeCDP.instances
    result, _connection = opened(manager)
    with pytest.raises(TransferError):
        manager.list(["target-1"])
    with pytest.raises(TransferError):
        manager.status(result["target_id"], ["invalid-download"])
