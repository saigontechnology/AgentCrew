"""Launch-root pinning and opt-in sandboxed, loopback-only transfer lifecycle."""

from __future__ import annotations

import json
import os
import shutil
import socket
import subprocess
import tempfile
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from loguru import logger

from AgentCrew.modules.browser_automation import downloads
from AgentCrew.modules.browser_automation import file_transfers as transfers
from AgentCrew.modules.browser_automation import service as browser
from AgentCrew.modules.chat.message.tool_manager import ToolManager
from AgentCrew.modules.events import EventBus
from AgentCrew.modules.events.hooks import HookRegistry
from verification.browser.test_advanced_integration import (
    Approver,
    LoopbackApprover,
    _execute,
    _manager,
    _tool,
)

CHROME = Path(
    "/home/quytruong/.cache/ms-playwright/chromium-1243/chrome-linux64/chrome"
)
LIVE = os.getenv("AGENTCREW_VERIFY_LOCAL_TARGET_OPEN") == "1"


def _setup(monkeypatch, project):
    from AgentCrew import setup
    from AgentCrew.modules import events

    monkeypatch.chdir(project)
    monkeypatch.setattr(events, "PluginManager", Mock())
    monkeypatch.setattr(setup, "GlobalConfig", Mock(return_value=Mock(read=dict)))
    return setup.ApplicationSetup(config_manager=Mock(), trusted_project_plugins=False)


def test_setup_captures_root_before_lazy_browser_construction(monkeypatch, tmp_path):
    project = tmp_path / "project"
    project.mkdir()
    app = _setup(monkeypatch, project)
    captured = transfers.CapturedProjectRoot(
        app._project_root, app._project_root_identity
    )
    assert captured.identity == (project.stat().st_dev, project.stat().st_ino)
    project.rename(tmp_path / "original-project")
    project.mkdir()
    (project / "approved.txt").write_text("unapproved replacement")
    svc = browser.BrowserAutomationService(project_root=captured)
    try:
        assert svc._advanced._preparation is None
        with pytest.raises(transfers.TransferError, match="identity changed"):
            svc._advanced._uploads()
        assert svc.chrome_manager.chrome_process is None
    finally:
        svc.cleanup()


def test_setup_identity_unavailable_does_not_fail_application_startup(
    monkeypatch, tmp_path
):
    stat = os.stat

    def unavailable(path, *args, **kwargs):
        if Path(path) == tmp_path and kwargs.get("follow_symlinks") is False:
            raise NotImplementedError("Unsupported launch identity")
        return stat(path, *args, **kwargs)

    monkeypatch.setattr(os, "stat", unavailable)
    app = _setup(monkeypatch, tmp_path)
    assert app._project_root_identity is None
    captured = transfers.CapturedProjectRoot(
        app._project_root, app._project_root_identity
    )
    svc = browser.BrowserAutomationService(project_root=captured)
    try:
        assert svc._advanced.project_root is captured
        with pytest.raises(transfers.TransferError, match="unavailable"):
            svc._advanced._uploads()
        assert svc.chrome_manager.chrome_process is None
    finally:
        svc.cleanup()


def test_direct_service_captures_root_before_first_upload(monkeypatch, tmp_path):
    monkeypatch.delenv("AGENTCREW_BROWSER_CDP_URL", raising=False)
    project = tmp_path / "project"
    project.mkdir()
    svc = browser.BrowserAutomationService(project_root=project)
    try:
        project.rename(tmp_path / "original-project")
        project.mkdir()
        with pytest.raises(transfers.TransferError, match="identity changed"):
            svc._advanced._uploads()
        assert svc.chrome_manager.chrome_process is None
    finally:
        svc.cleanup()


def test_unsupported_filesystem_does_not_disable_lazy_or_non_file_services(
    monkeypatch, tmp_path
):
    app = _setup(monkeypatch, tmp_path)
    monkeypatch.setattr(
        transfers,
        "_safe_filesystem",
        Mock(side_effect=transfers.TransferError("Unsupported")),
    )
    svc = browser.BrowserAutomationService(project_root=tmp_path)
    try:
        assert app._project_root_identity is not None
        assert svc._advanced.project_root.identity is None
        assert svc.chrome_manager.chrome_process is None
        assert svc.active_target_id is None
        with pytest.raises(transfers.TransferError, match="unavailable"):
            svc._advanced._uploads()
        assert svc.chrome_manager.chrome_process is None
        assert svc.list_targets()["success"]
    finally:
        svc.cleanup()


def _eventually(read):
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline:
        result = read()
        if result:
            return result
        time.sleep(0.05)
    pytest.fail("Disposable browser fixture did not reach the expected state")


@pytest.mark.skipif(not LIVE, reason="Opt in with AGENTCREW_VERIFY_LOCAL_TARGET_OPEN=1")
@pytest.mark.parametrize("isolated_first", [False, True])
@pytest.mark.parametrize("cleanup_failure", ["none", "filesystem", "disposal", "detach"])
def test_live_guarded_startup_upload_and_optin_download(
    monkeypatch, tmp_path, isolated_first, cleanup_failure
):
    assert CHROME.is_file() and os.geteuid() != 0
    monkeypatch.delenv("AGENTCREW_BROWSER_CDP_URL", raising=False)
    monkeypatch.delenv("AGENTCREW_DOCKER", raising=False)
    monkeypatch.setenv("AGENTCREW_DISABLE_GUI", "true")
    monkeypatch.setattr(EventBus, "_instance", EventBus())
    monkeypatch.setattr(HookRegistry.get_instance(), "_hooks", {})
    monkeypatch.setattr(
        ToolManager, "_load_persistent_auto_approved_tools", lambda _: set()
    )
    requests = []
    payload = b"Synthetic loopback download only.\n"

    class Handler(BaseHTTPRequestHandler):
        def handle(self):
            try:
                super().handle()
            except (BrokenPipeError, ConnectionResetError):
                pass

        def log_message(self, *_args):
            pass

        def do_GET(self):
            requests.append((self.command, self.path))
            if self.path == "/fixture":
                body = (
                    b'<!doctype html><title>Transfer fixture</title><link rel="icon" href="data:,">'
                    b'<label for="upload">Fixture upload</label><input id="upload" type="file" accept=".txt">'
                    b'<a id="download" href="/download" download>Fixture download</a>'
                )
            elif self.path == "/download":
                body = payload
            else:
                self.send_error(400)
                return
            self.send_response(200)
            self.send_header(
                "Content-Type",
                "application/octet-stream" if self.path == "/download" else "text/html",
            )
            if self.path == "/download":
                self.send_header(
                    "Content-Disposition", 'attachment; filename="fixture.txt"'
                )
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self):
            requests.append((self.command, self.path))
            self.send_error(405)

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    server.daemon_threads = True
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    origin = f"http://127.0.0.1:{server.server_port}"
    profile = tmp_path / "profile"
    staging = tmp_path / "transfers"
    staging.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(staging))
    monkeypatch.setenv("AGENTCREW_BROWSER_PROFILE_PATH", str(profile))
    monkeypatch.setattr(
        browser.ChromeManager, "_find_chrome_executable", lambda _: str(CHROME)
    )
    popen = subprocess.Popen

    def spawn(args, **kwargs):
        assert args[0] == str(CHROME)
        assert not any(
            arg in args for arg in ("--no-sandbox", "--disable-setuid-sandbox")
        )
        return popen(
            [
                *args,
                "--disable-background-networking",
                "--disable-component-update",
                "--disable-default-apps",
                "--disable-extensions",
                "--disable-sync",
                "--disable-quic",
                "--host-resolver-rules=MAP * ~NOTFOUND, EXCLUDE 127.0.0.1",
                f"--proxy-server={origin}",
                "--proxy-bypass-list=127.0.0.1",
                "--remote-debugging-address=127.0.0.1",
            ],
            **kwargs,
        )

    monkeypatch.setattr(subprocess, "Popen", spawn)
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    svc = browser.BrowserAutomationService(debug_port=port, project_root=tmp_path)
    connections, trace = [], []
    local_connection = downloads._LocalCDPConnection

    def connect(*args):
        connection = local_connection(*args)
        command = connection.command

        def traced(method, params=None, session_id=None):
            trace.append((connection, method, params or {}, session_id))
            return command(method, params, session_id)

        connection.command = traced
        connections.append(connection)
        return connection

    monkeypatch.setattr(downloads, "_LocalCDPConnection", connect)
    captured = []
    sink = logger.add(captured.append, format="{message}")
    process = None
    try:
        assert svc.chrome_manager.chrome_process is None and not profile.exists()
        manager = _manager(svc, Approver(), all_browser=True)
        result = _execute(
            manager,
            _tool(
                "open_browser_target",
                url=origin + "/fixture",
                isolated_downloads=isolated_first,
            ),
        )
        assert not result.is_error, result.result
        opened = {
            "target_id": next(
                line.removeprefix("target_id=")
                for line in result.result.splitlines()
                if line.startswith("target_id=")
            )
        }
        target = svc._registry.get(opened["target_id"])
        process = svc.chrome_manager.chrome_process
        assert process.poll() is None
        assert target.created_by_agentcrew and not target.adopted
        assert "--no-sandbox" not in process.args
        assert f"--user-data-dir={profile}" in process.args
        _eventually(
            lambda: svc._cdp_result(
                target.chrome_interface.Runtime.evaluate(
                    expression="document.readyState === 'complete'"
                )
            )["result"].get("value")
        )
        observed = svc.get_page_content(mode="interactive", target_id=target.target_id)
        control = next(row for row in observed["rows"] if row.get("type") == "file")
        (tmp_path / "approved.txt").write_text("Synthetic approved project upload.")
        upload = _tool(
            "upload_browser_file",
            element_uuid=control["uuid"],
            files=["approved.txt"],
            target_id=target.target_id,
        )
        denied_ui = LoopbackApprover(
            target, SimpleNamespace(origin=origin), action="deny_once"
        )
        denied = _execute(_manager(svc, denied_ui), upload)
        assert len(denied_ui.requests) == 1
        assert denied.is_error and not target.staged_uploads
        assert not list(staging.glob("agentcrew-upload-*"))
        allowed_ui = LoopbackApprover(target, SimpleNamespace(origin=origin))
        result = _execute(
            _manager(svc, allowed_ui), _tool("upload_browser_file", **upload["input"])
        )
        assert len(allowed_ui.requests) == 1
        assert not result.is_error, result.result
        assert json.loads(result.result)["verified"] is True
        assert json.loads(result.result)["submitted"] is False
        read = svc._cdp_result(
            target.chrome_interface.Runtime.evaluate(
                expression="document.querySelector('#upload').files[0].text()",
                awaitPromise=True,
                returnByValue=True,
            )
        )
        assert read["result"]["value"] == "Synthetic approved project upload."
        assert len(connections) == 1
        if not isolated_first:
            with pytest.raises(transfers.TransferError, match="isolated_downloads"):
                svc.manage_browser_downloads(target_id=target.target_id)
            opened = svc.open_target(
                origin + "/fixture", activate=False, isolated_downloads=True
            )
            assert opened["success"]
            assert svc.active_target_id == target.target_id
        download_target = svc._registry.get(opened["target_id"])
        _eventually(
            lambda: svc._cdp_result(
                download_target.chrome_interface.Runtime.evaluate(
                    expression="document.querySelector('#download') !== null"
                )
            )["result"].get("value")
        )
        svc._cdp_result(
            download_target.chrome_interface.Runtime.evaluate(
                expression="document.querySelector('#download').click(); true"
            )
        )
        rows = _eventually(
            lambda: svc.manage_browser_downloads(target_id=download_target.target_id)[
                "downloads"
            ]
        )
        download_id = rows[0]["download_id"]
        result = _execute(
            _manager(svc),
            _tool(
                "manage_browser_downloads",
                action="wait",
                download_id=download_id,
                target_id=download_target.target_id,
                timeout_ms=10000,
            ),
        )
        assert not result.is_error, result.result
        completed = json.loads(result.result)
        assert completed["state"] == "completed"
        assert Path(completed["local_path"]).read_bytes() == payload
        assert len(connections) == 1
        for index, (connection, method, params, _session_id) in enumerate(trace):
            assert method != "Browser.close"
            if method == "Target.createBrowserContext":
                assert trace[index - 1][:2] == (connection, "SystemInfo.getProcessInfo")
            if method == "Browser.setDownloadBehavior":
                assert params.get("browserContextId")
            if method == "DOM.setFileInputFiles":
                assert _session_id
        assert not [request for request in requests if request[0] != "GET"]
        staged = [
            path
            for record in target.staged_uploads
            for path in record["prepared"].paths_for(record["control"])
        ]
        peer_opened = svc.open_target(activate=False, isolated_downloads=True)
        assert peer_opened["success"], peer_opened
        peer = svc._registry.get(peer_opened["target_id"])
        transfers_manager = svc._advanced._downloads
        connection = transfers_manager._connection
        page = transfers_manager._pages[download_target.target_id]
        command = connection.command
        remove = downloads._remove_private_directory

        def refused(method, params=None, session_id=None):
            if (
                cleanup_failure == "disposal"
                and method == "Target.disposeBrowserContext"
                and params == {"browserContextId": page.context_id}
            ):
                raise transfers.TransferError("Synthetic private disposal failure")
            if cleanup_failure == "detach" and method == "Target.detachFromTarget":
                raise transfers.TransferError("Synthetic temporary detach failure")
            return command(method, params, session_id)

        def unavailable(path, *args):
            if path == page.directory:
                raise PermissionError("Synthetic private filesystem failure")
            return remove(path, *args)

        with monkeypatch.context() as broken:
            if cleanup_failure in {"disposal", "detach"}:
                broken.setattr(connection, "command", refused)
            elif cleanup_failure == "filesystem":
                broken.setattr(downloads, "_remove_private_directory", unavailable)
            if cleanup_failure == "detach":
                with transfers_manager.checked_target(download_target.target_id):
                    pass
                assert len(transfers_manager._pending_sessions) == 1
            else:
                assert svc.close_target(download_target.target_id)["success"]
            assert not transfers_manager._disconnected and not connection._closed
            assert transfers_manager._pages[peer.target_id].active
            assert svc.manage_browser_downloads(target_id=peer.target_id)[
                "downloads"
            ] == []
            assert svc._cdp_result(
                peer.chrome_interface.Runtime.evaluate(
                    expression="6 * 7", returnByValue=True
                )
            )["result"]["value"] == 42
        with transfers_manager.checked_target(peer.target_id) as (verified, session_id):
            assert verified.command(
                "Runtime.evaluate",
                {"expression": "6 * 7", "returnByValue": True},
                session_id,
            )["result"]["value"] == 42
        assert not transfers_manager._pending_sessions
        if cleanup_failure == "detach":
            assert svc.close_target(download_target.target_id)["success"]
        else:
            transfers_manager.close_target(download_target.target_id)
        assert svc.close_target(peer.target_id)["success"]
        assert Path(completed["local_path"]).read_bytes() == payload
        if target is not download_target:
            assert svc.close_target(target.target_id)["success"]
        assert all(not Path(path).exists() for path in staged)
        contexts = svc._advanced._downloads._connection.command(
            "Target.getBrowserContexts"
        )["browserContextIds"]
        assert all(
            page.context_id not in contexts
            for page in svc._advanced._downloads._pages.values()
        )
        assert process.poll() is None
        assert not any("Could not close" in str(message) for message in captured)
    finally:
        chrome_thread = svc.chrome_manager.chrome_thread
        if chrome_thread is not None:
            chrome_thread.join(10)
            assert not chrome_thread.is_alive()
        process = process or svc.chrome_manager.chrome_process
        svc.cleanup()
        logger.remove(sink)
        if process is not None:
            assert process.poll() is not None
            for stream in (process.stdout, process.stderr):
                if stream is not None:
                    stream.close()
        server.shutdown()
        server.server_close()
        thread.join(5)
        if profile.exists():
            shutil.rmtree(profile)
        for path in staging.iterdir():
            assert path.name.startswith("agentcrew-download-")
            shutil.rmtree(path)
        assert not profile.exists() and not list(staging.iterdir())
    assert not any("Could not close" in str(message) for message in captured)
    print(
        f"guarded startup isolated_first={isolated_first} cleanup_failure={cleanup_failure}: two isolated targets remained independent; one verified transfer socket; approved upload and completed download retained; owned process/profile/staging cleanup passed without duplicate-close warnings"
    )
