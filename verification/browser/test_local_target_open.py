"""Scoped offline regressions and opt-in disposable local Chromium target checks."""

import os
import shutil
import socket
import subprocess
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock, call

import pytest
from loguru import logger

from AgentCrew.modules.browser_automation import advanced_service, downloads
from AgentCrew.modules.browser_automation import service as browser
from AgentCrew.modules.browser_automation.file_transfers import TransferError
from AgentCrew.modules.browser_automation.targets import BrowserPageSession

PORT = 9333
PID = 4321
CHROME = Path(
    "/home/quytruong/.cache/ms-playwright/chromium-1243/chrome-linux64/chrome"
)
LIVE = os.getenv("AGENTCREW_VERIFY_LOCAL_TARGET_OPEN") == "1"
original_connection = downloads._LocalCDPConnection


def _page(target_id, authority=f"localhost:{PORT}"):
    return {
        "id": target_id,
        "type": "page",
        "url": "about:blank",
        "webSocketDebuggerUrl": f"ws://{authority}/devtools/page/{target_id}",
    }


def _active(service):
    session = BrowserPageSession(
        target_id="active",
        tab=_page("active"),
        websocket_url=_page("active")["webSocketDebuggerUrl"],
        created_by_agentcrew=True,
        chrome_interface=Mock(),
        console_listener=Mock(),
        connected=True,
        last_page_content="retained content",
        uuid_to_xpath_mapping={"retained": "//button"},
    )
    service._registry.add(session)
    service._activate(session)
    return session


def _assert_active(service, session):
    assert service._active_session is session
    assert service.active_target_id == session.target_id
    assert service.chrome_interface is session.chrome_interface
    assert service._chrome_interface is session.chrome_interface
    assert service._last_page_content == "retained content"
    assert service.uuid_to_xpath_mapping == {"retained": "//button"}
    assert service._console_listener_impl is session.console_listener
    assert service._is_initialized


@pytest.fixture
def offline(monkeypatch, tmp_path):
    monkeypatch.delenv("AGENTCREW_BROWSER_CDP_URL", raising=False)
    monkeypatch.delenv("AGENTCREW_DOCKER", raising=False)
    monkeypatch.setattr(
        subprocess, "Popen", Mock(side_effect=AssertionError("Offline"))
    )
    monkeypatch.setattr(
        socket, "create_connection", Mock(side_effect=AssertionError("Offline"))
    )
    sockets = []

    def socket_factory(*args):
        probe = MagicMock()
        probe.__enter__.return_value = probe
        sockets.append(probe)
        return probe

    factory = Mock(side_effect=socket_factory)
    monkeypatch.setattr(socket, "socket", factory)
    monkeypatch.setattr(socket, "has_ipv6", True)
    manager = Mock(chrome_process=None, chrome_thread=None)
    manager._user_data_dir = str(tmp_path / "profile")
    process = SimpleNamespace(pid=PID, poll=Mock(return_value=None))

    def start(profile):
        assert profile == "Default"
        manager.chrome_process = process

    manager.start_chrome_thread.side_effect = start
    manager.is_chrome_running.side_effect = lambda: manager.chrome_process is not None
    monkeypatch.setattr(browser, "ChromeManager", Mock(return_value=manager))
    monkeypatch.setattr(
        browser, "ConsoleListener", Mock(side_effect=lambda **kw: Mock())
    )
    monkeypatch.setattr(browser.time, "sleep", Mock())
    monkeypatch.setattr(browser, "connect_remote_tab", Mock())
    interfaces = []

    def interface_factory(**kwargs):
        interface = Mock(timeout=5, tabs=[_page("initial")])
        interface.SystemInfo.getProcessInfo.return_value = (
            {"result": {"processInfo": [{"type": "browser", "id": PID}]}},
            [],
        )
        interface.Target.getTargetInfo.return_value = (
            {
                "result": {
                    "targetInfo": {
                        "targetId": "isolated",
                        "type": "page",
                        "browserContextId": "private",
                    }
                }
            },
            [],
        )
        interface.Target.getTargets.return_value = (
            {
                "result": {
                    "targetInfos": [
                        {"targetId": "created", "type": "page"},
                        {"targetId": "initial", "type": "page"},
                        {"targetId": "unrelated", "type": "page"},
                    ]
                }
            },
            [],
        )
        interfaces.append(interface)
        return interface

    monkeypatch.setattr(
        browser.PyChromeDevTools, "ChromeInterface", Mock(side_effect=interface_factory)
    )

    def put(url, **kwargs):
        response = Mock()
        response.json.return_value = _page("created", kwargs["headers"]["Host"])
        return response

    def get(url, **kwargs):
        response = Mock()
        authority = kwargs.get("headers", {}).get("Host", f"127.0.0.1:{PORT}")
        response.json.return_value = {
            "webSocketDebuggerUrl": f"ws://{authority}/devtools/browser/owned"
        }
        return response

    monkeypatch.setattr(browser.requests, "put", Mock(side_effect=put))
    monkeypatch.setattr(browser.requests, "get", Mock(side_effect=get))
    connection = Mock()
    counter = 0

    def command(method, params=None, session_id=None):
        nonlocal counter
        if method == "SystemInfo.getProcessInfo":
            return {"processInfo": [{"type": "browser", "id": PID}]}
        if method == "Target.createBrowserContext":
            counter += 1
            return {"browserContextId": "private"}
        if method == "Target.createTarget":
            return {"targetId": "isolated"}
        if method == "Target.getTargetInfo":
            return {
                "targetInfo": {
                    "targetId": "isolated",
                    "type": "page",
                    "browserContextId": "private",
                }
            }
        if method == "Target.attachToTarget":
            return {"sessionId": "private-session"}
        if method == "Page.getFrameTree":
            return {"frameTree": {"frame": {"id": "main"}}}
        return {}

    connection.command.side_effect = command
    connection_factory = Mock(return_value=connection)
    monkeypatch.setattr(downloads, "_LocalCDPConnection", connection_factory)
    real_manager = advanced_service.IsolatedDownloadManager
    managers = []

    def make_downloads(*args, **kwargs):
        manager_instance = real_manager(*args, **kwargs)
        manager_instance.open_target = Mock(wraps=manager_instance.open_target)
        manager_instance.close_target = Mock(wraps=manager_instance.close_target)
        managers.append(manager_instance)
        return manager_instance

    download_factory = Mock(side_effect=make_downloads)
    monkeypatch.setattr(advanced_service, "IsolatedDownloadManager", download_factory)
    service = browser.BrowserAutomationService(debug_port=PORT)
    yield SimpleNamespace(
        service=service,
        manager=manager,
        process=process,
        interfaces=interfaces,
        sockets=sockets,
        socket_factory=factory,
        managers=managers,
        connection=connection,
        connection_factory=connection_factory,
        command=command,
        download_factory=download_factory,
        interface_factory=interface_factory,
    )
    service.cleanup()


def test_ordinary_first_open_and_discovery_keep_local_authority(offline):
    state = offline
    opened = state.service.open_target()
    assert opened["success"], opened
    assert opened["target_id"] == "created"
    browser.requests.put.assert_called_once_with(
        f"http://localhost:{PORT}/json/new?about%3Ablank",
        headers={"Host": f"localhost:{PORT}"},
        timeout=5,
        allow_redirects=False,
    )
    assert state.service.chrome_interface is state.interfaces[1]
    listed = state.service.list_targets()
    assert listed["popup_discovery"] == "available"
    assert {row["target_id"] for row in listed["targets"]} == {"created", "initial"}
    browser.requests.get.assert_called_once_with(
        f"http://localhost:{PORT}/json/version",
        headers={"Host": f"localhost:{PORT}"},
        timeout=5,
        allow_redirects=False,
    )
    assert browser.connect_remote_tab.call_args.args[1]["webSocketDebuggerUrl"] == (
        f"ws://localhost:{PORT}/devtools/browser/owned"
    )
    assert all(not interface.get_tabs.called for interface in state.interfaces[1:])
    state.service.cleanup()
    assert all(
        "unrelated" not in item.args[0] for item in browser.requests.get.call_args_list
    )


@pytest.mark.parametrize(
    "endpoint,origin",
    [
        ("http://remote:9222", "ws://remote:9222"),
        ("https://remote.example", "wss://remote.example"),
        ("http://[::1]:9222", "ws://[::1]:9222"),
    ],
)
def test_remote_creation_and_discovery_preserve_pinning(offline, endpoint, origin):
    service = offline.service
    service._cdp_url = endpoint
    opened = service.open_target()
    assert opened["success"]
    assert browser.connect_remote_tab.call_args.args[1]["webSocketDebuggerUrl"] == (
        f"{origin}/devtools/page/created"
    )
    assert service.list_targets()["popup_discovery"] == "available"
    assert browser.connect_remote_tab.call_args.args[1]["webSocketDebuggerUrl"] == (
        f"{origin}/devtools/browser/owned"
    )
    assert browser.requests.put.call_args.kwargs["headers"] == {"Host": "localhost"}
    assert browser.requests.get.call_args.kwargs["headers"] == {"Host": "localhost"}
    offline.manager.start_chrome_thread.assert_not_called()
    offline.socket_factory.assert_not_called()


@pytest.mark.parametrize(
    "advertised",
    [
        "ws://localhost/devtools/page/created",
        "ws://localhost:9222/devtools/page/created",
        "ws://remote:9333/devtools/page/created",
        "wss://localhost:9333/devtools/page/created",
    ],
)
def test_bad_local_advertisement_stays_rejected_and_preserves_active(
    offline, advertised
):
    service = offline.service
    active = _active(service)
    response = Mock()
    response.json.return_value = {
        **_page("created"),
        "webSocketDebuggerUrl": advertised,
    }
    browser.requests.put.side_effect = None
    browser.requests.put.return_value = response
    result = service.open_target()
    assert not result["success"]
    _assert_active(service, active)
    browser.connect_remote_tab.assert_not_called()
    assert set(service._registry.sessions) == {"active"}
    browser.requests.get.assert_called_once_with(
        f"http://localhost:{PORT}/json/close/created",
        headers={"Host": "localhost"},
        timeout=5,
        allow_redirects=False,
    )


def test_ordinary_attachment_failure_keeps_active_alias(offline, monkeypatch):
    service = offline.service
    active = _active(service)
    monkeypatch.setattr(
        service, "_enable_chrome_domains", Mock(side_effect=RuntimeError("fixture"))
    )
    result = service.open_target()
    assert not result["success"]
    _assert_active(service, active)
    assert set(service._registry.sessions) == {"active"}
    offline.interfaces[0].close.assert_called_once()
    assert browser.requests.get.call_args.args[0].endswith("/json/close/created")


@pytest.mark.parametrize("previous", ["none", "disconnected"])
def test_failed_ordinary_first_open_restores_prior_alias(offline, previous):
    service = offline.service
    active = None
    if previous == "disconnected":
        active = _active(service)
        active.connected = False
        service._is_initialized = False
    browser.requests.put.side_effect = RuntimeError("fixture creation failure")
    result = service.open_target()
    assert not result["success"]
    assert service._active_session is active
    assert service.active_target_id == (active.target_id if active else None)
    if active is not None:
        assert service.chrome_interface is active.chrome_interface
        assert service._last_page_content == "retained content"
        assert service._console_listener_impl is active.console_listener
    else:
        assert service.chrome_interface is None
    assert not service._is_initialized


@pytest.mark.parametrize("activate", [False, True])
def test_isolated_first_operation_launches_without_default_page_attachment(
    offline, activate
):
    state = offline
    result = state.service.open_target(isolated_downloads=True, activate=activate)
    assert result["success"], result
    assert result["active"] is activate
    assert result["isolated_downloads"]
    state.manager.start_chrome_thread.assert_called_once_with("Default")
    assert state.socket_factory.call_args_list == [
        call(socket.AF_INET, socket.SOCK_STREAM),
        call(socket.AF_INET6, socket.SOCK_STREAM),
    ]
    assert [probe.bind.call_args.args for probe in state.sockets] == [
        (("127.0.0.1", PORT),),
        (("::1", PORT),),
    ]
    assert all(probe.__exit__.called for probe in state.sockets)
    assert set(state.service._registry.sessions) == {"isolated"}
    session = state.service._registry.get("isolated")
    assert session.created_by_agentcrew and not session.adopted
    assert session.isolated_downloads
    assert state.connection.command.call_args_list[:2] == [
        call("SystemInfo.getProcessInfo"),
        call("Target.createBrowserContext", {"disposeOnDetach": True}),
    ]
    state.connection_factory.assert_called_once()
    assert len(state.interfaces) == 1
    assert all(
        not interface.SystemInfo.getProcessInfo.called for interface in state.interfaces
    )
    browser.requests.get.assert_not_called()
    assert all(not interface.get_tabs.called for interface in state.interfaces)
    state.managers[0].open_target.assert_called_once_with(
        "about:blank", isolated_downloads=True
    )
    browser.requests.put.assert_not_called()
    state.service.close_target("isolated")
    state.managers[0].close_target.assert_called_once_with("isolated")
    assert not state.service._registry.sessions
    browser.requests.get.assert_not_called()


@pytest.mark.parametrize("cleanup", ["explicit", "reset"])
def test_confirmed_private_disposal_skips_duplicate_http_close(offline, cleanup):
    state = offline
    result = state.service.open_target(isolated_downloads=True)
    assert result["success"], result
    if cleanup == "explicit":
        assert state.service.close_target(result["target_id"])["success"]
    else:
        state.service._reset_browser_state(cleanup_chrome=False)
    browser.requests.get.assert_not_called()
    assert not state.service._registry.sessions
    assert sum(
        item.args[0] == "Target.disposeBrowserContext"
        for item in state.connection.command.call_args_list
    ) == 1


@pytest.mark.parametrize("activate", [False, True])
def test_isolated_reuses_verified_owned_process(offline, activate):
    state = offline
    active = _active(state.service)
    state.manager.chrome_process = state.process
    result = state.service.open_target(isolated_downloads=True, activate=activate)
    assert result["success"], result
    state.manager.start_chrome_thread.assert_not_called()
    state.socket_factory.assert_not_called()
    if not activate:
        _assert_active(state.service, active)
    else:
        assert state.service.active_target_id == "isolated"
    browser.requests.put.assert_not_called()


@pytest.mark.parametrize("family_index", [0, 1])
def test_isolated_occupied_loopback_port_refuses_before_launch(offline, family_index):
    original = offline.socket_factory.side_effect

    def socket_factory(*args):
        probe = original(*args)
        if len(offline.sockets) == family_index + 1:
            probe.bind.side_effect = OSError("Address already in use")
        return probe

    offline.socket_factory.side_effect = socket_factory
    result = offline.service.open_target(isolated_downloads=True)
    assert not result["success"]
    offline.manager.start_chrome_thread.assert_not_called()
    offline.download_factory.assert_not_called()
    browser.requests.get.assert_not_called()
    browser.requests.put.assert_not_called()
    browser.connect_remote_tab.assert_not_called()
    assert all(probe.__exit__.called for probe in offline.sockets)


@pytest.mark.parametrize(
    "locked", ["SingletonLock", "Default/SingletonCookie", "SingletonSocket"]
)
def test_isolated_locked_profile_refuses_without_removing_locks(offline, locked):
    path = Path(offline.manager._user_data_dir) / locked
    path.parent.mkdir(parents=True, exist_ok=True)
    path.symlink_to("unavailable-profile-owner")
    result = offline.service.open_target(isolated_downloads=True)
    assert not result["success"]
    assert path.is_symlink()
    offline.manager.start_chrome_thread.assert_not_called()
    offline.socket_factory.assert_not_called()
    browser.requests.get.assert_not_called()


@pytest.mark.parametrize(
    "state", ["active", "launching", "exited", "no-pid", "bool-pid"]
)
def test_isolated_uncertain_process_ownership_never_connects_or_creates(offline, state):
    active = None
    if state == "active":
        active = _active(offline.service)
    elif state == "launching":
        offline.manager.chrome_thread = Mock()
        offline.manager.chrome_thread.is_alive.return_value = True
    elif state == "exited":
        offline.manager.chrome_process = SimpleNamespace(pid=PID, poll=lambda: 0)
    elif state == "no-pid":
        offline.manager.chrome_process = SimpleNamespace(poll=lambda: None)
    else:
        offline.manager.chrome_process = SimpleNamespace(pid=True, poll=lambda: None)
    result = offline.service.open_target(isolated_downloads=True)
    assert not result["success"]
    offline.manager.start_chrome_thread.assert_not_called()
    offline.socket_factory.assert_not_called()
    offline.download_factory.assert_not_called()
    browser.requests.get.assert_not_called()
    browser.requests.put.assert_not_called()
    if active:
        _assert_active(offline.service, active)


@pytest.mark.parametrize(
    "info",
    [
        None,
        {},
        [],
        [None],
        [{"type": "renderer", "id": PID}],
        [{"type": "browser", "id": PID + 1}],
        [{"type": "browser", "id": str(PID)}],
        [{"type": "browser", "id": True}],
        [{"type": "browser", "id": PID}, {"type": "browser", "id": PID}],
    ],
)
def test_isolated_bad_endpoint_process_information_preserves_active(
    offline, monkeypatch, info
):
    active = _active(offline.service)
    offline.manager.chrome_process = offline.process

    def command(method, params=None, session_id=None):
        assert method == "SystemInfo.getProcessInfo"
        return {"processInfo": info}

    offline.connection.command.side_effect = command
    result = offline.service.open_target(isolated_downloads=True)
    assert not result["success"]
    _assert_active(offline.service, active)
    offline.connection_factory.assert_called_once()
    assert offline.connection.command.call_args_list == [
        call("SystemInfo.getProcessInfo")
    ]
    offline.connection.close.assert_called_once()
    browser.requests.get.assert_not_called()
    browser.requests.put.assert_not_called()


@pytest.mark.parametrize("failure", ["connect", "command", "exit", "replace"])
def test_isolated_ownership_check_failure_never_reaches_context_creation(
    offline, monkeypatch, failure
):
    active = _active(offline.service)
    offline.manager.chrome_process = offline.process
    if failure == "connect":
        offline.connection_factory.side_effect = TransferError("fixture")
    else:

        def command(method, params=None, session_id=None):
            assert method == "SystemInfo.getProcessInfo"
            if failure == "command":
                raise TransferError("fixture")
            if failure == "exit":
                offline.process.poll.return_value = 0
            else:
                offline.manager.chrome_process = SimpleNamespace(
                    pid=PID, poll=lambda: None
                )
            return {"processInfo": [{"type": "browser", "id": PID}]}

        offline.connection.command.side_effect = command
    result = offline.service.open_target(isolated_downloads=True)
    assert not result["success"]
    _assert_active(offline.service, active)
    assert all(
        item.args[0] == "SystemInfo.getProcessInfo"
        for item in offline.connection.command.call_args_list
    )
    browser.requests.get.assert_not_called()
    browser.requests.put.assert_not_called()
    assert not list(
        Path(offline.manager._user_data_dir).parent.glob("agentcrew-download-*")
    )


@pytest.mark.parametrize(
    "websocket",
    [
        "ws://localhost/devtools/browser/owned",
        "ws://localhost:9222/devtools/browser/owned",
        "ws://external:9333/devtools/browser/owned",
        "ws://127.0.0.1:9333/devtools/page/owned",
        "ws://127.0.0.1:9333/devtools/browser/",
        "ws://user:password@127.0.0.1:9333/devtools/browser/owned",
        "ws://127.0.0.1:9333/devtools/browser/owned?query",
    ],
)
def test_isolated_bad_browser_endpoint_is_rejected_before_connecting(
    offline, websocket
):
    offline.manager.chrome_process = offline.process
    response = Mock(status_code=200)
    response.json.return_value = {"webSocketDebuggerUrl": websocket}
    browser.requests.get.side_effect = None
    browser.requests.get.return_value = response
    with pytest.raises(TransferError):
        original_connection(PORT, lambda _: None, lambda: None)
    offline.connection.command.assert_not_called()
    browser.connect_remote_tab.assert_not_called()


@pytest.mark.parametrize("failure", ["raise", "no-process", "exited"])
def test_isolated_failed_launch_does_not_fall_back_to_default_page(offline, failure):
    if failure == "raise":
        offline.manager.start_chrome_thread.side_effect = RuntimeError("fixture")
    elif failure == "no-process":
        offline.manager.start_chrome_thread.side_effect = None
    else:

        def start(profile):
            offline.manager.chrome_process = SimpleNamespace(pid=PID, poll=lambda: 1)

        offline.manager.start_chrome_thread.side_effect = start
    result = offline.service.open_target(isolated_downloads=True)
    assert not result["success"]
    offline.download_factory.assert_not_called()
    browser.requests.get.assert_not_called()
    browser.requests.put.assert_not_called()
    browser.connect_remote_tab.assert_not_called()
    assert not offline.service._registry.sessions
    assert offline.service.active_target_id is None


@pytest.mark.parametrize("remote", [True, False])
def test_remote_or_docker_isolated_refusal_precedes_all_startup(
    offline, monkeypatch, remote
):
    active = _active(offline.service)
    if remote:
        offline.service._cdp_url = "http://user:password@remote:9222"
    else:
        monkeypatch.setenv("AGENTCREW_DOCKER", "true")
    result = offline.service.open_target(isolated_downloads=True)
    assert not result["success"]
    _assert_active(offline.service, active)
    offline.manager.start_chrome_thread.assert_not_called()
    offline.socket_factory.assert_not_called()
    offline.download_factory.assert_not_called()
    browser.requests.get.assert_not_called()
    browser.requests.put.assert_not_called()
    browser.connect_remote_tab.assert_not_called()
    assert "password" not in str(result)


@pytest.mark.skipif(not LIVE, reason="Opt in with AGENTCREW_VERIFY_LOCAL_TARGET_OPEN=1")
@pytest.mark.parametrize("isolated,reset", [(False, False), (True, False), (True, True)])
def test_live_first_open_disposable_owned_sandboxed_chromium(
    monkeypatch, tmp_path, isolated, reset
):
    assert CHROME.is_file()
    assert os.geteuid() != 0
    monkeypatch.delenv("AGENTCREW_BROWSER_CDP_URL", raising=False)
    monkeypatch.delenv("AGENTCREW_DOCKER", raising=False)
    monkeypatch.setenv("AGENTCREW_DISABLE_GUI", "true")
    profile = tmp_path / "disposable-chromium-profile"
    monkeypatch.setenv("AGENTCREW_BROWSER_PROFILE_PATH", str(profile))
    monkeypatch.setattr(
        browser.ChromeManager, "_find_chrome_executable", lambda _: str(CHROME)
    )
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    if socket.has_ipv6:
        with socket.socket(socket.AF_INET6, socket.SOCK_STREAM) as probe:
            probe.bind(("::1", port))
    service = browser.BrowserAutomationService(debug_port=port)
    captured = []
    sink = logger.add(captured.append, format="{message}")
    process = None
    try:
        assert service.chrome_manager.chrome_process is None
        assert service.active_target_id is None and not profile.exists()
        result = service.open_target(isolated_downloads=isolated)
        assert result["success"], result
        process = service.chrome_manager.chrome_process
        assert process is not None and process.poll() is None
        assert f"--user-data-dir={profile}" in process.args
        assert "--no-sandbox" not in process.args
        assert "--disable-setuid-sandbox" not in process.args
        target = service._registry.get(result["target_id"])
        assert target.created_by_agentcrew and not target.adopted
        assert target.isolated_downloads is isolated
        assert f":{port}/devtools/page/" in target.websocket_url
        listing = service.list_targets()
        assert listing["popup_discovery"] == "available", listing
        assert result["target_id"] in {row["target_id"] for row in listing["targets"]}
        info = service._cdp_result(target.chrome_interface.Target.getTargetInfo())[
            "targetInfo"
        ]
        assert info["targetId"] == target.target_id
        directory = None
        if isolated:
            assert set(service._registry.sessions) == {target.target_id}
            assert info.get("browserContextId")
            assert service.manage_browser_downloads()["downloads"] == []
            downloads = service._advanced._downloads
            directory = downloads._pages[target.target_id].directory
            assert directory.is_dir()
        remote = browser.BrowserAutomationService(cdp_url=f"http://127.0.0.1:{port}")
        with monkeypatch.context() as refusal:
            blocked = Mock(
                side_effect=AssertionError("Remote transfers must not connect")
            )
            refusal.setattr(browser.requests, "get", blocked)
            refusal.setattr(browser.requests, "put", blocked)
            refusal.setattr(remote, "_new_interface", blocked)
            assert not remote.open_target(isolated_downloads=True)["success"]
            blocked.assert_not_called()
            remote.cleanup()
        if reset:
            service._reset_browser_state(cleanup_chrome=False)
        else:
            assert service.close_target(target.target_id)["success"]
        assert service._registry.get(target.target_id) is None
        if isolated:
            assert not directory.exists()
            assert downloads.is_disposed(target.target_id)
            if not reset:
                contexts = downloads._connection.command("Target.getBrowserContexts")[
                    "browserContextIds"
                ]
                assert info["browserContextId"] not in contexts
            assert service.active_target_id is None
        assert not any("Could not close" in str(message) for message in captured)
        print(
            f"live isolated={isolated} reset={reset}: target attached; discovery available; owned PID={process.pid}; sandbox flags intact; target/context cleanup passed without duplicate-close warnings"
        )
    finally:
        thread = service.chrome_manager.chrome_thread
        if thread is not None:
            thread.join(10)
            assert not thread.is_alive()
        process = process or service.chrome_manager.chrome_process
        service.cleanup()
        logger.remove(sink)
        if process is not None:
            assert process.poll() is not None
            for stream in (process.stdout, process.stderr):
                if stream is not None:
                    stream.close()
        if profile.exists():
            shutil.rmtree(profile)
        assert not profile.exists()
    assert not any("Could not close" in str(message) for message in captured)
    print(
        f"live isolated={isolated}: owned Chromium exited and disposable profile removed"
    )


@pytest.mark.skipif(not LIVE, reason="Opt in with AGENTCREW_VERIFY_LOCAL_TARGET_OPEN=1")
def test_live_occupied_loopback_listener_refuses_without_launch(monkeypatch, tmp_path):
    monkeypatch.delenv("AGENTCREW_BROWSER_CDP_URL", raising=False)
    monkeypatch.delenv("AGENTCREW_DOCKER", raising=False)
    monkeypatch.setenv(
        "AGENTCREW_BROWSER_PROFILE_PATH", str(tmp_path / "unused-profile")
    )
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as occupied:
        occupied.bind(("127.0.0.1", 0))
        occupied.listen(1)
        service = browser.BrowserAutomationService(debug_port=occupied.getsockname()[1])
        try:
            launch = Mock(side_effect=AssertionError("Occupied port must not launch"))
            monkeypatch.setattr(service.chrome_manager, "start_chrome_thread", launch)
            assert not service.open_target(isolated_downloads=True)["success"]
            launch.assert_not_called()
            assert service.chrome_manager.chrome_process is None
            assert not service._registry.sessions
            occupied.setblocking(False)
            with pytest.raises(BlockingIOError):
                occupied.accept()
        finally:
            service.cleanup()
    print("live occupied port: refused before launch or connection")
