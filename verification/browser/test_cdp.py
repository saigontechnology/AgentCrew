"""Offline checks for common CDP configuration and browser resource ownership."""

import asyncio
import socket
import subprocess
import sys
import threading
from importlib import import_module
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, call

import pytest
import requests
from click.testing import CliRunner

from AgentCrew import app as app_code
from AgentCrew.modules.browser_automation import console_listener as console
from AgentCrew.modules.browser_automation import service as browser
from AgentCrew.setup import ApplicationSetup

REAL_INTERFACE = browser.PyChromeDevTools.ChromeInterface
ROOT = Path(__file__).resolve().parents[2]
ENDPOINT = "http://browser:9222"
TARGET = {
    "id": "agentcrew-page",
    "type": "page",
    "webSocketDebuggerUrl": "ws://localhost:9222/devtools/page/agentcrew-page",
}


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    monkeypatch.delenv("AGENTCREW_BROWSER_CDP_URL", raising=False)
    monkeypatch.delenv("AGENTCREW_DOCKER", raising=False)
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
    monkeypatch.setattr(browser.time, "sleep", Mock())
    monkeypatch.setattr(browser.requests, "put", Mock())
    monkeypatch.setattr(browser.requests, "get", Mock())
    monkeypatch.setattr(browser.PyChromeDevTools, "ChromeInterface", Mock())
    monkeypatch.setattr(
        console.websocket, "create_connection", Mock(return_value=Mock())
    )
    browser.PyChromeDevTools.ChromeInterface.return_value.DOM.getDocument.return_value = (
        {"result": {"root": {"backendNodeId": 1}}},
        [],
    )
    browser.PyChromeDevTools.ChromeInterface.return_value.Page.navigate.return_value = (
        {"result": {"frameId": "main"}},
        [],
    )
    browser.PyChromeDevTools.ChromeInterface.return_value.Page.reload.return_value = (
        {"result": {}},
        [],
    )
    browser.PyChromeDevTools.ChromeInterface.return_value.timeout = 5
    browser.requests.put.return_value.json.side_effect = lambda: dict(TARGET)
    browser.PyChromeDevTools.ChromeInterface.return_value.tabs = [{"type": "page"}]
    browser.ChromeManager.return_value.is_chrome_running.side_effect = [False, True]
    yield


@pytest.fixture(params=["AgentCrew.main", "AgentCrew.main_docker"])
def cli_module(request, monkeypatch):
    from loguru import logger

    monkeypatch.setattr(logger, "remove", Mock())
    monkeypatch.setattr(logger, "add", Mock())
    module = import_module(request.param)
    if hasattr(module, "_start_version_check_background"):
        monkeypatch.setattr(
            module, "_start_version_check_background", Mock(return_value=({}, Mock()))
        )
        monkeypatch.setattr(module, "_show_version_result", Mock(return_value=False))
    return module


@pytest.mark.parametrize("command", ["chat", "job", "acp", "a2a-server"])
@pytest.mark.parametrize("source", ["flag", "environment", "override", "absent"])
def test_shared_option_reaches_service(
    cli_module, command, source, monkeypatch, tmp_path
):
    monkeypatch.chdir(tmp_path)
    if source in {"environment", "override"}:
        monkeypatch.setenv("AGENTCREW_BROWSER_CDP_URL", "http://environment:9333")
    observed = []
    application = Mock()

    def application_factory(*args, **kwargs):
        service = browser.BrowserAutomationService()
        observed.append(service._cdp_url)
        assert not service._is_initialized
        service.cleanup()
        return application

    monkeypatch.setattr(app_code, "AgentCrewApplication", application_factory)
    arguments = [command]
    if command == "chat" and cli_module.__name__ == "AgentCrew.main":
        arguments.append("--console")
    if source in {"flag", "override"}:
        arguments.extend(["--browser-cdp-url", ENDPOINT])
    if command == "job":
        arguments.append("Offline task")
    result = CliRunner().invoke(cli_module.cli, arguments)
    assert result.exit_code == 0, result.output
    expected = {
        "flag": ENDPOINT,
        "override": ENDPOINT,
        "environment": "http://environment:9333",
        "absent": None,
    }[source]
    assert observed == [expected]
    assert browser.os.environ.get("AGENTCREW_BROWSER_CDP_URL") == (
        "http://environment:9333" if source in {"environment", "override"} else None
    )
    browser.requests.put.assert_not_called()
    browser.PyChromeDevTools.ChromeInterface.assert_not_called()


def test_common_option_reaches_gui(cli_module, monkeypatch, tmp_path):
    if cli_module.__name__ != "AgentCrew.main":
        pytest.skip("Docker has no GUI entry point")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setitem(sys.modules, "PySide6", SimpleNamespace(__version__="6.11.0"))
    application = Mock()

    def create_application(*args, **kwargs):
        assert browser.os.environ["AGENTCREW_BROWSER_CDP_URL"] == ENDPOINT
        return application

    monkeypatch.setattr(app_code, "AgentCrewApplication", create_application)
    result = CliRunner().invoke(cli_module.cli, ["chat", "--browser-cdp-url", ENDPOINT])
    assert result.exit_code == 0, result.output
    application.run_gui.assert_called_once()
    application.run_console.assert_not_called()


def test_cli_override_restored_after_failure(monkeypatch):
    import click

    from AgentCrew.setup import common_options

    @click.command()
    @common_options
    def fail(**kwargs):
        assert browser.os.environ["AGENTCREW_BROWSER_CDP_URL"] == ENDPOINT
        raise RuntimeError("Intentional failure")

    monkeypatch.setenv("AGENTCREW_BROWSER_CDP_URL", "http://original:9222")
    result = CliRunner().invoke(fail, ["--browser-cdp-url", ENDPOINT])
    assert result.exit_code == 1
    assert browser.os.environ["AGENTCREW_BROWSER_CDP_URL"] == "http://original:9222"


def test_local_mode_remains_lazy_and_launches_on_demand():
    local_tab = {
        "id": "local-page",
        "type": "page",
        "webSocketDebuggerUrl": "ws://localhost:9333/devtools/page/local-page",
    }
    browser.PyChromeDevTools.ChromeInterface.return_value.tabs = [local_tab]
    service = browser.BrowserAutomationService(debug_port=9333)
    try:
        browser.ChromeManager.assert_called_once_with(debug_port=9333)
        service.chrome_manager.start_chrome_thread.assert_not_called()
        browser.PyChromeDevTools.ChromeInterface.assert_not_called()
        service._ensure_chrome_running("Custom")
        service.chrome_manager.start_chrome_thread.assert_called_once_with("Custom")
        browser.PyChromeDevTools.ChromeInterface.assert_called_once_with(
            host="localhost", port=9333, auto_connect=False, suppress_origin=True
        )
        service.chrome_interface.Network.enable.assert_called_once()
        service.chrome_interface.connect.assert_not_called()
        service._console_listener.start.assert_called_once_with(
            remote_tab={
                **local_tab,
                "webSocketDebuggerUrl": "ws://localhost:9333/devtools/page/local-page",
            }
        )
        browser.requests.put.assert_not_called()
    finally:
        service.cleanup()
    service.chrome_manager.cleanup.assert_called_once()


@pytest.mark.parametrize(
    "endpoint,websocket_origin",
    [
        (ENDPOINT, "ws://browser:9222"),
        ("https://browser.example", "wss://browser.example"),
        ("http://[::1]:9222/", "ws://[::1]:9222"),
    ],
)
def test_remote_attachment_owns_only_new_page(endpoint, websocket_origin):
    service = browser.BrowserAutomationService(cdp_url=endpoint)
    assert service.chrome_manager is None
    browser.ChromeManager.assert_not_called()
    browser.requests.put.assert_not_called()
    service._ensure_chrome_running()
    service._ensure_chrome_running()
    interface = service.chrome_interface
    assert interface.tabs == [
        {
            **TARGET,
            "webSocketDebuggerUrl": f"{websocket_origin}/devtools/page/agentcrew-page",
        }
    ]
    interface.connect.assert_not_called()
    console.websocket.create_connection.assert_called_once_with(
        interface.tabs[0]["webSocketDebuggerUrl"], timeout=5.0, suppress_origin=True
    )
    service._console_listener.start.assert_called_once_with(
        remote_tab=interface.tabs[0]
    )
    browser.requests.put.assert_called_once_with(
        f"{endpoint.rstrip('/')}/json/new?about:blank",
        headers={"Host": "localhost"},
        timeout=5,
        allow_redirects=False,
    )
    browser.requests.get.assert_not_called()
    interface.get_tabs.assert_not_called()
    service.cleanup()
    service.cleanup()
    assert interface.close.call_count == 2
    interface.Browser.close.assert_not_called()
    browser.requests.get.assert_called_once_with(
        f"{endpoint.rstrip('/')}/json/close/agentcrew-page",
        headers={"Host": "localhost"},
        timeout=5,
        allow_redirects=False,
    )
    browser.time.sleep.assert_not_called()


@pytest.mark.parametrize(
    "endpoint",
    [
        "",
        "not-a-url",
        "ws://browser:9222/devtools/browser/id",
        "file:///tmp/cdp",
        "http://browser:9222/json/version",
        "http://browser:9222?secret=value",
        "http://browser:9222/#fragment",
        "http://browser:invalid",
        "http://browser:0",
    ],
)
def test_invalid_remote_endpoint_fails_only_at_operation(endpoint):
    service = browser.BrowserAutomationService(cdp_url=endpoint)
    assert not service._is_initialized
    with pytest.raises(RuntimeError, match="HTTP\\(S\\) discovery origin"):
        service._ensure_chrome_running()
    browser.requests.put.assert_not_called()
    browser.ChromeManager.assert_not_called()
    service.cleanup()


def test_connection_failure_is_redacted_and_never_launches(monkeypatch):
    endpoint = "http://user:password@browser:9222"
    browser.requests.put.side_effect = requests.ConnectionError(f"Failed: {endpoint}")
    service = browser.BrowserAutomationService(cdp_url=endpoint)
    messages = []
    monkeypatch.setattr(browser.logger, "error", messages.append)
    result = service.navigate("https://example.invalid")
    assert result["success"] is False
    assert "external CDP browser" in result["error"]
    assert "No local browser was launched" in result["error"]
    assert "password" not in str(result) + str(messages)
    assert "browser:9222" not in str(result) + str(messages)
    browser.requests.put.assert_called_once()
    browser.requests.get.assert_not_called()
    browser.ChromeManager.assert_not_called()
    assert service.chrome_interface is None
    service.cleanup()


@pytest.mark.parametrize("failure", ["connect", "domain", "malformed-target"])
def test_partial_attachment_failure_closes_only_owned_page(failure):
    interface = browser.PyChromeDevTools.ChromeInterface.return_value
    if failure == "connect":
        console.websocket.create_connection.side_effect = RuntimeError(
            "credential-bearing URL"
        )
    elif failure == "domain":
        interface.Network.enable.side_effect = RuntimeError("credential-bearing URL")
    else:
        browser.requests.put.return_value.json.side_effect = lambda: {
            "id": TARGET["id"]
        }
    service = browser.BrowserAutomationService(cdp_url=ENDPOINT)
    with pytest.raises(RuntimeError, match="No local browser was launched"):
        service._ensure_chrome_running()
    assert not service._is_initialized
    assert service._remote_target_id is None
    assert browser.requests.get.call_args.args == (
        f"{ENDPOINT}/json/close/agentcrew-page",
    )
    browser.requests.get.assert_called_once()
    browser.ChromeManager.assert_not_called()
    service.cleanup()
    browser.requests.get.assert_called_once()


def test_disconnect_error_still_closes_owned_page():
    service = browser.BrowserAutomationService(cdp_url=ENDPOINT)
    service._ensure_chrome_running()
    service.chrome_interface.close.side_effect = RuntimeError(
        "socket already disconnected"
    )
    service.cleanup()
    browser.requests.get.assert_called_once()
    assert service.chrome_interface is None
    assert not service._is_initialized


def test_failed_page_cleanup_is_safe_and_idempotent():
    service = browser.BrowserAutomationService(cdp_url=ENDPOINT)
    service._ensure_chrome_running()
    browser.requests.get.side_effect = requests.ConnectionError("private endpoint")
    service.cleanup()
    service.cleanup()
    browser.requests.get.assert_called_once()
    browser.ChromeManager.assert_not_called()


def test_docker_without_endpoint_is_lazy_but_never_launches(monkeypatch):
    monkeypatch.setenv("AGENTCREW_DOCKER", "true")
    service = browser.BrowserAutomationService()
    browser.PyChromeDevTools.ChromeInterface.assert_not_called()
    with pytest.raises(
        RuntimeError, match="Docker browser tools require --browser-cdp-url"
    ):
        service._ensure_chrome_running()
    service.chrome_manager.start_chrome_thread.assert_not_called()
    browser.requests.put.assert_not_called()
    service.cleanup()


def test_docker_with_endpoint_uses_remote(monkeypatch):
    monkeypatch.setenv("AGENTCREW_DOCKER", "true")
    monkeypatch.setenv("AGENTCREW_BROWSER_CDP_URL", ENDPOINT)
    service = browser.BrowserAutomationService()
    service._ensure_chrome_running()
    browser.requests.put.assert_called_once()
    browser.ChromeManager.assert_not_called()
    service.cleanup()


def test_console_listener_stays_on_owned_page(monkeypatch):
    monkeypatch.setattr(console.threading, "Thread", Mock())
    console.threading.Thread.return_value.is_alive.return_value = False
    monkeypatch.setattr(
        console,
        "_find_page_tab_index",
        Mock(side_effect=AssertionError("Must not discover user tabs")),
    )
    listener = console.ConsoleListener()
    remote_tab = {
        **TARGET,
        "webSocketDebuggerUrl": f"ws://browser:9222/devtools/page/{TARGET['id']}",
    }
    listener.start(remote_tab=remote_tab)
    interface = listener._interface
    assert interface.tabs == [remote_tab]
    listener._reconnect_interface(force_tab_refresh=True)
    interface.connect.assert_not_called()
    assert console.websocket.create_connection.call_args_list == [
        call(remote_tab["webSocketDebuggerUrl"], timeout=5.0, suppress_origin=True),
        call(remote_tab["webSocketDebuggerUrl"], timeout=5.0, suppress_origin=True),
    ]
    assert listener._refresh_tab_index() == 0
    listener.stop()
    assert interface.close.call_count == 3
    interface.Browser.close.assert_not_called()


def test_listener_initialization_error_redacts_endpoint(monkeypatch):
    messages = []
    monkeypatch.setattr(console.logger, "warning", messages.append)
    console.websocket.create_connection.side_effect = RuntimeError(
        "http://user:password@browser:9222"
    )
    listener = console.ConsoleListener()
    listener.start(remote_tab=TARGET)
    assert messages == ["Failed to initialize remote browser console listener"]
    assert listener._interface is None
    browser.requests.get.assert_not_called()
    listener.stop()


def test_native_client_cached_tab_and_close_semantics(monkeypatch):
    transport = Mock()
    monkeypatch.setattr(
        console.websocket, "create_connection", Mock(return_value=transport)
    )
    interface = REAL_INTERFACE(auto_connect=False, suppress_origin=True)
    interface.tabs = [TARGET]
    interface.get_tabs = Mock(side_effect=AssertionError("No target discovery"))
    interface.connect(tab=0, update_tabs=False)
    console.websocket.create_connection.assert_called_once_with(
        TARGET["webSocketDebuggerUrl"], suppress_origin=True
    )
    interface.close()
    transport.close.assert_called_once()
    transport.send.assert_not_called()


def test_remote_adapter_bounds_handshake_and_closes_only_socket():
    transport = console.websocket.create_connection.return_value
    previous = Mock()
    interface = REAL_INTERFACE(auto_connect=False, timeout=2, suppress_origin=True)
    interface.ws = previous
    interface.get_tabs = Mock(side_effect=AssertionError("No discovery"))
    console.connect_remote_tab(interface, TARGET)
    console.websocket.create_connection.assert_called_once_with(
        TARGET["webSocketDebuggerUrl"], timeout=5.0, suppress_origin=True
    )
    assert interface.tabs == [TARGET]
    assert interface.ws is transport
    previous.close.assert_called_once()
    transport.settimeout.assert_called_once_with(2)
    interface.close()
    transport.close.assert_called_once()
    transport.send.assert_not_called()
    interface.get_tabs.assert_not_called()


@pytest.mark.parametrize(
    "failure", ["handshake", "configure", "stop-before", "stop-during"]
)
def test_remote_adapter_disconnects_and_redacts_failure(failure):
    event = threading.Event()
    interface = REAL_INTERFACE(auto_connect=False)
    transport = console.websocket.create_connection.return_value
    secret = "ws://user:password@browser:9222/devtools/page/id"
    if failure == "handshake":
        console.websocket.create_connection.side_effect = TimeoutError(secret)
    elif failure == "configure":
        transport.settimeout.side_effect = RuntimeError(secret)
    elif failure == "stop-before":
        event.set()
    else:

        def delayed_connect(*args, **kwargs):
            event.set()
            return transport

        console.websocket.create_connection.side_effect = delayed_connect
    with pytest.raises(
        RuntimeError, match="Remote CDP connection failed or was stopped"
    ) as error:
        console.connect_remote_tab(
            interface, {**TARGET, "webSocketDebuggerUrl": secret}, event
        )
    assert "password" not in str(error.value)
    assert interface.ws is None
    if failure in {"configure", "stop-during"}:
        transport.close.assert_called_once()
    if failure == "stop-before":
        console.websocket.create_connection.assert_not_called()


def test_stop_during_initial_remote_handshake_closes_late_socket(monkeypatch):
    entered = threading.Event()
    finish = threading.Event()
    transport = Mock()

    def delayed_connect(*args, **kwargs):
        entered.set()
        assert finish.wait(2), "Test did not release initial handshake"
        return transport

    monkeypatch.setattr(
        console.websocket, "create_connection", Mock(side_effect=delayed_connect)
    )
    listener = console.ConsoleListener()
    starter = threading.Thread(target=listener.start, kwargs={"remote_tab": TARGET})
    stopper = threading.Thread(target=listener.stop)
    starter.start()
    try:
        assert entered.wait(2)
        stopper.start()
        assert listener._stop_event.wait(2)
    finally:
        finish.set()
        starter.join(2)
        if stopper.ident is not None:
            stopper.join(2)
        listener.stop()
    assert not starter.is_alive()
    assert not stopper.is_alive()
    assert listener._thread is None
    assert listener._interface is None
    assert listener._stop_event.is_set()
    transport.close.assert_called_once()
    transport.recv.assert_not_called()
    console.websocket.create_connection.assert_called_once_with(
        TARGET["webSocketDebuggerUrl"], timeout=5.0, suppress_origin=True
    )


def test_stop_defers_restart_until_delayed_reconnect_worker_exits(monkeypatch):
    reading_old = threading.Event()
    disconnect_old = threading.Event()
    reconnect_entered = threading.Event()
    finish_reconnect = threading.Event()
    reading_new = threading.Event()
    stop_new = threading.Event()
    old_socket, late_socket, new_socket = Mock(), Mock(), Mock()
    new_readers = []

    def read_old():
        reading_old.set()
        assert disconnect_old.wait(2), "Test did not interrupt old socket"
        raise console.websocket.WebSocketConnectionClosedException("old socket closed")

    def read_new():
        new_readers.append(threading.current_thread())
        reading_new.set()
        assert stop_new.wait(2), "Test did not stop new socket"
        raise console.websocket.WebSocketConnectionClosedException("new socket closed")

    old_socket.recv.side_effect = read_old
    old_socket.close.side_effect = disconnect_old.set
    new_socket.recv.side_effect = read_new
    new_socket.close.side_effect = stop_new.set
    connections = []

    def create_connection(url, **kwargs):
        connections.append((url, kwargs))
        if len(connections) == 1:
            return old_socket
        if len(connections) == 2:
            reconnect_entered.set()
            assert finish_reconnect.wait(2), "Test did not release reconnect"
            return late_socket
        assert len(connections) == 3, "Unexpected overlapping connection"
        return new_socket

    old_interface = REAL_INTERFACE(auto_connect=False, timeout=1, suppress_origin=True)
    new_interface = REAL_INTERFACE(auto_connect=False, timeout=1, suppress_origin=True)
    for interface in (old_interface, new_interface):
        interface.Log = Mock()
        interface.Runtime = Mock()
        interface.get_tabs = Mock(
            side_effect=AssertionError("Must not discover user tabs")
        )
    browser.PyChromeDevTools.ChromeInterface.side_effect = [
        old_interface,
        new_interface,
    ]
    monkeypatch.setattr(
        console.websocket, "create_connection", Mock(side_effect=create_connection)
    )
    listener = console.ConsoleListener()
    next_target = {
        **TARGET,
        "id": "next-page",
        "webSocketDebuggerUrl": "ws://browser:9222/devtools/page/next-page",
    }
    old_thread = None
    join_old = None
    try:
        listener.start(remote_tab=TARGET)
        old_thread = listener._thread
        join_old = old_thread.join
        assert reading_old.wait(2)
        disconnect_old.set()
        assert reconnect_entered.wait(2)
        monkeypatch.setattr(
            old_thread, "join", Mock(side_effect=lambda timeout: join_old(0))
        )
        listener.stop()
        assert old_thread.is_alive()
        assert listener._thread is old_thread
        assert listener._stop_event.is_set()
        listener.start(remote_tab=next_target)
        assert listener._thread is old_thread
        assert listener._interface is old_interface
        assert listener._remote_tab is TARGET
        assert listener._stop_event.is_set()
        assert len(connections) == 2
        finish_reconnect.set()
        join_old(2)
        assert not old_thread.is_alive()
        assert listener._interface is None
        late_socket.close.assert_called_once()
        late_socket.recv.assert_not_called()
        listener.start(remote_tab=next_target)
        new_thread = listener._thread
        assert new_thread is not old_thread
        assert reading_new.wait(2)
        assert new_readers == [new_thread]
        assert listener._interface is new_interface
        assert new_interface.tabs == [next_target]
        assert old_interface.tabs == [TARGET]
    finally:
        disconnect_old.set()
        finish_reconnect.set()
        stop_new.set()
        listener.stop()
        if join_old is not None:
            join_old(2)
    assert listener._thread is None
    assert listener._interface is None
    new_socket.close.assert_called()
    assert connections == [
        (TARGET["webSocketDebuggerUrl"], {"timeout": 5.0, "suppress_origin": True}),
        (TARGET["webSocketDebuggerUrl"], {"timeout": 5.0, "suppress_origin": True}),
        (
            next_target["webSocketDebuggerUrl"],
            {"timeout": 5.0, "suppress_origin": True},
        ),
    ]


@pytest.mark.parametrize("plugin_failure", [False, True])
def test_application_shutdown_cleans_browser_even_if_plugins_fail(plugin_failure):
    setup = object.__new__(ApplicationSetup)
    setup.services = {"browser": Mock()}
    setup.agent_manager = None
    setup.shutdown_plugins = AsyncMock(
        side_effect=RuntimeError("plugin") if plugin_failure else None
    )
    setup._close_memory_service = AsyncMock()
    setup._close_tool_result_summary_service = AsyncMock()
    setup._close_app_owned_standalone_llms = AsyncMock()
    from AgentCrew.modules.llm.service_manager import ServiceManager

    manager = Mock()
    manager.drain_pending_closes = AsyncMock()
    from unittest.mock import patch

    with patch.object(ServiceManager, "get_instance", return_value=manager):
        if plugin_failure:
            with pytest.raises(RuntimeError, match="plugin"):
                asyncio.run(setup.shutdown())
        else:
            asyncio.run(setup.shutdown())
    setup.services["browser"].cleanup.assert_called_once()
    setup._close_memory_service.assert_awaited_once()


def _page(target_id, url="about:blank"):
    return {
        "id": target_id,
        "type": "page",
        "title": target_id,
        "url": url,
        "webSocketDebuggerUrl": f"ws://localhost:9222/devtools/page/{target_id}",
    }


def test_second_open_issues_second_put_and_tracks_both_ids():
    pages = [dict(TARGET), _page("second-page", "https://example.com")]
    browser.requests.put.return_value.json.side_effect = lambda: dict(pages.pop(0))
    service = browser.BrowserAutomationService(cdp_url=ENDPOINT)
    service._ensure_chrome_running()
    opened = service.open_target("https://example.com")
    try:
        assert opened["success"] is True
        assert opened["target_id"] == "second-page"
        assert set(service._registry.sessions) == {"agentcrew-page", "second-page"}
        assert browser.requests.put.call_count == 2
        assert browser.requests.put.call_args_list[1] == call(
            f"{ENDPOINT}/json/new?https%3A%2F%2Fexample.com",
            headers={"Host": "localhost"},
            timeout=5,
            allow_redirects=False,
        )
    finally:
        service.cleanup()


def test_list_before_use_does_not_launch_or_create():
    service = browser.BrowserAutomationService(cdp_url=ENDPOINT)
    listed = service.list_targets()
    assert listed == {
        "success": True,
        "targets": [],
        "popup_discovery": "unavailable",
    }
    browser.requests.put.assert_not_called()
    browser.requests.get.assert_not_called()
    browser.ChromeManager.assert_not_called()
    browser.PyChromeDevTools.ChromeInterface.assert_not_called()
    service.cleanup()


def test_list_omits_unrelated_pages(monkeypatch):
    service = browser.BrowserAutomationService(cdp_url=ENDPOINT)
    service._ensure_chrome_running()
    secret = "https://user:password@private.example/secret"
    unrelated_id = "user-tab"
    monkeypatch.setattr(
        service,
        "_discover_target_infos",
        lambda: [
            {
                "targetId": TARGET["id"],
                "type": "page",
                "title": "Owned",
                "url": "about:blank",
            },
            {
                "targetId": unrelated_id,
                "type": "page",
                "title": "User",
                "url": secret,
                "openerId": "someone-else",
            },
            {"targetId": "browser-target", "type": "browser", "url": secret},
        ],
    )
    messages = []
    monkeypatch.setattr(browser.logger, "warning", messages.append)
    monkeypatch.setattr(browser.logger, "error", messages.append)
    try:
        listed = service.list_targets()
        ids = {row["target_id"] for row in listed["targets"]}
        assert TARGET["id"] in ids
        assert unrelated_id not in ids
        assert "browser-target" not in ids
        assert secret not in str(listed) + str(messages)
        assert "password" not in str(listed) + str(messages)
    finally:
        service.cleanup()


def test_connect_refuses_unrelated_id_without_opening_its_websocket(monkeypatch):
    service = browser.BrowserAutomationService(cdp_url=ENDPOINT)
    service._ensure_chrome_running()
    unrelated = "user-tab"
    secret_url = "https://user:password@private.example/secret"
    monkeypatch.setattr(
        service,
        "_discover_target_infos",
        lambda: [
            {
                "targetId": unrelated,
                "type": "page",
                "title": "User",
                "url": secret_url,
                "webSocketDebuggerUrl": "ws://user:password@browser:9222/devtools/page/user-tab",
            }
        ],
    )
    before = list(console.websocket.create_connection.call_args_list)
    try:
        result = service.connect_target(unrelated)
        assert result["success"] is False
        assert "password" not in str(result)
        assert "private.example" not in str(result)
        assert console.websocket.create_connection.call_args_list == before
        browser.requests.get.assert_not_called()
    finally:
        service.cleanup()


def test_opener_chain_is_connectable_and_unlinked_page_is_not(monkeypatch):
    service = browser.BrowserAutomationService(cdp_url=ENDPOINT)
    service._ensure_chrome_running()
    child = "popup-child"
    grandchild = "popup-grand"
    unrelated = "user-tab"
    monkeypatch.setattr(
        service,
        "_discover_target_infos",
        lambda: [
            {
                "targetId": TARGET["id"],
                "type": "page",
                "title": "Owned",
                "url": "about:blank",
            },
            {
                "targetId": child,
                "type": "page",
                "title": "Child",
                "url": "https://owned.example/child",
                "openerId": TARGET["id"],
            },
            {
                "targetId": grandchild,
                "type": "page",
                "title": "Grand",
                "url": "https://owned.example/grand",
                "parentId": child,
            },
            {
                "targetId": unrelated,
                "type": "page",
                "title": "User",
                "url": "https://secret.example/nope",
            },
        ],
    )
    try:
        listed = {row["target_id"] for row in service.list_targets()["targets"]}
        assert {TARGET["id"], child, grandchild} <= listed
        assert unrelated not in listed
        connected = service.connect_target(grandchild)
        assert connected["success"] is True
        assert service._remote_target_id == grandchild
        opened = [
            item.args[0] for item in console.websocket.create_connection.call_args_list
        ]
        assert any(grandchild in url for url in opened)
        assert all(unrelated not in url for url in opened)
        assert all("secret.example" not in url for url in opened)
        refused = service.connect_target(unrelated)
        assert refused["success"] is False
        assert "secret.example" not in str(refused)
    finally:
        service.cleanup()


def test_explicit_target_id_routes_without_changing_active_alias():
    first = Mock()
    second = Mock()
    first.timeout = 5
    second.timeout = 5
    first.Page.reload.return_value = ({"result": {}}, [])
    second.Page.reload.return_value = ({"result": {}}, [])
    browser.PyChromeDevTools.ChromeInterface.side_effect = [first, second]
    pages = [dict(TARGET), _page("second-page", "https://example.com")]
    browser.requests.put.return_value.json.side_effect = lambda: dict(pages.pop(0))
    service = browser.BrowserAutomationService(cdp_url=ENDPOINT)
    service._ensure_chrome_running()
    opened = service.open_target("https://example.com", activate=True)
    try:
        assert opened["target_id"] == "second-page"
        assert service.chrome_interface is second
        assert service._remote_target_id == "second-page"
        refreshed = service.refresh(target_id=TARGET["id"])
        assert refreshed["success"] is True
        first.Page.reload.assert_called()
        second.Page.reload.assert_not_called()
        assert service.chrome_interface is second
        assert service._remote_target_id == "second-page"
        service.refresh()
        second.Page.reload.assert_called()
        first.Page.reload.assert_called_once()
        assert service.chrome_interface is second
    finally:
        service.cleanup()


def test_close_closes_only_requested_owned_id(monkeypatch):
    pages = [dict(TARGET), _page("second-page")]
    browser.requests.put.return_value.json.side_effect = lambda: dict(pages.pop(0))
    service = browser.BrowserAutomationService(cdp_url=ENDPOINT)
    service._ensure_chrome_running()
    service.open_target("https://example.com", activate=True)
    monkeypatch.setattr(service, "_discover_target_infos", list)
    try:
        closed = service.close_target(TARGET["id"])
        assert closed["success"] is True
        assert [item.args[0] for item in browser.requests.get.call_args_list] == [
            f"{ENDPOINT}/json/close/{TARGET['id']}"
        ]
        assert service._remote_target_id == "second-page"
        assert set(service._registry.sessions) == {"second-page"}
        closed_active = service.close_target("second-page")
        assert closed_active["success"] is True
        assert service._remote_target_id is None
        assert service.chrome_interface is None
        assert service._registry.sessions == {}
        refused = service.close_target("user-tab")
        assert refused["success"] is False
        assert [item.args[0] for item in browser.requests.get.call_args_list] == [
            f"{ENDPOINT}/json/close/{TARGET['id']}",
            f"{ENDPOINT}/json/close/second-page",
        ]
    finally:
        service.cleanup()


def test_failed_explicit_target_does_not_clear_active_content():
    from AgentCrew.modules.browser_automation.tool import (
        get_browser_get_content_tool_handler,
    )

    pages = [dict(TARGET), _page("second-page")]
    browser.requests.put.return_value.json.side_effect = lambda: dict(pages.pop(0))
    service = browser.BrowserAutomationService(cdp_url=ENDPOINT)
    service._ensure_chrome_running()
    service.open_target("https://example.com", activate=True)
    active = service._active_session
    inactive = service._registry.get(TARGET["id"])
    active.last_page_content = "active-content"
    service._last_page_content = "active-content"
    inactive.last_page_content = "first-content"
    interface = service.chrome_interface
    handler = get_browser_get_content_tool_handler(service)
    try:
        service.remember_page_content("", "missing-page")
        with pytest.raises(RuntimeError):
            asyncio.run(handler(target_id="missing-page"))
        assert active.last_page_content == "active-content"
        assert service._last_page_content == "active-content"
        assert inactive.last_page_content == "first-content"
        assert service.chrome_interface is interface
        assert service._remote_target_id == "second-page"

        service.get_page_content = Mock(
            return_value={
                "success": True,
                "content": "fresh-first",
                "url": "about:blank",
            }
        )
        service.capture_screenshot = Mock(return_value={"success": False})
        asyncio.run(handler(target_id=TARGET["id"]))
        assert inactive.last_page_content == "fresh-first"
        assert active.last_page_content == "active-content"
        assert service._last_page_content == "active-content"
        assert service.chrome_interface is interface
        assert service._remote_target_id == "second-page"
    finally:
        service.cleanup()


def test_element_uuid_from_another_target_is_not_used_implicitly():
    pages = [dict(TARGET), _page("second-page")]
    browser.requests.put.return_value.json.side_effect = lambda: dict(pages.pop(0))
    service = browser.BrowserAutomationService(cdp_url=ENDPOINT)
    service._ensure_chrome_running()
    service.open_target("https://example.com", activate=True)
    try:
        service._registry.get(TARGET["id"]).uuid_to_xpath_mapping["abc12345"] = (
            "//owned"
        )
        result = service.click_element("abc12345")
        assert result["success"] is False
        assert "agentcrew-page" in result["error"]
        explicit = service.click_element("abc12345", target_id="second-page")
        assert explicit["success"] is False
        assert "agentcrew-page" in explicit["error"]
        assert service._remote_target_id == "second-page"
    finally:
        service.cleanup()


def test_closing_active_target_activates_remaining():
    pages = [dict(TARGET), _page("second-page")]
    browser.requests.put.return_value.json.side_effect = lambda: dict(pages.pop(0))
    service = browser.BrowserAutomationService(cdp_url=ENDPOINT)
    service._ensure_chrome_running()
    service.open_target("https://example.com", activate=True)
    try:
        closed = service.close_target("second-page")
        assert closed["success"] is True
        assert service._remote_target_id == TARGET["id"]
        assert service._active_session.target_id == TARGET["id"]
        assert [item.args[0] for item in browser.requests.get.call_args_list] == [
            f"{ENDPOINT}/json/close/second-page"
        ]
    finally:
        service.cleanup()


def test_cleanup_closes_all_tracked_created_ids_and_no_others():
    pages = [dict(TARGET), _page("second-page")]
    browser.requests.put.return_value.json.side_effect = lambda: dict(pages.pop(0))
    service = browser.BrowserAutomationService(cdp_url=ENDPOINT)
    service._ensure_chrome_running()
    service.open_target("https://example.com", activate=False)
    service.cleanup()
    closed = [item.args[0] for item in browser.requests.get.call_args_list]
    assert set(closed) == {
        f"{ENDPOINT}/json/close/{TARGET['id']}",
        f"{ENDPOINT}/json/close/second-page",
    }
    assert len(closed) == 2
    assert all("/json/version" not in url and "/json/list" not in url for url in closed)
    service.cleanup()
    assert len(browser.requests.get.call_args_list) == 2


def test_local_listener_stays_pinned_after_second_target(monkeypatch):
    class RecordingListener:
        def __init__(self, debug_port=9222):
            self.debug_port = debug_port
            self.remote_tab = None
            self.starts = []

        def start(self, remote_tab=None):
            self.remote_tab = dict(remote_tab) if remote_tab else None
            self.starts.append(self.remote_tab)

        def stop(self):
            pass

    listeners = []

    def factory(*args, **kwargs):
        listener = RecordingListener(*args, **kwargs)
        listeners.append(listener)
        return listener

    monkeypatch.setattr(browser, "ConsoleListener", factory)
    local_tab = {
        "id": "local-page",
        "type": "page",
        "webSocketDebuggerUrl": "ws://localhost:9333/devtools/page/local-page",
    }
    first = Mock()
    second = Mock()
    first.tabs = [local_tab]
    first.timeout = 5
    second.timeout = 5
    first.Page.reload.return_value = ({"result": {}}, [])
    second.Page.reload.return_value = ({"result": {}}, [])
    browser.PyChromeDevTools.ChromeInterface.side_effect = [first, second]
    browser.requests.put.return_value.json.side_effect = lambda: {
        "id": "local-2",
        "type": "page",
        "webSocketDebuggerUrl": "ws://localhost:9333/devtools/page/local-2",
    }
    service = browser.BrowserAutomationService(debug_port=9333)
    service._ensure_chrome_running()
    opened = service.open_target("https://example.com", activate=True)
    try:
        assert opened["success"] is True
        assert listeners[0].remote_tab["id"] == "local-page"
        assert len(listeners[0].starts) == 1
        assert listeners[1].remote_tab["id"] == "local-2"
        first.connect.assert_not_called()
        second.connect.assert_not_called()
        assert listeners[0].remote_tab["webSocketDebuggerUrl"].endswith("/local-page")
    finally:
        service.cleanup()


def test_multi_target_errors_redact_endpoint_secrets(monkeypatch):
    endpoint = "http://user:password@browser:9222"
    service = browser.BrowserAutomationService(cdp_url=endpoint)
    service._ensure_chrome_running()
    browser.requests.put.side_effect = requests.ConnectionError(f"Failed: {endpoint}")
    messages = []
    monkeypatch.setattr(browser.logger, "error", messages.append)
    monkeypatch.setattr(browser.logger, "warning", messages.append)
    try:
        result = service.open_target("https://example.com")
        refused = service.connect_target("user-tab")
        blob = str(result) + str(refused) + str(messages)
        assert result["success"] is False
        assert refused["success"] is False
        assert "password" not in blob
        assert "browser:9222" not in blob
    finally:
        service.cleanup()


def test_docker_packaging_keeps_client_but_not_browser():
    dockerfile = (ROOT / "docker" / "Dockerfile").read_text()
    for package in (
        "chromium",
        "libnss3",
        "libatk-bridge2.0-0",
        "libdrm2",
        "libxkbcommon0",
        "libxcomposite1",
        "libxdamage1",
        "libxrandr2",
        "libgbm1",
        "libxss1",
        "libasound2",
    ):
        assert f"  {package} \\" not in dockerfile
    assert "CHROME_BIN" not in dockerfile
    assert "chrome_user_data" not in dockerfile
    assert 'AGENTCREW_DOCKER="true"' in dockerfile
    for package in ("libgl1", "libglib2.0-0", "ca-certificates"):
        assert package in dockerfile
    assert (
        "pychromedevtools==1.0.4"
        in (ROOT / "docker" / "pyproject.docker.toml").read_text()
    )
