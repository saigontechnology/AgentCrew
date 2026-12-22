"""Offline event checks plus opt-in sandboxed, loopback-only Chromium checks.

Set AGENTCREW_VERIFY_CHROME to an executable to opt into the disposable live fixture.
All other checks prohibit browser startup and real I/O.
"""

import json
import os
import queue
import socket
import subprocess
import tempfile
import threading
import time
from collections import Counter
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock
from urllib.parse import urlsplit

import pytest

from AgentCrew.modules.browser_automation import console_listener as console
from AgentCrew.modules.browser_automation.dialogs import (
    MAX_DIALOG_DRAIN_EVENTS,
    MAX_DIALOG_MESSAGE_LENGTH,
    REDACTED_MESSAGE,
    DialogResponse,
)
from AgentCrew.modules.browser_automation.network_listener import (
    MAX_INFLIGHT_REQUESTS,
    NETWORK_BUFFER_SIZE,
)

REAL_INTERFACE = console.PyChromeDevTools.ChromeInterface
TARGET = {
    "id": "owned-page",
    "type": "page",
    "webSocketDebuggerUrl": "ws://browser:9222/devtools/page/owned-page",
}
SECRET = "PRIVATE-CREDENTIAL-1729"
NETWORK_KEYS = {"method", "status", "resource_type", "duration_ms", "state"}


class EventSocket:
    def __init__(self):
        self.incoming = queue.Queue()
        self.sent = []
        self.readers = []
        self.senders = []
        self.timeout = 0.1
        self.connected = True
        self.on_dialog = None
        self.on_enable = None

    def settimeout(self, timeout):
        self.timeout = timeout

    def emit(self, message):
        self.incoming.put(json.dumps(message))

    def recv(self):
        self.readers.append(threading.current_thread())
        try:
            item = self.incoming.get(timeout=self.timeout)
        except queue.Empty:
            raise console.websocket.WebSocketTimeoutException() from None
        if isinstance(item, Exception):
            raise item
        return item

    def send(self, raw):
        if not self.connected:
            raise console.websocket.WebSocketConnectionClosedException(SECRET)
        message = json.loads(raw)
        self.sent.append(message)
        self.senders.append(threading.current_thread())
        if message["method"].endswith(".enable"):
            if self.on_enable is not None:
                self.on_enable(message)
            self.emit({"id": message["id"], "result": {}})
        elif self.on_dialog is not None:
            self.on_dialog(message)

    def close(self):
        self.connected = False
        self.incoming.put(console.websocket.WebSocketConnectionClosedException(SECRET))


@pytest.fixture(autouse=True)
def offline(monkeypatch, request):
    if "live_browser_events" in request.fixturenames:
        return
    blocked = Mock(side_effect=AssertionError("Offline fixture forbids external I/O"))
    monkeypatch.setattr(socket.socket, "connect", blocked)
    monkeypatch.setattr(socket, "create_connection", blocked)
    monkeypatch.setattr(subprocess, "Popen", blocked)
    monkeypatch.setattr(console.requests.sessions.Session, "request", blocked)
    monkeypatch.setattr(console.websocket, "create_connection", blocked)
    monkeypatch.setattr(console.PyChromeDevTools, "ChromeInterface", blocked)
    monkeypatch.setattr(console, "_find_page_tab_index", blocked)


def _bound_listener():
    listener = console.ConsoleListener()
    transport = EventSocket()
    listener._remote_tab = dict(TARGET)
    listener._interface = REAL_INTERFACE(auto_connect=False, suppress_origin=True)
    listener._interface.ws = transport
    listener._event_socket = transport
    listener._target_identity = listener._page_identity(TARGET)
    return listener, transport


@pytest.fixture
def bound():
    listener, transport = _bound_listener()
    try:
        yield listener, transport
    finally:
        listener.stop()


@pytest.fixture
def running(monkeypatch):
    transport = EventSocket()
    interface = REAL_INTERFACE(auto_connect=False, suppress_origin=True)
    interface.get_tabs = Mock(side_effect=AssertionError("No target discovery"))
    interface.pop_messages = Mock(side_effect=AssertionError("No discarded events"))
    interface.wait_result = Mock(side_effect=AssertionError("No synchronous reader"))
    monkeypatch.setattr(
        console.PyChromeDevTools, "ChromeInterface", Mock(return_value=interface)
    )
    monkeypatch.setattr(
        console.websocket, "create_connection", Mock(return_value=transport)
    )
    listener = console.ConsoleListener()
    listener.start(remote_tab=dict(TARGET))
    try:
        _eventually(lambda: len(transport.sent) >= 4)
        yield listener, transport
    finally:
        listener.stop()
        assert listener._thread is None
        assert listener._interface is None
        interface.get_tabs.assert_not_called()
        interface.pop_messages.assert_not_called()
        interface.wait_result.assert_not_called()


def _eventually(condition, timeout=2):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        value = condition()
        if value:
            return value
        time.sleep(0.002)
    raise AssertionError("Listener condition timed out")


def _request(
    listener,
    request_id="r1",
    timestamp=10,
    resource_type="Fetch",
    method="GET",
    **extra,
):
    listener._dispatch(
        {
            "method": "Network.requestWillBeSent",
            "params": {
                "requestId": request_id,
                "timestamp": timestamp,
                "type": resource_type,
                "request": {
                    "method": method,
                    "url": f"https://user:{SECRET}@example.com/account/{SECRET}?token={SECRET}#{SECRET}",
                    "headers": {"Authorization": SECRET},
                    "postData": SECRET,
                },
                **extra,
            },
        }
    )


def _complete(
    listener, request_id="r1", status=200, resource_type="Fetch", timestamp=10.25
):
    listener._dispatch(
        {
            "method": "Network.responseReceived",
            "params": {
                "requestId": request_id,
                "type": resource_type,
                "response": {
                    "status": status,
                    "url": SECRET,
                    "headers": {"Set-Cookie": SECRET},
                    "securityDetails": {"subjectName": SECRET},
                },
            },
        }
    )
    listener._dispatch(
        {
            "method": "Network.loadingFinished",
            "params": {"requestId": request_id, "timestamp": timestamp},
        }
    )


def _opening(dialog_type="confirm", **extra):
    return {
        "method": "Page.javascriptDialogOpening",
        "params": {
            "type": dialog_type,
            "url": f"https://user:{SECRET}@example.com:8443/private/{SECRET}?token={SECRET}#{SECRET}",
            "message": f"Confirm {SECRET}",
            "defaultPrompt": SECRET,
            "hasBrowserHandler": False,
            **extra,
        },
    }


def _claim(listener, action="accept", prompt_text=None, timeout=1):
    pending = listener.pending_dialog()
    assert pending is not None
    response = listener._dialogs.claim(
        pending["dialog_id"], action, prompt_text, timeout
    )
    assert isinstance(response, DialogResponse)
    return response


def test_metadata_redirect_hops_and_no_sensitive_storage(bound):
    listener, _ = bound
    _request(listener, method="POST")
    _request(
        listener,
        timestamp=10.1,
        redirectResponse={
            "status": 302,
            "url": SECRET,
            "headers": {"Location": SECRET},
        },
    )
    _complete(listener, status=201)
    rows = listener.get_network_logs()
    assert rows == [
        {
            "method": "POST",
            "status": 302,
            "resource_type": "Fetch",
            "duration_ms": 100.0,
            "state": "redirected",
        },
        {
            "method": "GET",
            "status": 201,
            "resource_type": "Fetch",
            "duration_ms": 150.0,
            "state": "finished",
        },
    ]
    assert all(set(row) == NETWORK_KEYS for row in rows)
    assert SECRET not in repr(listener._network.__dict__) + repr(rows)
    assert not listener._network._inflight


@pytest.mark.parametrize("canceled,state", [(False, "failed"), (True, "canceled")])
def test_failures_keep_only_safe_classification(bound, canceled, state):
    listener, _ = bound
    _request(listener, method=SECRET, resource_type=SECRET)
    listener._dispatch(
        {
            "method": "Network.loadingFailed",
            "params": {
                "requestId": "r1",
                "timestamp": 10.5,
                "type": SECRET,
                "canceled": canceled,
                "errorText": SECRET,
                "blockedReason": SECRET,
            },
        }
    )
    assert listener.get_network_logs() == [
        {
            "method": "OTHER",
            "status": None,
            "resource_type": "Other",
            "duration_ms": 500.0,
            "state": state,
        }
    ]
    assert SECRET not in repr(listener._network.__dict__)


def test_network_is_bounded_including_incomplete_requests(bound):
    listener, _ = bound
    for index in range(MAX_INFLIGHT_REQUESTS + 10):
        _request(listener, request_id=f"{SECRET}-{index}")
    assert len(listener._network._inflight) == MAX_INFLIGHT_REQUESTS
    assert SECRET not in repr(listener._network.__dict__)
    _complete(listener, request_id=f"{SECRET}-0")
    assert listener.get_network_logs() == []
    listener._network.reset()
    for index in range(NETWORK_BUFFER_SIZE + 10):
        _request(listener, request_id=str(index))
        _complete(listener, request_id=str(index))
    rows = listener.get_network_logs(limit=500)
    assert len(rows) == NETWORK_BUFFER_SIZE
    rows[0]["method"] = SECRET
    assert SECRET not in repr(
        listener.get_network_logs(limit=500, since_last_read=False)
    )
    assert listener.get_network_logs() == []
    _request(listener)
    _complete(listener)
    assert len(listener.get_network_logs()) == 1


def test_filters_and_limit_consume_snapshot_but_full_reads_do_not(bound):
    listener, _ = bound
    for index, (kind, status) in enumerate(
        [("Fetch", 200), ("XHR", 503), ("Document", 404)]
    ):
        _request(listener, request_id=str(index), resource_type=kind)
        _complete(listener, request_id=str(index), status=status, resource_type=kind)
    assert len(listener.get_network_logs(since_last_read=False)) == 3
    rows = listener.get_network_logs(resource_types=["xhr"], status_min=500)
    assert [row["status"] for row in rows] == [503]
    assert listener.get_network_logs() == []
    assert len(listener.get_network_logs(since_last_read=False)) == 3
    listener._network.reset()
    for index in range(3):
        _request(listener, request_id=str(index))
        _complete(listener, request_id=str(index))
    assert len(listener.get_network_logs(limit=1)) == 1
    assert listener.get_network_logs() == []


@pytest.mark.parametrize(
    "arguments",
    [
        {"limit": 0},
        {"limit": -1},
        {"limit": 501},
        {"limit": True},
        {"limit": SECRET},
        {"status_min": 99},
        {"status_min": 600},
        {"status_min": True},
        {"status_min": SECRET},
        {"resource_types": SECRET},
        {"resource_types": [SECRET]},
        {"since_last_read": 1},
    ],
)
def test_network_validation_does_not_consume_or_echo_input(bound, arguments):
    listener, _ = bound
    _request(listener)
    _complete(listener)
    with pytest.raises(ValueError) as error:
        listener.get_network_logs(**arguments)
    assert SECRET not in str(error.value)
    assert len(listener.get_network_logs()) == 1


@pytest.mark.parametrize(
    "number", [float("nan"), float("inf"), -1, True, 10**400, SECRET, None]
)
def test_invalid_numbers_never_leak_nonfinite_or_unbounded_values(bound, number):
    listener, _ = bound
    _request(listener, timestamp=number)
    _complete(listener, status=number, timestamp=number)
    rows = listener.get_network_logs()
    assert rows[0]["status"] is None
    assert rows[0]["duration_ms"] is None
    json.dumps(rows, allow_nan=False)


def test_ignored_events_foreign_sessions_and_targets(bound):
    listener, _ = bound
    for message in (
        {
            "method": "Network.requestWillBeSentExtraInfo",
            "params": {"requestId": "r1", "headers": {"Cookie": SECRET}},
        },
        {
            "method": "Network.webSocketFrameReceived",
            "params": {"response": {"payloadData": SECRET}},
        },
        {
            "method": "Network.responseReceived",
            "params": {"requestId": "unknown", "response": {"status": 200}},
        },
        {"method": "Network.loadingFinished", "params": {"requestId": "unknown"}},
        {**_opening(), "sessionId": "foreign-session"},
        _opening(targetId="foreign-page"),
        [],
        None,
        {"method": []},
        {"method": "Network.loadingFailed", "params": []},
    ):
        listener._dispatch(message)
    assert listener.get_network_logs() == []
    assert listener.pending_dialog() is None
    assert SECRET not in repr(listener._network.__dict__) + repr(
        listener._dialogs.__dict__
    )


def test_each_listener_is_target_specific(bound):
    listener, _ = bound
    other, _ = _bound_listener()
    try:
        _request(listener)
        _complete(listener)
        listener._dispatch(_opening())
        assert len(listener.get_network_logs()) == 1
        assert other.get_network_logs() == []
        assert other.pending_dialog() is None
    finally:
        other.stop()


def test_dialog_observation_is_redacted_bounded_and_not_an_auto_response(bound):
    listener, transport = bound
    listener._dispatch(_opening(message=SECRET * 10000))
    pending = listener.pending_dialog()
    assert set(pending) == {"dialog_id", "type", "origin", "message"}
    assert len(pending["dialog_id"]) == 32
    assert pending["origin"] == "https://example.com:8443"
    assert pending["message"] == REDACTED_MESSAGE
    pending["message"] = SECRET
    assert listener.pending_dialog()["message"] == REDACTED_MESSAGE
    assert SECRET not in repr(listener._dialogs.__dict__)
    listener._flush_dialog_response()
    assert transport.sent == []


@pytest.mark.parametrize(
    "message",
    [
        "",
        f"Confirm {SECRET} café 漢字 [red]<b>literal</b>",
        "x" * MAX_DIALOG_MESSAGE_LENGTH,
    ],
)
def test_exact_dialog_text_is_copied_only_for_host_approval(bound, message):
    listener, transport = bound
    listener._dispatch(_opening(message=message))
    pending = listener.pending_dialog()
    dialog_id = pending["dialog_id"]
    expected = {**pending, "message": message}
    assert listener.dialog_approval_details(dialog_id) == expected
    assert listener.dialog_approval_details("stale") is None
    details = listener.dialog_approval_details(dialog_id)
    details["message"] = "modified by caller"
    details["origin"] = "modified by caller"
    assert listener.dialog_approval_details(dialog_id) == expected
    assert listener.pending_dialog() == pending
    assert pending["message"] == (REDACTED_MESSAGE if message else "")
    assert SECRET not in repr(listener._dialogs.__dict__)
    assert SECRET not in repr(listener.get_logs())
    listener._flush_dialog_response()
    assert transport.sent == []


@pytest.mark.parametrize(
    "message",
    [
        "x" * (MAX_DIALOG_MESSAGE_LENGTH + 1),
        None,
        42,
        {"text": SECRET},
        [SECRET],
        *[
            f"{SECRET}{chr(codepoint)}misleading"
            for codepoint in (
                10,
                13,
                9,
                0,
                27,
                127,
                133,
                0x202E,
                0x2066,
                0x200B,
                0xFEFF,
                0x00AD,
                0x2028,
                0x2029,
                0xD800,
            )
        ],
    ],
)
def test_undisplayable_dialog_messages_fail_closed_without_truncation(bound, message):
    listener, transport = bound
    listener._dispatch(_opening(message=message))
    dialog_id = listener.pending_dialog()["dialog_id"]
    assert listener.pending_dialog()["message"] == REDACTED_MESSAGE
    assert listener.dialog_approval_details(dialog_id) is None
    assert listener._dialogs._approval is None
    result = listener._dialogs.claim(dialog_id, "accept", None, 1)
    assert result == {
        "success": False,
        "error": "Dialog message is unavailable for approval",
    }
    assert SECRET not in repr(result) + repr(listener._dialogs.__dict__)
    listener._flush_dialog_response()
    assert transport.sent == []


@pytest.mark.parametrize("dialog_id", [None, 1, {}, [], SECRET])
def test_invalid_host_dialog_identity_is_unavailable(bound, dialog_id):
    listener, _ = bound
    listener._dispatch(_opening())
    assert listener.dialog_approval_details(dialog_id) is None


@pytest.mark.parametrize(
    "change",
    [
        "close",
        "replace",
        "invalid_replacement",
        "detach",
        "target",
        "socket",
        "disconnect",
        "stop",
    ],
)
def test_host_dialog_details_are_discarded_when_no_longer_current(bound, change):
    listener, transport = bound
    listener._dispatch(_opening())
    dialog_id = listener.pending_dialog()["dialog_id"]
    assert listener.dialog_approval_details(dialog_id)["message"] == f"Confirm {SECRET}"
    if change == "close":
        listener._dispatch(
            {"method": "Page.javascriptDialogClosed", "params": {"userInput": SECRET}}
        )
    elif change == "replace":
        listener._dispatch(_opening("alert", message="Replacement"))
        replacement = listener.pending_dialog()["dialog_id"]
        assert listener.dialog_approval_details(replacement)["message"] == "Replacement"
    elif change == "invalid_replacement":
        listener._dispatch(_opening("unsupported", message=SECRET))
    elif change == "detach":
        listener._dispatch(
            {"method": "Inspector.detached", "params": {"reason": SECRET}}
        )
    elif change == "target":
        listener._remote_tab = {**TARGET, "id": "other-page"}
    elif change == "socket":
        listener._interface.ws = EventSocket()
    elif change == "disconnect":
        transport.connected = False
    else:
        listener.stop()
    assert listener.dialog_approval_details(dialog_id) is None
    assert SECRET not in repr(listener._dialogs.__dict__)
    if change != "replace":
        assert listener._dialogs._approval is None
    assert transport.sent == []


def test_claim_erases_host_details_before_sending_or_waiting(bound):
    listener, _ = bound
    listener._dispatch(_opening("prompt"))
    dialog_id = listener.pending_dialog()["dialog_id"]
    assert listener.dialog_approval_details(dialog_id) is not None
    response = _claim(listener, "prompt", SECRET, timeout=0)
    assert listener.dialog_approval_details(dialog_id) is None
    assert listener._dialogs._approval is None
    assert listener._dialogs.wait(response)["success"] is False
    assert response.prompt_text is None


def test_network_events_delivered_on_worker_are_metadata_only(running):
    listener, transport = running
    sender = Mock(_dispatch=transport.emit)
    _request(sender, method="POST")
    _complete(sender, status=201)
    rows = _eventually(lambda: listener.get_network_logs(since_last_read=False))
    assert rows == [
        {
            "method": "POST",
            "status": 201,
            "resource_type": "Fetch",
            "duration_ms": 250.0,
            "state": "finished",
        }
    ]
    assert set(transport.readers) == {listener._thread}
    assert SECRET not in repr(rows) + repr(listener._network.__dict__)


@pytest.mark.parametrize(
    "url",
    [
        f"file:///private/{SECRET}",
        f"data:text/plain,{SECRET}",
        "https://[bad",
        "https://host:invalid",
        "https://host:0",
        "https://host\n/private",
    ],
)
def test_dialog_non_http_or_malformed_origin_is_opaque(bound, url):
    listener, _ = bound
    listener._dispatch(_opening(url=url))
    assert listener.pending_dialog()["origin"] == "opaque"


@pytest.mark.parametrize(
    "change", ["close", "replace", "detach", "target", "socket", "stop"]
)
def test_stale_queued_responses_never_dispatch(bound, change):
    listener, transport = bound
    listener._dispatch(_opening())
    old_id = listener.pending_dialog()["dialog_id"]
    response = _claim(listener)
    if change == "close":
        listener._dispatch(
            {"method": "Page.javascriptDialogClosed", "params": {"userInput": SECRET}}
        )
    elif change == "replace":
        listener._dispatch(_opening("alert"))
        assert listener.pending_dialog()["dialog_id"] != old_id
    elif change == "detach":
        listener._dispatch(
            {"method": "Inspector.detached", "params": {"reason": SECRET}}
        )
    elif change == "target":
        listener._remote_tab = {**TARGET, "id": "other-page"}
    elif change == "socket":
        listener._interface.ws = EventSocket()
    else:
        listener.stop()
    listener._flush_dialog_response()
    assert response.done.is_set()
    assert response.result["success"] is False
    assert listener._dialogs.claim(old_id, "accept", None, 1)["success"] is False
    assert transport.sent == []
    assert SECRET not in repr(response.result)


@pytest.mark.parametrize(
    "dialog_type,action,prompt,params",
    [
        ("alert", "accept", None, {"accept": True}),
        ("confirm", "dismiss", None, {"accept": False}),
        ("beforeunload", "accept", None, {"accept": True}),
        ("prompt", "prompt", SECRET, {"accept": True, "promptText": SECRET}),
        ("prompt", "prompt", "", {"accept": True, "promptText": ""}),
        ("prompt", "dismiss", None, {"accept": False}),
    ],
)
def test_response_uses_only_event_worker_and_matching_ack(
    running, dialog_type, action, prompt, params
):
    listener, transport = running

    def acknowledge(message):
        transport.emit({"id": message["id"] + 100, "result": {}})
        transport.emit(
            {"method": "Page.javascriptDialogClosed", "params": {"userInput": SECRET}}
        )
        transport.emit({"id": message["id"], "result": {}})

    transport.on_dialog = acknowledge
    transport.emit(_opening(dialog_type))
    pending = _eventually(listener.pending_dialog)
    assert listener.respond_dialog(pending["dialog_id"], action, prompt) == {
        "success": True
    }
    assert transport.sent[-1]["method"] == "Page.handleJavaScriptDialog"
    assert transport.sent[-1]["params"] == params
    assert set(transport.readers) == {listener._thread}
    assert set(transport.senders) == {listener._thread}
    assert listener.pending_dialog() is None
    assert (
        listener.respond_dialog(pending["dialog_id"], action, prompt)["success"]
        is False
    )
    assert (
        len(
            [
                row
                for row in transport.sent
                if row["method"] == "Page.handleJavaScriptDialog"
            ]
        )
        == 1
    )
    assert SECRET not in repr(listener._dialogs.__dict__)


@pytest.mark.parametrize(
    "action,prompt",
    [
        (SECRET, None),
        ("prompt", None),
        ("accept", SECRET),
        ("dismiss", SECRET),
        ("accept", 1),
        ("accept", "x" * 4097),
    ],
)
def test_incompatible_arguments_do_not_consume_dialog(bound, action, prompt):
    listener, transport = bound
    listener._dispatch(_opening())
    pending = listener.pending_dialog()
    result = listener._dialogs.claim(pending["dialog_id"], action, prompt, 1)
    assert result["success"] is False
    assert SECRET not in repr(result)
    assert listener.pending_dialog() == pending
    assert transport.sent == []


@pytest.mark.parametrize(
    "action,text",
    [
        ("accept", None),
        ("accept", ""),
        ("accept", SECRET),
        ("prompt", None),
        ("prompt", "line\nbreak"),
        ("prompt", "hidden\u202evalue"),
        ("dismiss", SECRET),
    ],
)
def test_prompt_requires_explicit_printable_response_or_dismiss(bound, action, text):
    listener, transport = bound
    listener._dispatch(_opening("prompt"))
    pending = listener.pending_dialog()
    result = listener._dialogs.claim(pending["dialog_id"], action, text, 1)
    assert result["success"] is False
    assert listener.pending_dialog() == pending
    assert SECRET not in repr(result)
    assert transport.sent == []


def test_timeout_before_send_cancels_queue_without_retaining_prompt(bound):
    listener, transport = bound
    listener._dispatch(_opening("prompt"))
    response = _claim(listener, "prompt", SECRET, timeout=0)
    assert listener._dialogs.wait(response)["success"] is False
    listener._flush_dialog_response()
    assert transport.sent == []
    assert response.prompt_text is None
    assert SECRET not in repr(response)


def test_timeout_after_send_and_late_ack_never_retry(running, monkeypatch):
    listener, transport = running
    monkeypatch.setattr(console, "DIALOG_RESPONSE_TIMEOUT_SECONDS", 0.2)
    transport.emit(_opening())
    pending = _eventually(listener.pending_dialog)
    result = listener.respond_dialog(pending["dialog_id"], "accept")
    assert result["success"] is False
    assert "do not retry" in result["error"]
    commands = [
        row for row in transport.sent if row["method"] == "Page.handleJavaScriptDialog"
    ]
    assert len(commands) == 1
    transport.emit({"id": commands[0]["id"], "result": {}})
    assert listener.respond_dialog(pending["dialog_id"], "accept")["success"] is False
    assert listener.pending_dialog() is None


def test_raw_cdp_error_is_not_exposed(running, monkeypatch):
    listener, transport = running
    messages = []
    monkeypatch.setattr(console.logger, "warning", messages.append)
    transport.on_dialog = lambda message: transport.emit(
        {"id": message["id"], "error": {"message": SECRET}}
    )
    transport.emit(_opening("prompt"))
    pending = _eventually(listener.pending_dialog)
    result = listener.respond_dialog(pending["dialog_id"], "prompt", SECRET)
    assert result == {"success": False, "error": "Browser rejected dialog response"}
    assert SECRET not in repr(result) + repr(messages)


def test_shutdown_cancels_waiter_and_joins_worker(running):
    listener, transport = running
    transport.emit(_opening("prompt"))
    pending = _eventually(listener.pending_dialog)
    results = []
    caller = threading.Thread(
        target=lambda: results.append(
            listener.respond_dialog(pending["dialog_id"], "prompt", SECRET)
        )
    )
    worker = listener._thread
    caller.start()
    try:
        _eventually(
            lambda: any(
                row["method"] == "Page.handleJavaScriptDialog" for row in transport.sent
            )
        )
        listener.stop()
    finally:
        caller.join(2)
    assert not caller.is_alive()
    assert not worker.is_alive()
    assert results and results[0]["success"] is False
    assert SECRET not in repr(results)
    assert listener.pending_dialog() is None
    assert listener.get_network_logs() == []


def test_reconnect_clears_metadata_and_dialog_generations(bound, monkeypatch):
    listener, old_transport = bound
    _request(listener)
    _complete(listener)
    listener._dispatch(_opening())
    response = _claim(listener)
    transport = EventSocket()
    monkeypatch.setattr(
        console.websocket, "create_connection", Mock(return_value=transport)
    )
    listener._interface.timeout = 1
    listener._reconnect_interface(force_tab_refresh=True)
    assert response.done.is_set()
    assert response.result["success"] is False
    assert old_transport.connected is False
    assert listener.get_network_logs() == []
    assert listener.pending_dialog() is None
    assert listener._target_identity == listener._page_identity(TARGET)
    assert listener._interface.ws is transport


def test_event_domains_enabled_on_listener_and_console_compatibility(running):
    listener, transport = running
    enabled = {row["method"]: row["params"] for row in transport.sent}
    assert enabled == {
        "Log.enable": {},
        "Runtime.enable": {},
        "Network.enable": {"maxPostDataSize": 0},
        "Page.enable": {},
    }
    transport.emit(
        {
            "method": "Log.entryAdded",
            "params": {"entry": {"level": "warning", "text": "offline warning"}},
        }
    )
    rows = _eventually(lambda: listener.get_logs(since_last_read=False)["logs"])
    assert rows[0]["level"] == "WARN"
    assert rows[0]["text"] == "offline warning"
    assert listener.get_logs()["count"] == 1
    assert listener.get_logs()["count"] == 0
    assert listener.clear_logs()["success"] is True


def test_early_dialog_during_domain_enable_is_not_discarded(monkeypatch):
    transport = EventSocket()
    interface = REAL_INTERFACE(auto_connect=False, suppress_origin=True)
    interface.get_tabs = Mock(side_effect=AssertionError("No discovery"))
    interface.pop_messages = Mock(
        side_effect=AssertionError("No event draining helper")
    )
    transport.on_enable = lambda message: (
        transport.emit(_opening()) if message["method"] == "Page.enable" else None
    )
    monkeypatch.setattr(
        console.PyChromeDevTools, "ChromeInterface", Mock(return_value=interface)
    )
    monkeypatch.setattr(
        console.websocket, "create_connection", Mock(return_value=transport)
    )
    listener = console.ConsoleListener()
    listener.start(remote_tab=dict(TARGET))
    try:
        assert _eventually(listener.pending_dialog)["message"] == REDACTED_MESSAGE
        assert all(row["method"].endswith(".enable") for row in transport.sent)
        interface.pop_messages.assert_not_called()
    finally:
        listener.stop()
        assert listener._thread is None


def test_concurrent_response_attempts_claim_only_once(running):
    listener, transport = running
    transport.on_dialog = lambda message: transport.emit(
        {"id": message["id"], "result": {}}
    )
    transport.emit(_opening())
    dialog_id = _eventually(listener.pending_dialog)["dialog_id"]
    barrier = threading.Barrier(3)
    results = []

    def respond():
        barrier.wait(timeout=2)
        results.append(listener.respond_dialog(dialog_id, "accept"))

    callers = [threading.Thread(target=respond) for _ in range(2)]
    for caller in callers:
        caller.start()
    try:
        barrier.wait(timeout=2)
    finally:
        for caller in callers:
            caller.join(2)
    assert all(not caller.is_alive() for caller in callers)
    assert sorted(result["success"] for result in results) == [False, True]
    assert (
        len(
            [
                row
                for row in transport.sent
                if row["method"] == "Page.handleJavaScriptDialog"
            ]
        )
        == 1
    )


def test_send_exception_is_redacted_and_never_retried(running, monkeypatch):
    listener, transport = running
    messages = []
    monkeypatch.setattr(console.logger, "warning", messages.append)

    def fail_send(message):
        listener._stop_event.set()
        raise RuntimeError(SECRET)

    transport.on_dialog = fail_send
    transport.emit(_opening("prompt"))
    dialog_id = _eventually(listener.pending_dialog)["dialog_id"]
    result = listener.respond_dialog(dialog_id, "prompt", SECRET)
    assert result["success"] is False
    assert SECRET not in repr(result) + repr(messages)
    listener.stop()
    assert (
        len(
            [
                row
                for row in transport.sent
                if row["method"] == "Page.handleJavaScriptDialog"
            ]
        )
        == 1
    )


def test_ack_wait_is_bounded_even_when_socket_send_is_still_in_progress(
    running, monkeypatch
):
    listener, transport = running
    entered = threading.Event()
    release = threading.Event()
    completed = threading.Event()
    results = []
    monkeypatch.setattr(console, "DIALOG_RESPONSE_TIMEOUT_SECONDS", 0.2)

    def slow_send(message):
        entered.set()
        assert release.wait(2), "Test did not release fake send"
        transport.emit({"id": message["id"], "result": {}})

    transport.on_dialog = slow_send
    transport.emit(_opening("prompt"))
    dialog_id = _eventually(listener.pending_dialog)["dialog_id"]

    def respond():
        results.append(listener.respond_dialog(dialog_id, "prompt", SECRET))
        completed.set()

    caller = threading.Thread(target=respond)
    caller.start()
    try:
        assert entered.wait(1)
        assert completed.wait(0.6), (
            "Socket send must not hold the acknowledgment wait lock"
        )
        assert results[0]["success"] is False
        assert "do not retry" in results[0]["error"]
        assert SECRET not in repr(listener._dialogs.__dict__)
    finally:
        release.set()
        caller.join(2)
    assert not caller.is_alive()


def test_replacement_after_send_cannot_be_satisfied_by_old_ack(bound):
    listener, transport = bound
    listener._dispatch(_opening())
    old_response = _claim(listener)
    listener._flush_dialog_response()
    old_command_id = transport.sent[-1]["id"]
    listener._dispatch(_opening())
    assert old_response.done.is_set()
    assert old_response.result["success"] is False
    response = _claim(listener)
    listener._flush_dialog_response()
    command_id = transport.sent[-1]["id"]
    assert command_id != old_command_id
    listener._dispatch({"id": old_command_id, "result": {}})
    assert not response.done.is_set()
    listener._dispatch({"id": command_id, "result": {}})
    assert response.result == {"success": True}


@pytest.mark.parametrize("invalid_id", [True, 1.0, "1", None, [], {}])
def test_dialog_ack_requires_an_exact_integer_command_id(bound, invalid_id):
    listener, transport = bound
    listener._dispatch(_opening())
    response = _claim(listener)
    listener._flush_dialog_response()
    command_id = transport.sent[-1]["id"]
    assert command_id == 1
    listener._dispatch({"id": invalid_id, "result": {}})
    assert not response.done.is_set()
    listener._dispatch({"id": command_id, "result": {}})
    assert response.result == {"success": True}


def test_nonblocking_event_drain_is_bounded(bound):
    listener, transport = bound
    listener._dispatch(_opening())
    response = _claim(listener)
    for _ in range(MAX_DIALOG_DRAIN_EVENTS):
        listener._dialogs.note_drained_event()
    listener._flush_dialog_response()
    assert response.done.is_set()
    assert response.result["success"] is False
    assert "not sent" in response.result["error"]
    assert transport.sent == []


def test_worker_queue_checks_deadline_without_a_waiter(bound):
    listener, transport = bound
    listener._dispatch(_opening())
    response = _claim(listener, timeout=0)
    assert listener._dialogs.has_queued_response() is False
    assert response.done.is_set()
    listener._flush_dialog_response()
    assert transport.sent == []


def test_domain_failure_invalidates_observations_without_raw_error(bound):
    listener, transport = bound
    listener._enable_domains()
    listener._dispatch(_opening())
    command = transport.sent[-1]
    listener._dispatch({"id": command["id"], "error": {"message": SECRET}})
    assert listener.pending_dialog() is None
    assert listener._reconnect_needed is True


@pytest.mark.parametrize(
    "tab",
    [
        {**TARGET, "type": "browser"},
        {**TARGET, "webSocketDebuggerUrl": "ws://browser/devtools/browser/private"},
        {"id": "incomplete"},
    ],
)
def test_refuse_non_page_target_before_any_connection(tab):
    listener = console.ConsoleListener()
    listener.start(remote_tab=tab)
    assert listener._interface is None
    console.PyChromeDevTools.ChromeInterface.assert_not_called()
    console.websocket.create_connection.assert_not_called()
    assert listener.respond_dialog("unknown", "accept")["success"] is False
    listener.stop()


@pytest.fixture
def live_browser_events(monkeypatch):
    executable = os.environ.get("AGENTCREW_VERIFY_CHROME")
    if not executable:
        pytest.skip("Set AGENTCREW_VERIFY_CHROME for disposable sandboxed live checks")
    if not Path(executable).is_file() or not os.access(executable, os.X_OK):
        pytest.fail("Explicit disposable Chromium executable is unavailable")
    monkeypatch.setenv("NO_PROXY", "127.0.0.1,localhost,::1")
    monkeypatch.setenv("no_proxy", "127.0.0.1,localhost,::1")
    slow_started = threading.Event()
    release_slow = threading.Event()

    class FixtureHandler(BaseHTTPRequestHandler):
        def handle(self):
            try:
                super().handle()
            except (BrokenPipeError, ConnectionResetError):
                pass

        def log_message(self, format, *args):
            pass

        def do_GET(self):
            parsed = urlsplit(self.path)
            if parsed.scheme or parsed.netloc:
                self.send_error(400)
                return
            length = int(self.headers.get("Content-Length", 0))
            if length:
                self.rfile.read(length)
            route = parsed.path
            if route == "/failed":
                self.connection.shutdown(socket.SHUT_RDWR)
                self.connection.close()
                return
            if route == "/slow":
                slow_started.set()
                release_slow.wait(10)
            if route == "/fixture":
                status = 200
                body = (
                    b"<!doctype html><title>Synthetic browser events</title>"
                    b'<link rel="icon" href="data:,"><body data-fixture="events">Fixture'
                    b'<label for="upload">Synthetic upload</label>'
                    b'<input id="upload" type="file" accept=".txt"></body>'
                )
            elif route == "/redirect":
                status, body = 302, b""
            elif route in {"/ok", "/slow"}:
                status = 201 if self.command == "POST" else 200
                body = SECRET.encode()
            else:
                status, body = 404, b"synthetic missing endpoint"
            self.send_response(status)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("Connection", "close")
            self.send_header("X-Fixture-Secret", SECRET)
            self.send_header(
                "Content-Security-Policy",
                "default-src 'none'; connect-src 'self'; img-src data:; "
                "script-src 'unsafe-inline'; base-uri 'none'; form-action 'none'",
            )
            if route == "/redirect":
                self.send_header("Location", f"/ok?token={SECRET}")
            self.end_headers()
            try:
                self.wfile.write(body)
            except (BrokenPipeError, ConnectionResetError):
                pass

        do_POST = do_GET

    server = ThreadingHTTPServer(("127.0.0.1", 0), FixtureHandler)
    server.daemon_threads = True
    server_thread = threading.Thread(target=server.serve_forever, daemon=True)
    origin = f"http://127.0.0.1:{server.server_port}"
    listener = console.ConsoleListener()
    trace = []
    dialog_commands = set()
    dispatch = listener._dispatch
    send = listener._send_command

    def traced_send(method, params):
        command_id = send(method, params)
        if method == "Page.handleJavaScriptDialog":
            dialog_commands.add(command_id)
            trace.append(("sent", command_id))
        return command_id

    def traced_dispatch(message):
        dispatch(message)
        method = message.get("method")
        if method == "Page.javascriptDialogOpening":
            pending = listener.pending_dialog()
            trace.append(
                ("opened", listener._dialogs._generation, pending["dialog_id"])
            )
        elif method == "Page.javascriptDialogClosed":
            trace.append(("closed", listener._dialogs._generation))
        elif message.get("id") in dialog_commands:
            trace.append(("ack", message["id"], "error" not in message))

    monkeypatch.setattr(listener, "_send_command", traced_send)
    monkeypatch.setattr(listener, "_dispatch", traced_dispatch)
    control = None
    process = None
    session = console.requests.Session()
    session.trust_env = False
    with (
        tempfile.TemporaryDirectory(prefix="agentcrew-event-profile-") as profile,
        tempfile.TemporaryFile() as errors,
    ):
        try:
            server_thread.start()
            process = subprocess.Popen(
                [
                    executable,
                    "--headless=new",
                    "--disable-gpu",
                    "--disable-dev-shm-usage",
                    "--no-first-run",
                    "--no-default-browser-check",
                    "--disable-background-networking",
                    "--disable-component-update",
                    "--disable-default-apps",
                    "--disable-extensions",
                    "--disable-sync",
                    "--disable-quic",
                    "--metrics-recording-only",
                    "--host-resolver-rules=MAP * ~NOTFOUND, EXCLUDE 127.0.0.1",
                    f"--proxy-server={origin}",
                    "--proxy-bypass-list=127.0.0.1",
                    "--remote-debugging-address=127.0.0.1",
                    "--remote-debugging-port=0",
                    f"--user-data-dir={profile}",
                    "about:blank",
                ],
                stdout=subprocess.DEVNULL,
                stderr=errors,
            )
            port_file = Path(profile) / "DevToolsActivePort"

            def ready():
                if process.poll() is not None:
                    pytest.fail(
                        "Sandboxed Chromium exited; no unsandboxed fallback is permitted"
                    )
                return port_file.exists() and port_file.read_text().strip()

            _eventually(ready, timeout=15)
            port = int(port_file.read_text().splitlines()[0])
            endpoint = f"http://127.0.0.1:{port}"
            version = session.get(endpoint + "/json/version", timeout=5).json()[
                "Browser"
            ]
            protocol = session.get(endpoint + "/json/protocol", timeout=5).json()
            page_domain = next(
                domain for domain in protocol["domains"] if domain["domain"] == "Page"
            )
            assert {"javascriptDialogOpening", "javascriptDialogClosed"} <= {
                event["name"] for event in page_domain["events"]
            }
            tab = session.put(endpoint + "/json/new?about:blank", timeout=5).json()
            control = console.websocket.create_connection(
                tab["webSocketDebuggerUrl"], timeout=5, suppress_origin=True
            )
            listener.start(remote_tab=tab)
            _eventually(
                lambda: (
                    listener._thread is not None
                    and not listener._domains_need_enable
                    and not listener._domain_commands
                )
            )
            command_counter = 0

            def command(method, params=None):
                nonlocal command_counter
                command_counter += 1
                control.send(
                    json.dumps(
                        {
                            "id": command_counter,
                            "method": method,
                            "params": params or {},
                        }
                    )
                )
                while True:
                    message = json.loads(control.recv())
                    if message.get("id") == command_counter:
                        if "error" in message:
                            raise AssertionError("Synthetic CDP command failed")
                        return message["result"]

            def evaluate(expression, await_promise=False, user_gesture=False):
                result = command(
                    "Runtime.evaluate",
                    {
                        "expression": expression,
                        "returnByValue": True,
                        "awaitPromise": await_promise,
                        "userGesture": user_gesture,
                    },
                )
                if "exceptionDetails" in result:
                    raise AssertionError("Synthetic fixture JavaScript failed")
                return result["result"].get("value")

            navigation = command("Page.navigate", {"url": origin + "/fixture"})
            assert "errorText" not in navigation, navigation.get("errorText")
            _eventually(
                lambda: evaluate("document.body?.dataset.fixture === 'events'"),
                timeout=5,
            )
            _eventually(
                lambda: any(
                    row["resource_type"] == "Document" and row["state"] == "finished"
                    for row in listener.get_network_logs(since_last_read=False)
                )
            )
            print(
                f"Sandboxed {version}; disposable profile; synthetic loopback fixture"
            )
            yield SimpleNamespace(
                listener=listener,
                tab=tab,
                port=port,
                process=process,
                command=command,
                evaluate=evaluate,
                origin=origin,
                trace=trace,
                slow_started=slow_started,
                release_slow=release_slow,
            )
        finally:
            release_slow.set()
            listener.stop()
            if control is not None:
                control.close()
            if process is not None and process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait(timeout=5)
            session.close()
            server.shutdown()
            server.server_close()
            server_thread.join(timeout=5)
            assert listener._thread is None
            assert not server_thread.is_alive()


def test_live_network_metadata_outcomes_and_filters(live_browser_events):
    live = live_browser_events
    listener = live.listener
    assert live.evaluate(
        """(async () => {
        await fetch('/ok?token=PRIVATE-CREDENTIAL-1729', {
            method: 'POST', headers: {'X-Fixture-Secret': 'PRIVATE-CREDENTIAL-1729'},
            body: 'PRIVATE-CREDENTIAL-1729'
        }).then(response => response.text());
        await fetch('/redirect?token=PRIVATE-CREDENTIAL-1729').then(response => response.text());
        await new Promise(resolve => {
            const xhr = new XMLHttpRequest();
            xhr.open('GET', '/missing?token=PRIVATE-CREDENTIAL-1729');
            xhr.onloadend = resolve; xhr.send();
        });
        await fetch('/failed', {method: 'POST'}).catch(() => {});
        window.fixtureAbort = new AbortController();
        fetch('/slow', {signal: window.fixtureAbort.signal}).catch(() => {});
        return true;
    })()""",
        await_promise=True,
    )
    assert live.slow_started.wait(5)
    assert live.evaluate("window.fixtureAbort.abort(); true")
    expected = Counter(
        {
            ("POST", 201, "Fetch", "finished"): 1,
            ("GET", 302, "Fetch", "redirected"): 1,
            ("GET", 200, "Fetch", "finished"): 1,
            ("GET", 404, "XHR", "finished"): 1,
            ("POST", None, "Fetch", "failed"): 1,
            ("GET", None, "Fetch", "canceled"): 1,
        }
    )

    def outcomes():
        return Counter(
            (row["method"], row["status"], row["resource_type"], row["state"])
            for row in listener.get_network_logs(since_last_read=False)
            if row["resource_type"] in {"Fetch", "XHR"}
        )

    try:
        _eventually(lambda: outcomes() == expected, timeout=5)
    except AssertionError:
        assert outcomes() == expected
        raise
    rows = listener.get_network_logs(since_last_read=False)
    assert all(set(row) == NETWORK_KEYS for row in rows)
    assert all(
        isinstance(row["duration_ms"], (int, float))
        and 0 <= row["duration_ms"] <= 86_400_000
        for row in rows
    )
    assert SECRET not in repr(rows) + repr(listener._network.__dict__)
    assert [
        row["status"]
        for row in listener.get_network_logs(resource_types=["XHR"], status_min=400)
    ] == [404]
    assert listener.get_network_logs() == []
    assert listener.get_network_logs(since_last_read=False) == rows
    live.release_slow.set()


def test_live_dialog_delivery_exact_host_text_generation_and_ack(live_browser_events):
    live = live_browser_events
    listener = live.listener
    last_id = None
    last_generation = listener._dialogs._generation
    for dialog_type, action, prompt, expected in (
        ("alert", "accept", None, None),
        ("confirm", "dismiss", None, False),
        ("confirm", "accept", None, True),
        ("prompt", "prompt", SECRET, SECRET),
        ("prompt", "dismiss", None, None),
    ):
        message = f"Synthetic {dialog_type}: {SECRET} café 漢字 [red]<b>literal</b>"
        arguments = json.dumps(message)
        if dialog_type == "prompt":
            arguments += ", " + json.dumps(SECRET)
        assert live.evaluate(
            f"setTimeout(() => {{ window.fixtureDialogResult = {dialog_type}({arguments}); }}, 50); true"
        )
        pending = _eventually(listener.pending_dialog)
        dialog_id = pending["dialog_id"]
        generation = listener._dialogs._generation
        assert pending["type"] == dialog_type
        assert pending["message"] == REDACTED_MESSAGE
        assert listener.dialog_approval_details(dialog_id) == {
            "origin": live.origin,
            "type": dialog_type,
            "dialog_id": dialog_id,
            "message": message,
        }
        assert generation > last_generation
        assert dialog_id != last_id
        if last_id is not None:
            assert listener.dialog_approval_details(last_id) is None
            assert listener.respond_dialog(last_id, "accept")["success"] is False
        assert listener.respond_dialog(dialog_id, action, prompt) == {"success": True}
        _eventually(
            lambda generation=generation: ("closed", generation + 1) in live.trace
        )
        command_id = [event[1] for event in live.trace if event[0] == "sent"][-1]
        _eventually(
            lambda command_id=command_id: ("ack", command_id, True) in live.trace
        )
        assert ("opened", generation, dialog_id) in live.trace
        assert listener.pending_dialog() is None
        assert listener.dialog_approval_details(dialog_id) is None
        assert listener._dialogs._approval is None
        assert live.evaluate("window.fixtureDialogResult") == expected
        assert SECRET not in repr(live.trace) + repr(listener._dialogs.__dict__)
        assert SECRET not in repr(listener.get_logs(since_last_read=False))
        last_id, last_generation = dialog_id, generation + 1

    assert live.evaluate(
        "window.onbeforeunload = () => 'Synthetic leave'; navigator.userActivation.hasBeenActive",
        user_gesture=True,
    )
    assert live.evaluate(
        "setTimeout(() => location.assign('/fixture?after'), 50); true"
    )
    pending = _eventually(listener.pending_dialog)
    dialog_id = pending["dialog_id"]
    generation = listener._dialogs._generation
    assert pending["type"] == "beforeunload"
    assert listener.dialog_approval_details(dialog_id) is not None
    assert listener.respond_dialog(dialog_id, "dismiss") == {"success": True}
    _eventually(lambda: ("closed", generation + 1) in live.trace)
    command_id = [event[1] for event in live.trace if event[0] == "sent"][-1]
    _eventually(lambda: ("ack", command_id, True) in live.trace)
    assert listener.dialog_approval_details(dialog_id) is None
    assert live.evaluate("location.search") == ""
    assert live.evaluate("window.onbeforeunload = null; true")

    live.command("Page.enable")
    assert live.evaluate("setTimeout(() => confirm('Synthetic host closes'), 50); true")
    pending = _eventually(listener.pending_dialog)
    dialog_id = pending["dialog_id"]
    generation = listener._dialogs._generation
    assert (
        listener.dialog_approval_details(dialog_id)["message"]
        == "Synthetic host closes"
    )
    live.command("Page.handleJavaScriptDialog", {"accept": False})
    _eventually(lambda: ("closed", generation + 1) in live.trace)
    assert listener.dialog_approval_details(dialog_id) is None
    assert listener.respond_dialog(dialog_id, "accept")["success"] is False
