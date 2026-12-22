"""Offline regression checks for target-scoped browser service integration."""

from __future__ import annotations

import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from AgentCrew.modules.browser_automation import service as browser
from AgentCrew.modules.browser_automation.element_identity import ElementReference
from AgentCrew.modules.browser_automation.targets import BrowserPageSession
from AgentCrew.modules.browser_automation.visual import VisualFrame


@pytest.fixture
def service(monkeypatch):
    monkeypatch.delenv("AGENTCREW_BROWSER_CDP_URL", raising=False)
    monkeypatch.delenv("AGENTCREW_DOCKER", raising=False)
    monkeypatch.setattr(browser, "ChromeManager", Mock())
    monkeypatch.setattr(browser, "ConsoleListener", Mock())
    monkeypatch.setattr(browser.time, "sleep", Mock())
    monkeypatch.setattr(
        browser.JavaScriptExecutor,
        "get_current_url",
        Mock(return_value="https://example.invalid"),
    )
    instance = browser.BrowserAutomationService()
    instance._request_close = Mock()
    for index, target_id in enumerate(("first", "second"), 1):
        interface = Mock()
        interface.DOM.getDocument.return_value = (
            {"result": {"root": {"backendNodeId": index}}},
            [],
        )
        interface.Page.navigate.return_value = ({"result": {"frameId": "main"}}, [])
        interface.Page.reload.return_value = ({"result": {}}, [])
        interface.Page.getLayoutMetrics.return_value = (
            {
                "result": {
                    "cssLayoutViewport": {
                        "clientWidth": 1000,
                        "clientHeight": 500,
                        "pageX": 0,
                        "pageY": 0,
                    }
                }
            },
            [],
        )
        session = BrowserPageSession(
            target_id=target_id,
            tab={"id": target_id, "type": "page"},
            websocket_url=f"ws://localhost:9222/devtools/page/{target_id}",
            created_by_agentcrew=True,
            chrome_interface=interface,
            console_listener=Mock(),
            connected=True,
            document_id=index,
            uuid_to_xpath_mapping={f"{target_id}-uuid": f"//{target_id}"},
            xpath_to_uuid_mapping={f"//{target_id}": f"{target_id}-uuid"},
            last_page_content=f"{target_id} content",
        )
        session.document_contexts.document_id = index
        session.document_contexts.execution_context_id = index
        session.element_references.remember(
            f"{target_id}-uuid", ElementReference(f"{target_id}-node", index, index, f"//{target_id}")
        )
        interface.Runtime.evaluate.return_value = (
            {"result": {"result": {"value": {"success": True, "rows": [], "frames": [], "document_generation": f"doc-{index}"}}}}, []
        )
        instance._registry.add(session)
        instance._visual_frames[target_id] = VisualFrame(
            frame_id=f"{target_id}-frame",
            origin_x=0,
            origin_y=0,
            width=1000,
            height=500,
            viewport_width=1000,
            viewport_height=500,
            document_id=index,
            visual_viewport=(0, 0, 0, 0, 1000, 500, 1),
        )
    instance._activate(instance._registry.get("second"))
    yield instance
    instance.cleanup()


@pytest.fixture
def actions(monkeypatch):
    module = SimpleNamespace(
        **{
            name: Mock(return_value={"success": True, "method": name})
            for name in (
                "click",
                "input_text",
                "select_option",
                "set_checked",
                "scroll",
                "wait_for",
            )
        }
    )
    monkeypatch.setitem(
        sys.modules, "AgentCrew.modules.browser_automation.dom_actions", module
    )
    monkeypatch.setattr(
        sys.modules["AgentCrew.modules.browser_automation"],
        "dom_actions",
        module,
        raising=False,
    )
    return module


@pytest.mark.parametrize("remote", [False, True])
@pytest.mark.parametrize("failure", ["exception", "navigation-error", "protocol-error"])
def test_failed_active_navigation_keeps_other_sessions_and_shutdown_tracking(
    service, remote, failure
):
    if remote:
        service._cdp_url = "http://user:password@private-browser:9222"
        service._remote_base_url = service._cdp_url
    second = service._registry.get("second")
    first = service._registry.get("first")
    interface = second.chrome_interface
    secret = "http://user:password@private-browser:9222"
    if failure == "exception":
        interface.Page.navigate.side_effect = RuntimeError(secret)
    elif failure == "navigation-error":
        interface.Page.navigate.return_value = ({"result": {"errorText": secret}}, [])
    else:
        interface.Page.navigate.return_value = (
            None,
            [{"id": 1, "error": {"message": secret}}],
        )
    result = service.navigate("https://example.invalid")
    assert result["success"] is False
    assert "password" not in str(result)
    assert "private-browser" not in str(result)
    assert service.active_target_id == "second"
    assert service.chrome_interface is interface
    assert set(service._registry.sessions) == {"first", "second"}
    assert set(service._visual_frames) == {"first"}
    assert first.uuid_to_xpath_mapping == {"first-uuid": "//first"}
    assert first.last_page_content == "first content"
    assert second.uuid_to_xpath_mapping == {}
    assert second.last_page_content == ""
    assert second.connected and first.connected
    interface.close.assert_not_called()
    first.chrome_interface.close.assert_not_called()
    service.chrome_manager.cleanup.assert_not_called()
    service._request_close.assert_not_called()
    if not remote:
        assert "Page.navigate" in result["error"]
    service.cleanup()
    assert {entry.args[1] for entry in service._request_close.call_args_list} == {
        "first",
        "second",
    }


@pytest.mark.parametrize("operation", ["navigate", "refresh", "close_target"])
def test_lifecycle_invalidation_is_only_for_selected_target(service, operation):
    kwargs = {"target_id": "first"}
    if operation == "navigate":
        kwargs["url"] = "https://example.invalid"
    result = getattr(service, operation)(**kwargs)
    assert result["success"] is True
    assert service.active_target_id == "second"
    assert "second" in service._visual_frames
    assert "first" not in service._visual_frames
    assert service._registry.get("second").uuid_to_xpath_mapping == {
        "second-uuid": "//second"
    }


@pytest.mark.parametrize(
    "method,args,helper,kwargs",
    [
        ("click_element", ("first-uuid",), "click", {}),
        (
            "input_data",
            ("first-uuid", "private value"),
            "input_text",
            {"value": "private value", "method": "fill"},
        ),
        (
            "select_option",
            ("first-uuid", "choice"),
            "select_option",
            {"value": "choice"},
        ),
        ("set_checked", ("first-uuid", True), "set_checked", {"checked": True}),
        ("scroll", ("down",), "scroll", {"direction": "down", "amount": 500}),
    ],
)
def test_dom_operations_route_to_requested_page(
    service, actions, method, args, helper, kwargs
):
    first = service._registry.get("first")
    result = getattr(service, method)(*args, target_id="first")
    assert result["success"] is True
    xpath = None if method == "scroll" else first.element_references.by_uuid["first-uuid"]
    getattr(actions, helper).assert_called_once_with(
        first.chrome_interface, xpath, **kwargs
    )
    assert service.active_target_id == "second"
    assert set(service._visual_frames) == {"second"}
    assert first.uuid_to_xpath_mapping == {"first-uuid": "//first"}
    assert "private value" not in str(result)


def test_input_type_method_and_scoped_scroll(service, actions):
    assert service.input_data("first-uuid", "private value", "first", "type")["success"]
    actions.input_text.assert_called_once_with(
        service._registry.get("first").chrome_interface,
        service._registry.get("first").element_references.by_uuid["first-uuid"],
        value="private value",
        method="type",
    )
    assert service.scroll("up", 123, "first-uuid", "first")["success"]
    actions.scroll.assert_called_once_with(
        service._registry.get("first").chrome_interface,
        service._registry.get("first").element_references.by_uuid["first-uuid"],
        direction="up",
        amount=123,
    )


@pytest.mark.parametrize(
    "condition",
    [
        "text_visible",
        "text_hidden",
        "url_contains",
        "element_visible",
        "element_enabled",
    ],
)
def test_wait_contract_and_frame_preservation(service, actions, condition):
    text = (
        "ready"
        if condition in {"text_visible", "text_hidden", "url_contains"}
        else None
    )
    element_uuid = "first-uuid" if text is None else None
    result = service.wait_for(condition, text, element_uuid, 1234, "first")
    assert result["success"]
    actions.wait_for.assert_called_once_with(
        service._registry.get("first").chrome_interface,
        condition,
        text,
        service._registry.get("first").element_references.by_uuid[element_uuid] if element_uuid else None,
        1234,
    )
    assert set(service._visual_frames) == {"first", "second"}
    assert service.active_target_id == "second"


@pytest.mark.parametrize(
    "kwargs",
    [
        {"condition": "bad"},
        {"condition": "text_visible"},
        {"condition": "element_visible", "text": "bad"},
        {"condition": "text_hidden", "text": "ready", "element_uuid": "first-uuid"},
    ],
)
def test_invalid_wait_contract_does_not_dispatch(service, actions, kwargs):
    assert service.wait_for(**kwargs)["success"] is False
    actions.wait_for.assert_not_called()


def test_foreign_uuid_and_input_exception_never_echo_supplied_value(
    service, actions, monkeypatch
):
    logs = []
    monkeypatch.setattr(browser.logger, "error", logs.append)
    secret = "private'value\nsecret"
    missing = service.input_data("first-uuid", secret)
    assert missing["success"] is False
    assert missing["target_id"] == "first"
    actions.input_text.assert_not_called()
    actions.input_text.side_effect = RuntimeError(repr(secret))
    failed = service.input_data("first-uuid", secret, target_id="first")
    assert failed["success"] is False
    assert "private" not in str(missing) + str(failed) + str(logs)
    assert "secret" not in str(failed) + str(logs)
    assert service._operation_session is None


def test_replaced_document_clears_old_xpath_uuid_without_dispatch(service, actions):
    first = service._registry.get("first")
    first.chrome_interface.DOM.getDocument.return_value = (
        {"result": {"root": {"backendNodeId": 99}}},
        [],
    )
    result = service.click_element("first-uuid", target_id="first")
    assert result["success"] is False
    actions.click.assert_not_called()
    assert not first.uuid_to_xpath_mapping
    assert not first.xpath_to_uuid_mapping
    assert "first" not in service._visual_frames
    assert service._registry.get("second").uuid_to_xpath_mapping


@pytest.mark.parametrize(
    "rendered", ["rendered text", {"success": True, "content": "rendered text"}]
)
def test_text_content_uses_sanitized_extractor_and_preserves_maps(
    service, monkeypatch, rendered
):
    extractor = Mock(return_value=rendered)
    monkeypatch.setattr(
        browser.element_extractor, "extract_visible_text", extractor, raising=False
    )
    clickable = Mock(side_effect=AssertionError("must not scan elements"))
    monkeypatch.setattr(browser, "extract_clickable_elements", clickable)
    monkeypatch.setattr(
        browser.JavaScriptExecutor,
        "filter_hidden_elements",
        Mock(side_effect=AssertionError("must not scan markup")),
    )
    result = service.get_page_content("first", mode="text")
    assert result["success"]
    assert result["content"] == "rendered text"
    extractor.assert_called_once_with(service._registry.get("first").chrome_interface)
    assert service._registry.get("first").uuid_to_xpath_mapping == {
        "first-uuid": "//first"
    }
    assert service.active_target_id == "second"


@pytest.mark.parametrize("mode", ["full", "interactive"])
def test_content_modes_keep_canvas_only_pages_successful(service, monkeypatch, mode):
    filtered = Mock(
        return_value={
            "success": True,
            "html": "<html><body><canvas></canvas></body></html>",
        }
    )
    monkeypatch.setattr(browser.JavaScriptExecutor, "filter_hidden_elements", filtered)
    for name in (
        "extract_clickable_elements",
        "extract_input_elements",
        "extract_scrollable_elements",
    ):
        monkeypatch.setattr(browser, name, Mock(return_value=("", set())))
    monkeypatch.setattr(
        service,
        "_painted_surfaces",
        Mock(
            return_value=[
                {
                    "few_interactive_controls": True,
                    "bounds": {"x": 0, "y": 0, "width": 400, "height": 200},
                }
            ]
        ),
    )
    result = service.get_page_content("first", mode=mode)
    assert result["success"]
    assert "get_browser_visual_context" in result["content"]
    if mode == "interactive":
        filtered.assert_not_called()
    else:
        filtered.assert_called_once()


def test_cdp_matched_response_takes_precedence_over_events():
    matched = {"id": 7, "result": {"value": "matched"}}
    events = [
        {"method": "Page.frameNavigated", "params": {}},
        {"id": 99, "result": {"value": "unrelated"}},
    ]
    assert browser.BrowserAutomationService._cdp_result((matched, events)) == {
        "value": "matched"
    }
    assert (
        browser._runtime_evaluate_value(
            ({"id": 8, "result": {"result": {"value": "complete"}}}, events)
        )
        == "complete"
    )
    with pytest.raises(RuntimeError):
        browser.BrowserAutomationService._cdp_result(
            (None, [{"method": "Page.frameNavigated"}])
        )


def test_explicit_active_target_keeps_compatibility_maps_current(service):
    service._begin_operation("second")
    try:
        service.uuid_to_xpath_mapping = {"new": "//new"}
        service.xpath_to_uuid_mapping = {"//new": "new"}
    finally:
        service._end_operation()
    assert service.uuid_to_xpath_mapping == {"new": "//new"}
    assert service._uuid_to_xpath_mapping == {"new": "//new"}
    assert service.xpath_to_uuid_mapping == {"//new": "new"}


def test_failed_second_attachment_does_not_teardown_existing_targets(
    service, monkeypatch
):
    service._cdp_url = "http://browser:9222"
    service._remote_base_url = service._cdp_url
    monkeypatch.setattr(service, "_validate_remote_endpoint", Mock())
    monkeypatch.setattr(
        service,
        "_put_new_page",
        Mock(
            return_value={
                "id": "failed-third",
                "type": "page",
                "webSocketDebuggerUrl": "ws://browser:9222/devtools/page/failed-third",
            }
        ),
    )
    monkeypatch.setattr(service, "_new_interface", Mock(return_value=Mock()))
    monkeypatch.setattr(
        browser,
        "connect_remote_tab",
        Mock(side_effect=RuntimeError("private endpoint")),
    )
    with pytest.raises(RuntimeError, match="external CDP browser"):
        service._initialize_remote_chrome()
    assert set(service._registry.sessions) == {"first", "second"}
    assert service.active_target_id == "second"
    service._request_close.assert_called_once_with(
        "http://browser:9222", "failed-third"
    )
    service._registry.get("first").chrome_interface.close.assert_not_called()
    service._registry.get("second").chrome_interface.close.assert_not_called()


@pytest.mark.parametrize(
    "method,kwargs",
    [("get_page_content", {"mode": []}), ("wait_for", {"condition": []})],
)
def test_unhashable_mode_or_condition_is_a_safe_refusal(service, method, kwargs):
    assert getattr(service, method)(**kwargs)["success"] is False


def test_no_matched_cdp_reply_does_not_accept_stale_messages():
    with pytest.raises(RuntimeError, match="no matched response"):
        browser.BrowserAutomationService._cdp_result(
            (None, [{"id": 99, "result": {"frameId": "unrelated"}}])
        )


def test_lookup_connection_failure_is_redacted(service, monkeypatch):
    monkeypatch.setattr(
        service,
        "_session_for_call",
        Mock(side_effect=RuntimeError("private input value")),
    )
    result = service.lookup_element_xpath("first-uuid", target_id="first")
    assert result["success"] is False
    assert "private" not in str(result)


@pytest.mark.parametrize("html", ["", " ", "<div></div>", "<script>ignored()</script>"])
def test_full_content_refuses_genuinely_empty_pages(service, monkeypatch, html):
    monkeypatch.setattr(
        browser.JavaScriptExecutor,
        "filter_hidden_elements",
        Mock(return_value={"success": True, "html": html}),
    )
    for name in (
        "extract_clickable_elements",
        "extract_input_elements",
        "extract_scrollable_elements",
    ):
        monkeypatch.setattr(browser, name, Mock(return_value=("No elements", set())))
    monkeypatch.setattr(service, "_painted_surfaces", Mock(return_value=[]))
    result = service.get_page_content("first")
    assert result == {
        "success": False,
        "error": (
            "Could not convert HTML to markdown"
            if html
            else "Could not extract HTML content"
        ),
    }
    assert service.active_target_id == "second"
    assert service._registry.get("second").uuid_to_xpath_mapping
    assert service._operation_session is None


@pytest.mark.parametrize("html", ["", "<div></div>"])
@pytest.mark.parametrize("control", ["clickable", "input", "scrollable"])
def test_full_content_accepts_controls_without_markdown(
    service, monkeypatch, html, control
):
    monkeypatch.setattr(
        browser.JavaScriptExecutor,
        "filter_hidden_elements",
        Mock(return_value={"success": True, "html": html}),
    )
    for kind in ("clickable", "input", "scrollable"):
        monkeypatch.setattr(
            browser,
            f"extract_{kind}_elements",
            Mock(
                return_value=(
                    ("Control", {"//control"}) if kind == control else ("", set())
                )
            ),
        )
    monkeypatch.setattr(service, "_painted_surfaces", Mock(return_value=[]))
    service._registry.get("first").chrome_interface.Runtime.evaluate.return_value = (
        {"result": {"result": {"value": {"success": True, "frames": [], "document_generation": "doc-1",
            "rows": [{"reference": "control-node", "xpath": "//control", "kinds": [control]}]}}}}, []
    )
    result = service.get_page_content("first")
    assert result["success"]
    assert result["content"] == "Control"
    assert set(service._registry.get("first").xpath_to_uuid_mapping) == {"//control"}
    assert service.active_target_id == "second"


def test_canvas_without_advisory_still_counts_as_nonempty(service, monkeypatch):
    monkeypatch.setattr(
        browser.JavaScriptExecutor,
        "filter_hidden_elements",
        Mock(return_value={"success": True, "html": "<canvas></canvas>"}),
    )
    for name in (
        "extract_clickable_elements",
        "extract_input_elements",
        "extract_scrollable_elements",
    ):
        monkeypatch.setattr(browser, name, Mock(return_value=("", set())))
    surfaces = Mock(return_value=[{"few_interactive_controls": False}])
    monkeypatch.setattr(service, "_painted_surfaces", surfaces)
    assert service.get_page_content("first")["success"]
    surfaces.assert_called_once_with()


def test_connection_ensure_does_not_duplicate_document_reads(service):
    service._ensure_chrome_running()
    for session in service._registry.sessions.values():
        session.chrome_interface.DOM.getDocument.assert_not_called()


@pytest.mark.parametrize(
    "method,args,kwargs",
    [
        ("lookup_element_xpath", ("first-uuid",), {}),
        ("click_element", ("first-uuid",), {}),
        ("input_data", ("first-uuid", "private value"), {}),
        ("select_option", ("first-uuid", "choice"), {}),
        ("set_checked", ("first-uuid", True), {}),
        ("scroll", ("down",), {"element_uuid": "first-uuid"}),
        ("wait_for", ("element_visible",), {"element_uuid": "first-uuid"}),
    ],
)
def test_uuid_operations_validate_document_once(service, actions, method, args, kwargs):
    assert getattr(service, method)(*args, target_id="first", **kwargs)["success"]
    service._registry.get(
        "first"
    ).chrome_interface.DOM.getDocument.assert_called_once_with(depth=0)
    service._registry.get("second").chrome_interface.DOM.getDocument.assert_not_called()
    assert service.active_target_id == "second"


@pytest.mark.parametrize(
    "method,args,kwargs",
    [
        ("lookup_element_xpath", ("first-uuid",), {}),
        ("click_element", ("first-uuid",), {}),
        ("input_data", ("first-uuid", "private value"), {}),
        ("select_option", ("first-uuid", "choice"), {}),
        ("set_checked", ("first-uuid", True), {}),
        ("scroll", ("down",), {"element_uuid": "first-uuid"}),
        ("wait_for", ("element_visible",), {"element_uuid": "first-uuid"}),
    ],
)
def test_unverifiable_document_stops_uuid_dispatch(
    service, actions, method, args, kwargs
):
    service._registry.get(
        "first"
    ).chrome_interface.DOM.getDocument.side_effect = RuntimeError("private value")
    result = getattr(service, method)(*args, target_id="first", **kwargs)
    assert result["success"] is False
    assert "private" not in str(result)
    for action in vars(actions).values():
        action.assert_not_called()
    assert service.active_target_id == "second"
    assert service._operation_session is None


def test_content_keeps_before_and_after_identity_checks(service, monkeypatch):
    for name in (
        "extract_clickable_elements",
        "extract_input_elements",
        "extract_scrollable_elements",
    ):
        monkeypatch.setattr(browser, name, Mock(return_value=("", set())))
    monkeypatch.setattr(service, "_painted_surfaces", Mock(return_value=[]))
    result = service.get_page_content("first", mode="interactive")
    assert result["success"]
    assert (
        service._registry.get("first").chrome_interface.DOM.getDocument.call_count == 2
    )


@pytest.mark.parametrize("remote", [False, True])
@pytest.mark.parametrize(
    "failure",
    [
        None,
        "capture",
        "empty",
        "unmatched",
        "none",
        "protocol-error",
        "optimizer",
        "url",
        "draw",
        "draw-result",
    ],
)
def test_annotated_screenshot_always_cleans_attempted_overlay(
    service, monkeypatch, failure, remote
):
    if remote:
        service._cdp_url = "http://user:password@private-browser:9222"
        service._remote_base_url = service._cdp_url
    logs = []
    for level in ("error", "warning", "info"):
        monkeypatch.setattr(browser.logger, level, logs.append)
    first = service._registry.get("first")
    second = service._registry.get("second")
    interface = first.chrome_interface
    interface.Page.captureScreenshot.return_value = (
        {"id": 8, "result": {"data": "c3ludGhldGlj"}},
        [],
    )
    draw = Mock(return_value={"success": True, "count": 1})
    remove = Mock(return_value={"success": True})
    optimizer = Mock(return_value="data:image/webp;base64,c3ludGhldGlj")
    monkeypatch.setattr(browser.JavaScriptExecutor, "draw_element_boxes", draw)
    monkeypatch.setattr(browser.JavaScriptExecutor, "remove_element_boxes", remove)
    monkeypatch.setattr(browser, "optimize_image_data_uri", optimizer)
    if failure == "capture":
        interface.Page.captureScreenshot.side_effect = RuntimeError("private value")
    elif failure == "empty":
        interface.Page.captureScreenshot.return_value = ({"id": 8, "result": {}}, [])
    elif failure == "unmatched":
        interface.Page.captureScreenshot.return_value = (
            None,
            [{"id": 99, "result": {"data": "private value"}}],
        )
    elif failure == "none":
        interface.Page.captureScreenshot.return_value = None
    elif failure == "protocol-error":
        interface.Page.captureScreenshot.return_value = (
            {"id": 8, "error": {"message": "private value"}},
            [],
        )
    elif failure == "optimizer":
        optimizer.side_effect = RuntimeError("private value")
    elif failure == "url":
        browser.JavaScriptExecutor.get_current_url.side_effect = RuntimeError(
            "private value"
        )
    elif failure == "draw":
        draw.side_effect = RuntimeError("private value")
    elif failure == "draw-result":
        draw.return_value = {"success": False, "error": "private value"}
    result = service.capture_screenshot(format="jpeg", quality=70, target_id="first")
    assert result["success"] is (failure in {None, "draw-result"})
    remove.assert_called_once_with(interface)
    draw.assert_called_once_with(interface, {"first-uuid": "agentcrew-ref:first-node"}, context_id=1)
    interface.DOM.getDocument.assert_called_once_with(depth=0)
    if failure != "draw":
        interface.Page.captureScreenshot.assert_called_once_with(
            format="jpeg", quality=70, fromSurface=True, captureBeyondViewport=False
        )
    phases = {
        "capture": "Page.captureScreenshot",
        "unmatched": "Page.captureScreenshot (no matched CDP response)",
        "none": "Page.captureScreenshot (no matched CDP response)",
        "protocol-error": "Page.captureScreenshot",
        "optimizer": "image optimization",
        "url": "current URL lookup",
        "draw": "element annotation",
    }
    if failure in phases:
        phase = phases[failure]
        assert f"Browser screenshot capture failed during {phase}." in result["error"]
        assert f"Browser screenshot capture failed during {phase}" in logs
        assert "Could not connect" not in result["error"]
        if failure in {"unmatched", "none"}:
            assert "Hidden pages may not" in result["error"]
            assert "Page content may still be available" in result["error"]
            assert "does not establish a browser connection failure" in result["error"]
            assert "capture was not retried" in result["error"]
        else:
            assert "Hidden pages" not in result["error"]
    assert "private" not in str(result) + str(logs)
    assert "password" not in str(result) + str(logs)
    assert service._operation_session is None
    assert service.active_target_id == "second"
    assert service.chrome_interface is second.chrome_interface
    assert first.last_page_content == "first content"
    assert second.last_page_content == "second content"
    assert second.uuid_to_xpath_mapping == {"second-uuid": "//second"}
    second.chrome_interface.Page.captureScreenshot.assert_not_called()
    if failure in {
        "capture",
        "empty",
        "unmatched",
        "none",
        "protocol-error",
        "url",
        "draw",
    }:
        optimizer.assert_not_called()
    interface.Page.bringToFront.assert_not_called()
    interface.Target.activateTarget.assert_not_called()
    interface.Emulation.setFocusEmulationEnabled.assert_not_called()
    service._request_close.assert_not_called()


@pytest.mark.parametrize("cleanup_failure", ["exception", "result"])
@pytest.mark.parametrize("capture_failure", [False, True])
def test_overlay_cleanup_failure_does_not_mask_capture_or_leak_data(
    service, monkeypatch, cleanup_failure, capture_failure
):
    interface = service._registry.get("first").chrome_interface
    interface.Page.captureScreenshot.return_value = (
        {"id": 8, "result": {"data": "c3ludGhldGlj"}},
        [],
    )
    if capture_failure:
        interface.Page.captureScreenshot.side_effect = RuntimeError("private value")
    monkeypatch.setattr(
        browser.JavaScriptExecutor,
        "draw_element_boxes",
        Mock(return_value={"success": True, "count": 1}),
    )
    remove = Mock(return_value={"success": False, "error": "private value"})
    if cleanup_failure == "exception":
        remove.side_effect = RuntimeError("private value")
    monkeypatch.setattr(browser.JavaScriptExecutor, "remove_element_boxes", remove)
    monkeypatch.setattr(
        browser,
        "optimize_image_data_uri",
        Mock(return_value="data:image/png;base64,c3ludGhldGlj"),
    )
    warnings = []
    monkeypatch.setattr(browser.logger, "warning", warnings.append)
    result = service.capture_screenshot(target_id="first")
    assert result["success"] is not capture_failure
    assert warnings == ["Could not remove screenshot element boxes"]
    assert "private" not in str(result)
    assert service._operation_session is None
    assert service.active_target_id == "second"


def test_screenshot_revalidates_mapping_before_drawing(service, monkeypatch):
    first = service._registry.get("first")
    first.chrome_interface.DOM.getDocument.return_value = (
        {"id": 6, "result": {"root": {"backendNodeId": 99}}},
        [],
    )
    draw = Mock()
    remove = Mock()
    monkeypatch.setattr(browser.JavaScriptExecutor, "draw_element_boxes", draw)
    monkeypatch.setattr(browser.JavaScriptExecutor, "remove_element_boxes", remove)
    first.chrome_interface.Page.captureScreenshot.return_value = ({"result": {}}, [])
    assert service.capture_screenshot(target_id="first")["success"] is False
    draw.assert_not_called()
    remove.assert_not_called()
    assert not first.uuid_to_xpath_mapping
    assert "first" not in service._visual_frames
    assert "second" in service._visual_frames


def test_exceptional_key_dispatch_does_not_echo_raw_key_or_modifiers(
    service, monkeypatch
):
    monkeypatch.setattr(
        browser.JavaScriptExecutor,
        "dispatch_key_event",
        Mock(side_effect=RuntimeError("private value")),
    )
    logs = []
    monkeypatch.setattr(browser.logger, "error", logs.append)
    result = service.dispatch_key_event("private value", ["private modifier"], "first")
    assert result == {
        "success": False,
        "error": service._public_browser_error("key dispatch", "Input dispatch"),
    }
    assert "private" not in str(result) + str(logs)
    assert service._operation_session is None
    assert service.active_target_id == "second"
