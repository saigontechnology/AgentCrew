"""Offline checks for visual browser coordinates. No Chrome and no network."""

from __future__ import annotations

import base64
import io
from unittest.mock import Mock

import pytest

from AgentCrew.modules.browser_automation import service as browser
from AgentCrew.modules.browser_automation.element_identity import ElementReference
from AgentCrew.modules.browser_automation.js_loader import JavaScriptExecutor
from AgentCrew.modules.browser_automation.service import BrowserAutomationService
from AgentCrew.modules.browser_automation.visual import (
    VisualCoordinateError,
    VisualFrame,
    parse_grid_cell,
    require_norm,
    validate_visual_action,
    validate_zoom,
    zoom_clip,
)


def _frame() -> VisualFrame:
    return VisualFrame(
        frame_id="frame-1",
        origin_x=0.0,
        origin_y=0.0,
        width=1000.0,
        height=500.0,
        viewport_width=1000.0,
        viewport_height=500.0,
        document_id=1,
        visual_viewport=(0.0, 0.0, 0.0, 0.0, 1000.0, 500.0, 1.0),
    )


def _service() -> BrowserAutomationService:
    service = BrowserAutomationService()
    service._ensure_chrome_running = Mock()
    service._chrome_interface = Mock()
    service.chrome_interface.DOM.getDocument.return_value = (
        {"result": {"root": {"backendNodeId": 1}}},
        [],
    )
    service.chrome_interface.Page.getLayoutMetrics.return_value = (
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
    service._confirmation_image = Mock(return_value={"type": "image_url"})
    service.chrome_interface.Input.dispatchMouseEvent.return_value = (
        {"result": {}},
        [],
    )
    service.chrome_interface.Input.insertText.return_value = ({"result": {}}, [])
    service._visual_frames["active"] = _frame()
    return service


def _png_bytes() -> bytes:
    from PIL import Image

    image = Image.new("RGB", (20, 20), "white")
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def test_grid_cell_and_norm_conversion():
    assert parse_grid_cell("R1C1") == (50, 50)
    assert parse_grid_cell("r4c7") == (650, 350)
    assert require_norm(0, "x") == 0
    assert require_norm(1000, "y") == 1000
    with pytest.raises(VisualCoordinateError):
        require_norm(1001, "x")
    with pytest.raises(VisualCoordinateError):
        require_norm(-1, "y")
    with pytest.raises(VisualCoordinateError):
        parse_grid_cell("R11C1")


def test_zoom_clip_maps_normalized_region_and_rejects_tiny_clip():
    origin_x, origin_y, width, height, scale = zoom_clip(1000, 1000, 0, 0, 500, 500)

    assert (origin_x, origin_y, width, height) == (0.0, 0.0, 500.0, 500.0)
    assert scale == pytest.approx(1.6)
    with pytest.raises(VisualCoordinateError):
        zoom_clip(200, 200, 0, 0, 10, 100)


def test_stale_frame_does_not_dispatch_mouse():
    service = _service()
    result = service.perform_visual_action("click", frame_id="missing", x=10, y=10)

    assert result["success"] is False
    assert "stale" in result["error"]
    service.chrome_interface.Input.dispatchMouseEvent.assert_not_called()


def test_missing_frame_id_does_not_dispatch_mouse():
    service = _service()
    result = service.perform_visual_action("click", x=10, y=10)

    assert result["success"] is False
    service.chrome_interface.Input.dispatchMouseEvent.assert_not_called()


def test_click_dispatches_converted_css_point(monkeypatch):
    monkeypatch.setattr(browser.time, "sleep", Mock())
    service = _service()

    result = service.perform_visual_action("click", frame_id="frame-1", x=500, y=500)

    assert result["success"] is True
    service.chrome_interface.Input.dispatchMouseEvent.assert_any_call(
        type="mousePressed",
        x=500.0,
        y=250.0,
        button="left",
        clickCount=1,
    )
    service.chrome_interface.Input.dispatchMouseEvent.assert_any_call(
        type="mouseReleased",
        x=500.0,
        y=250.0,
        button="left",
        clickCount=1,
    )


def test_drag_dispatches_move_sequence(monkeypatch):
    monkeypatch.setattr(browser.time, "sleep", Mock())
    service = _service()

    result = service.perform_visual_action(
        "drag",
        frame_id="frame-1",
        x=0,
        y=0,
        to_x=500,
        to_y=500,
    )

    assert result["success"] is True
    moved = [
        call.kwargs
        for call in service.chrome_interface.Input.dispatchMouseEvent.call_args_list
        if call.kwargs.get("type") == "mouseMoved"
    ]
    assert moved[0]["x"] == 0.0
    assert moved[-1]["x"] == 500.0
    assert moved[-1]["y"] == 250.0
    assert len(moved) >= 6
    service.chrome_interface.Input.dispatchMouseEvent.assert_any_call(
        type="mouseReleased",
        x=500.0,
        y=250.0,
        button="left",
        clickCount=1,
    )


def test_scroll_dispatches_mouse_wheel(monkeypatch):
    monkeypatch.setattr(browser.time, "sleep", Mock())
    service = _service()

    result = service.perform_visual_action(
        "scroll",
        frame_id="frame-1",
        grid_cell="R1C1",
    )

    assert result["success"] is True
    service.chrome_interface.Input.dispatchMouseEvent.assert_any_call(
        type="mouseWheel",
        x=50.0,
        y=25.0,
        button="none",
        clickCount=0,
        deltaX=0.0,
        deltaY=-240.0,
    )


def test_visual_context_does_not_draw_dom_boxes(monkeypatch):
    monkeypatch.setattr(
        JavaScriptExecutor,
        "draw_element_boxes",
        Mock(side_effect=AssertionError("drew boxes")),
    )
    monkeypatch.setattr(
        JavaScriptExecutor,
        "detect_painted_surfaces",
        Mock(return_value={"success": True, "surfaces": []}),
    )
    monkeypatch.setattr(
        JavaScriptExecutor,
        "execute_and_parse_result",
        Mock(return_value=1),
    )
    service = _service()
    encoded = base64.b64encode(_png_bytes()).decode("ascii")
    service.chrome_interface.Page.getLayoutMetrics.return_value = (
        None,
        {"result": {"cssLayoutViewport": {"clientWidth": 800, "clientHeight": 600}}},
    )
    service.chrome_interface.Page.captureScreenshot.return_value = (
        None,
        {"result": {"data": encoded}},
    )

    result = service.get_visual_context()

    assert result["success"] is True
    assert result["screenshot"]["agentcrew_image_role"] == "browser_visual"
    assert "frame_id=" in result["text"]
    JavaScriptExecutor.draw_element_boxes.assert_not_called()


def test_click_element_uses_verified_uuid_reference(monkeypatch):
    from AgentCrew.modules.browser_automation import dom_actions

    service = _service()
    reference = ElementReference("captured-button", 1, 1, "//button")
    service.uuid_to_xpath_mapping = {"abc": "//button"}
    service._element_references.remember("abc", reference)
    service._document_contexts.document_id = 1
    service._document_contexts.execution_context_id = 1
    service.chrome_interface.Runtime.evaluate.return_value = (
        {"result": {"result": {"value": {"success": True}}}}, []
    )
    dispatch = Mock(return_value={"success": True})
    monkeypatch.setattr(dom_actions, "click", dispatch)
    service._dispatch_visual_point = Mock()

    result = service.click_element("abc")

    assert result["success"] is True
    dispatch.assert_called_once_with(service.chrome_interface, reference)
    service._dispatch_visual_point.assert_not_called()


def test_painted_hint_mentions_visual_tool(monkeypatch):
    service = _service()
    monkeypatch.setattr(
        JavaScriptExecutor,
        "detect_painted_surfaces",
        Mock(
            return_value={
                "success": True,
                "surfaces": [
                    {
                        "few_interactive_controls": True,
                        "bounds": {"x": 1, "y": 2, "width": 300, "height": 200},
                        "area_ratio": 0.8,
                        "interactive_centers_inside": 0,
                    }
                ],
            }
        ),
    )

    hint = service._painted_surface_hint()

    assert "get_browser_visual_context" in hint


@pytest.mark.parametrize(
    "action,kwargs",
    [
        ("invalid", {}),
        ("click", {"x": 1}),
        ("click", {"x": 1, "y": 2, "grid_cell": "R1C1"}),
        ("click", {"grid_cell": ""}),
        ("click", {"grid_cell": 2}),
        ("click", {"x": float("nan"), "y": 2}),
        ("click", {"x": float("inf"), "y": 2}),
        ("click", {"x": 1.5, "y": 2}),
        ("click", {"x": True, "y": 2}),
        ("click", {"x": 1001, "y": 2}),
        ("drag", {"x": 1, "y": 2}),
        ("drag", {"x": 1, "y": 2, "to_x": -1, "to_y": 2}),
        ("hover", {"x": 1, "y": 2, "to_grid_cell": "R1C1"}),
        ("scroll", {"x": 1, "y": 2, "delta_y": float("nan")}),
        ("scroll", {"x": 1, "y": 2, "delta_y": "secret"}),
        ("click", {"x": 1, "y": 2, "delta_x": 1}),
        ("type_text", {"text": 1}),
        ("type_text", {"text": ""}),
        ("click", {"x": 1, "y": 2, "text": "secret"}),
    ],
)
def test_pure_visual_validation_rejects_invalid_action_arguments(action, kwargs):
    with pytest.raises(VisualCoordinateError):
        validate_visual_action(action, **kwargs)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"x": 1},
        {"x": 0, "y": 0, "width": 0, "height": 2},
        {"x": 999, "y": 0, "width": 2, "height": 20},
        {"x": float("nan"), "y": 0, "width": 20, "height": 20},
    ],
)
def test_pure_zoom_validation_rejects_incomplete_or_out_of_range_regions(kwargs):
    with pytest.raises(VisualCoordinateError):
        validate_zoom(**kwargs)


def test_pure_validation_requires_no_frame():
    validate_visual_action("type_text", text="hello")
    validate_visual_action("drag", grid_cell="R1C1", to_grid_cell="R2C2")
    validate_visual_action("scroll", x=10, y=20, delta_y=-10.5)
    validate_zoom()
    validate_zoom(0, 0, 1000, 1000)


@pytest.mark.parametrize("change", ["viewport", "scroll", "document", "unverifiable"])
def test_changed_live_state_rejects_frame_without_input_or_recapture(change):
    service = _service()
    if change == "document":
        service.chrome_interface.DOM.getDocument.return_value = (
            {"result": {"root": {"backendNodeId": 2}}},
            [],
        )
    elif change == "unverifiable":
        service.chrome_interface.DOM.getDocument.return_value = (None, [])
    else:
        viewport = {
            "clientWidth": 999 if change == "viewport" else 1000,
            "clientHeight": 500,
            "pageX": 0,
            "pageY": 20 if change == "scroll" else 0,
        }
        service.chrome_interface.Page.getLayoutMetrics.return_value = (
            {"result": {"cssLayoutViewport": viewport}},
            [],
        )
    result = service.perform_visual_action("click", frame_id="frame-1", x=10, y=10)
    assert result["success"] is False
    assert "stale" in result["error"]
    service.chrome_interface.Input.dispatchMouseEvent.assert_not_called()
    service.chrome_interface.Page.captureScreenshot.assert_not_called()
    assert "active" not in service._visual_frames


def test_post_click_document_change_suppresses_confirmation_without_failing_action():
    service = _service()

    def dispatch(**kwargs):
        if kwargs["type"] == "mouseReleased":
            service.chrome_interface.DOM.getDocument.return_value = (
                {"result": {"root": {"backendNodeId": 2}}},
                [],
            )
        return ({"result": {}}, [])

    service.chrome_interface.Input.dispatchMouseEvent.side_effect = dispatch
    result = service.perform_visual_action("click", frame_id="frame-1", x=10, y=10)
    assert result["success"] is True
    assert result["confirmation"] is None
    assert "get_browser_visual_context" in result["confirmation_error"]
    service._confirmation_image.assert_not_called()
    assert not service._visual_frames


@pytest.mark.parametrize(
    "action,kwargs", [("scroll", {}), ("drag", {"to_x": 20, "to_y": 20})]
)
def test_moving_actions_invalidate_frame_and_skip_old_confirmation(action, kwargs):
    service = _service()
    result = service.perform_visual_action(
        action, frame_id="frame-1", x=10, y=10, **kwargs
    )
    assert result["success"] is True
    assert not service._visual_frames
    assert result["confirmation"] is None
    service._confirmation_image.assert_not_called()


def test_visual_typing_never_echoes_supplied_text_or_exception(monkeypatch):
    service = _service()
    secret = "quote' secret\nvalue"
    monkeypatch.setattr(
        service.chrome_interface.Input,
        "insertText",
        Mock(side_effect=RuntimeError(repr(secret))),
    )
    result = service.perform_visual_action("type_text", frame_id="frame-1", text=secret)
    assert result["success"] is False
    assert "secret" not in str(result)
    assert "input_value" not in result


def test_invalid_visual_action_does_not_initialize_browser():
    service = _service()
    result = service.perform_visual_action("drag", x=1, y=2)
    assert result["success"] is False
    service._ensure_chrome_running.assert_not_called()


@pytest.mark.parametrize(
    "action,kwargs",
    [
        ("click", {"x": 10, "y": 10}),
        ("hover", {"grid_cell": "R1C1"}),
        ("type_text", {"text": "private value"}),
    ],
)
def test_unchanged_visual_frame_can_be_reused(action, kwargs):
    service = _service()
    for _ in range(2):
        result = service.perform_visual_action(action, frame_id="frame-1", **kwargs)
        assert result["success"]
        assert service._visual_frames["active"].frame_id == "frame-1"
        assert "private value" not in str(result)


def test_confirmation_failure_does_not_fail_or_invalidate_unchanged_action():
    service = _service()
    service._confirmation_image.side_effect = RuntimeError("private endpoint")
    result = service.perform_visual_action("click", frame_id="frame-1", x=10, y=10)
    assert result["success"]
    assert result["confirmation"] is None
    assert "do not repeat" in result["confirmation_error"]
    assert "private" not in str(result)
    assert "active" in service._visual_frames


def test_stale_state_during_confirmation_discards_image_but_keeps_action_successful():
    service = _service()

    def confirmation(*args):
        service.chrome_interface.DOM.getDocument.return_value = (
            {"result": {"root": {"backendNodeId": 2}}},
            [],
        )
        return {"type": "image_url"}

    service._confirmation_image.side_effect = confirmation
    result = service.perform_visual_action("click", frame_id="frame-1", x=10, y=10)
    assert result["success"]
    assert result["confirmation"] is None
    assert not service._visual_frames


def test_visual_typing_insert_text_failure_never_logs_supplied_text(monkeypatch):
    service = _service()
    messages = []
    monkeypatch.setattr(browser.logger, "error", messages.append)
    service.chrome_interface.Input.insertText.side_effect = RuntimeError(
        "repr('private value')"
    )
    result = service.perform_visual_action(
        "type_text", frame_id="frame-1", text="private value"
    )
    assert result["success"] is False
    assert "private" not in str(result) + str(messages)
    assert not service._visual_frames


def test_confirmation_clip_uses_page_scroll_offset(monkeypatch):
    service = _service()
    frame = VisualFrame(
        frame_id="scrolled",
        origin_x=0,
        origin_y=0,
        width=1000,
        height=500,
        viewport_width=1000,
        viewport_height=500,
        document_id=1,
        scroll_x=20,
        scroll_y=800,
    )
    capture = Mock(return_value=_png_bytes())
    monkeypatch.setattr(service, "_capture_png", capture)
    BrowserAutomationService._confirmation_image(service, frame, (500, 250))
    clip = capture.call_args.args[0]
    assert clip["x"] == 440
    assert clip["y"] == 990


def test_visual_focus_navigation_prevents_typing_into_replaced_document():
    service = _service()

    def dispatch(**kwargs):
        if kwargs["type"] == "mouseReleased":
            service.chrome_interface.DOM.getDocument.return_value = (
                {"result": {"root": {"backendNodeId": 2}}},
                [],
            )
        return ({"result": {}}, [])

    service.chrome_interface.Input.dispatchMouseEvent.side_effect = dispatch
    result = service.perform_visual_action(
        "type_text", frame_id="frame-1", x=10, y=10, text="private value"
    )
    assert result["success"] is False
    service.chrome_interface.Input.insertText.assert_not_called()
    assert not service._visual_frames
    assert "private" not in str(result)
