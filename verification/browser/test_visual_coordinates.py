"""Offline checks for visual browser coordinates. No Chrome and no network."""

from __future__ import annotations

import base64
import io
from unittest.mock import Mock

import pytest

from AgentCrew.modules.browser_automation import service as browser
from AgentCrew.modules.browser_automation.js_loader import JavaScriptExecutor
from AgentCrew.modules.browser_automation.service import BrowserAutomationService
from AgentCrew.modules.browser_automation.visual import (
    VisualCoordinateError,
    VisualFrame,
    parse_grid_cell,
    require_norm,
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
    )


def _service() -> BrowserAutomationService:
    service = BrowserAutomationService()
    service._ensure_chrome_running = Mock()
    service._chrome_interface = Mock()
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


def test_click_element_still_uses_uuid_xpath():
    service = BrowserAutomationService()
    service.uuid_to_xpath_mapping = {"abc": "//button"}
    resolved = Mock(return_value={"success": True, "uuid": "abc"})
    service._click_element_resolved = resolved

    result = service.click_element("abc")

    assert result["success"] is True
    resolved.assert_called_once_with("abc", "//button")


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
