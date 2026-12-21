"""Coordinate frames for painted browser surfaces.

The agent points at an annotated screenshot using 0-1000 coordinates or a
10 by 10 grid cell. This module converts those points to CSS pixels. It does
not talk to Chrome.
"""

from __future__ import annotations

import io
import math
import re
from dataclasses import dataclass

NORM_MAX = 1000
GRID_SIZE = 10
MIN_CLIP_CSS = 40.0
MAX_CLIP_SCALE = 3.0
TARGET_CLIP_LONG_SIDE = 800.0
BROWSER_VISUAL_IMAGE_ROLE = "browser_visual"
_CELL_RE = re.compile(r"^R([0-9]{1,2})C([0-9]{1,2})$", re.IGNORECASE)


class VisualCoordinateError(ValueError):
    """Raised when an agent supplies a point this frame cannot use."""


@dataclass(frozen=True)
class VisualFrame:
    """CSS rectangle that the latest annotated screenshot represents."""

    frame_id: str
    origin_x: float
    origin_y: float
    width: float
    height: float
    viewport_width: float
    viewport_height: float
    document_id: int | None = None
    scroll_x: float = 0.0
    scroll_y: float = 0.0
    visual_viewport: tuple[float, ...] = ()


def require_norm(value: object, name: str) -> int:
    """Accept an integer from 0 to 1000. Reject anything outside that range."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise VisualCoordinateError(f"{name} must be an integer from 0 to 1000.")
    if not 0 <= value <= NORM_MAX:
        raise VisualCoordinateError(f"{name} must be from 0 to 1000.")
    number = float(value)
    if not math.isfinite(number) or not number.is_integer():
        raise VisualCoordinateError(f"{name} must be an integer from 0 to 1000.")
    return round(number)


def parse_grid_cell(cell: str) -> tuple[int, int]:
    """Convert R4C7 to the normalized center of that 10 by 10 cell."""
    match = _CELL_RE.fullmatch(cell.strip()) if isinstance(cell, str) else None
    if not match:
        raise VisualCoordinateError(
            "grid_cell must look like R4C7, from R1C1 through R10C10."
        )
    row = int(match.group(1))
    col = int(match.group(2))
    if not 1 <= row <= GRID_SIZE or not 1 <= col <= GRID_SIZE:
        raise VisualCoordinateError("grid_cell must be from R1C1 through R10C10.")
    x_norm = round(((col - 0.5) / GRID_SIZE) * NORM_MAX)
    y_norm = round(((row - 0.5) / GRID_SIZE) * NORM_MAX)
    return x_norm, y_norm


def resolve_point(
    *,
    x: object = None,
    y: object = None,
    grid_cell: object = None,
) -> tuple[int, int]:
    """Resolve one point from normalized coordinates or a grid cell."""
    has_cell = grid_cell is not None
    has_x = x is not None
    has_y = y is not None
    if has_cell and (has_x or has_y):
        raise VisualCoordinateError("Provide either x and y or grid_cell, not both.")
    if has_cell:
        return parse_grid_cell(grid_cell)
    if not has_x or not has_y:
        raise VisualCoordinateError("Provide both x and y, or a grid_cell.")
    return require_norm(x, "x"), require_norm(y, "y")


def resolve_optional_point(
    *,
    x: object = None,
    y: object = None,
    grid_cell: object = None,
) -> tuple[int, int] | None:
    """Return a point when the caller supplied one, otherwise None."""
    has_cell = grid_cell is not None
    if x is None and y is None and not has_cell:
        return None
    return resolve_point(x=x, y=y, grid_cell=grid_cell)


def validate_visual_action(action: str, **kwargs) -> None:
    """Validate visual action arguments without a browser or a visual frame."""
    supported = {
        "click",
        "double_click",
        "right_click",
        "hover",
        "drag",
        "scroll",
        "type_text",
    }
    if not isinstance(action, str) or action not in supported:
        raise VisualCoordinateError(
            "Invalid visual action. Supported actions: "
            + ", ".join(sorted(supported))
            + "."
        )
    allowed = {
        "x",
        "y",
        "grid_cell",
        "to_x",
        "to_y",
        "to_grid_cell",
        "delta_x",
        "delta_y",
        "text",
        "frame_id",
        "target_id",
    }
    if any(key not in allowed for key in kwargs):
        raise VisualCoordinateError("Unknown visual action argument.")
    point = resolve_optional_point(
        x=kwargs.get("x"), y=kwargs.get("y"), grid_cell=kwargs.get("grid_cell")
    )
    end = resolve_optional_point(
        x=kwargs.get("to_x"), y=kwargs.get("to_y"), grid_cell=kwargs.get("to_grid_cell")
    )
    if action != "type_text" and point is None:
        raise VisualCoordinateError("This action requires x and y, or a grid_cell.")
    if action == "drag" and end is None:
        raise VisualCoordinateError("drag requires a start point and an end point.")
    if action != "drag" and end is not None:
        raise VisualCoordinateError("Only drag accepts an end point.")
    text = kwargs.get("text")
    if action == "type_text":
        if (
            not isinstance(text, str)
            or not text
            or any(0xD800 <= ord(c) <= 0xDFFF for c in text)
        ):
            raise VisualCoordinateError("type_text requires non-empty valid text.")
    elif text is not None:
        raise VisualCoordinateError("Only type_text accepts text.")
    for name in ("delta_x", "delta_y"):
        value = kwargs.get(name)
        if value is None:
            continue
        if action != "scroll":
            raise VisualCoordinateError("Only scroll accepts wheel deltas.")
        try:
            valid = (
                isinstance(value, (int, float))
                and not isinstance(value, bool)
                and math.isfinite(value)
            )
        except (OverflowError, ValueError):
            valid = False
        if not valid:
            raise VisualCoordinateError("Wheel deltas must be finite numbers.")


def validate_zoom(x=None, y=None, width=None, height=None) -> None:
    """Validate a complete optional normalized zoom region without a frame."""
    values = (x, y, width, height)
    if all(value is None for value in values):
        return
    if any(value is None for value in values):
        raise VisualCoordinateError("Zoom requires x, y, width, and height together.")
    x_norm, y_norm, width_norm, height_norm = (
        require_norm(value, name)
        for value, name in zip(values, ("x", "y", "width", "height"))
    )
    if width_norm <= 0 or height_norm <= 0:
        raise VisualCoordinateError("Zoom width and height must be greater than 0.")
    if x_norm + width_norm > NORM_MAX or y_norm + height_norm > NORM_MAX:
        raise VisualCoordinateError("Zoom region must stay inside 0-1000.")


def norm_to_css(frame: VisualFrame, x_norm: int, y_norm: int) -> tuple[float, float]:
    """Map a normalized point into the CSS rectangle of a visual frame."""
    css_x = frame.origin_x + (x_norm / NORM_MAX) * frame.width
    css_y = frame.origin_y + (y_norm / NORM_MAX) * frame.height
    return css_x, css_y


def assert_inside_frame(frame: VisualFrame, css_x: float, css_y: float) -> None:
    """Reject a converted point that escaped the stored frame."""
    if (
        css_x < frame.origin_x - 0.5
        or css_y < frame.origin_y - 0.5
        or css_x > frame.origin_x + frame.width + 0.5
        or css_y > frame.origin_y + frame.height + 0.5
    ):
        raise VisualCoordinateError(
            "Point is outside the visual frame. Call get_browser_visual_context again."
        )


def clamp_to_viewport(
    css_x: float,
    css_y: float,
    viewport_width: float,
    viewport_height: float,
) -> tuple[float, float]:
    """Keep a CSS point inside the viewport before sending a mouse event."""
    max_x = max(viewport_width - 1, 0.0)
    max_y = max(viewport_height - 1, 0.0)
    return min(max(css_x, 0.0), max_x), min(max(css_y, 0.0), max_y)


def zoom_clip(
    viewport_width: float,
    viewport_height: float,
    x: object,
    y: object,
    width: object,
    height: object,
) -> tuple[float, float, float, float, float]:
    """Convert a normalized zoom region into a CSS clip and capture scale.

    The scale only changes screenshot resolution. Normalized coordinates still
    map to the clip rectangle, not to image pixels.
    """
    validate_zoom(x, y, width, height)
    x_norm = require_norm(x, "x")
    y_norm = require_norm(y, "y")
    width_norm = require_norm(width, "width")
    height_norm = require_norm(height, "height")

    origin_x = (x_norm / NORM_MAX) * viewport_width
    origin_y = (y_norm / NORM_MAX) * viewport_height
    clip_width = (width_norm / NORM_MAX) * viewport_width
    clip_height = (height_norm / NORM_MAX) * viewport_height
    if clip_width < MIN_CLIP_CSS or clip_height < MIN_CLIP_CSS:
        raise VisualCoordinateError(
            "Zoom region is smaller than 40 CSS pixels on one side."
        )

    long_side = max(clip_width, clip_height)
    scale = 1.0
    if long_side < TARGET_CLIP_LONG_SIDE:
        scale = min(MAX_CLIP_SCALE, TARGET_CLIP_LONG_SIDE / long_side)
    return origin_x, origin_y, clip_width, clip_height, scale


def annotate_grid(image_bytes: bytes) -> tuple[bytes, int, int]:
    """Draw a 10 by 10 grid on a screenshot without touching the page."""
    from PIL import Image, ImageDraw, ImageFont

    with Image.open(io.BytesIO(image_bytes)) as source:
        image = source.convert("RGB")
    draw = ImageDraw.Draw(image)
    width, height = image.size
    font = ImageFont.load_default()
    for index in range(1, GRID_SIZE):
        x_line = round(width * index / GRID_SIZE)
        y_line = round(height * index / GRID_SIZE)
        draw.line([(x_line, 0), (x_line, height)], fill=(220, 40, 40), width=1)
        draw.line([(0, y_line), (width, y_line)], fill=(220, 40, 40), width=1)

    cell_width = width / GRID_SIZE
    cell_height = height / GRID_SIZE
    if cell_width >= 36 and cell_height >= 16:
        for row in range(1, GRID_SIZE + 1):
            for col in range(1, GRID_SIZE + 1):
                label_x = round((col - 1) * cell_width) + 2
                label_y = round((row - 1) * cell_height) + 1
                draw.text(
                    (label_x, label_y),
                    f"R{row}C{col}",
                    fill=(180, 20, 20),
                    font=font,
                )

    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue(), width, height


def draw_crosshair(image_bytes: bytes, x: float, y: float) -> bytes:
    """Mark the dispatched point on a confirmation crop."""
    from PIL import Image, ImageDraw

    with Image.open(io.BytesIO(image_bytes)) as source:
        image = source.convert("RGB")
    draw = ImageDraw.Draw(image)
    radius = 8
    draw.line([(x - 12, y), (x + 12, y)], fill=(255, 0, 0), width=2)
    draw.line([(x, y - 12), (x, y + 12)], fill=(255, 0, 0), width=2)
    draw.ellipse(
        (x - radius, y - radius, x + radius, y + radius),
        outline=(255, 0, 0),
        width=2,
    )
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def image_size(image_bytes: bytes) -> tuple[int, int]:
    """Return the pixel size of an encoded image."""
    from PIL import Image

    with Image.open(io.BytesIO(image_bytes)) as image:
        return image.size


def visual_image_part(data_uri: str) -> dict[str, object]:
    """Build an image part that vision preprocessing can recognize and strip."""
    return {
        "type": "image_url",
        "image_url": {"url": data_uri},
        "agentcrew_image_role": BROWSER_VISUAL_IMAGE_ROLE,
    }
