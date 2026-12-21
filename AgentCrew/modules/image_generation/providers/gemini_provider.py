from __future__ import annotations

import asyncio
import mimetypes
import os
from io import BytesIO

from loguru import logger

from .base import BaseImageProvider, ImageGenerationResult

MAX_IMAGE_COMPRESSED_BYTES = 32 * 1024 * 1024
MAX_IMAGE_DIMENSION = 8192
MAX_IMAGE_PIXELS = 16_777_216
ALLOWED_IMAGE_FORMATS = ("PNG", "JPEG", "WEBP")


def _read_file_sync(path: str) -> bytes:
    """Synchronous helper: read file as bytes."""
    with open(path, "rb") as f:
        return f.read()


def _check_image_dimensions(width: int, height: int) -> None:
    if (
        width <= 0
        or height <= 0
        or width > MAX_IMAGE_DIMENSION
        or height > MAX_IMAGE_DIMENSION
        or width * height > MAX_IMAGE_PIXELS
    ):
        raise ValueError("Gemini image exceeds decoded pixel budget")


def _encode_webp(data: bytes, declared_mime: str | None) -> bytes:
    """Encode PNG/JPEG/WebP within the local application decoding budget.

    Reject compressed input above 32 MiB before opening it, and dimensions above
    8192 per side or 16,777,216 total pixels before loading it (allows 4K square).
    WebP headers are checked before opening, since its decoder allocates a canvas.
    Pillow's own decompression-bomb protections remain enabled and unchanged.
    """
    from PIL import Image, UnidentifiedImageError

    if len(data) > MAX_IMAGE_COMPRESSED_BYTES:
        raise ValueError("Gemini image exceeds compressed byte budget")
    try:
        if data.startswith(b"RIFF") and data[8:12] == b"WEBP":
            from PIL import WebPImagePlugin

            get_size = getattr(WebPImagePlugin, "_get_size", None)
            if not callable(get_size):
                raise ValueError("Gemini returned invalid image bytes")
            size = get_size(data[:30])
            if size is None:
                raise ValueError("Gemini returned invalid image bytes")
            _check_image_dimensions(*size)
        with Image.open(BytesIO(data), formats=ALLOWED_IMAGE_FORMATS) as image:
            detected_mime = Image.MIME.get(image.format)
            if image.format not in ALLOWED_IMAGE_FORMATS or not detected_mime:
                raise ValueError("Gemini returned an unsupported image format")
            if declared_mime and declared_mime.lower() != detected_mime:
                raise ValueError("Gemini image MIME mismatch")
            _check_image_dimensions(*image.size)
            image.load()
            output = BytesIO()
            mode = (
                "RGBA"
                if "A" in image.getbands() or "transparency" in image.info
                else "RGB"
            )
            image.convert(mode).save(output, format="WEBP", lossless=True)
            return output.getvalue()
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as exc:
        raise ValueError("Gemini returned invalid image bytes") from exc


class GeminiImageProvider(BaseImageProvider):
    """Google Gemini image generation provider using gemini-3.1-flash-image."""

    def __init__(self):
        self._api_key = os.getenv("GEMINI_API_KEY")
        self._client = None
        if self._api_key:
            try:
                from google import genai
                from google.genai import types

                self._client = genai.Client(
                    api_key=self._api_key,
                    http_options=types.HttpOptions(api_version="v1"),
                )
                self._types = types
            except ImportError:
                logger.warning(
                    "google-genai package not installed; "
                    "Gemini image generation will not be available."
                )

    @property
    def name(self) -> str:
        return "gemini"

    @property
    def model_id(self) -> str:
        return "gemini-3.1-flash-image"

    def is_available(self) -> bool:
        return bool(self._client)

    def supports_reference_images(self) -> bool:
        return True

    async def generate(
        self,
        prompt: str,
        size: str = "1024x1024",
        reference_images: list[str] | None = None,
    ) -> ImageGenerationResult:
        if not self._client:
            raise RuntimeError("Gemini API key not configured or client not available")

        contents = []

        if reference_images:
            for img_path in reference_images:
                mime_type, _ = mimetypes.guess_type(img_path)
                if not mime_type:
                    mime_type = "image/png"
                img_data = await asyncio.to_thread(_read_file_sync, img_path)
                contents.append(
                    self._types.Part.from_bytes(data=img_data, mime_type=mime_type)
                )

        contents.append(prompt)

        config = self._types.GenerateContentConfig(
            response_modalities=["TEXT", "IMAGE"],
        )

        response = await self._client.aio.models.generate_content(
            model=self.model_id,
            contents=contents,
            config=config,
        )

        image_data = None
        mime_type = "image/png"
        if not response or not response.candidates:
            raise SystemError("Image generated failed.")

        parts = []

        if response.candidates[0].content and response.candidates[0].content.parts:
            parts = response.candidates[0].content.parts

        for part in parts:
            if hasattr(part, "inline_data") and part.inline_data:
                image_data = part.inline_data.data
                mime_type = getattr(part.inline_data, "mime_type", None)
                break

        if not image_data:
            raise RuntimeError("Gemini did not return an image in the response")

        webp_data = await asyncio.to_thread(_encode_webp, image_data, mime_type)
        return ImageGenerationResult(
            image_data=webp_data,
            mime_type="image/webp",
            provider=self.name,
            model=self.model_id,
        )
