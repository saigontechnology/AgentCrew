"""Offline actual-adapter regressions for Docling 2.153 and Pillow 13."""

import asyncio
import base64
import socket
import subprocess
from io import BytesIO
from pathlib import Path
from unittest.mock import AsyncMock, Mock

import pytest
from docling.datamodel.base_models import (
    ConversionStatus,
    DoclingComponentType,
    ErrorItem,
    InputFormat,
)
from docling.document_converter import WordFormatOption
from docling.pipeline.simple_pipeline import SimplePipeline
from docx import Document
from openpyxl import Workbook
from PIL import Image
from pptx import Presentation

from AgentCrew.modules.utils import file_handler as files


@pytest.fixture(autouse=True)
def offline(monkeypatch, tmp_path):
    guards = []
    for owner, attribute in (
        (socket.socket, "connect"),
        (socket, "create_connection"),
        (subprocess, "Popen"),
    ):
        guard = Mock(side_effect=AssertionError("External operation forbidden"))
        monkeypatch.setattr(owner, attribute, guard)
        guards.append(guard)
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("TRANSFORMERS_OFFLINE", "1")
    monkeypatch.setenv("HF_HOME", str(tmp_path / "empty-huggingface"))
    monkeypatch.setattr(files, "OPTIMIZED_IMAGE_OUTPUT_DIR", str(tmp_path / "images"))
    monkeypatch.setattr(
        files.FileHandler, "_resolve_picture_description_options", lambda self: None
    )
    yield
    for guard in guards:
        guard.assert_not_called()


@pytest.fixture
def handler():
    instance = files.FileHandler()
    instance.initialize_docling_parser()
    assert instance.converter is not None
    return instance


@pytest.fixture
def docx_path(tmp_path):
    path = tmp_path / "synthetic.docx"
    document = Document()
    document.add_heading("Offline document", level=1)
    document.add_paragraph("Synthetic migration paragraph")
    table = document.add_table(rows=2, cols=2)
    for row, values in zip(table.rows, (("Name", "Value"), ("offline", "42"))):
        for cell, value in zip(row.cells, values):
            cell.text = value
    document.save(path)
    return path


def test_docx_actual_adapter_and_cached_converter(handler, docx_path):
    converter = handler.converter
    result = handler.process_file(str(docx_path))
    assert result["type"] == "text"
    assert "Offline document" in result["text"]
    assert "Synthetic migration paragraph" in result["text"]
    assert "offline" in result["text"] and "42" in result["text"]
    handler.initialize_docling_parser()
    assert handler.converter is converter
    assert set(converter.initialized_pipelines) != set()
    for pipeline in converter.initialized_pipelines.values():
        assert isinstance(pipeline, SimplePipeline)
        assert not pipeline.pipeline_options.enable_remote_services
        assert not pipeline.pipeline_options.do_picture_description


def test_xlsx_actual_adapter(handler, tmp_path):
    path = tmp_path / "synthetic.xlsx"
    workbook = Workbook()
    workbook.active.append(["Offline sheet", "Value"])
    workbook.active.append(["synthetic", 42])
    workbook.save(path)
    result = handler.process_file(str(path))
    assert result["type"] == "text"
    assert "Offline sheet" in result["text"] and "42" in result["text"]


def test_pptx_actual_adapter(handler, tmp_path):
    path = tmp_path / "synthetic.pptx"
    presentation = Presentation()
    slide = presentation.slides.add_slide(presentation.slide_layouts[1])
    slide.shapes.title.text = "Offline slide"
    slide.placeholders[1].text = "Synthetic migration slide"
    presentation.save(path)
    result = handler.process_file(str(path))
    assert result["type"] == "text"
    assert "Offline slide" in result["text"]
    assert "Synthetic migration slide" in result["text"]


def test_html_converter_and_retained_text_adapter(handler, tmp_path):
    path = tmp_path / "synthetic.html"
    html = "<!DOCTYPE html><html><body><h1>Offline HTML</h1><p>Synthetic paragraph</p></body></html>"
    path.write_text(html)
    converted = handler.converter.convert(path, raises_on_error=False)
    assert converted.status == ConversionStatus.SUCCESS
    assert not converted.errors
    assert "Offline HTML" in converted.document.export_to_markdown()
    result = handler.process_file(str(path))
    assert result == {"type": "text", "text": f"Content of {path}:\n\n{html}"}


def test_async_docling_fallback(handler, docx_path, monkeypatch):
    monkeypatch.setattr(files, "ANYDOC_ENABLED", False)
    result = asyncio.run(handler.async_process_file(str(docx_path)))
    assert "Synthetic migration paragraph" in result["text"]


def test_corrupt_docx_rejected_by_real_converter_and_adapter(
    handler, tmp_path, monkeypatch
):
    path = tmp_path / "corrupt.docx"
    path.write_bytes(b"PK\x03\x04not a valid Office ZIP")
    monkeypatch.setattr(files, "ANYDOC_ENABLED", False)
    assert handler.process_file(str(path)) is None
    assert asyncio.run(handler.async_process_file(str(path))) is None


@pytest.mark.parametrize("status", list(ConversionStatus))
def test_real_pipeline_statuses_reach_adapter(handler, docx_path, monkeypatch, status):
    class StatusPipeline(SimplePipeline):
        def _determine_status(self, result):
            return status

    options = handler.converter.format_to_options[InputFormat.DOCX].pipeline_options
    handler.converter.format_to_options[InputFormat.DOCX] = WordFormatOption(
        pipeline_cls=StatusPipeline, pipeline_options=options
    )
    monkeypatch.setattr(files, "ANYDOC_ENABLED", False)
    result = handler.process_file(str(docx_path))
    if status == ConversionStatus.SUCCESS:
        assert "Synthetic migration paragraph" in result["text"]
    else:
        assert result is None


@pytest.mark.parametrize("failure", ["partial", "failure", "success_with_errors"])
@pytest.mark.parametrize("fallback", [False, True])
def test_real_pipeline_errors_reject_or_use_existing_anydoc(
    handler, docx_path, monkeypatch, failure, fallback
):
    observed = []

    class ErrorPipeline(SimplePipeline):
        def _build_document(self, result):
            if failure == "failure":
                raise RuntimeError("Synthetic backend failure")
            return super()._build_document(result)

        def _enrich_document(self, result):
            result = super()._enrich_document(result)
            result.errors.append(
                ErrorItem(
                    component_type=DoclingComponentType.PIPELINE,
                    module_name="offline-regression",
                    error_message="Synthetic enrichment failure",
                )
            )
            return result

        def execute(self, *args, **kwargs):
            result = super().execute(*args, **kwargs)
            if failure == "success_with_errors":
                result.status = ConversionStatus.SUCCESS
            observed.append(result)
            return result

    options = handler.converter.format_to_options[InputFormat.DOCX].pipeline_options
    handler.converter.format_to_options[InputFormat.DOCX] = WordFormatOption(
        pipeline_cls=ErrorPipeline, pipeline_options=options
    )
    monkeypatch.setattr(files, "ANYDOC_ENABLED", fallback)
    fallback_calls = []

    async def retain_markdown(intermediate):
        fallback_calls.append(intermediate)
        return intermediate.markdown

    monkeypatch.setattr(handler, "_describe_and_inject_anydoc", retain_markdown)
    result = handler.process_file(str(docx_path))
    assert len(observed) == 1
    assert observed[0].errors
    expected = {
        "partial": ConversionStatus.PARTIAL_SUCCESS,
        "failure": ConversionStatus.FAILURE,
        "success_with_errors": ConversionStatus.SUCCESS,
    }
    assert observed[0].status == expected[failure]
    if fallback:
        assert len(fallback_calls) == 1
        assert "Synthetic migration paragraph" in result["text"]
    else:
        assert result is None
        assert not fallback_calls


@pytest.mark.parametrize("mode", ["RGB", "RGBA", "L", "P", "CMYK"])
def test_pillow_actual_image_helpers(tmp_path, mode):
    stream = BytesIO()
    image = Image.new(mode, (40, 20))
    image.save(stream, format="JPEG" if mode == "CMYK" else "PNG")
    raw = stream.getvalue()
    path = tmp_path / ("source.jpg" if mode == "CMYK" else "source.png")
    path.write_bytes(raw)
    optimized = files.optimize_image_bytes(raw, mode)
    assert optimized is not None
    with Image.open(optimized[0]) as output:
        assert output.format == "WEBP"
        assert output.size == (40, 20)
        output.load()
    assert base64.b64decode(optimized[1]) == Path(optimized[0]).read_bytes()
    result = files.FileHandler().process_file(str(path))
    assert result["type"] == "image_url"
    assert result["image_url"]["url"].startswith("data:image/webp;base64,")
    uri = "data:image/png;base64," + base64.b64encode(raw).decode()
    assert files.optimize_image_data_uri(uri).startswith("data:image/webp;base64,")
    assert path.read_bytes() == raw


def test_pillow_exif_orientation_resize_and_alpha(tmp_path):
    path = tmp_path / "oriented.jpg"
    image = Image.new("RGB", (3000, 1000), "red")
    exif = Image.Exif()
    exif[274] = 6
    image.save(path, exif=exif)
    optimized = files.optimize_image_file(str(path))
    with Image.open(optimized) as output:
        assert output.size == (683, 2048)
        assert output.getexif().get(274) is None
    raw = BytesIO()
    Image.new("RGBA", (8, 8), (255, 0, 0, 0)).save(raw, format="PNG")
    result = files.optimize_image_bytes(raw.getvalue(), "alpha")
    with Image.open(result[0]) as output:
        assert output.mode == "RGBA"
        assert output.getpixel((0, 0))[3] == 0


def test_invalid_image_and_uri_fallbacks(tmp_path):
    assert files.optimize_image_bytes(b"not an image", "invalid") is None
    assert files.optimize_image_file(str(tmp_path / "missing.png")) is None
    for uri in (
        "plain text",
        "data:image/png;base64,@@@",
        "data:image/png;base64,bm90IGFuIGltYWdl",
    ):
        assert files.optimize_image_data_uri(uri) == uri


def test_rejected_local_paths_do_not_convert(handler, tmp_path):
    assert handler.process_file(str(tmp_path / "missing.docx")) is None
    path = tmp_path / "synthetic.zip"
    path.write_bytes(b"rejected")
    assert handler.process_file(str(path)) is None
    assert not handler.converter.initialized_pipelines


ORIGINAL_PICTURE_RESOLVER = files.FileHandler._resolve_picture_description_options


@pytest.fixture
def picture_selection(monkeypatch, tmp_path):
    from AgentCrew.modules.config import GlobalConfig

    monkeypatch.setattr(
        files.FileHandler,
        "_resolve_picture_description_options",
        ORIGINAL_PICTURE_RESOLVER,
    )
    monkeypatch.setattr(GlobalConfig, "get_last_used_provider", lambda self: "google")
    monkeypatch.setenv("AGENTCREW_CONFIG_PATH", str(tmp_path / "config.json"))
    for config in files.PICTURE_DESCRIPTION_PROVIDERS.values():
        monkeypatch.delenv(config["api_key_env"], raising=False)
    for name in (
        "GOOGLE_API_KEY",
        "GOOGLE_GENAI_USE_VERTEXAI",
        "GOOGLE_GENAI_USE_ENTERPRISE",
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("GEMINI_API_KEY", "offline-docling-key")
    monkeypatch.setenv("GOOGLE_GENAI_API_VERSION", "v1beta")
    monkeypatch.setenv("GOOGLE_GEMINI_BASE_URL", "https://sdk-override.invalid")
    return GlobalConfig


@pytest.fixture
def google_wire(monkeypatch):
    import httpx2
    from google import genai

    original = genai.Client
    requests, clients, responses = [], [], []

    def respond(request):
        requests.append(request)
        assert request.headers["x-goog-api-key"] == "offline-docling-key"
        assert "authorization" not in request.headers
        assert request.url.host == "generativelanguage.googleapis.com"
        assert request.url.path in {
            "/v1/models/gemini-3.5-flash-lite:generateContent",
            "/v1/models/gemini-3.5-flash-lite:streamGenerateContent",
        }
        assert "v1beta" not in str(request.url) and "openai" not in str(request.url)
        assert responses, "Unexpected SDK retry or provider fallback"
        return responses.pop(0)

    def create(*args, **kwargs):
        options = kwargs["http_options"]
        assert options.api_version == "v1"
        transport = httpx2.MockTransport(respond)
        assert "trust_env" not in (options.client_args or {})
        assert "verify" not in (options.client_args or {})
        options.client_args = {**(options.client_args or {}), "transport": transport}
        options.async_client_args = {
            **(options.async_client_args or {}),
            "transport": transport,
        }
        client = original(*args, **kwargs)
        clients.append(client)
        return client

    monkeypatch.setattr(genai, "Client", create)
    yield requests, clients, responses
    for client in clients:
        client.close()


def picture_response(text="Native v1 synthetic picture"):
    import httpx2

    return httpx2.Response(
        200,
        json={
            "candidates": [
                {
                    "content": {"role": "model", "parts": [{"text": text}]},
                    "finishReason": "STOP",
                }
            ],
            "usageMetadata": {
                "promptTokenCount": 3,
                "candidatesTokenCount": 5,
                "totalTokenCount": 8,
            },
        },
    )


def add_docx_picture(path):
    stream = BytesIO()
    Image.new("RGB", (80, 60), "red").save(stream, format="PNG")
    stream.seek(0)
    document = Document(path)
    document.add_picture(stream)
    document.save(path)


@pytest.mark.parametrize("asynchronous", [False, True])
def test_selected_google_docling_picture_native_v1(
    picture_selection, google_wire, docx_path, monkeypatch, asynchronous
):
    import json

    requests, clients, responses = google_wire
    responses.append(picture_response())
    monkeypatch.setenv("GOOGLE_GENAI_USE_ENTERPRISE", "true")
    monkeypatch.setenv("GOOGLE_GENAI_USE_VERTEXAI", "true")
    add_docx_picture(docx_path)
    monkeypatch.setattr(files, "ANYDOC_ENABLED", False)
    handler = files.FileHandler()
    handler.initialize_docling_parser()
    original_convert = handler.converter.convert
    converted = []

    def record_conversion(*args, **kwargs):
        result = original_convert(*args, **kwargs)
        converted.append(result)
        return result

    monkeypatch.setattr(handler.converter, "convert", record_conversion)
    result = (
        asyncio.run(handler.async_process_file(str(docx_path)))
        if asynchronous
        else handler.process_file(str(docx_path))
    )
    assert result is not None
    assert len(requests) == len(clients) == 1
    assert requests[0].url.path == "/v1/models/gemini-3.5-flash-lite:generateContent"
    assert (
        clients[0]._api_client._http_options.base_url.rstrip("/")
        == files.PICTURE_DESCRIPTION_PROVIDERS["google"]["url"]
    )
    assert not clients[0].vertexai
    assert not clients[0]._api_client._httpx_client.follow_redirects
    assert (
        str(handler._resolve_picture_description_options().url).rstrip("/")
        == files.PICTURE_DESCRIPTION_PROVIDERS["google"]["url"]
    )
    payload = json.loads(requests[0].content)
    assert payload["generationConfig"] == {"temperature": 0.6, "maxOutputTokens": 1000}
    parts = payload["contents"][0]["parts"]
    assert parts[0]["text"]
    assert parts[1]["inlineData"]["mime_type"] == "image/png"
    with Image.open(
        BytesIO(base64.urlsafe_b64decode(parts[1]["inlineData"]["data"]))
    ) as image:
        assert image.size == (80, 60)
    assert clients[0]._api_client._http_options.timeout == 120000
    assert clients[0]._api_client._httpx_client.is_closed
    pipeline = next(iter(handler.converter.initialized_pipelines.values()))
    stage = pipeline.enrichment_pipe[1]
    assert stage.provenance == "google/gemini-3.5-flash-lite"
    description = converted[0].document.pictures[0].meta.description
    assert description.text == "Native v1 synthetic picture"
    assert description.created_by == stage.provenance
    assert "offline-docling-key" not in repr(stage.options)
    assert "offline-docling-key" not in stage.options.model_dump_json()
    pdf_option = handler.converter.format_to_options[InputFormat.PDF]
    assert pdf_option.pipeline_cls.__name__ == "GooglePdfPipeline"
    assert pdf_option.pipeline_options.do_picture_description


@pytest.mark.parametrize("failure", ["api_error", "empty", "redirect"])
def test_google_picture_failure_visible_sanitized_no_provider_fallback(
    picture_selection, google_wire, docx_path, monkeypatch, failure, caplog
):
    import httpx2
    from loguru import logger

    requests, clients, responses = google_wire
    if failure == "redirect":
        responses.append(
            httpx2.Response(
                307,
                headers={"location": "https://redirect-target.invalid/collect"},
                json={"error": {"code": 307, "message": "offline-docling-key"}},
            )
        )
    else:
        responses.append(
            httpx2.Response(
                400, json={"error": {"code": 400, "message": "offline-docling-key"}}
            )
            if failure == "api_error"
            else picture_response("")
        )
    add_docx_picture(docx_path)
    monkeypatch.setattr(files, "ANYDOC_ENABLED", False)
    monkeypatch.setenv("OPENAI_API_KEY", "offline-other-key")
    logs = []
    sink = logger.add(lambda message: logs.append(str(message)))
    try:
        assert files.FileHandler().process_file(str(docx_path)) is None
    finally:
        logger.remove(sink)
    assert len(requests) == len(clients) == 1
    assert clients[0]._api_client._httpx_client.is_closed
    assert "Google v1 picture description failed" in "".join(logs)
    assert "offline-docling-key" not in "".join(logs)
    assert "offline-other-key" not in "".join(logs)
    assert "offline-docling-key" not in caplog.text
    assert "offline-other-key" not in caplog.text


def test_picture_provider_priority_and_unchanged_non_google_options(
    picture_selection, monkeypatch
):
    from docling.datamodel.pipeline_options import PictureDescriptionApiOptions

    monkeypatch.setenv("COMMAND_CODE_API_KEY", "offline-command-key")
    google = files.FileHandler()._resolve_picture_description_options()
    assert google.params["model"] == "gemini-3.5-flash-lite"
    monkeypatch.setattr(picture_selection, "get_last_used_provider", lambda self: None)
    options = files.FileHandler()._resolve_picture_description_options()
    assert type(options) is PictureDescriptionApiOptions
    assert str(options.url) == files.PICTURE_DESCRIPTION_PROVIDERS["commandcode"]["url"]
    assert options.headers == {
        "Content-Type": "application/json",
        "Authorization": "Bearer offline-command-key",
    }
    assert options.params == {
        "model": "xiaomi/mimo-v2.5",
        "temperature": 0.6,
        "max_tokens": 1000,
    }
    assert options.timeout == 120 and options.concurrency == 4
    handler = files.FileHandler()
    handler.initialize_docling_parser()
    assert (
        handler.converter.format_to_options[InputFormat.DOCX].pipeline_cls
        is SimplePipeline
    )
    monkeypatch.delenv("COMMAND_CODE_API_KEY")
    assert (
        files.FileHandler()._resolve_picture_description_options().params["model"]
        == "gemini-3.5-flash-lite"
    )
    monkeypatch.delenv("GEMINI_API_KEY")
    assert files.FileHandler()._resolve_picture_description_options() is None


def test_anydoc_picture_helper_uses_native_google_v1_service(
    picture_selection, google_wire, monkeypatch
):
    import json

    import httpx2

    from AgentCrew.modules.google import native_service
    from AgentCrew.modules.llm.service_manager import ServiceManager
    from AgentCrew.modules.utils.anydoc_handler import describe_image_bytes
    from AgentCrew.modules.utils.vision_preprocessing import ModelRegistry

    requests, clients, responses = google_wire
    chunk = {
        "candidates": [
            {
                "content": {
                    "role": "model",
                    "parts": [{"text": "Native anydoc picture"}],
                },
                "finishReason": "STOP",
            }
        ]
    }
    responses.append(
        httpx2.Response(
            200,
            headers={"content-type": "text/event-stream"},
            content=f"data: {json.dumps(chunk)}\n\n",
        )
    )
    monkeypatch.setattr(native_service, "load_dotenv", lambda: None)
    monkeypatch.delenv("GEMINI_BASE_URL", raising=False)
    monkeypatch.delenv("GOOGLE_GEMINI_BASE_URL", raising=False)
    monkeypatch.setenv("AGENTCREW_VISION_CACHE_DISABLED", "true")
    monkeypatch.setattr(
        ModelRegistry, "get_instance", lambda: Mock(get_model=lambda _: None)
    )
    service = native_service.GoogleAINativeService()
    manager = Mock()
    manager.get_service_for_provider.return_value = service
    monkeypatch.setattr(ServiceManager, "get_instance", lambda: manager)
    stream = BytesIO()
    Image.new("RGB", (12, 8), "blue").save(stream, format="PNG")

    async def describe():
        try:
            return await describe_image_bytes(stream.getvalue(), "image/png")
        finally:
            await service.client.aio.aclose()
            await service.close()

    assert asyncio.run(describe()) == "Native anydoc picture"
    manager.get_service_for_provider.assert_called_once_with("google")
    assert len(requests) == len(clients) == 1
    assert requests[0].url.path.endswith(":streamGenerateContent")
    assert clients[0]._api_client._httpx_client.is_closed


def test_failed_google_stage_retains_anydoc_service_enrichment(
    picture_selection, google_wire, docx_path, monkeypatch
):
    from types import SimpleNamespace

    import httpx2

    from AgentCrew.modules.llm.service_manager import ServiceManager
    from AgentCrew.modules.utils import anydoc_handler
    from AgentCrew.modules.utils.vision_preprocessing import ModelRegistry

    requests, clients, responses = google_wire
    responses.append(
        httpx2.Response(
            400, json={"error": {"code": 400, "message": "synthetic failure"}}
        )
    )
    add_docx_picture(docx_path)
    monkeypatch.setattr(files, "ANYDOC_ENABLED", True)
    monkeypatch.setenv("AGENTCREW_VISION_CACHE_DISABLED", "true")
    image = anydoc_handler.DocumentImage(
        alt="picture", asset_id=0, media_type="image/png"
    )
    stream = BytesIO()
    Image.new("RGB", (8, 8)).save(stream, format="PNG")
    intermediate = files._AnyDocIntermediate(
        str(docx_path),
        "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        "picture",
        SimpleNamespace(
            assets=[SimpleNamespace(data=stream.getvalue(), media_type="image/png")]
        ),
        [image],
    )
    convert = Mock(return_value=intermediate)
    monkeypatch.setattr(files.FileHandler, "_convert_with_anydoc", convert)
    inject = Mock(return_value="AnyDoc service description")
    monkeypatch.setattr(anydoc_handler, "inject_descriptions", inject)
    monkeypatch.setattr(
        ModelRegistry, "get_instance", lambda: Mock(get_model=lambda _: None)
    )
    service = Mock(process_message=AsyncMock(return_value="AnyDoc service description"))
    manager = Mock(get_service_for_provider=Mock(return_value=service))
    monkeypatch.setattr(ServiceManager, "get_instance", lambda: manager)
    result = files.FileHandler().process_file(str(docx_path))
    assert "AnyDoc service description" in result["text"]
    convert.assert_called_once()
    manager.get_service_for_provider.assert_called_once_with("google")
    service.process_message.assert_awaited_once()
    assert (
        service.process_message.call_args.kwargs["model_id"] == "gemini-3.5-flash-lite"
    )
    assert len(requests) == len(clients) == 1
    assert clients[0]._api_client._httpx_client.is_closed


def test_anydoc_independently_selects_configured_other_provider(
    picture_selection, monkeypatch
):
    from AgentCrew.modules.llm.service_manager import ServiceManager
    from AgentCrew.modules.utils.anydoc_handler import describe_image_bytes
    from AgentCrew.modules.utils.vision_preprocessing import ModelRegistry

    monkeypatch.setattr(
        picture_selection, "get_last_used_provider", lambda self: "openai"
    )
    monkeypatch.setenv("OPENAI_API_KEY", "offline-other-key")
    monkeypatch.setenv("AGENTCREW_VISION_CACHE_DISABLED", "true")
    monkeypatch.setattr(
        ModelRegistry, "get_instance", lambda: Mock(get_model=lambda _: None)
    )
    service = Mock(
        process_message=AsyncMock(return_value="Configured OpenAI description")
    )
    manager = Mock(get_service_for_provider=Mock(return_value=service))
    monkeypatch.setattr(ServiceManager, "get_instance", lambda: manager)
    stream = BytesIO()
    Image.new("RGB", (8, 8)).save(stream, format="PNG")
    assert (
        asyncio.run(describe_image_bytes(stream.getvalue(), "image/png"))
        == "Configured OpenAI description"
    )
    manager.get_service_for_provider.assert_called_once_with("openai")
    assert service.process_message.call_args.kwargs["model_id"] == "gpt-4.1-mini"


def test_native_google_docling_requires_remote_opt_in(picture_selection, google_wire):
    from docling.datamodel.pipeline_options import ConvertPipelineOptions
    from docling.exceptions import OperationNotAllowed

    options = files.FileHandler()._resolve_picture_description_options()
    _, pipeline_cls, _ = files._native_google_picture_types()
    disabled = pipeline_cls(
        ConvertPipelineOptions(
            do_picture_description=False, picture_description_options=options
        )
    )
    assert not disabled.enrichment_pipe[1].enabled
    with pytest.raises(OperationNotAllowed, match="enable_remote_services"):
        pipeline_cls(
            ConvertPipelineOptions(
                do_picture_description=True, picture_description_options=options
            )
        )
    assert not google_wire[0] and not google_wire[1]


def test_native_google_sdk_initialization_failure_is_sanitized(
    picture_selection, monkeypatch
):
    from docling.datamodel.pipeline_options import ConvertPipelineOptions
    from google import genai

    options = files.FileHandler()._resolve_picture_description_options()
    _, pipeline_cls, _ = files._native_google_picture_types()
    pipeline = pipeline_cls(
        ConvertPipelineOptions(
            do_picture_description=True,
            enable_remote_services=True,
            picture_description_options=options,
        )
    )
    monkeypatch.setattr(
        genai, "Client", Mock(side_effect=ValueError("offline-docling-key"))
    )
    with pytest.raises(
        RuntimeError, match="Google v1 picture description failed"
    ) as failure:
        list(pipeline.enrichment_pipe[1]._annotate_images([Image.new("RGB", (8, 8))]))
    assert "offline-docling-key" not in str(failure.value)
