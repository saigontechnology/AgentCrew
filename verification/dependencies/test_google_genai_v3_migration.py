"""Offline Google 3.6.1 wire/schema checks, not live model availability checks."""

import base64
import importlib.metadata
import json
import socket
from io import BytesIO
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import httpx2
import numpy as np
import pytest
from google import genai
from google.genai import errors, types
from PIL import Image

from AgentCrew.modules.agents.base import MessageType
from AgentCrew.modules.agents.local_agent import LocalAgent
from AgentCrew.modules.agents.message_metadata import attach_stream_metadata
from AgentCrew.modules.google import native_service
from AgentCrew.modules.image_generation.providers.gemini_provider import (
    GeminiImageProvider,
)
from AgentCrew.modules.memory.google_genai_ef import GoogleGenAiEmbeddingFunction


@pytest.fixture(autouse=True)
def offline(monkeypatch, tmp_path):
    monkeypatch.setattr(native_service, "load_dotenv", lambda: None)
    monkeypatch.setenv("AGENTCREW_CONFIG_PATH", str(tmp_path / "config.json"))
    monkeypatch.setenv("GEMINI_API_KEY", "offline-google-key")
    monkeypatch.setenv("GOOGLE_GENAI_API_VERSION", "v1beta")
    monkeypatch.delenv("GEMINI_BASE_URL", raising=False)
    for name in (
        "GOOGLE_GENAI_USE_VERTEXAI",
        "GOOGLE_GENAI_USE_ENTERPRISE",
        "GOOGLE_API_KEY",
        "GOOGLE_GENAI_HTTP_CLIENT",
    ):
        monkeypatch.delenv(name, raising=False)
    guard = Mock(side_effect=AssertionError("Live network is forbidden"))
    monkeypatch.setattr(socket.socket, "connect", guard)
    monkeypatch.setattr(socket, "create_connection", guard)
    yield
    guard.assert_not_called()


@pytest.fixture
def clients(monkeypatch):
    original = genai.Client
    created = []
    requests = []
    responses = []

    def respond(request):
        requests.append(request)
        assert request.headers["x-goog-api-key"] == "offline-google-key"
        assert "/v1/" in request.url.path
        assert "v1beta" not in str(request.url)
        assert responses, "Unexpected SDK retry or fallback request"
        return responses.pop(0)

    def construct(*args, **kwargs):
        options = kwargs["http_options"]
        assert options.api_version == "v1"
        transport = httpx2.MockTransport(respond)
        options.client_args = {"transport": transport, "trust_env": False}
        options.async_client_args = {"transport": transport, "trust_env": False}
        client = original(*args, **kwargs)
        created.append(client)
        return client

    monkeypatch.setattr(genai, "Client", construct)
    yield requests, responses, created
    for client in created:
        client.close()


def sse(*chunks):
    return httpx2.Response(
        200,
        headers={"content-type": "text/event-stream"},
        content="".join(f"data: {json.dumps(chunk)}\n\n" for chunk in chunks),
    )


def configure_native(monkeypatch, service):
    monkeypatch.setattr(
        native_service.ModelRegistry,
        "get_model_capabilities",
        lambda _: ["tool_use", "thinking", "structured_output"],
    )
    monkeypatch.setattr(
        native_service.ModelRegistry, "get_model_sample_params", lambda _: None
    )
    service.temperature = 0.4
    service.system_prompt = "Offline system instruction"


def test_sdk_version_and_default_transport():
    assert importlib.metadata.version("google-genai") == "3.6.1"
    client = genai.Client(
        api_key="offline-google-key", http_options=types.HttpOptions(api_version="v1")
    )
    try:
        assert isinstance(client._api_client._httpx_client, httpx2.Client)
        assert client._api_client._httpx_client._trust_env is True
        assert client._api_client._http_options.api_version == "v1"
    finally:
        client.close()


@pytest.mark.parametrize("base_url", [None, "https://gateway.invalid/proxy"])
@pytest.mark.asyncio
async def test_native_wire_stream(monkeypatch, clients, base_url):
    requests, responses, _ = clients
    service = native_service.GoogleAINativeService(
        api_key="offline-google-key", base_url=base_url
    )
    configure_native(monkeypatch, service)
    service.register_tool(
        {
            "name": "lookup",
            "description": "Lookup",
            "parameters": {
                "type": "object",
                "properties": {"key": {"type": "string"}},
                "required": ["key"],
            },
        },
        lambda key: key,
    )
    responses.append(
        sse(
            {
                "candidates": [
                    {
                        "content": {
                            "role": "model",
                            "parts": [
                                {"thought": True, "text": "Plan"},
                                {"text": "Answer"},
                                {
                                    "functionCall": {
                                        "name": "lookup",
                                        "args": {"key": "value"},
                                    }
                                },
                            ],
                        },
                        "finishReason": "STOP",
                    }
                ],
                "usageMetadata": {
                    "promptTokenCount": 12,
                    "candidatesTokenCount": 4,
                    "cachedContentTokenCount": 3,
                },
            }
        )
    )
    stream = await service.stream_assistant_response(
        [{"role": "user", "content": "Hi"}]
    )
    async with stream:
        chunks = [chunk async for chunk in stream]
    assert len(chunks) == 1
    text, tools, usage, delta, thinking = service.process_stream_chunk(
        chunks[0], "", []
    )
    assert text == delta == "Answer"
    assert thinking == ("Plan", None)
    assert tools[0]["name"] == "lookup"
    assert tools[0]["input"] == {"key": "value"}
    assert (usage.input_tokens, usage.output_tokens, usage.cached_tokens) == (9, 4, 3)
    assert len(requests) == 1
    request = requests[0]
    assert (
        request.url.path
        == ("/proxy" if base_url else "")
        + "/v1/models/gemini-3.6-flash:streamGenerateContent"
    )
    assert request.url.host == (
        "gateway.invalid" if base_url else "generativelanguage.googleapis.com"
    )
    body = json.loads(request.content)
    assert body["contents"] == [{"role": "user", "parts": [{"text": "Hi"}]}]
    assert body["generationConfig"]["thinkingConfig"] == {
        "include_thoughts": True,
        "thinking_level": "HIGH",
    }
    assert body["tools"][0]["functionDeclarations"][0]["name"] == "lookup"
    assert body["systemInstruction"]["parts"][0]["text"] == service.system_prompt
    await service.client.aio.aclose()


@pytest.mark.parametrize("status", [400, 404])
@pytest.mark.asyncio
async def test_native_v1_errors_are_not_empty_success(monkeypatch, clients, status):
    requests, responses, _ = clients
    service = native_service.GoogleAINativeService(api_key="offline-google-key")
    configure_native(monkeypatch, service)
    responses.append(
        httpx2.Response(
            status,
            json={
                "error": {
                    "code": status,
                    "status": "INVALID_ARGUMENT" if status == 400 else "NOT_FOUND",
                    "message": "requested model or feature is unsupported on v1",
                }
            },
        )
    )
    with pytest.raises(errors.ClientError, match="unsupported on v1"):
        stream = await service.stream_assistant_response(
            [{"role": "user", "content": "Hi"}]
        )
        async with stream:
            async for _ in stream:
                pytest.fail("Error response must not produce a chunk")
    assert len(requests) == 1
    assert "gemini-3.6-flash" in str(requests[0].url)
    await service.client.aio.aclose()


@pytest.mark.asyncio
async def test_stream_adapter_propagates_error_after_text():
    async def failing_stream():
        yield "partial"
        raise errors.ClientError(400, {"error": {"message": "unsupported v1 feature"}})

    adapter = native_service.GoogleStreamAdapter(failing_stream())
    assert await anext(adapter) == "partial"
    with pytest.raises(errors.ClientError, match="unsupported v1 feature"):
        await anext(adapter)


@pytest.mark.asyncio
async def test_native_thinking_history_and_json_request(monkeypatch, clients):
    requests, responses, _ = clients
    service = native_service.GoogleAINativeService(api_key="offline-google-key")
    configure_native(monkeypatch, service)
    service.structured_output = {
        "type": "object",
        "properties": {"answer": {"type": "string"}},
    }
    responses.append(
        sse(
            {
                "candidates": [
                    {"content": {"parts": [{"text": "{}"}]}, "finishReason": "STOP"}
                ]
            }
        )
    )
    stream = await service.stream_assistant_response(
        [
            {
                "role": "assistant",
                "content": [{"type": "thinking", "thinking": "Plan"}],
            },
            {"role": "user", "content": "Continue"},
        ]
    )
    assert len([chunk async for chunk in stream]) == 1
    body = json.loads(requests[0].content)
    assert body["contents"][0]["parts"][0] == {"thought": True, "text": "Plan"}
    assert body["generationConfig"]["responseMimeType"] == "application/json"
    assert body["generationConfig"]["responseJsonSchema"] == service.structured_output
    assert "tools" not in body
    await service.client.aio.aclose()


@pytest.mark.parametrize(
    "model", ["gemini-3.6-flash", "gemini-3.8-flash", "gemini-4-neon"]
)
@pytest.mark.asyncio
async def test_process_message_request_fields(monkeypatch, clients, model):
    requests, responses, _ = clients
    service = native_service.GoogleAINativeService(api_key="offline-google-key")
    monkeypatch.setattr(service, "calculate_cost", lambda *_: 0)
    responses.append(
        sse(
            {
                "candidates": [
                    {"content": {"parts": [{"text": "Answer"}]}, "finishReason": "STOP"}
                ]
            }
        )
    )
    assert await service.process_message("Hi", model_id=model) == "Answer"
    body = json.loads(requests[0].content)
    expected = (
        {"thinking_level": "MINIMAL"}
        if model == "gemini-3.6-flash"
        else {"thinking_level": "LOW"}
    )
    assert body["generationConfig"]["thinkingConfig"] == expected
    assert all(
        key not in body["generationConfig"] for key in ("temperature", "topP", "topK")
    )
    assert f"/models/{model}:" in requests[0].url.path
    await service.client.aio.aclose()


@pytest.mark.parametrize("model,dimension", [("gemini-embedding-001", 3072)])
def test_embedding_wire_dimensions_and_output(clients, model, dimension):
    requests, responses, _ = clients
    embedding = GoogleGenAiEmbeddingFunction(
        api_key="offline-google-key", model_name=model
    )
    responses.extend(
        [
            httpx2.Response(200, json={"embeddings": [{"values": [0.25] * dimension}]})
            for _ in range(2)
        ]
    )
    output = embedding(["first", "second"])
    assert len(output) == 2
    assert all(
        vector.shape == (dimension,) and vector.dtype == np.float32 for vector in output
    )
    assert output[0][0] == np.float32(0.25)
    assert embedding.get_config() == {
        "model_name": "gemini-embedding-001",
        "task_type": "RETRIEVAL_DOCUMENT",
        "api_key_env_var": "CHROMA_GOOGLE_GENAI_API_KEY",
    }
    assert len(requests) == 2
    for request in requests:
        assert (
            request.url.path
            == f"/v1/models/{model.removeprefix('models/')}:batchEmbedContents"
        )
        body = json.loads(request.content)
        assert body["requests"][0]["taskType"] == "RETRIEVAL_DOCUMENT"
    with pytest.raises(ValueError, match="only supports text"):
        embedding([b"not text"])


def test_embedding_model_error_no_substitution(clients):
    requests, responses, _ = clients
    embedding = GoogleGenAiEmbeddingFunction(
        api_key="offline-google-key", model_name="configured-unavailable-model"
    )
    responses.append(
        httpx2.Response(
            404,
            json={
                "error": {
                    "code": 404,
                    "message": "configured model not available on v1",
                }
            },
        )
    )
    with pytest.raises(errors.ClientError, match="not available on v1"):
        embedding(["document"])
    assert len(requests) == 1
    assert "configured-unavailable-model" in requests[0].url.path


@pytest.mark.parametrize("model", ["models/embedding-001", "embedding-001"])
@pytest.mark.parametrize("task_type", ["RETRIEVAL_DOCUMENT", None, ""])
def test_legacy_embedding_retirement_is_explicit(clients, model, task_type):
    requests, _, _ = clients
    embedding = GoogleGenAiEmbeddingFunction(
        api_key="offline-google-key", model_name=model, task_type=task_type
    )
    with pytest.raises(ValueError, match="retired on 2025-10-30.*re-embed"):
        embedding(["document"])
    assert requests == []
    assert embedding.model_name == model
    assert embedding.task_type == task_type
    with pytest.raises(ValueError, match="Expected Embeddings to be non-empty"):
        embedding([])


@pytest.mark.parametrize("consumer", ["native", "image", "embedding"])
@pytest.mark.asyncio
async def test_sdk_base_url_preserved_for_every_consumer(
    monkeypatch, clients, consumer
):
    _, _, created = clients
    monkeypatch.setenv("GOOGLE_GEMINI_BASE_URL", "https://sdk-gateway.invalid/custom")
    if consumer == "native":
        native_service.GoogleAINativeService()
    elif consumer == "image":
        GeminiImageProvider()
    else:
        GoogleGenAiEmbeddingFunction(api_key="offline-google-key")
    options = created[0]._api_client._http_options
    assert options.api_version == "v1"
    assert options.base_url == "https://sdk-gateway.invalid/custom"
    await created[0].aio.aclose()


@pytest.mark.asyncio
async def test_native_app_base_url_precedes_sdk_environment(monkeypatch, clients):
    _, _, created = clients
    monkeypatch.setenv("GOOGLE_GEMINI_BASE_URL", "https://sdk-gateway.invalid")
    monkeypatch.setenv("GEMINI_BASE_URL", "https://app-gateway.invalid")
    native_service.GoogleAINativeService()
    assert (
        created[0]._api_client._http_options.base_url == "https://app-gateway.invalid"
    )
    await created[0].aio.aclose()


@pytest.mark.asyncio
async def test_stream_adapter_transport_failure_and_normal_exhaustion():
    async def normal():
        yield "text"

    adapter = native_service.GoogleStreamAdapter(normal())
    assert [chunk async for chunk in adapter] == ["text"]

    async def broken():
        raise httpx2.ReadError("offline connection interrupted")
        yield

    with pytest.raises(httpx2.ReadError, match="connection interrupted"):
        await anext(native_service.GoogleStreamAdapter(broken()))


@pytest.mark.parametrize(
    "source_format,mode,declared_mime",
    [
        ("PNG", "RGB", "image/png"),
        ("JPEG", "RGB", "image/jpeg"),
        ("PNG", "RGBA", "image/png"),
        ("PNG", "RGBA", None),
        ("WEBP", "RGBA", "image/webp"),
    ],
)
@pytest.mark.asyncio
async def test_image_production_webp(
    clients, tmp_path, source_format, mode, declared_mime
):
    requests, responses, _ = clients
    provider = GeminiImageProvider()
    image = Image.new(
        mode, (9, 7), (10, 20, 30, 64) if mode == "RGBA" else (10, 20, 30)
    )
    source = BytesIO()
    image.save(
        source,
        format=source_format,
        **({"lossless": True} if source_format == "WEBP" else {}),
    )
    reference = tmp_path / "reference.png"
    Image.new("RGB", (2, 2)).save(reference)
    inline = {"data": base64.b64encode(source.getvalue()).decode()}
    if declared_mime:
        inline["mimeType"] = declared_mime
    responses.append(
        httpx2.Response(
            200,
            json={
                "candidates": [
                    {
                        "content": {
                            "parts": [{"text": "Generated"}, {"inlineData": inline}]
                        }
                    }
                ]
            },
        )
    )
    result = await provider.generate("Draw", reference_images=[str(reference)])
    assert result.mime_type == "image/webp"
    assert result.provider == "gemini"
    assert result.model == "gemini-3.1-flash-image"
    with Image.open(BytesIO(result.image_data)) as decoded:
        assert decoded.format == "WEBP"
        assert decoded.size == (9, 7)
        if mode == "RGBA":
            assert decoded.getpixel((0, 0))[3] == 64
    assert len(requests) == 1
    assert requests[0].url.path == "/v1/models/gemini-3.1-flash-image:generateContent"
    body = json.loads(requests[0].content)
    assert body["generationConfig"] == {"responseModalities": ["TEXT", "IMAGE"]}
    assert body["contents"][0]["parts"][0]["inlineData"]["mime_type"] == "image/png"
    await provider._client.aio.aclose()


@pytest.mark.parametrize("invalid", [False, True])
@pytest.mark.asyncio
async def test_image_rejects_mismatched_mime_or_invalid_bytes(clients, invalid):
    requests, responses, _ = clients
    provider = GeminiImageProvider()
    source = BytesIO()
    Image.new("RGB", (2, 2)).save(source, format="PNG")
    responses.append(
        httpx2.Response(
            200,
            json={
                "candidates": [
                    {
                        "content": {
                            "parts": [
                                {
                                    "inlineData": {
                                        "mimeType": "image/jpeg",
                                        "data": base64.b64encode(
                                            b"not an image"
                                            if invalid
                                            else source.getvalue()
                                        ).decode(),
                                    }
                                }
                            ]
                        }
                    }
                ]
            },
        )
    )
    with pytest.raises(
        ValueError, match="invalid image bytes" if invalid else "MIME mismatch"
    ):
        await provider.generate("Draw")
    assert len(requests) == 1
    await provider._client.aio.aclose()


@pytest.mark.parametrize("with_ids", [True, False])
@pytest.mark.asyncio
async def test_signed_parallel_tools_through_actual_message_builders(
    monkeypatch, clients, with_ids
):
    requests, responses, _ = clients
    service = native_service.GoogleAINativeService(api_key="offline-google-key")
    configure_native(monkeypatch, service)
    signature = base64.b64encode(b"original-signature\x00\xff").decode()
    parts = [
        {"text": "Looking up"},
        {
            "functionCall": {"name": "lookup", "args": {"key": "A"}},
            "thoughtSignature": signature,
        },
        {"functionCall": {"name": "lookup", "args": {"key": "B"}}},
    ]
    if with_ids:
        parts[1]["functionCall"]["id"] = "call-A"
        parts[2]["functionCall"]["id"] = "call-B"
    responses.append(
        sse(
            {
                "candidates": [
                    {
                        "content": {"role": "model", "parts": parts},
                        "finishReason": "STOP",
                    }
                ]
            }
        )
    )
    agent = LocalAgent("Offline", "Offline checks", service, {}, [])
    agent.pre_process_message = AsyncMock(side_effect=lambda messages: messages)
    stream = agent.process_messages([{"role": "user", "content": "Look up both"}])
    received = [item async for item in stream]
    tool_uses = agent.tool_uses
    assert len(tool_uses) == 2
    assert tool_uses[0]["id"] != tool_uses[1]["id"]
    assistant = stream.format_assistant_message(received[-1][0], tool_uses=tool_uses)
    history = [
        {"role": "user", "content": "Look up both"},
        assistant,
        agent.format_message(
            MessageType.ToolResult,
            {"tool_use": tool_uses[0], "tool_result": {"value": 42}},
        ),
        agent.format_message(
            MessageType.ToolResult,
            {
                "tool_use": tool_uses[1],
                "tool_result": "failed locally",
                "is_error": True,
            },
        ),
    ]
    history = json.loads(json.dumps(history))
    responses.append(
        sse(
            {
                "candidates": [
                    {"content": {"parts": [{"text": "Done"}]}, "finishReason": "STOP"}
                ]
            }
        )
    )
    second = agent.process_messages(history)
    assert len([chunk async for chunk in second]) == 1
    body = json.loads(requests[1].content)
    assert body["contents"][1] == {"role": "model", "parts": parts}
    results = body["contents"][2]["parts"]
    expected = [
        {"functionResponse": {"name": "lookup", "response": {"output": {"value": 42}}}},
        {
            "functionResponse": {
                "name": "lookup",
                "response": {"error": "ERROR: failed locally"},
            }
        },
    ]
    if with_ids:
        expected[0]["functionResponse"]["id"] = "call-A"
        expected[1]["functionResponse"]["id"] = "call-B"
    assert results == expected
    await service.client.aio.aclose()


@pytest.mark.asyncio
async def test_unsigned_current_tool_history_is_actionable(monkeypatch, clients):
    requests, _, _ = clients
    service = native_service.GoogleAINativeService(api_key="offline-google-key")
    configure_native(monkeypatch, service)
    with pytest.raises(
        ValueError, match="Start a new conversation or restore signed Google history"
    ):
        await service.stream_assistant_response(
            [
                {"role": "user", "content": "Resume"},
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [{"id": "old", "name": "lookup", "arguments": {}}],
                },
                {"role": "tool", "tool_call_id": "old", "content": "old result"},
            ]
        )
    assert requests == []
    await service.client.aio.aclose()


@pytest.mark.parametrize(
    "model,minimum",
    [
        ("gemini-3.6-flash", "MINIMAL"),
        ("gemini-3.5-flash-lite", "MINIMAL"),
        ("gemini-3.8-flash", "LOW"),
        ("gemini-4-carbon", "LOW"),
        ("gemini-4-argon", "LOW"),
        ("gemini-4-hydrogen", "LOW"),
        ("gemini-4-neon", "LOW"),
        ("gemma-4-31b-it", "MINIMAL"),
    ],
)
@pytest.mark.asyncio
async def test_thinking_levels_and_sampling_overrides(
    monkeypatch, clients, model, minimum
):
    requests, responses, _ = clients
    service = native_service.GoogleAINativeService(api_key="offline-google-key")
    configure_native(monkeypatch, service)
    service.model = model
    assert service.set_think("0") is False
    assert service.thinking_enabled is True
    assert service.reasoning_effort == minimum
    if model in {
        "gemini-3.8-flash",
        "gemini-4-carbon",
        "gemini-4-argon",
        "gemini-4-hydrogen",
        "gemini-4-neon",
    }:
        with pytest.raises(ValueError, match="Unsupported thinking level"):
            service.set_think("minimal")
    if model.startswith("gemma"):
        with pytest.raises(ValueError, match="Unsupported thinking level"):
            service.set_think("low")
    monkeypatch.setattr(
        native_service.ModelRegistry,
        "get_model_sample_params",
        lambda _: SimpleNamespace(
            temperature=0.7,
            top_p=0.8,
            top_k=12,
            frequency_penalty=None,
            presence_penalty=None,
        ),
    )
    responses.append(
        sse(
            {
                "candidates": [
                    {"content": {"parts": [{"text": "OK"}]}, "finishReason": "STOP"}
                ]
            }
        )
    )
    result = await service.stream_assistant_response(
        [{"role": "user", "content": "Hi"}]
    )
    assert len([chunk async for chunk in result]) == 1
    config = json.loads(requests[0].content)["generationConfig"]
    assert config["thinkingConfig"]["thinking_level"] == minimum
    for key in ("temperature", "topP", "topK"):
        assert (key not in config) == service._omit_sampling(model)
    await service.client.aio.aclose()


@pytest.mark.parametrize(
    "model", ["gemini-2.5-flash", "custom-experimental", "gemma-4-31b-it"]
)
@pytest.mark.asyncio
async def test_process_message_preserves_other_model_sampling(
    monkeypatch, clients, model
):
    requests, responses, _ = clients
    service = native_service.GoogleAINativeService(api_key="offline-google-key")
    monkeypatch.setattr(service, "calculate_cost", lambda *_: 0)
    responses.append(
        sse(
            {
                "candidates": [
                    {"content": {"parts": [{"text": "OK"}]}, "finishReason": "STOP"}
                ]
            }
        )
    )
    assert await service.process_message("Hi", temperature=0.2, model_id=model) == "OK"
    assert json.loads(requests[0].content)["generationConfig"]["temperature"] == 0.2
    await service.client.aio.aclose()


def test_embedding_2_task_type_no_fallback(clients):
    requests, _, _ = clients
    embedding = GoogleGenAiEmbeddingFunction(
        api_key="offline-google-key", model_name="gemini-embedding-2"
    )
    with pytest.raises(ValueError, match="does not support task_type.*No fallback"):
        embedding(["document"])
    assert requests == []


@pytest.mark.asyncio
async def test_sequential_signed_steps_empty_text_signature_and_state_isolation(
    monkeypatch, clients
):
    requests, responses, _ = clients
    service = native_service.GoogleAINativeService(api_key="offline-google-key")
    configure_native(monkeypatch, service)
    agent = LocalAgent("Offline", "Offline", service, {}, [])
    agent.pre_process_message = AsyncMock(side_effect=lambda messages: messages)
    history = [{"role": "user", "content": "Two steps"}]
    originals = []
    for step in (1, 2):
        signature = base64.b64encode(f"step-{step}".encode()).decode()
        parts = [
            {
                "functionCall": {
                    "name": "lookup",
                    "id": f"call-{step}",
                    "args": {"step": step},
                },
                "thoughtSignature": signature,
            }
        ]
        originals.append(parts)
        responses.append(
            sse({"candidates": [{"content": {"parts": parts}, "finishReason": "STOP"}]})
        )
        stream = agent.process_messages(history)
        received = [item async for item in stream]
        history.append(
            stream.format_assistant_message(received[-1][0], tool_uses=agent.tool_uses)
        )
        history.append(
            agent.format_message(
                MessageType.ToolResult,
                {"tool_use": agent.tool_uses[0], "tool_result": f"result-{step}"},
            )
        )
        history = json.loads(json.dumps(history))
    final_parts = [
        {"text": "Done"},
        {"text": "", "thoughtSignature": base64.b64encode(b"final").decode()},
    ]
    responses.append(
        sse(
            *[
                {
                    "candidates": [
                        {
                            "content": {"parts": [part]},
                            **({"finishReason": "STOP"} if i else {}),
                        }
                    ]
                }
                for i, part in enumerate(final_parts)
            ]
        )
    )
    final = agent.process_messages(history)
    text = [item async for item in final][-1][0]
    history.append(final.format_assistant_message(text))
    third = json.loads(requests[2].content)["contents"]
    assert third[1]["parts"] == originals[0]
    assert third[3]["parts"] == originals[1]
    responses.append(
        sse(
            {
                "candidates": [
                    {
                        "content": {"parts": [{"text": "Continued"}]},
                        "finishReason": "STOP",
                    }
                ]
            }
        )
    )
    continuation = agent.process_messages(
        json.loads(json.dumps(history)) + [{"role": "user", "content": "Continue"}]
    )
    assert len([item async for item in continuation]) == 1
    assert json.loads(requests[3].content)["contents"][5]["parts"] == final_parts
    first_state, second_state = (
        service.create_stream_state(),
        service.create_stream_state(),
    )
    chunk = types.GenerateContentResponse.model_validate(
        {"candidates": [{"content": {"parts": originals[0]}}]}
    )
    service.process_stream_chunk(chunk, "", [], first_state)
    assert second_state["google_genai"]["parts"] == []
    saved = {"role": "assistant", "content": ""}
    attach_stream_metadata(saved, first_state)
    first_state["google_genai"]["parts"].clear()
    assert saved["_metadata"]["provider_state"]["google_genai"]["parts"]
    await service.client.aio.aclose()


def test_google_metadata_does_not_change_other_provider_state():
    message = {"role": "assistant", "content": "unchanged"}
    attach_stream_metadata(message, None)
    attach_stream_metadata(message, {"unrelated": True})
    assert message == {"role": "assistant", "content": "unchanged"}
    attach_stream_metadata(
        message,
        {
            "provider": "openai",
            "model": "existing",
            "reasoning_items": [{"type": "reasoning", "id": "existing"}],
        },
    )
    assert message["_metadata"]["provider_state"] == {
        "openai_responses": {
            "provider": "openai",
            "model": "existing",
            "output_items": [{"type": "reasoning", "id": "existing"}],
        }
    }


def test_older_unsigned_history_and_shrunk_metadata_are_not_resurrected(
    monkeypatch, clients
):
    service = native_service.GoogleAINativeService(api_key="offline-google-key")
    old = {
        "role": "assistant",
        "content": "Earlier",
        "tool_calls": [{"id": "old", "name": "lookup", "arguments": {}}],
    }
    history = [
        old,
        {"role": "tool", "tool_call_id": "old", "content": "old output"},
        {"role": "user", "content": "New turn"},
    ]
    warnings = []
    monkeypatch.setattr(native_service.logger, "warning", warnings.append)
    converted = service._convert_internal_format(history)
    assert any("If v1 rejects" in warning for warning in warnings)
    assert converted[0].parts[-1].function_call.id == "old"
    assert converted[1].parts[0].function_response.id == "old"
    old.pop("tool_calls")
    attach_stream_metadata(
        old,
        {
            "google_genai": {
                "model": service.model,
                "parts": [
                    {"function_call": {"id": "old", "name": "lookup", "args": {}}}
                ],
            }
        },
    )
    converted = service._convert_internal_format([old, history[-1]])
    assert all(not part.function_call for part in converted[0].parts)


@pytest.mark.parametrize("model", ["gemini-2.5-flash", "custom-experimental"])
@pytest.mark.asyncio
async def test_stream_preserves_older_and_unknown_sampling(monkeypatch, clients, model):
    requests, responses, _ = clients
    service = native_service.GoogleAINativeService(api_key="offline-google-key")
    configure_native(monkeypatch, service)
    service.model = model
    service.thinking_enabled = False
    monkeypatch.setattr(
        native_service.ModelRegistry,
        "get_model_sample_params",
        lambda _: SimpleNamespace(
            temperature=0.7,
            top_p=0.8,
            top_k=12,
            frequency_penalty=None,
            presence_penalty=None,
        ),
    )
    responses.append(
        sse(
            {
                "candidates": [
                    {"content": {"parts": [{"text": "OK"}]}, "finishReason": "STOP"}
                ]
            }
        )
    )
    stream = await service.stream_assistant_response(
        [{"role": "user", "content": "Hi"}]
    )
    assert len([chunk async for chunk in stream]) == 1
    config = json.loads(requests[0].content)["generationConfig"]
    assert (config["temperature"], config["topP"], config["topK"]) == (0.7, 0.8, 12)
    await service.client.aio.aclose()


@pytest.fixture
def request_hooks(monkeypatch):
    from AgentCrew.modules.events.hooks import Hook, HookPoints, HookRegistry

    monkeypatch.setattr(HookRegistry, "_instance", None)
    registry = HookRegistry.get_instance()

    def install(handler):
        registry.register(Hook(HookPoints.AGENT_PROCESS, "before", handler))

    return install


@pytest.mark.asyncio
async def test_hook_selected_models_remain_bound_during_interleaved_signed_streams(
    monkeypatch, clients, request_hooks
):
    requests, responses, _ = clients
    service = native_service.GoogleAINativeService(api_key="offline-google-key")
    configure_native(monkeypatch, service)
    selected = {"A": "gemini-4-carbon", "B": "gemini-4-neon"}
    request_hooks(
        lambda ctx: {**ctx, "model_id": selected[ctx["messages"][0]["content"]]}
    )
    agent = LocalAgent("Offline", "Offline", service, {}, [])
    agent.pre_process_message = AsyncMock(side_effect=lambda messages: messages)
    streams, calls, original_parts = {}, {}, {}
    for label, model in selected.items():
        parts = [
            {"text": f"answer-{label}"},
            {
                "functionCall": {
                    "name": "lookup",
                    "id": f"call-{label}",
                    "args": {"key": label},
                },
                "thoughtSignature": base64.b64encode(
                    f"signature-{label}".encode()
                ).decode(),
            },
        ]
        original_parts[label] = parts
        responses.append(
            sse(
                *[
                    {
                        "candidates": [
                            {
                                "content": {"parts": [part]},
                                **({"finishReason": "STOP"} if i else {}),
                            }
                        ]
                    }
                    for i, part in enumerate(parts)
                ]
            )
        )
        streams[label] = agent.process_messages(
            [{"role": "user", "content": label}],
            callback=lambda tools, usage, label=label: calls.update({label: tools}),
        )
        assert (await anext(streams[label]))[0] == f"answer-{label}"
        assert streams[label]._stream_state["google_genai"]["model"] == model
        assert f"/models/{model}:" in requests[-1].url.path
    assert service.model == selected["B"]
    states = [streams[label]._stream_state["google_genai"] for label in selected]
    assert states[0] is not states[1] and states[0]["parts"] is not states[1]["parts"]
    histories = {}
    for label, model in selected.items():
        assert len([item async for item in streams[label]]) == 1
        assistant = streams[label].format_assistant_message(
            f"answer-{label}", tool_uses=calls[label]
        )
        state = assistant["_metadata"]["provider_state"]["google_genai"]
        assert state["model"] == model
        assert [part.get("text") for part in state["parts"] if "text" in part] == [
            f"answer-{label}"
        ]
        histories[label] = json.loads(
            json.dumps(
                [
                    {"role": "user", "content": label},
                    assistant,
                    agent.format_message(
                        MessageType.ToolResult,
                        {"tool_use": calls[label][0], "tool_result": "OK"},
                    ),
                ]
            )
        )
    for label, model in selected.items():
        responses.append(
            sse(
                {
                    "candidates": [
                        {
                            "content": {"parts": [{"text": "Done"}]},
                            "finishReason": "STOP",
                        }
                    ]
                }
            )
        )
        assert (
            len([item async for item in agent.process_messages(histories[label])]) == 1
        )
        assert f"/models/{model}:" in requests[-1].url.path
        assert (
            json.loads(requests[-1].content)["contents"][1]["parts"]
            == original_parts[label]
        )
    streams["A"]._stream_state["google_genai"]["parts"].clear()
    assert histories["A"][1]["_metadata"]["provider_state"]["google_genai"]["parts"]
    assert streams["B"]._stream_state["google_genai"]["parts"]
    await service.client.aio.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize("provider", ["responses", "stateless"])
async def test_shared_post_hook_state_binding_preserves_other_providers(
    request_hooks, provider
):
    from AgentCrew.modules.llm.token_usage import TokenUsage
    from AgentCrew.modules.openai.response_service import OpenAIResponseService

    request_hooks(lambda ctx: {**ctx, "model_id": "hook-selected"})
    if provider == "responses":
        service = object.__new__(OpenAIResponseService)
        service._provider_name = "openai"
        item = SimpleNamespace(
            type="reasoning",
            id="opaque-item",
            encrypted_content="opaque-test-payload",
            model_dump=lambda **_: {
                "type": "reasoning",
                "id": "opaque-item",
                "encrypted_content": "opaque-test-payload",
            },
        )
        event = SimpleNamespace(type="response.output_item.done", item=item)
    else:
        service = SimpleNamespace(_provider_name="stateless")
        event = "answer"
        service.process_stream_chunk = Mock(
            return_value=("answer", [], TokenUsage(), "answer", None)
        )
    service.model = "original"
    request_models = []

    async def generate(messages, **kwargs):
        request_models.append(service.model)

        async def chunks():
            yield event

        return native_service.GoogleStreamAdapter(chunks())

    service.stream_assistant_response = generate
    agent = LocalAgent("Offline", "Offline", service, {}, [])
    agent.pre_process_message = AsyncMock(side_effect=lambda messages: messages)
    stream = agent.process_messages([{"role": "user", "content": "Hi"}])
    assert len([item async for item in stream]) == 1
    assert request_models == ["hook-selected"]
    assert service.model == "original"
    saved = stream.format_assistant_message("answer")
    if provider == "responses":
        state = saved["_metadata"]["provider_state"]["openai_responses"]
        assert state["model"] == "hook-selected"
        assert state["output_items"][0]["encrypted_content"] == "opaque-test-payload"
        other = service.create_stream_state()
        assert other["reasoning_items"] == []
        assert other["reasoning_items"] is not stream._stream_state["reasoning_items"]
    else:
        assert "_metadata" not in saved
        assert len(service.process_stream_chunk.call_args.args) == 3


@pytest.mark.parametrize(
    "namespaces",
    [
        ("google_genai",),
        ("openai_responses",),
        ("google_genai", "openai_responses"),
        (),
    ],
)
def test_debug_copy_redacts_captured_parts_without_mutating_replay(namespaces):
    from AgentCrew.modules.agents.message_metadata import (
        redact_message_for_debug,
        safe_reasoning_diagnostics,
    )

    google_parts = [
        {
            "thought": True,
            "text": "private-thought",
            "thought_signature": "private-signature",
        },
        {
            "function_call": {
                "name": "private-tool",
                "args": {"key": "private-argument"},
            }
        },
        {"inline_data": {"mime_type": "image/png", "data": "private-inline-bytes"}},
    ]
    providers = {
        "google_genai": {"model": "gemini-4-carbon", "parts": google_parts},
        "openai_responses": {
            "provider": "openai",
            "model": "model",
            "output_items": [
                {
                    "type": "reasoning",
                    "id": "rs1",
                    "encrypted_content": "private-encrypted",
                },
            ],
        },
    }
    message = {
        "role": "assistant",
        "content": "canonical visible content",
        "_metadata": {
            "version": 1,
            "provider_state": {name: providers[name] for name in namespaces},
        },
    }
    before = json.dumps(message)
    redacted = redact_message_for_debug(message)
    diagnostics = safe_reasoning_diagnostics(message)
    assert json.dumps(message) == before
    assert "private-" not in json.dumps(redacted)
    assert "private-" not in json.dumps(diagnostics)
    assert redacted["content"] == message["content"]
    if "google_genai" in namespaces:
        assert (
            redacted["_metadata"]["provider_state"]["google_genai"]["parts"]
            == "<redacted>"
        )
        assert (
            message["_metadata"]["provider_state"]["google_genai"]["parts"]
            == google_parts
        )
    redacted["_metadata"]["provider_state"].clear()
    assert json.dumps(message) == before


@pytest.mark.parametrize(
    "size",
    [
        (0, 1),
        (1, 0),
        (-1, 1),
        (1, -1),
        (8193, 1),
        (1, 8193),
        (4096, 4097),
        (8192, 2049),
    ],
)
def test_image_budget_rejects_dimensions_before_load_or_encode(monkeypatch, size):
    from AgentCrew.modules.image_generation.providers import gemini_provider

    monkeypatch.setitem(Image.MIME, "PNG", "image/png")
    image = Mock(format="PNG", size=size)
    image.__enter__ = Mock(return_value=image)
    image.__exit__ = Mock(return_value=False)
    opened = Mock(return_value=image)
    monkeypatch.setattr(Image, "open", opened)
    with pytest.raises(ValueError, match="^Gemini image exceeds decoded pixel budget$"):
        gemini_provider._encode_webp(b"header", "image/png")
    assert opened.call_args.kwargs["formats"] == ("PNG", "JPEG", "WEBP")
    image.load.assert_not_called()
    image.convert.assert_not_called()


@pytest.mark.parametrize("size", [(8192, 1), (1, 8192), (8192, 2048), (4096, 4096)])
def test_image_budget_accepts_exact_dimension_and_pixel_boundaries(monkeypatch, size):
    from AgentCrew.modules.image_generation.providers import gemini_provider

    monkeypatch.setitem(Image.MIME, "PNG", "image/png")
    image = Mock(format="PNG", size=size, info={})
    image.getbands.return_value = ("R", "G", "B")
    image.__enter__ = Mock(return_value=image)
    image.__exit__ = Mock(return_value=False)
    monkeypatch.setattr(Image, "open", Mock(return_value=image))
    gemini_provider._encode_webp(b"header", "image/png")
    image.load.assert_called_once()
    image.convert.return_value.save.assert_called_once()
    assert gemini_provider.MAX_IMAGE_DIMENSION == 8192
    assert gemini_provider.MAX_IMAGE_PIXELS == 16_777_216


@pytest.mark.parametrize("excess", [0, 1])
def test_image_compressed_budget_checked_before_open(monkeypatch, excess):
    from AgentCrew.modules.image_generation.providers import gemini_provider

    opened = Mock(side_effect=ValueError("open reached"))
    monkeypatch.setattr(Image, "open", opened)
    assert gemini_provider.MAX_IMAGE_COMPRESSED_BYTES == 32 * 1024 * 1024
    data = b"x" * (gemini_provider.MAX_IMAGE_COMPRESSED_BYTES + excess)
    with pytest.raises(
        ValueError, match="compressed byte budget" if excess else "open reached"
    ):
        gemini_provider._encode_webp(data, "image/png")
    assert opened.call_count == (0 if excess else 1)


@pytest.mark.parametrize("source_format", ["BMP", "GIF", "TIFF"])
def test_image_rejects_unexpected_decoders_before_load(monkeypatch, source_format):
    from AgentCrew.modules.image_generation.providers import gemini_provider

    data = BytesIO()
    Image.new("RGB", (2, 2)).save(data, format=source_format)
    load = Mock(side_effect=AssertionError("Unexpected load"))
    monkeypatch.setattr(Image.Image, "load", load)
    with pytest.raises(ValueError, match="^Gemini returned invalid image bytes$"):
        gemini_provider._encode_webp(data.getvalue(), None)
    load.assert_not_called()


@pytest.mark.parametrize(
    "data,mime", [(b"invalid", None), (b"", None), (None, "untrusted-mime\nsecret")]
)
def test_image_validation_messages_do_not_include_untrusted_mime(
    monkeypatch, data, mime
):
    from AgentCrew.modules.image_generation.providers import gemini_provider

    if data is None:
        source = BytesIO()
        Image.new("RGB", (2, 2)).save(source, format="PNG")
        data = source.getvalue()
    load = Mock(side_effect=AssertionError("Unexpected load"))
    monkeypatch.setattr(Image.Image, "load", load)
    with pytest.raises(ValueError) as error:
        gemini_provider._encode_webp(data, mime)
    assert str(error.value) in (
        "Gemini returned invalid image bytes",
        "Gemini image MIME mismatch",
    )
    assert "untrusted" not in str(error.value) and "secret" not in str(error.value)
    load.assert_not_called()


@pytest.mark.parametrize("size", [(8193, 1), (1, 8193), (4096, 4097)])
def test_real_png_headers_exceeding_budget_never_load(monkeypatch, size):
    import struct
    import zlib

    from AgentCrew.modules.image_generation.providers import gemini_provider

    def chunk(kind, data):
        payload = kind + data
        return (
            struct.pack(">I", len(data))
            + payload
            + struct.pack(">I", zlib.crc32(payload))
        )

    header = struct.pack(">IIBBBBB", *size, 8, 2, 0, 0, 0)
    data = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header) + chunk(b"IDAT", b"")
    load = Mock(side_effect=AssertionError("Unexpected load"))
    monkeypatch.setattr(Image.Image, "load", load)
    with pytest.raises(ValueError, match="^Gemini image exceeds decoded pixel budget$"):
        gemini_provider._encode_webp(data, "image/png")
    load.assert_not_called()


def webp_header(chunk, width, height):
    if chunk == b"VP8 ":
        payload = (
            b"\x10\x00\x00\x9d\x01\x2a"
            + width.to_bytes(2, "little")
            + height.to_bytes(2, "little")
        )
    elif chunk == b"VP8L":
        bits = (width - 1) | ((height - 1) << 14)
        payload = b"\x2f" + bits.to_bytes(4, "little")
    else:
        assert chunk == b"VP8X"
        payload = (
            b"\x00" * 4
            + (width - 1).to_bytes(3, "little")
            + (height - 1).to_bytes(3, "little")
        )
    body = b"WEBP" + chunk + len(payload).to_bytes(4, "little") + payload
    body += b"\x00" * (len(payload) % 2)
    return b"RIFF" + len(body).to_bytes(4, "little") + body


@pytest.mark.parametrize("chunk", [b"VP8 ", b"VP8L", b"VP8X"])
@pytest.mark.parametrize(
    "size",
    [(8193, 1), (1, 8193), (4096, 4097), (4097, 4096), (8192, 2049), (2049, 8192)],
)
def test_real_webp_headers_rejected_before_decoder_allocation(monkeypatch, chunk, size):
    from PIL import WebPImagePlugin

    from AgentCrew.modules.image_generation.providers import gemini_provider

    decoder = Mock(side_effect=AssertionError("Allocating WebP decoder entered"))
    monkeypatch.setattr(WebPImagePlugin._webp, "WebPAnimDecoder", decoder)
    with pytest.raises(ValueError, match="^Gemini image exceeds decoded pixel budget$"):
        gemini_provider._encode_webp(webp_header(chunk, *size), "image/webp")
    decoder.assert_not_called()


@pytest.mark.parametrize("chunk", [b"VP8 ", b"VP8L", b"VP8X"])
@pytest.mark.parametrize(
    "size", [(8192, 1), (1, 8192), (8192, 2048), (2048, 8192), (4096, 4096)]
)
def test_real_webp_headers_allow_exact_budgets_before_open(monkeypatch, chunk, size):
    from AgentCrew.modules.image_generation.providers import gemini_provider

    opened = Mock(side_effect=RuntimeError("Budget accepted before open"))
    monkeypatch.setattr(Image, "open", opened)
    with pytest.raises(RuntimeError, match="^Budget accepted before open$"):
        gemini_provider._encode_webp(webp_header(chunk, *size), "image/webp")
    opened.assert_called_once()


@pytest.mark.parametrize(
    "data",
    [
        webp_header(b"VP8 ", 1, 1)[:29],
        webp_header(b"VP8L", 1, 1)[:24],
        webp_header(b"VP8X", 1, 1)[:29],
        b"RIFF\x04\x00\x00\x00WEBP",
        webp_header(b"VP8 ", 1, 1)[:23] + b"bad" + b"\x01\x00\x01\x00",
        webp_header(b"VP8L", 1, 1)[:20] + b"\x00" * 6,
        b"RIFF\x16\x00\x00\x00WEBP????" + b"\x00" * 14,
    ],
)
def test_real_webp_invalid_headers_fail_closed_before_open(monkeypatch, data):
    from AgentCrew.modules.image_generation.providers import gemini_provider

    opened = Mock(side_effect=AssertionError("Image.open entered"))
    monkeypatch.setattr(Image, "open", opened)
    with pytest.raises(ValueError, match="^Gemini returned invalid image bytes$"):
        gemini_provider._encode_webp(data, "image/webp")
    opened.assert_not_called()


@pytest.mark.parametrize("helper", ["missing", "none", "parse_none"])
def test_webp_header_helper_unavailable_or_parse_none_fails_closed(monkeypatch, helper):
    from PIL import WebPImagePlugin

    from AgentCrew.modules.image_generation.providers import gemini_provider

    if helper == "missing":
        monkeypatch.delattr(WebPImagePlugin, "_get_size")
    else:
        monkeypatch.setattr(
            WebPImagePlugin,
            "_get_size",
            None if helper == "none" else Mock(return_value=None),
        )
    opened = Mock(side_effect=AssertionError("Image.open entered"))
    monkeypatch.setattr(Image, "open", opened)
    with pytest.raises(ValueError, match="^Gemini returned invalid image bytes$"):
        gemini_provider._encode_webp(webp_header(b"VP8X", 1, 1), "image/webp")
    opened.assert_not_called()


def test_real_4k_square_boundary_conversion_preserves_pillow_protection():
    from AgentCrew.modules.image_generation.providers import gemini_provider

    protection = Image.MAX_IMAGE_PIXELS
    source = BytesIO()
    Image.new("RGB", (4096, 4096), (10, 20, 30)).save(source, format="PNG")
    output = gemini_provider._encode_webp(source.getvalue(), "image/png")
    with Image.open(BytesIO(output)) as image:
        assert image.format == "WEBP"
        assert image.size == (4096, 4096)
        assert image.getpixel((0, 0)) == (10, 20, 30)
    assert Image.MAX_IMAGE_PIXELS == protection


@pytest.mark.asyncio
async def test_request_failure_after_hook_restores_model_and_keeps_bound_state(
    monkeypatch, clients, request_hooks
):
    service = native_service.GoogleAINativeService(api_key="offline-google-key")
    configure_native(monkeypatch, service)
    request_hooks(lambda ctx: {**ctx, "model_id": "gemini-4-carbon"})
    original = service.model
    service.stream_assistant_response = AsyncMock(
        side_effect=ValueError("offline failure")
    )
    agent = LocalAgent("Offline", "Offline", service, {}, [])
    agent.pre_process_message = AsyncMock(side_effect=lambda messages: messages)
    stream = agent.process_messages([{"role": "user", "content": "Hi"}])
    with pytest.raises(ValueError, match="offline failure"):
        await anext(stream)
    assert service.model == original
    assert stream._stream_state["google_genai"] == {
        "model": "gemini-4-carbon",
        "parts": [],
    }
    await stream.aclose()
    await service.client.aio.aclose()
