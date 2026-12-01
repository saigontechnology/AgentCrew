"""Offline real-SDK regressions for Together's OpenAI-compatible transport."""

import ast
import asyncio
import importlib.util
import json
import socket
import sys
import tomllib
from copy import deepcopy
from pathlib import Path
from unittest.mock import Mock

import httpx2
import pytest
import pytest_asyncio
from openai import (
    APIError,
    AsyncOpenAI,
    AuthenticationError,
    BadRequestError,
    RateLimitError,
)

from AgentCrew.modules.config.global_config import GlobalConfig
from AgentCrew.modules.custom_llm.service import CustomLLMService
from AgentCrew.modules.llm.model_definitions.together import TOGETHER_MODELS
from AgentCrew.modules.llm.model_registry import ModelRegistry
from AgentCrew.modules.llm.service_manager import ServiceManager
from AgentCrew.modules.together.service import TogetherAIService

ROOT = Path(__file__).resolve().parents[2]
TOOL = {
    "type": "function",
    "function": {
        "name": "weather",
        "parameters": {"type": "object", "properties": {"city": {"type": "string"}}},
    },
}


@pytest.fixture(autouse=True)
def offline(monkeypatch, tmp_path):
    monkeypatch.setenv("PYTHON_DOTENV_DISABLED", "1")
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("AGENTCREW_CONFIG_PATH", str(tmp_path / "config.json"))
    monkeypatch.setenv("TOGETHER_API_KEY", "offline-together-key")
    monkeypatch.setenv("OPENAI_API_KEY", "must-not-be-used")
    monkeypatch.setenv("OPENAI_BASE_URL", "https://openai-must-not-be-used.invalid/v1")
    monkeypatch.delenv("TOGETHER_BASE_URL", raising=False)
    monkeypatch.setattr(GlobalConfig, "_instance", None)
    monkeypatch.setattr(GlobalConfig, "_cached_config", None)
    monkeypatch.setattr(GlobalConfig, "_cached_mtime", None)
    monkeypatch.setattr(ModelRegistry, "_instance", None)
    monkeypatch.setattr(ModelRegistry, "_initialize_models", lambda self: None)
    ModelRegistry.get_instance()._load_provider_models("together")
    guards = []
    for name in ("connect", "connect_ex"):
        guard = Mock(side_effect=AssertionError("Network forbidden"))
        monkeypatch.setattr(socket.socket, name, guard)
        guards.append(guard)
    yield
    for guard in guards:
        guard.assert_not_called()


class EventStream(httpx2.AsyncByteStream):
    def __init__(self, events, *, wait=False):
        self.events = events
        self.wait = wait
        self.entered = asyncio.Event()
        self.closed = False

    async def __aiter__(self):
        for event in self.events:
            yield ("data: " + json.dumps(event) + "\n\n").encode()
        self.entered.set()
        if self.wait:
            await asyncio.Event().wait()
        else:
            yield b"data: [DONE]\n\n"

    async def aclose(self):
        self.closed = True


def chunk(delta=None, usage=None):
    return {
        "id": "together-chunk",
        "object": "chat.completion.chunk",
        "created": 0,
        "model": TOGETHER_MODELS[0].id,
        "choices": [{"index": 0, "delta": delta, "finish_reason": None}]
        if delta is not None
        else [],
        "usage": usage,
    }


@pytest_asyncio.fixture
async def service():
    instance = TogetherAIService()
    await instance.client.close()
    requests = []
    streams = []

    def handler(request):
        requests.append(request)
        stream = EventStream([chunk({"content": "hello"})])
        streams.append(stream)
        return httpx2.Response(
            200, headers={"content-type": "text/event-stream"}, stream=stream
        )

    instance.client = AsyncOpenAI(
        api_key=instance.api_key,
        base_url=instance.base_url,
        max_retries=0,
        http_client=httpx2.AsyncClient(transport=httpx2.MockTransport(handler)),
    )
    yield instance, requests, streams
    await instance.close()
    assert instance.client.is_closed()


@pytest.mark.asyncio
@pytest.mark.parametrize("model", TOGETHER_MODELS, ids=lambda m: m.id)
async def test_every_catalog_model_keeps_together_chat_endpoint(service, model):
    instance, requests, streams = service
    instance.model = model.id
    instance.system_prompt = "system"
    instance.register_tool(deepcopy(TOOL), lambda: None)
    instance.structured_output = {"type": "object", "properties": {}}
    async with await instance.stream_assistant_response(
        [{"role": "user", "content": "hello"}]
    ) as response:
        assert len([item async for item in response]) == 1
    request = requests[0]
    body = json.loads(request.content)
    assert str(request.url) == "https://api.together.ai/v1/chat/completions"
    assert request.headers["authorization"] == "Bearer offline-together-key"
    assert body["model"] == model.id
    assert body["max_tokens"] == 20000 and body["stream"] is True
    assert body["stream_options"] == {"include_usage": True}
    assert body["messages"][0] == {"role": "system", "content": "system"}
    assert body["tools"] == [TOOL]
    assert "min_p" not in body
    if model.force_sample_params and model.force_sample_params.temperature is not None:
        assert body["temperature"] == model.force_sample_params.temperature
    if "structured_output" in model.capabilities:
        assert (
            body["response_format"]["json_schema"]["schema"]
            == instance.structured_output
        )
    assert streams[0].closed


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "base", ["https://proxy.invalid/prefix/v1", "https://proxy.invalid/prefix/v1/"]
)
async def test_explicit_key_and_custom_base_override_openai_environment(
    monkeypatch, base
):
    monkeypatch.setenv("TOGETHER_BASE_URL", base)
    instance = TogetherAIService(api_key="explicit-together-key")
    await instance.client.close()
    requests = []

    def handler(request):
        requests.append(request)
        return httpx2.Response(
            200, headers={"content-type": "text/event-stream"}, stream=EventStream([])
        )

    instance.client = AsyncOpenAI(
        api_key=instance.api_key,
        base_url=instance.base_url,
        max_retries=0,
        http_client=httpx2.AsyncClient(transport=httpx2.MockTransport(handler)),
    )
    try:
        assert await instance.process_message("hello") == ""
        assert str(requests[0].url) == base.rstrip("/") + "/chat/completions"
        assert requests[0].headers["authorization"] == "Bearer explicit-together-key"
    finally:
        await instance.close()


def test_missing_together_key_never_uses_openai_key(monkeypatch):
    monkeypatch.delenv("TOGETHER_API_KEY")
    with pytest.raises(ValueError, match="TOGETHER_API_KEY"):
        TogetherAIService()


@pytest.mark.asyncio
async def test_history_tools_vision_and_metadata_are_serialized_without_mutation(
    service,
):
    instance, requests, _ = service
    history = [
        {"role": "consolidated", "content": "summary", "metadata": {"internal": True}},
        {
            "role": "assistant",
            "content": [
                {"type": "thinking", "thinking": "reason"},
                {"type": "text", "text": "answer"},
            ],
            "tool_calls": [
                {"id": "call-1", "name": "weather", "arguments": {"city": "Hà Nội"}}
            ],
            "agent": "internal",
            "_metadata": {"internal": True},
        },
        {
            "role": "tool",
            "tool_call_id": "call-1",
            "content": [
                {"type": "text", "text": "result"},
                {
                    "type": "image_url",
                    "image_url": {"url": "data:image/png;base64,AA=="},
                },
            ],
            "tool_name": "weather",
            "is_error": False,
            "is_rejected": False,
        },
        {"role": "user", "content": "continue", "tool_call_id": "internal"},
    ]
    before = deepcopy(history)
    instance.system_prompt = "system"
    async with await instance.stream_assistant_response(history) as response:
        _ = [item async for item in response]
    body = json.loads(requests[0].content)
    assert history == before
    assert body["messages"][1] == {"role": "user", "content": "summary"}
    assistant = body["messages"][2]
    assert assistant["reasoning_content"] == "reason"
    assert json.loads(assistant["tool_calls"][0]["function"]["arguments"]) == {
        "city": "Hà Nội"
    }
    assert body["messages"][3] == {
        "role": "tool",
        "tool_call_id": "call-1",
        "content": "result",
    }
    assert body["messages"][4]["content"][1]["type"] == "image_url"
    assert body["messages"][5] == {"role": "user", "content": "continue"}
    assert not any(
        key in message
        for message in body["messages"]
        for key in ("_metadata", "agent", "tool_name", "is_error", "is_rejected")
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "effort,expected",
    [
        ("low", "low"),
        ("medium", "medium"),
        ("high", "high"),
        (8192, {"enabled": True}),
        ("none", None),
        ("0", None),
    ],
)
async def test_thinking_and_tools_disabled_request(service, effort, expected):
    instance, requests, _ = service
    assert instance.set_think(effort)
    instance.register_tool(deepcopy(TOOL), lambda: None)
    async with await instance.stream_assistant_response(
        [{"role": "user", "content": "hello"}], tools_enabled=False
    ) as response:
        _ = [item async for item in response]
    body = json.loads(requests[0].content)
    assert "tools" not in body and "tool_choice" not in body
    assert body.get("reasoning_effort") == (
        expected if isinstance(expected, str) else None
    )
    assert body.get("reasoning") == (expected if isinstance(expected, dict) else None)


@pytest.mark.asyncio
@pytest.mark.parametrize("reasoning_field", ["reasoning", "reasoning_content"])
@pytest.mark.parametrize("cache_shape", ["flat", "nested"])
async def test_real_sse_text_parallel_tool_fragments_reasoning_and_cost(
    service, reasoning_field, cache_shape
):
    instance, _, _ = service
    usage = {"prompt_tokens": 100, "completion_tokens": 20, "total_tokens": 120}
    usage.update(
        {"cached_tokens": 30}
        if cache_shape == "flat"
        else {"prompt_tokens_details": {"cached_tokens": 30}}
    )
    events = [
        chunk({reasoning_field: "reason"}),
        chunk({"content": "answer"}),
        chunk(
            {
                "tool_calls": [
                    {
                        "index": 1,
                        "id": "call-2",
                        "type": "function",
                        "function": {"name": "weather", "arguments": '{"city":'},
                    }
                ]
            }
        ),
        chunk(
            {
                "tool_calls": [
                    {
                        "index": 0,
                        "id": "call-1",
                        "type": "function",
                        "function": {
                            "name": "weather",
                            "arguments": '{"city":"Paris"}',
                        },
                    }
                ]
            }
        ),
        chunk({"tool_calls": [{"index": 1, "function": {"arguments": '"Tokyo"}'}}]}),
        chunk(usage=usage),
    ]
    stream = EventStream(events)
    await instance.client.close()
    instance.client = AsyncOpenAI(
        api_key=instance.api_key,
        base_url=instance.base_url,
        max_retries=0,
        http_client=httpx2.AsyncClient(
            transport=httpx2.MockTransport(
                lambda _: httpx2.Response(
                    200, headers={"content-type": "text/event-stream"}, stream=stream
                )
            )
        ),
    )
    text, tools, thinking = "", [], []
    async with await instance.stream_assistant_response(
        [{"role": "user", "content": "hello"}]
    ) as response:
        async for event in response:
            text, tools, tokens, _, thought = instance.process_stream_chunk(
                event, text, tools, {}
            )
            if thought:
                thinking.append(thought[0])
    assert text.strip() == "answer" and thinking == ["reason"]
    assert [(tool["id"], tool["input"]) for tool in tools] == [
        ("call-1", {"city": "Paris"}),
        ("call-2", {"city": "Tokyo"}),
    ]
    assert (tokens.input_tokens, tokens.output_tokens, tokens.cached_tokens) == (
        70,
        20,
        30,
    )
    model = TOGETHER_MODELS[0]
    assert instance.calculate_cost(70, 20, 30) == pytest.approx(
        (
            70 * model.input_token_price_1m
            + 20 * model.output_token_price_1m
            + 30 * model.cached_token_price_1m
        )
        / 1_000_000
    )
    assert stream.closed


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "status,error",
    [(400, BadRequestError), (401, AuthenticationError), (429, RateLimitError)],
)
async def test_http_errors_propagate_without_endpoint_fallback(service, status, error):
    instance, _, _ = service
    await instance.client.close()
    requests = []

    def handler(request):
        requests.append(request)
        return httpx2.Response(
            status,
            json={
                "error": {
                    "message": "offline failure",
                    "type": "together_error",
                    "code": "synthetic",
                }
            },
        )

    instance.client = AsyncOpenAI(
        api_key=instance.api_key,
        base_url=instance.base_url,
        max_retries=0,
        http_client=httpx2.AsyncClient(transport=httpx2.MockTransport(handler)),
    )
    with pytest.raises(error):
        await instance.stream_assistant_response([{"role": "user", "content": "hello"}])
    assert len(requests) == 1 and requests[0].url.path == "/v1/chat/completions"


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["error", "cancel", "early"])
async def test_stream_error_cancellation_and_early_close(service, mode):
    instance, _, _ = service
    events = (
        [{"error": {"message": "offline stream failure"}}]
        if mode == "error"
        else [chunk({"content": "first"})]
    )
    stream = EventStream(events, wait=mode == "cancel")
    await instance.client.close()
    instance.client = AsyncOpenAI(
        api_key=instance.api_key,
        base_url=instance.base_url,
        max_retries=0,
        http_client=httpx2.AsyncClient(
            transport=httpx2.MockTransport(
                lambda _: httpx2.Response(
                    200, headers={"content-type": "text/event-stream"}, stream=stream
                )
            )
        ),
    )
    if mode == "error":
        with pytest.raises(APIError):
            await instance.process_message("hello")
    elif mode == "cancel":
        task = asyncio.create_task(instance.process_message("hello"))
        await asyncio.wait_for(stream.entered.wait(), 2)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    else:
        async with await instance.stream_assistant_response(
            [{"role": "user", "content": "hello"}]
        ) as response:
            async for _ in response:
                break
    assert stream.closed


@pytest.mark.asyncio
async def test_auxiliary_and_validation_requests_use_together(service):
    instance, requests, streams = service
    history = [{"role": "user", "content": "hello", "_metadata": {"internal": True}}]
    assert await instance.process_message(history) == "hello"
    assert "_metadata" not in json.loads(requests[0].content)["messages"][1]
    assert streams[0].closed
    await instance.client.close()
    seen = []

    def handler(request):
        seen.append(request)
        return httpx2.Response(
            200,
            json={
                "id": "offline",
                "object": "chat.completion",
                "created": 0,
                "model": instance.model,
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": "stop",
                        "message": {"role": "assistant", "content": "{}"},
                    }
                ],
                "usage": {
                    "prompt_tokens": 10,
                    "completion_tokens": 2,
                    "total_tokens": 12,
                },
            },
        )

    instance.client = AsyncOpenAI(
        api_key=instance.api_key,
        base_url=instance.base_url,
        max_retries=0,
        http_client=httpx2.AsyncClient(transport=httpx2.MockTransport(handler)),
    )
    assert await instance.validate_spec("hello") == "{}"
    assert str(seen[0].url) == "https://api.together.ai/v1/chat/completions"
    assert json.loads(seen[0].content)["response_format"] == {"type": "json_object"}


@pytest.mark.asyncio
async def test_factory_clone_and_detection_preserve_together(monkeypatch):
    from AgentCrew.setup import PROVIDER_LIST, ApplicationSetup

    monkeypatch.setattr(ServiceManager, "_instance", None)
    monkeypatch.setattr(
        ServiceManager, "_load_custom_provider_configs", lambda self: None
    )
    manager = ServiceManager.get_instance()
    original = manager.get_service_for_provider("together")
    clone = manager.clone_service(original)
    try:
        assert isinstance(original, CustomLLMService) and isinstance(
            clone, TogetherAIService
        )
        assert original.provider_name == clone.provider_name == "together"
        assert original.model == clone.model == TOGETHER_MODELS[0].id
        assert "together" in PROVIDER_LIST
        assert original._service_family == clone._service_family == "together"
        monkeypatch.delenv("OPENAI_API_KEY")
        for key in (
            "ANTHROPIC_API_KEY",
            "GEMINI_API_KEY",
            "DEEPINFRA_API_KEY",
            "GITHUB_COPILOT_API_KEY",
            "FIREWORKS_API_KEY",
            "OPENCODE_API_KEY",
            "COMMAND_CODE_API_KEY",
            "REFUSELESS_API_KEY",
        ):
            monkeypatch.delenv(key, raising=False)
        assert (
            ApplicationSetup.detect_provider(object.__new__(ApplicationSetup))
            == "together"
        )
    finally:
        await original.close()
        await clone.close()


def test_no_native_together_dependency_or_runtime_import():
    for manifest in (ROOT / "pyproject.toml", ROOT / "docker/pyproject.docker.toml"):
        assert not any(
            item.startswith("together")
            for item in tomllib.loads(manifest.read_text())["project"]["dependencies"]
        )
    lock = ROOT / "uv.lock"
    if lock.exists():
        assert "together" not in {
            package["name"] for package in tomllib.loads(lock.read_text())["package"]
        }
    for path in (ROOT / "AgentCrew").rglob("*.py"):
        for node in ast.walk(ast.parse(path.read_bytes())):
            if isinstance(node, ast.Import):
                assert not any(
                    alias.name == "together" or alias.name.startswith("together.")
                    for alias in node.names
                )
            elif isinstance(node, ast.ImportFrom) and node.level == 0:
                assert node.module != "together" and not (node.module or "").startswith(
                    "together."
                )
    assert importlib.util.find_spec("together") is None
    assert "together" not in sys.modules


@pytest.mark.asyncio
async def test_legacy_function_call_and_interleaved_streams_are_local(service):
    from openai.types.chat import ChatCompletionChunk

    instance, _, _ = service
    left_tools, right_tools = [], []
    left_state, right_state = {}, {}
    events = [
        (
            {"function_call": {"name": "weather", "arguments": '{"city":'}},
            left_tools,
            left_state,
        ),
        (
            {
                "tool_calls": [
                    {
                        "index": 0,
                        "id": "right",
                        "type": "function",
                        "function": {
                            "name": "weather",
                            "arguments": '{"city":"Tokyo"}',
                        },
                    }
                ]
            },
            right_tools,
            right_state,
        ),
        ({"function_call": {"arguments": '"Paris"}'}}, left_tools, left_state),
    ]
    for delta, tools, state in events:
        event = ChatCompletionChunk.model_validate(chunk(delta))
        before = event.model_dump()
        instance.process_stream_chunk(event, "", tools, state)
        assert event.model_dump() == before
    assert left_tools[0]["input"] == {"city": "Paris"}
    assert right_tools[0]["input"] == {"city": "Tokyo"}
    assert left_state == right_state == {}


@pytest.mark.asyncio
async def test_thinking_is_not_enabled_for_non_thinking_models(service):
    instance, _, _ = service
    instance.model = "Qwen/Qwen3.5-9B"
    assert instance.set_think("high") is False


@pytest.mark.asyncio
async def test_tool_result_text_lists_and_scalars_preserve_legacy_content(service):
    instance, _, _ = service
    history = [
        {
            "role": "tool",
            "tool_call_id": "one",
            "content": ["plain", None, 42, {"type": "text", "text": "typed"}],
        },
        {"role": "tool", "tool_call_id": "two", "content": None},
    ]
    before = deepcopy(history)
    converted = instance._convert_internal_format(history)
    assert converted[0]["content"] == "plain\n42\ntyped"
    assert converted[1]["content"] == ""
    assert history == before
