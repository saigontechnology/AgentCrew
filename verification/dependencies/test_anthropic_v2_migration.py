"""Anthropic 2.14 wire regressions: fake credentials, MockTransport, no provider traffic.

Run in an isolated Python 3.12 environment with the worktree on PYTHONPATH.
API migration: https://platform.claude.com/docs/en/api/migration-2026-10-21
"""

import asyncio
import copy
import importlib.metadata
import json
import socket
from typing import get_args

import anthropic
import httpx2
import pytest

from AgentCrew.modules.anthropic import service as service_module
from AgentCrew.modules.llm.token_usage import TokenUsage

FAKE_KEY = "migration-test-not-a-real-key"
BASE_URL = "https://gateway.invalid/anthropic/"


def message(content=None, stop_reason=None, usage=None):
    return {
        "id": "msg_test",
        "type": "message",
        "role": "assistant",
        "model": "claude-sonnet-5-5",
        "content": content or [],
        "stop_reason": stop_reason,
        "stop_sequence": None,
        "usage": usage
        or {
            "input_tokens": 11,
            "output_tokens": 0,
            "cache_read_input_tokens": 7,
            "cache_creation_input_tokens": 5,
        },
    }


def events_for(blocks=(), stop_reason="end_turn", usage=None):
    events = [{"type": "message_start", "message": message(usage=usage)}]
    for index, (block, deltas) in enumerate(blocks):
        events.append(
            {"type": "content_block_start", "index": index, "content_block": block}
        )
        events.extend(
            {"type": "content_block_delta", "index": index, "delta": delta}
            for delta in deltas
        )
        events.append({"type": "content_block_stop", "index": index})
    events.extend(
        [
            {
                "type": "message_delta",
                "delta": {"stop_reason": stop_reason, "stop_sequence": None},
                "usage": {"output_tokens": 13},
            },
            {"type": "message_stop"},
        ]
    )
    return events


def encode_sse(events):
    return "".join(
        f"event: {event['type']}\ndata: {json.dumps(event)}\n\n" for event in events
    ).encode()


class TrackingStream(httpx2.AsyncByteStream):
    def __init__(self, events, failure=None):
        self.data = encode_sse(events)
        self.failure = failure
        self.closed = False

    async def __aiter__(self):
        for offset in range(0, len(self.data), 17):
            yield self.data[offset : offset + 17]
        if self.failure:
            raise self.failure("synthetic disconnect")

    async def aclose(self):
        self.closed = True


@pytest.fixture(autouse=True)
def isolated(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("AGENTCREW_CONFIG_PATH", str(tmp_path / "absent.json"))
    monkeypatch.setenv("PYTHON_DOTENV_DISABLED", "1")
    monkeypatch.setattr(service_module, "load_dotenv", lambda: None)
    monkeypatch.setattr(
        service_module.ModelRegistry,
        "get_model_capabilities",
        lambda *args: ["tool_use", "thinking"],
    )

    def forbidden(*args, **kwargs):
        raise AssertionError("Real network traffic is forbidden")

    monkeypatch.setattr(socket.socket, "connect", forbidden)


@pytest.fixture
def make_service(monkeypatch):
    original = anthropic.AsyncAnthropic

    def make(events=None, handler=None, failure=None):
        requests = []
        body_stream = TrackingStream(
            events if events is not None else events_for(), failure
        )

        def transport(request):
            requests.append(request)
            if handler:
                return handler(request)
            return httpx2.Response(
                200, headers={"content-type": "text/event-stream"}, stream=body_stream
            )

        def client(**kwargs):
            return original(
                **kwargs,
                max_retries=0,
                http_client=anthropic.DefaultAsyncHttpxClient(
                    transport=httpx2.MockTransport(transport),
                    trust_env=False,
                ),
            )

        monkeypatch.setattr(service_module, "AsyncAnthropic", client)
        service = service_module.AnthropicService(api_key=FAKE_KEY, base_url=BASE_URL)
        return service, requests, body_stream

    return make


def user_messages():
    return [{"role": "user", "content": [{"type": "text", "text": "hello"}]}]


async def consume(service):
    text, tools, usage, thinking, events, partial = "", [], TokenUsage(), [], [], []
    try:
        async with await service.stream_assistant_response(user_messages()) as stream:
            async for event in stream:
                events.append(event)
                if event.type == "input_json":
                    partial.append(copy.deepcopy(event.snapshot))
                text, tools, chunk_usage, chunk_text, thought = (
                    service.process_stream_chunk(event, text, tools)
                )
                assert chunk_text is None or isinstance(chunk_text, str)
                usage = usage.merge(chunk_usage)
                if thought:
                    thinking.append(thought)
        return text, tools, usage, thinking, events, partial
    finally:
        await service.close()


def test_constructor_environment_and_explicit_precedence(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", FAKE_KEY)
    monkeypatch.setenv("ANTHROPIC_BASE_URL", BASE_URL)
    service = service_module.AnthropicService()
    explicit = service_module.AnthropicService(
        api_key=FAKE_KEY, base_url="https://explicit.invalid/prefix/"
    )
    try:
        assert str(service.client.base_url) == BASE_URL
        assert str(explicit.client.base_url) == "https://explicit.invalid/prefix/"
        for client in (service.client, explicit.client):
            assert client.default_headers["anthropic-version"] == "2026-10-21"
            assert client.auth_headers == {"Authorization": f"Bearer {FAKE_KEY}"}
            assert client.max_retries == 2
    finally:
        asyncio.run(service.close())
        asyncio.run(explicit.close())


def test_installed_sdk_metadata():
    assert importlib.metadata.version("anthropic") == anthropic.__version__ == "2.14.0"
    assert "httpx2" in " ".join(importlib.metadata.requires("anthropic"))


def test_actual_stream_text_thinking_tool_input_and_usage(make_service):
    blocks = [
        (
            {"type": "thinking", "thinking": "", "signature": ""},
            [
                {"type": "thinking_delta", "thinking": "reason"},
                {"type": "signature_delta", "signature": "synthetic-signature"},
            ],
        ),
        ({"type": "text", "text": ""}, [{"type": "text_delta", "text": "Hello"}]),
        (
            {"type": "tool_use", "id": "tool_test", "name": "lookup", "input": {}},
            [
                {"type": "input_json_delta", "partial_json": '{"query":'},
                {"type": "input_json_delta", "partial_json": '"weather"}'},
            ],
        ),
    ]
    service, requests, body_stream = make_service(events_for(blocks, "tool_use"))
    service.register_tool(
        {
            "type": "function",
            "function": {
                "name": "lookup",
                "description": "Lookup",
                "parameters": {"type": "object"},
            },
        },
        lambda: None,
    )
    text, tools, usage, thinking, events, partial = asyncio.run(consume(service))
    assert text == "Hello"
    assert thinking == [("reason", None), (None, "synthetic-signature")]
    assert len(tools) == 1
    assert {key: tools[0][key] for key in ("id", "name", "input")} == {
        "id": "tool_test",
        "name": "lookup",
        "input": {"query": "weather"},
    }
    assert tools[0]["response"].type == "tool_use"
    assert partial == [{}, {"query": "weather"}]
    assert (
        usage.input_tokens,
        usage.cached_tokens,
        usage.cache_creation_tokens,
        usage.output_tokens,
        usage.total_tokens,
    ) == (11, 7, 5, 13, 36)
    assert any(
        isinstance(event.delta, anthropic.types.TextDelta)
        for event in events
        if event.type == "content_block_delta"
    )
    assert events[-1].message.stop_reason == "tool_use"
    request = requests[0]
    assert str(request.url) == BASE_URL + "v1/messages"
    assert request.headers["anthropic-version"] == "2026-10-21"
    assert request.headers["authorization"] == f"Bearer {FAKE_KEY}"
    assert "x-api-key" not in request.headers
    assert FAKE_KEY not in str(request.url) and FAKE_KEY not in request.content.decode()
    body = json.loads(request.content)
    assert body["model"] == "claude-sonnet-5-5"
    assert body["max_tokens"] == 20000 and body["stream"] is True
    assert body["thinking"] == {"type": "adaptive"}
    assert body["output_config"] == {"effort": "high"}
    assert body["tools"] == service.tools
    assert body["messages"][0]["content"][0]["cache_control"] == {"type": "ephemeral"}
    assert not {"temperature", "top_p", "top_k"} & body.keys()
    assert body_stream.closed and service.client.is_closed()


@pytest.mark.parametrize(
    "model,thinking",
    [
        ("claude-fable-5-2", {"type": "adaptive"}),
        ("claude-opus-5-5", {"type": "adaptive"}),
        ("claude-haiku-5-5", {"type": "adaptive"}),
        ("claude-sonnet-4-6", {"type": "enabled", "budget_tokens": 2048}),
        ("legacy-custom-model", None),
    ],
)
def test_request_thinking_routes_and_temperature_report(make_service, model, thinking):
    service, requests, _ = make_service()
    service.model = model
    service.thinking_enabled = thinking is not None
    service.thinking_budget = 2048
    warnings = []
    sink = service_module.logger.add(
        lambda record: warnings.append(str(record)), level="WARNING"
    )
    try:
        asyncio.run(consume(service))
    finally:
        service_module.logger.remove(sink)
    body = json.loads(requests[0].content)
    assert body["model"] == model
    assert body.get("thinking") == thinking
    assert "temperature" not in body
    assert any("no longer supports temperature" in warning for warning in warnings) == (
        thinking is None
    )


@pytest.mark.parametrize(
    "reason", get_args(anthropic.types.StopReason) + ("future_stop",)
)
def test_stop_reason_contract(make_service, reason):
    service, _, body_stream = make_service(events_for(stop_reason=reason))
    if reason == "refusal":
        with pytest.raises(ValueError, match="Request has been refused"):
            asyncio.run(consume(service))
    else:
        result = asyncio.run(consume(service))
        assert result[1] == []
        assert result[4][-1].message.stop_reason == reason
    assert body_stream.closed and service.client.is_closed()


@pytest.mark.parametrize(
    "block",
    [
        {"type": "redacted_thinking", "data": "synthetic"},
        {
            "type": "server_tool_use",
            "id": "srv_test",
            "name": "web_search",
            "input": {},
        },
        {"type": "web_search_tool_result", "tool_use_id": "srv_test", "content": []},
        {"type": "container_upload", "file_id": "file_test"},
        {"type": "future_block", "opaque": "synthetic"},
    ],
)
def test_non_client_tool_blocks_not_executed(make_service, block):
    service, _, _ = make_service(events_for([(block, [])], "tool_use"))
    result = asyncio.run(consume(service))
    assert result[0] == "" and result[1] == []


@pytest.mark.parametrize(
    "status,error",
    [
        (400, anthropic.BadRequestError),
        (401, anthropic.AuthenticationError),
        (403, anthropic.PermissionDeniedError),
        (404, anthropic.NotFoundError),
        (413, anthropic.RequestTooLargeError),
        (429, anthropic.RateLimitError),
        (500, anthropic.InternalServerError),
        (529, anthropic.OverloadedError),
    ],
)
def test_mapped_status_errors(make_service, status, error):
    service, requests, _ = make_service(
        handler=lambda request: httpx2.Response(
            status,
            json={
                "type": "error",
                "error": {"type": "api_error", "message": "synthetic"},
            },
        )
    )
    with pytest.raises(error) as caught:
        asyncio.run(consume(service))
    assert isinstance(caught.value, anthropic.APIStatusError)
    assert caught.value.status_code == status and len(requests) == 1
    assert service.client.is_closed()


@pytest.mark.parametrize(
    "failure,error",
    [
        (httpx2.ConnectError, anthropic.APIConnectionError),
        (httpx2.ReadTimeout, anthropic.APITimeoutError),
    ],
)
def test_connection_and_timeout_mapping(make_service, failure, error):
    def handler(request):
        raise failure("synthetic", request=request)

    service, _, _ = make_service(handler=handler)
    with pytest.raises(error):
        asyncio.run(consume(service))
    assert service.client.is_closed()


def test_midstream_disconnect_and_close(make_service):
    service, _, body_stream = make_service(events_for()[:1], failure=httpx2.ReadError)
    with pytest.raises(httpx2.ReadError, match="synthetic disconnect"):
        asyncio.run(consume(service))
    assert body_stream.closed and service.client.is_closed()


def test_sse_error_and_close(make_service):
    service, _, body_stream = make_service(
        [
            {
                "type": "error",
                "error": {"type": "overloaded_error", "message": "synthetic"},
            }
        ]
    )
    with pytest.raises(anthropic.APIError):
        asyncio.run(consume(service))
    assert body_stream.closed and service.client.is_closed()


@pytest.mark.parametrize(
    "role,content",
    [
        (
            "assistant",
            [{"type": "document", "source": {"type": "text", "data": "synthetic"}}],
        ),
        (
            "user",
            [
                {
                    "type": "text",
                    "text": "synthetic",
                    "citations": [{"type": "synthetic"}],
                }
            ],
        ),
        (
            "user",
            [
                {
                    "type": "search_result",
                    "content": [
                        {"type": "text", "text": "synthetic", "citations": [1]}
                    ],
                }
            ],
        ),
        ("tool", [{"type": "text", "text": "synthetic", "citations": [1]}]),
    ],
)
def test_incompatible_history_explicitly_rejected(make_service, role, content):
    service, requests, _ = make_service()
    try:
        with pytest.raises(
            ValueError, match="Anthropic API 2026-10-21 does not support"
        ):
            service._convert_internal_format([{"role": role, "content": content}])
        assert requests == []
    finally:
        asyncio.run(service.close())


def test_allowed_history_not_stripped(make_service):
    service, _, _ = make_service()
    history = [
        {
            "role": "assistant",
            "content": [
                {"type": "text", "text": "answer", "citations": [{"type": "synthetic"}]}
            ],
        },
        {
            "role": "user",
            "content": [
                {
                    "type": "document",
                    "citations": {"enabled": True},
                    "source": {"type": "text", "data": "synthetic"},
                }
            ],
        },
        {
            "role": "assistant",
            "content": [
                {"type": "web_fetch_tool_result", "content": {"type": "document"}}
            ],
        },
    ]
    try:
        assert service._convert_internal_format(copy.deepcopy(history)) == history
    finally:
        asyncio.run(service.close())


def test_process_message_and_validate_spec(make_service, monkeypatch):
    def handler(request):
        body = json.loads(request.content)
        assert request.headers["anthropic-version"] == "2026-10-21"
        assert "temperature" not in body
        if body.get("stream"):
            return httpx2.Response(
                200,
                headers={"content-type": "text/event-stream"},
                content=encode_sse(
                    events_for(
                        [
                            (
                                {"type": "text", "text": ""},
                                [{"type": "text_delta", "text": "summary"}],
                            )
                        ]
                    )
                ),
            )
        return httpx2.Response(
            200,
            json=message(
                [
                    {
                        "type": "thinking",
                        "thinking": "synthetic",
                        "signature": "synthetic",
                    },
                    {"type": "text", "text": "spec"},
                ],
                "end_turn",
                {"input_tokens": 2, "output_tokens": 3},
            ),
        )

    service, requests, _ = make_service(handler=handler)
    monkeypatch.setattr(service, "calculate_cost", lambda *args: 0.0)

    async def run():
        try:
            assert await service.process_message("summarize") == "summary"
            assert await service.validate_spec("validate") == "spec"
        finally:
            await service.close()

    asyncio.run(run())
    assert len(requests) == 2


def test_tools_disabled_and_default_timeouts(make_service):
    service, requests, _ = make_service()
    service.tools = [{"name": "lookup", "input_schema": {"type": "object"}}]

    async def run():
        try:
            async with await service.stream_assistant_response(
                user_messages(), tools_enabled=False
            ) as stream:
                async for _ in stream:
                    pass
        finally:
            await service.close()

    assert service.client.timeout.read == 600 and service.client.timeout.connect == 5
    asyncio.run(run())
    assert "tools" not in json.loads(requests[0].content)


def test_early_exit_closes_stream(make_service):
    service, _, body_stream = make_service()

    async def run():
        try:
            async with await service.stream_assistant_response(
                user_messages()
            ) as stream:
                async for _ in stream:
                    break
            assert body_stream.closed
        finally:
            await service.close()

    asyncio.run(run())
    assert service.client.is_closed()


def test_unknown_event_and_citation_delta(make_service):
    events = events_for(
        [
            (
                {"type": "text", "text": ""},
                [
                    {"type": "text_delta", "text": "answer"},
                    {
                        "type": "citations_delta",
                        "citation": {
                            "type": "char_location",
                            "cited_text": "synthetic",
                            "document_index": 0,
                            "document_title": "test",
                            "start_char_index": 0,
                            "end_char_index": 9,
                        },
                    },
                ],
            )
        ]
    )
    events.insert(0, {"type": "future_event", "data": "synthetic"})
    service, _, _ = make_service(events)
    result = asyncio.run(consume(service))
    assert result[0] == "answer" and result[1] == []
    assert result[4][0].type == "future_event"


def test_native_tool_schema_and_no_payload_logging(make_service):
    blocks = [
        (
            {"type": "tool_use", "id": "tool_test", "name": "lookup", "input": {}},
            [
                {
                    "type": "input_json_delta",
                    "partial_json": '{"query":"private-synthetic-marker"}',
                },
            ],
        )
    ]
    service, requests, _ = make_service(events_for(blocks, "tool_use"))
    tool = {
        "name": "lookup",
        "input_schema": {
            "type": "object",
            "properties": {"query": {"type": "string"}},
            "additionalProperties": False,
        },
        "strict": True,
        "eager_input_streaming": True,
    }
    service.register_tool(tool, lambda: None)
    logs = []
    sink = service_module.logger.add(lambda record: logs.append(str(record)))
    try:
        result = asyncio.run(consume(service))
    finally:
        service_module.logger.remove(sink)
    assert result[1][0]["input"] == {"query": "private-synthetic-marker"}
    assert json.loads(requests[0].content)["tools"] == [tool]
    assert all("private-synthetic-marker" not in record for record in logs)


@pytest.mark.parametrize("mode", ["environment", "explicit", "disabled"])
def test_sdk_proxy_precedence_without_network(monkeypatch, mode):
    import anthropic._base_client as base_client

    calls = []
    transports = []

    class DummyTransport(httpx2.AsyncBaseTransport):
        def __init__(self, **kwargs):
            transports.append(kwargs.get("proxy"))

        async def handle_async_request(self, request):
            raise AssertionError("Proxy checks must not send requests")

    def environment_proxies():
        calls.append("environment")
        return {"all://": "http://environment.invalid:8080"}

    monkeypatch.setattr(base_client, "get_environment_proxies", environment_proxies)
    monkeypatch.setattr(base_client, "AsyncHTTPTransport", DummyTransport)
    options = (
        {"proxy": "http://explicit.invalid:8080"}
        if mode == "explicit"
        else {"trust_env": mode != "disabled"}
    )
    client = anthropic.DefaultAsyncHttpxClient(**options)
    asyncio.run(client.aclose())
    assert calls == (["environment"] if mode == "environment" else [])
    expected = {
        "environment": ["http://environment.invalid:8080", None],
        "explicit": ["http://explicit.invalid:8080", None],
        "disabled": [None],
    }
    assert transports == expected[mode]
