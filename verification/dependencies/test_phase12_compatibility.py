"""Offline compatibility checks for the approved dependency update slice."""

import asyncio
import base64
from io import BytesIO, StringIO
from types import SimpleNamespace
from unittest.mock import Mock

import anyio
import httpx
import markdown
import pytest
import pytest_asyncio
import yaml
from a2a.server.agent_execution import AgentExecutor
from a2a.server.context import ServerCallContext
from a2a.types.a2a_pb2 import (
    AgentCapabilities,
    AgentCard,
    AgentInterface,
    AgentSkill,
    GetTaskRequest,
    Message,
    Part,
    Role,
    SendMessageRequest,
    SubscribeToTaskRequest,
    Task,
    TaskState,
    TaskStatus,
    TaskStatusUpdateEvent,
)
from cursor_sdk.errors import PermissionDeniedError
from dotenv import dotenv_values
from mcp import ClientSession
from mcp import types as mcp_types
from mcp.server.lowlevel import Server
from mcp.shared.memory import create_client_server_memory_streams
from openai.types.chat import ChatCompletionChunk
from openai.types.responses import (
    ResponseFunctionCallArgumentsDeltaEvent,
    ResponseOutputItemAddedEvent,
)
from PIL import Image
from rich.console import Console

from AgentCrew.modules.a2a.artifact_stream import AnswerArtifactState, _TurnChunkBuffer
from AgentCrew.modules.a2a.server import A2AServer, AgentCrewRequestHandlerV2
from AgentCrew.modules.a2a.session_store import InMemoryAgentCrewTaskStore
from AgentCrew.modules.agents import LocalAgent
from AgentCrew.modules.agents.cursor_agent import _is_authentication_error
from AgentCrew.modules.config.config_management import ConfigManagement
from AgentCrew.modules.console.display_handlers import DisplayHandlers
from AgentCrew.modules.openai.response_service import OpenAIResponseService
from AgentCrew.modules.openai.service import OpenAIService
from AgentCrew.modules.utils.anydoc_handler import anydoc_to_markdown_and_document
from AgentCrew.modules.utils.file_handler import optimize_image_bytes


@pytest.fixture(autouse=True)
def forbid_external_calls(monkeypatch):
    guards = []
    for target in (
        "socket.socket.connect",
        "socket.create_connection",
        "subprocess.Popen",
    ):
        guard = Mock(side_effect=AssertionError(f"Unexpected external call: {target}"))
        monkeypatch.setattr(target, guard)
        guards.append(guard)
    yield
    for guard in guards:
        guard.assert_not_called()


class OfflineExecutor(AgentExecutor):
    def __init__(self):
        self.started = asyncio.Event()
        self.release = asyncio.Event()

    async def execute(self, context, event_queue):
        task_id, context_id = context.task_id, context.context_id
        await event_queue.enqueue_event(
            Task(
                id=task_id,
                context_id=context_id,
                status=TaskStatus(state=TaskState.TASK_STATE_WORKING),
            )
        )
        if context.get_user_input() == "wait":
            self.started.set()
            await self.release.wait()
        state = TaskState.TASK_STATE_COMPLETED
        if context.get_user_input() == "pause":
            state = TaskState.TASK_STATE_INPUT_REQUIRED
        else:
            buffer = _TurnChunkBuffer(
                event_queue,
                task_id,
                context_id,
                AnswerArtifactState(artifact_id="answer-fixed"),
            )
            buffer.add_answer("Hello ")
            await buffer.flush()
            buffer.add_answer("world")
            await asyncio.gather(buffer.flush(), buffer.flush())
        await event_queue.enqueue_event(
            TaskStatusUpdateEvent(
                task_id=task_id,
                context_id=context_id,
                status=TaskStatus(state=state),
            )
        )

    async def cancel(self, context, event_queue):
        await event_queue.enqueue_event(
            TaskStatusUpdateEvent(
                task_id=context.task_id,
                context_id=context.context_id,
                status=TaskStatus(state=TaskState.TASK_STATE_CANCELED),
            )
        )


@pytest_asyncio.fixture
async def handler():
    executor = OfflineExecutor()
    instance = AgentCrewRequestHandlerV2(
        agent_executor=executor,
        task_store=InMemoryAgentCrewTaskStore("offline"),
        agent_card=AgentCard(
            name="Offline",
            description="Synthetic offline agent",
            version="1.0",
            skills=[
                AgentSkill(
                    id="offline",
                    name="Offline",
                    description="Synthetic offline skill",
                    tags=["offline"],
                )
            ],
            supported_interfaces=[
                AgentInterface(
                    protocol_binding="JSONRPC",
                    protocol_version="1.0",
                    url="http://offline.invalid/",
                )
            ],
            capabilities=AgentCapabilities(streaming=True),
            default_input_modes=["text/plain"],
            default_output_modes=["text/plain"],
        ),
    )
    yield instance, executor
    executor.release.set()
    await instance.aclose()
    assert not instance._background_tasks


def request(text, task_id=""):
    return SendMessageRequest(
        message=Message(
            message_id=f"message-{text}",
            context_id="context-fixed",
            task_id=task_id,
            role=Role.ROLE_USER,
            parts=[Part(text=text)],
        )
    )


@pytest.mark.asyncio
async def test_a2a_input_required_continuation_snapshot_and_terminal_replay(handler):
    instance, _ = handler
    context = ServerCallContext()
    paused = await instance.on_message_send(request("pause"), context)
    assert paused.status.state == TaskState.TASK_STATE_INPUT_REQUIRED
    completed = await instance.on_message_send(request("continue", paused.id), context)
    assert completed.id == paused.id
    assert completed.context_id == "context-fixed"
    assert completed.status.state == TaskState.TASK_STATE_COMPLETED
    assert completed.artifacts[0].artifact_id == "answer-fixed"
    assert "".join(part.text for part in completed.artifacts[0].parts) == "Hello world"
    snapshot = await instance.on_get_task(GetTaskRequest(id=completed.id), context)
    for _ in range(2):
        replay = [
            item
            async for item in instance.on_subscribe_to_task(
                SubscribeToTaskRequest(id=completed.id), context
            )
        ]
        assert replay == [snapshot]
    snapshot.status.state = TaskState.TASK_STATE_FAILED
    fresh = await instance.task_store.get(completed.id, context)
    assert fresh.status.state == TaskState.TASK_STATE_COMPLETED


@pytest.mark.asyncio
async def test_a2a_live_resubscribe_keeps_ids_and_reaches_terminal_state(handler):
    instance, executor = handler
    context = ServerCallContext()
    events = []
    first_event = asyncio.Event()

    async def consume():
        async for event in instance.on_message_send_stream(request("wait"), context):
            events.append(event)
            first_event.set()

    producer = asyncio.create_task(consume())
    try:
        await asyncio.wait_for(executor.started.wait(), 3)
        await asyncio.wait_for(first_event.wait(), 3)
        task_id = events[0].id

        async def resubscribe():
            return [
                item
                async for item in instance.on_subscribe_to_task(
                    SubscribeToTaskRequest(id=task_id), context
                )
            ]

        subscriber = asyncio.create_task(resubscribe())
        await asyncio.sleep(0)
        executor.release.set()
        replay = await asyncio.wait_for(subscriber, 3)
        await asyncio.wait_for(producer, 3)
        assert replay
        for event in replay:
            assert getattr(event, "task_id", task_id) == task_id
        saved = await instance.task_store.get(task_id, context)
        assert saved.status.state == TaskState.TASK_STATE_COMPLETED
        assert saved.context_id == "context-fixed"
    finally:
        executor.release.set()
        producer.cancel()
        await asyncio.gather(producer, return_exceptions=True)


@pytest_asyncio.fixture
async def production_route_client():
    agent = object.__new__(LocalAgent)
    agent.name = "Offline"
    agent.description = "Synthetic offline agent"
    agent.tool_definitions = {"offline": ({"description": "Offline tool"}, None, None)}
    manager = SimpleNamespace(agents={agent.name: agent}, get_agent=lambda _: agent)
    server = A2AServer(manager, base_url="http://offline.invalid", api_key="")
    try:
        task = Task(
            id="task-fixed",
            context_id="context-fixed",
            status=TaskStatus(state=TaskState.TASK_STATE_COMPLETED),
        )
        await server._task_stores[0].save(task, ServerCallContext())
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=server.app),
            base_url="http://offline.invalid",
        ) as client:
            yield client
    finally:
        await server.aclose()
        await server.aclose()


@pytest.mark.asyncio
async def test_a2a_production_v1_get_task_preserves_task_and_context_ids(
    production_route_client,
):
    response = await production_route_client.post(
        "/Offline/",
        headers={"A2A-Version": "1.0"},
        json={
            "jsonrpc": "2.0",
            "id": "request-fixed",
            "method": "GetTask",
            "params": {"id": "task-fixed"},
        },
    )
    assert response.status_code == 200
    payload = response.json()
    assert "error" not in payload, payload.get("error")
    assert payload["jsonrpc"] == "2.0"
    assert payload["id"] == "request-fixed"
    assert payload["result"]["id"] == "task-fixed"
    assert payload["result"]["contextId"] == "context-fixed"


@pytest.mark.asyncio
async def test_a2a_production_legacy_v03_tasks_get_remains_unsupported(
    production_route_client,
):
    response = await production_route_client.post(
        "/Offline/",
        json={
            "jsonrpc": "2.0",
            "id": "request-fixed",
            "method": "tasks/get",
            "params": {"id": "task-fixed"},
        },
    )
    assert response.status_code == 200
    assert response.json() == {
        "jsonrpc": "2.0",
        "id": "request-fixed",
        "error": {"code": -32601, "message": "Method not found"},
    }


def test_cursor_permission_denial_remains_a_typed_auth_failure():
    assert _is_authentication_error(PermissionDeniedError("Not allowed"))
    assert not _is_authentication_error(RuntimeError("unrelated failure"))


def test_dotenv_and_config_roundtrip(tmp_path):
    assert dotenv_values(stream=StringIO('NAME="offline value"\nEMPTY=\n')) == {
        "NAME": "offline value",
        "EMPTY": "",
    }
    for suffix in ("json", "toml"):
        path = tmp_path / f"config.{suffix}"
        config = ConfigManagement()
        config.config_path = str(path)
        config.config_data = {"name": "offline", "enabled": True}
        config.save_config()
        assert ConfigManagement(str(path)).config_data == config.config_data


def test_yaml_configuration_roundtrip():
    config = {"name": "offline", "enabled": True, "tools": ["synthetic"]}
    assert yaml.safe_load(yaml.safe_dump(config)) == config


def test_markdown_extensions_and_pygments():
    rendered = markdown.markdown(
        "| A | B |\n| --- | --- |\n| 1 | 2 |\n\n```python\nprint('offline')\n```",
        output_format="html",
        extensions=["tables", "fenced_code", "codehilite", "nl2br", "sane_lists"],
    )
    assert "<table>" in rendered
    assert 'class="codehilite"' in rendered
    assert "offline" in rendered


def test_image_optimization_and_terminal_data_uri(tmp_path, monkeypatch):
    stream = BytesIO()
    Image.new("RGB", (12, 8), "red").save(stream, format="PNG")
    raw = stream.getvalue()
    optimized = optimize_image_bytes(raw, "offline-image", str(tmp_path))
    assert optimized is not None
    with Image.open(optimized[0]) as image:
        assert image.format == "WEBP"
        assert image.size == (12, 8)
    uri = "data:image/png;base64," + base64.b64encode(raw).decode()
    decoded = DisplayHandlers._data_uri_to_image(uri)
    assert decoded.size == (12, 8)
    assert DisplayHandlers._data_uri_to_image("invalid") is None
    monkeypatch.setenv("TEXTUAL_IMAGE_RENDERER", "halfcell")
    output = StringIO()
    display = DisplayHandlers(SimpleNamespace(console=Console(file=output, width=60)))
    display.display_image_from_data_uri(uri)
    assert "Image display error" not in output.getvalue()
    assert output.getvalue()


def test_openai_chat_stream_uses_real_sdk_chunks():
    service = object.__new__(OpenAIService)
    tools = []
    response = ""
    for index, fragment in enumerate(('{"value":', "42}")):
        chunk = ChatCompletionChunk.model_validate(
            {
                "id": "chunk-fixed",
                "created": 0,
                "model": "offline",
                "object": "chat.completion.chunk",
                "choices": [
                    {
                        "index": 0,
                        "delta": {
                            "tool_calls": [
                                {
                                    "index": 0,
                                    "id": "call-fixed" if index == 0 else None,
                                    "function": {
                                        "name": "offline" if index == 0 else None,
                                        "arguments": fragment,
                                    },
                                }
                            ]
                        },
                    }
                ],
            }
        )
        response, tools, *_ = service.process_stream_chunk(chunk, response, tools)
    assert tools[0]["id"] == "call-fixed"
    assert tools[0]["name"] == "offline"
    assert tools[0]["input"] == {"value": 42}


def test_openai_responses_stream_uses_real_sdk_events():
    service = object.__new__(OpenAIResponseService)
    tools = []
    event = ResponseOutputItemAddedEvent.model_validate(
        {
            "type": "response.output_item.added",
            "sequence_number": 0,
            "output_index": 0,
            "item": {
                "type": "function_call",
                "id": "item-fixed",
                "call_id": "call-fixed",
                "name": "offline",
                "arguments": "",
            },
        }
    )
    service.process_stream_chunk(event, "", tools)
    for index, fragment in enumerate(('{"value":', "42}")):
        event = ResponseFunctionCallArgumentsDeltaEvent(
            type="response.function_call_arguments.delta",
            sequence_number=index + 1,
            output_index=0,
            item_id="item-fixed",
            delta=fragment,
        )
        service.process_stream_chunk(event, "", tools)
    assert tools[0]["id"] == "call-fixed"
    assert tools[0]["name"] == "offline"
    assert tools[0]["input"] == {"value": 42}


@pytest.mark.asyncio
async def test_mcp_in_memory_initialize_tool_call_and_shutdown():
    async def list_tools(_context, _params):
        return mcp_types.ListToolsResult(
            tools=[
                mcp_types.Tool(
                    name="echo",
                    description="Offline echo",
                    input_schema={"type": "object", "properties": {}},
                )
            ]
        )

    async def call_tool(_context, params):
        assert params.name == "echo"
        return mcp_types.CallToolResult(
            content=[mcp_types.TextContent(type="text", text=params.arguments["value"])]
        )

    server = Server("offline", on_list_tools=list_tools, on_call_tool=call_tool)
    async with (
        create_client_server_memory_streams() as (client, server_streams),
        anyio.create_task_group() as group,
    ):
        group.start_soon(
            server.run, *server_streams, server.create_initialization_options()
        )
        async with ClientSession(*client) as session:
            result = await session.initialize()
            assert result.server_info.name == "offline"
            tools = await session.list_tools()
            assert [tool.name for tool in tools.tools] == ["echo"]
            result = await session.call_tool("echo", {"value": "synthetic"})
            assert not result.is_error
            assert result.content[0].text == "synthetic"
        group.cancel_scope.cancel()


def test_anydoc_csv_integration(tmp_path):
    path = tmp_path / "offline.csv"
    path.write_text("name,value\nalpha,42\n", encoding="utf-8")
    text, document = anydoc_to_markdown_and_document(path)
    assert "alpha" in text
    assert "42" in text
    assert document is None
