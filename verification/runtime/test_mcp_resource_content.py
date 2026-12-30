"""Offline MCP resource results through A2A history and provider conversion."""

import asyncio
import copy
import json
import socket
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from mcp.types import (
    BlobResourceContents,
    ReadResourceResult,
    Resource,
    TextResourceContents,
)
from openai.types.chat import ChatCompletionToolMessageParam
from pydantic import TypeAdapter, ValidationError

from AgentCrew.modules.a2a.tool_executor import ToolCallResult, ToolExecutor
from AgentCrew.modules.agents.local_agent import LocalAgent
from AgentCrew.modules.agents.message_formatter import AgentMessageFormatter
from AgentCrew.modules.agents.tool_result_summary import AgentToolResultCoordinator
from AgentCrew.modules.anthropic.service import AnthropicService
from AgentCrew.modules.events.hooks import HookRegistry
from AgentCrew.modules.mcpclient import service as mcp_service
from AgentCrew.modules.mcpclient.service import MCPService
from AgentCrew.modules.memory import resources as provenance
from AgentCrew.modules.openai.response_service import OpenAIResponseService
from AgentCrew.modules.openai.service import OpenAIService

ROOT = Path(__file__).resolve().parents[2]
URI = "fixture://resources/example.txt"
TEXT = "Fictional resource content: café\nSecond line."


@pytest.fixture(autouse=True)
def offline(monkeypatch, tmp_path):
    def reject(*args, **kwargs):
        raise AssertionError("Network access is forbidden")

    monkeypatch.setattr(socket.socket, "connect", reject)
    monkeypatch.setattr(socket.socket, "connect_ex", reject)
    monkeypatch.setattr(socket, "create_connection", reject)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))
    assert Path(mcp_service.__file__).resolve() == (
        ROOT / "AgentCrew/modules/mcpclient/service.py"
    )
    registry = object.__new__(HookRegistry)
    registry._initialized = True
    registry._hooks = {}
    registry._registration_counter = 0
    monkeypatch.setattr(HookRegistry, "_instance", registry)
    monkeypatch.setattr(provenance, "_EXTRACTORS", provenance._EXTRACTORS.copy())


@pytest.fixture
def harness():
    service = object.__new__(MCPService)
    service.file_handler = None
    service.server_resources = {"fixture": [{"uri": URI, "name": "Example"}]}
    service._get_server_config = Mock(return_value=SimpleNamespace(name="fixture"))
    session = SimpleNamespace(
        list_resources=AsyncMock(
            return_value=SimpleNamespace(
                resources=[
                    Resource(
                        uri=URI,
                        name="Example",
                        description="Fictional café",
                        mime_type="text/plain",
                    )
                ],
                next_cursor=None,
            )
        ),
        read_resource=AsyncMock(
            return_value=ReadResourceResult(
                contents=[
                    TextResourceContents(uri=URI, mime_type="text/plain", text=TEXT)
                ]
            )
        ),
    )
    service._create_session = AsyncMock(return_value=(session, object()))
    service._close_session = AsyncMock()

    async def replace(server, resources):
        service.server_resources[server] = resources

    service._replace_server_resources = AsyncMock(side_effect=replace)
    service._publish_refreshed_mcp_resources = Mock()
    llm = object.__new__(OpenAIService)
    llm.tool_handlers = {}
    agent = object.__new__(LocalAgent)
    agent.name = "Offline fixture"
    agent.services = {}
    agent.history = []
    agent.llm = llm
    agent._memory_coordinator = Mock()
    agent._tool_result_coordinator = AgentToolResultCoordinator(
        agent, AgentMessageFormatter(agent)
    )
    agent.validate_tool_use = Mock(return_value=None)

    def register(definition, factory, service_instance):
        llm.tool_handlers[definition()["function"]["name"]] = factory(service_instance)

    agent.register_tool = register
    service._register_get_resource_tool(agent, "fixture-id", "fixture")
    service._register_refresh_resources_tool(agent, "fixture", require_active=False)
    store = SimpleNamespace(append_history=AsyncMock())
    executor = ToolExecutor(store, agent.name, lambda: None)
    return SimpleNamespace(
        service=service, session=session, agent=agent, store=store, executor=executor
    )


async def execute(harness, name, arguments=None, *, parallel=True):
    call = {"id": "fixture-call", "name": name, "input": arguments or {}}
    if parallel:
        result = await harness.executor.execute_tool_calls(
            harness.agent,
            "task",
            "context",
            [call],
            harness.agent.history,
            SimpleNamespace(),
            "owner",
            AsyncMock(return_value=asyncio.Event()),
        )
    else:
        result = await harness.executor.execute_single_tool(
            harness.agent,
            "task",
            "context",
            call,
            harness.agent.history,
            SimpleNamespace(),
            "owner",
            AsyncMock(return_value=asyncio.Event()),
        )
    assert result == ToolCallResult.CONTINUE
    message = harness.agent.history[-1]
    assert harness.store.append_history.call_args.args[1] is message
    return message


def chat_content(message):
    converted = object.__new__(OpenAIService)._convert_internal_format(
        [copy.deepcopy(message)]
    )[0]
    validated = TypeAdapter(ChatCompletionToolMessageParam).validate_python(converted)
    content = validated["content"]
    return content if isinstance(content, str) else list(content)


@pytest.mark.asyncio
@pytest.mark.parametrize("parallel", [False, True])
@pytest.mark.parametrize("empty", [False, True])
async def test_refresh_is_provider_safe_and_keeps_resource_metadata(
    harness, empty, parallel
):
    second_uri = "ui://screens/example%20screen.html?view=grid&language=vi#section-2"
    expected_resources = [
        {
            "uri": URI,
            "name": "Example",
            "title": "Màn hình\nDetails",
            "description": "Fictional café\nSecond line.",
            "mimeType": "text/plain",
        },
        {"uri": second_uri, "name": "Minimal resource"},
    ]
    if empty:
        harness.session.list_resources.return_value.resources = []
        expected_resources = []
        expected_text = "### Server: `fixture`\n\nNo resources available."
    else:
        first_resource = harness.session.list_resources.return_value.resources[0]
        first_resource.title = "Màn hình\nDetails"
        first_resource.description = "Fictional café\nSecond line."
        harness.session.list_resources.return_value.resources.append(
            Resource(uri=second_uri, name="Minimal resource")
        )
        expected_text = (
            "### Server: `fixture`\n\n"
            "- Resource\n"
            f"  - **uri**: `{URI}`\n"
            "  - **name**: Example\n"
            "  - **title**: Màn hình\n    Details\n"
            "  - **description**: Fictional café\n    Second line.\n"
            "  - **mimeType**: text/plain\n"
            "- Resource\n"
            f"  - **uri**: `{second_uri}`\n"
            "  - **name**: Minimal resource"
        )
    message = await execute(harness, "fixture__refresh_resources", parallel=parallel)
    content = chat_content(message)
    assert content == [{"type": "text", "text": expected_text}]
    assert harness.service.server_resources["fixture"] == expected_resources
    harness.service._replace_server_resources.assert_awaited_once_with(
        "fixture", expected_resources
    )
    harness.service._close_session.assert_awaited_once()
    harness.service._publish_refreshed_mcp_resources.assert_called_once_with(
        "fixture",
        expected_resources,
        harness.agent,
        require_active=False,
    )
    anthropic = object.__new__(AnthropicService)._convert_internal_format(
        [copy.deepcopy(message)]
    )
    assert anthropic[0]["content"][0]["content"] == content
    responses = object.__new__(OpenAIResponseService)
    responses._provider_name = "openai"
    responses.model = "fixture-model"
    output = responses._convert_internal_format([message])[0]
    assert json.loads(output["output"]) == content


@pytest.mark.asyncio
@pytest.mark.parametrize("text", [TEXT, "", "<html><body>Fictional HTML</body></html>"])
async def test_text_get_resource_content_reaches_chat_provider(harness, text):
    harness.session.read_resource.return_value.contents[0].text = text
    message = await execute(harness, "fixture__get_resource", {"uri": URI})
    assert isinstance(message["content"], provenance.ResourceToolResult)
    assert message["content"].accessed is True
    content = chat_content(message)
    assert len(content) == 1
    assert content[0]["type"] == "text"
    assert content[0]["text"].endswith("\n\n" + text)
    harness.session.read_resource.assert_awaited_once_with(URI)
    harness.service._close_session.assert_awaited_once()


@pytest.mark.asyncio
async def test_mixed_resource_and_nontext_fallback_contracts_unchanged(harness):
    harness.session.read_resource.return_value.contents.append(
        BlobResourceContents(
            uri="fixture://resources/file.pdf",
            mime_type="application/pdf",
            blob="ZmljdGlvbmFs",
        )
    )
    harness.service._get_file_handler = Mock(
        return_value=SimpleNamespace(
            async_process_file=AsyncMock(
                side_effect=[{"type": "text", "text": TEXT}, None]
            )
        )
    )
    message = await execute(harness, "fixture__get_resource", {"uri": URI})
    assert message["content"].accessed is True
    assert message["content"][0] == {"type": "text", "text": TEXT}
    assert "Unsupported MIME type: application/pdf" in message["content"][1]["text"]
    assert chat_content(message) == message["content"]


@pytest.mark.asyncio
async def test_image_resource_fallback_keeps_image_block(harness, monkeypatch):
    monkeypatch.setattr(mcp_service, "optimize_image_data_uri", lambda uri: uri)
    harness.session.read_resource.return_value.contents = [
        BlobResourceContents(uri=URI, mime_type="image/png", blob="ZmljdGlvbmFs")
    ]
    harness.service._get_file_handler = Mock(
        return_value=SimpleNamespace(async_process_file=AsyncMock(return_value=None))
    )
    message = await execute(harness, "fixture__get_resource", {"uri": URI})
    assert message["content"].accessed is True
    assert message["content"] == [
        {
            "type": "image_url",
            "image_url": {"url": "data:image/png;base64,ZmljdGlvbmFs"},
        }
    ]
    anthropic = object.__new__(AnthropicService)._convert_internal_format([message])
    assert anthropic[0]["content"][0]["content"][0]["type"] == "image"
    harness.service._close_session.assert_awaited_once()


def test_resources_envelope_reproduces_reported_iterator_signature():
    message = {
        "role": "tool",
        "tool_call_id": "fixture-call",
        "content": {"resources": []},
    }
    validated = TypeAdapter(ChatCompletionToolMessageParam).validate_python(message)
    with pytest.raises(ValidationError) as error:
        list(validated["content"])
    assert error.value.errors()[0]["type"] == "dict_type"
    assert error.value.errors()[0]["input"] == "resources"


@pytest.mark.asyncio
@pytest.mark.parametrize("tool", ["get_resource", "refresh_resources"])
async def test_read_or_refresh_failure_closes_session_and_is_provider_safe(
    harness, tool
):
    if tool == "get_resource":
        harness.session.read_resource.side_effect = OSError("Fictional read failure")
    else:
        harness.session.list_resources.side_effect = OSError("Fictional list failure")
    message = await execute(
        harness, f"fixture__{tool}", {"uri": URI} if tool == "get_resource" else {}
    )
    content = chat_content(message)
    if tool == "get_resource":
        assert message["content"].accessed is False
        assert "Fictional read failure" in content[0]["text"]
    else:
        assert content.startswith("ERROR:")
        assert "Fictional list failure" in content
        harness.service._replace_server_resources.assert_not_awaited()
        harness.service._publish_refreshed_mcp_resources.assert_not_called()
    harness.service._close_session.assert_awaited_once()
