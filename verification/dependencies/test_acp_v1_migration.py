"""Offline ACP v1 migration checks using real SDK schemas and transports."""

from __future__ import annotations

import asyncio
import json
import os
import subprocess
import sys
from contextlib import ExitStack, asynccontextmanager, contextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

import pytest
from acp import PROTOCOL_VERSION, RequestError, connect_to_agent, run_agent
from acp import schema as s
from loguru import logger
from pydantic import ValidationError

from AgentCrew.modules.acp.agent import AgentCrewAcpAgent, run_acp_agent
from AgentCrew.modules.acp.client_communication import ClientCommunication
from AgentCrew.modules.acp.mcp import normalize_acp_mcp_servers
from AgentCrew.modules.acp.session_store import AcpSessionStore
from AgentCrew.modules.acp.tools import filesystem, terminal
from AgentCrew.modules.acp.tools.context import AcpSessionContext, _current_acp_session
from AgentCrew.modules.acp.tools.permission_broker import AcpPermissionBroker
from AgentCrew.modules.agents import AgentManager, LocalAgent
from AgentCrew.modules.agents.agent_response_stream import AgentResponseStream
from AgentCrew.modules.agents.base import MessageType
from AgentCrew.modules.agents.message_formatter import AgentMessageFormatter
from AgentCrew.modules.config.global_config import GlobalConfig
from AgentCrew.modules.llm.model_registry import ModelRegistry
from AgentCrew.modules.llm.service_manager import ServiceManager
from AgentCrew.modules.llm.token_usage import TokenUsage
from AgentCrew.modules.llm.types import Model
from AgentCrew.modules.mcpclient import MCPSessionManager

ROOT = Path(__file__).resolve().parents[2]
TOOL = {"id": "call-fixed", "name": "write_file", "input": {"value": "synthetic"}}


def wire(model):
    return model.model_dump(mode="json", by_alias=True, exclude_none=True)


class OfflineAgent(LocalAgent):
    def __init__(self, name):
        self.name = name
        self.description = "Synthetic offline backend"
        self.is_active = True
        self.model_id = "offline/echo"
        self.llm = SimpleNamespace(set_think=lambda _: True)
        self.tool_definitions = {"write_file": (None, None, None)}
        self.executed = []
        self.streams_closed = 0
        self.started = asyncio.Event()
        self.resync_tools_to_llm = Mock()

    def get_model(self):
        return self.model_id

    async def update_llm_service_async(self, llm):
        self.llm = llm
        self.model_id = llm.model_id

    def register_tool(self, definition, handler, service):
        tool = definition()["function"]
        self.tool_definitions[tool["name"]] = (tool, handler, service)

    def validate_tool_use(self, tool_use):
        return None

    async def execute_tool_call(self, tool_use):
        self.executed.append(tool_use)
        return {"ok": True}

    def process_messages(self, messages, callback=None, tools_enabled=True):
        async def generate(_state):
            try:
                self.started.set()
                if messages[-1].get("content") == [{"type": "text", "text": "wait"}]:
                    await asyncio.Event().wait()
                tool_uses = [] if messages[-1]["role"] == "tool" else [dict(TOOL)]
                callback(tool_uses, TokenUsage(input_tokens=2, output_tokens=1))
                yield "Synthetic answer", "Synthetic answer", ("Synthetic thought", "")
            finally:
                self.streams_closed += 1

        return AgentResponseStream(self, lambda: None, generate)

    def format_message(self, kind, data):
        if kind == MessageType.ToolResult:
            return AgentMessageFormatter(self).format_tool_result(
                data["tool_use"],
                data["tool_result"],
                data["is_error"],
                data["is_rejected"],
            )
        content = [{"type": "text", "text": data["message"]}]
        if data.get("thinking"):
            content.insert(0, {"type": "thinking", "thinking": data["thinking"][0]})
        return {
            "role": "assistant",
            "content": content,
            "tool_calls": data.get("tool_uses", []),
        }

    def extract_last_user_message_for_memory(self, history):
        return "synthetic"

    def store_memory_if_available(self, *args, **kwargs):
        return None

    def calculate_usage_cost(self, *args):
        return 0.0


@contextmanager
def offline_host(root):
    agents = {name: OfflineAgent(name) for name in ("Offline", "Other")}
    manager = SimpleNamespace(
        agents=agents,
        get_local_agent=agents.get,
        get_current_agent=lambda: agents["Offline"],
    )
    models = {
        f"offline/{name}": Model(
            id=name,
            provider="offline",
            name=name,
            description="Synthetic model",
            capabilities=["tool_use", "stream", "thinking"],
            max_context_token=1024,
        )
        for name in ("echo", "other")
    }
    registry = SimpleNamespace(models=models, get_model=models.get)
    services = SimpleNamespace(
        set_model_for_llm=Mock(),
        apply_model_defaults=Mock(),
        get_service_for_model=lambda model: SimpleNamespace(
            model_id=f"offline/{model.id}", set_think=lambda _: True
        ),
    )
    mcp_service = SimpleNamespace(
        _acp_server_configs={},
        register_tools_for_agent=AsyncMock(),
        deregister_server_tools=AsyncMock(),
    )
    mcp_manager = SimpleNamespace(initialized=True, mcp_service=mcp_service)
    with ExitStack() as stack:
        for target, value in (
            (AgentManager, manager),
            (ModelRegistry, registry),
            (ServiceManager, services),
            (MCPSessionManager, mcp_manager),
        ):
            stack.enter_context(
                patch.object(target, "get_instance", return_value=value)
            )
        stack.enter_context(
            patch.object(GlobalConfig, "read", return_value={"global_settings": {}})
        )
        stack.enter_context(patch.object(GlobalConfig, "set_last_used_model"))
        host = AgentCrewAcpAgent(
            manager, "Offline", AcpSessionStore(str(root / "sessions"))
        )
        yield host, agents, mcp_service


class OfflineClient:
    def __init__(self, choice="allow_once"):
        self.choice = choice
        self.updates = []
        self.permissions = []
        self.effects = []

    async def session_update(self, session_id, update, **kwargs):
        self.updates.append((session_id, wire(update)))

    async def request_permission(self, session_id, tool_call, options, **kwargs):
        self.permissions.append(
            (session_id, wire(tool_call), [wire(o) for o in options])
        )
        outcome = (
            {"outcome": "cancelled"}
            if self.choice == "cancelled"
            else {"outcome": "selected", "optionId": self.choice}
        )
        return s.RequestPermissionResponse.model_validate({"outcome": outcome})

    async def read_text_file(self, session_id, path, line=None, limit=None, **kwargs):
        self.effects.append(("read", session_id, path, line, limit))
        return s.ReadTextFileResponse(content="synthetic buffer")

    async def write_text_file(self, session_id, path, content, **kwargs):
        self.effects.append(("write", session_id, path, content))
        return s.WriteTextFileResponse()

    async def create_terminal(self, session_id, command, **kwargs):
        self.effects.append(("create", session_id, command, kwargs))
        return s.CreateTerminalResponse(terminal_id="terminal-fixed")

    async def wait_for_terminal_exit(self, session_id, terminal_id, **kwargs):
        return s.WaitForTerminalExitResponse(exit_code=0)

    async def terminal_output(self, session_id, terminal_id, **kwargs):
        return s.TerminalOutputResponse(output="synthetic output", truncated=False)

    async def kill_terminal(self, session_id, terminal_id, **kwargs):
        self.effects.append(("kill", session_id, terminal_id))
        return s.KillTerminalResponse()

    async def release_terminal(self, session_id, terminal_id, **kwargs):
        self.effects.append(("release", session_id, terminal_id))
        return s.ReleaseTerminalResponse()


@asynccontextmanager
async def connected(host, client, unstable=True):
    tasks = []
    writers = []

    def accept(reader, writer):
        writers.append(writer)
        tasks.append(
            asyncio.create_task(
                run_agent(host, writer, reader, use_unstable_protocol=unstable)
            )
        )

    server = await asyncio.start_server(accept, "127.0.0.1", 0)
    reader, writer = await asyncio.open_connection(
        "127.0.0.1", server.sockets[0].getsockname()[1]
    )
    conn = connect_to_agent(client, writer, reader, use_unstable_protocol=unstable)
    try:
        async with asyncio.timeout(10):
            yield conn
    finally:
        await host.aclose()
        writer.close()
        for peer in writers:
            peer.close()
        await asyncio.wait_for(conn.close(), 3)
        server.close()
        await server.wait_closed()
        await asyncio.wait_for(asyncio.gather(*tasks), 5)


@pytest.mark.asyncio
@pytest.mark.parametrize("version", [0, 1, 999])
@pytest.mark.parametrize("terminal_auth", [False, True])
async def test_initialize_negotiates_v1_without_new_capabilities(
    tmp_path, version, terminal_auth
):
    with offline_host(tmp_path) as (host, _, _):
        caps = s.ClientCapabilities(field_meta={"terminal-auth": terminal_auth})
        result = wire(await host.initialize(version, caps))
        assert result["protocolVersion"] == PROTOCOL_VERSION == 1
        caps = result["agentCapabilities"]
        assert caps["loadSession"] is True
        assert caps["mcpCapabilities"] == {"http": True, "sse": True, "acp": False}
        assert caps["promptCapabilities"]["embeddedContext"] is True
        assert {k for k, v in caps["sessionCapabilities"].items() if v is not None} == {
            "list",
            "resume",
            "close",
        }
        assert [m["id"] for m in result["authMethods"]] == ["agentcrew-auth"] + (
            ["chatgpt-codex"] if terminal_auth else []
        )
        await host.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "choice, executed",
    [
        ("allow_once", True),
        ("allow_always", True),
        ("reject_once", False),
        ("cancelled", False),
        ("unknown", False),
    ],
)
async def test_real_sdk_roundtrip_prompt_tools_permissions_and_replay(
    tmp_path, choice, executed
):
    client = OfflineClient(choice)
    with offline_host(tmp_path) as (host, agents, _):
        async with connected(host, client) as conn:
            init = await conn.initialize(
                protocol_version=1, client_capabilities=s.ClientCapabilities()
            )
            assert init.protocol_version == 1
            await conn.authenticate(method_id="agentcrew-auth")
            created = await conn.new_session(cwd=str(tmp_path), mcp_servers=[])
            sid = created.session_id
            assert sid.startswith("agentcrew-") and len(sid) == 42
            assert created.modes.current_mode_id == "Offline"
            response = await conn.prompt(
                session_id=sid, prompt=[s.TextContentBlock(text="hello")]
            )
            assert response.stop_reason == "end_turn"
            assert bool(agents["Offline"].executed) is executed
            assert agents["Offline"].streams_closed == 2
            assert _current_acp_session.get() is None
            updates = [u for session, u in client.updates if session == sid]
            assert any(u["sessionUpdate"] == "agent_thought_chunk" for u in updates)
            start = next(u for u in updates if u["sessionUpdate"] == "tool_call")
            done = next(u for u in updates if u["sessionUpdate"] == "tool_call_update")
            assert start["toolCallId"] == done["toolCallId"] == "call-fixed"
            assert start["rawInput"] == TOOL["input"]
            assert done["status"] == ("completed" if executed else "failed")
            assert done["content"][0]["type"] == "content"
            assert done["content"][0]["content"]["type"] == "text"
            assert done["rawOutput"] == (
                {"ok": True} if executed else "Tool execution rejected by user."
            )
            assert client.permissions[0][1]["toolCallId"] == "call-fixed"
            assert len(client.permissions) == 1
            listed = await conn.list_sessions(cwd=str(tmp_path))
            assert [item.session_id for item in listed.sessions] == [sid]
            await conn.set_session_mode(session_id=sid, mode_id="Other")
            await conn.set_config_option(
                session_id=sid, config_id="model", value="offline/other"
            )
            await conn.set_config_option(
                session_id=sid, config_id="thought_level", value="low"
            )
            assert host._sessions[sid].model_id == "offline/other"
            with pytest.raises(RequestError):
                await conn.set_config_option(
                    session_id=sid, config_id="model", value="missing/model"
                )
            await conn.close_session(session_id=sid)
            assert sid not in host._sessions
            await conn.resume_session(session_id=sid, cwd=str(tmp_path), mcp_servers=[])
            assert host._sessions[sid].agent_name == "Other"
            assert host._sessions[sid].thought_level == "low"
            before = len(client.updates)
            await conn.load_session(session_id=sid, cwd=str(tmp_path), mcp_servers=[])
            replay = [u for _, u in client.updates[before:]]
            assert any(u["sessionUpdate"] == "user_message_chunk" for u in replay)
            assert any(u.get("toolCallId") == "call-fixed" for u in replay)
            assert host._sessions[sid].current_task is None


@pytest.mark.asyncio
async def test_stable_only_transport_and_cancel_cleanup(tmp_path):
    client = OfflineClient()
    with offline_host(tmp_path) as (host, agents, _):
        async with connected(host, client, unstable=False) as conn:
            await conn.initialize(protocol_version=1)
            sid = (await conn.new_session(cwd=str(tmp_path))).session_id
            task = asyncio.create_task(
                conn.prompt(session_id=sid, prompt=[s.TextContentBlock(text="wait")])
            )
            await asyncio.wait_for(agents["Offline"].started.wait(), 3)
            await conn.cancel(session_id=sid)
            assert (await asyncio.wait_for(task, 3)).stop_reason == "cancelled"
            assert host._sessions[sid].current_task is None
            assert agents["Offline"].streams_closed == 1
            await conn.close_session(session_id=sid)
            await conn.resume_session(session_id=sid, cwd=str(tmp_path))
            await conn.close_session(session_id=sid)
        assert host._sessions == {} and host._session_locks == {}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "choice, expected",
    [
        ("allow_once", "allow_once"),
        ("allow_always", "allow_once"),
        ("reject_once", "reject"),
        ("reject_always", "reject"),
        ("cancelled", "reject"),
        ("unknown", "reject"),
    ],
)
async def test_permission_outcomes_and_fail_closed(choice, expected):
    client = OfflineClient(choice)
    broker = AcpPermissionBroker(client, "session-fixed")
    assert await broker.request_permission(TOOL) == expected
    if choice == "allow_always":
        assert await broker.request_permission(TOOL) == "allow_once"
        assert len(client.permissions) == 1
    if choice == "reject_always":
        assert await broker.request_permission(TOOL) == "reject"
        assert len(client.permissions) == 1
    client.request_permission = AsyncMock(side_effect=ValueError("synthetic failure"))
    assert (
        await AcpPermissionBroker(client, "session-fixed").request_permission(TOOL)
        == "reject"
    )
    assert (
        await AcpPermissionBroker(None, "session-fixed").request_permission(TOOL)
        == "reject"
    )


@pytest.mark.asyncio
async def test_actual_filesystem_and_terminal_boundaries_with_sdk_transport(
    tmp_path, monkeypatch
):
    for module, names in (
        (filesystem, ("_local_read_file", "_local_write_file")),
        (
            terminal,
            (
                "_local_run_command",
                "_local_check_command_status",
                "_local_terminate_command",
            ),
        ),
    ):
        for name in names:
            monkeypatch.setattr(
                module,
                name,
                AsyncMock(side_effect=AssertionError("local fallback must not run")),
            )
    client = OfflineClient()
    with offline_host(tmp_path) as (host, agents, _):
        async with connected(host, client) as conn:
            caps = s.ClientCapabilities(
                fs=s.FileSystemCapabilities(read_text_file=True, write_text_file=True),
                terminal=True,
            )
            await conn.initialize(protocol_version=1, client_capabilities=caps)
            sid = (await conn.new_session(cwd=str(tmp_path))).session_id
            state = host._sessions[sid]
            await host._tool_manager.ensure_tools_for_session(sid, state)
            assert {"acp_read_file", "acp_write_file", "acp_run_command"} <= agents[
                "Offline"
            ].tool_definitions.keys()
            ctx = AcpSessionContext(
                host._conn, sid, caps, state.tool_state.acp_active_terminals
            )
            token = _current_acp_session.set(ctx)
            try:
                path = str(tmp_path / "fictional.txt")
                assert (
                    "synthetic buffer"
                    in await filesystem.get_acp_read_file_tool_handler()(
                        file_path=path, start_line=2, end_line=4
                    )
                )
                assert (
                    "successfully via ACP"
                    in await filesystem.get_acp_write_file_tool_handler()(
                        file_path=path, write_blocks="synthetic"
                    )
                )
                assert not Path(path).exists()
                blocked = await terminal.get_acp_run_command_tool_handler()(
                    command="synthetic-command",
                    working_dir="/workspace/offline-fixture",
                )
                assert blocked == "Error: command blocked by security policy"
                from AgentCrew.modules.command_execution import constants

                monkeypatch.setattr(
                    constants,
                    "PROHIBITED_WORKING_PATHS",
                    {"linux": ["/etc"], "darwin": ["/etc"], "win32": []},
                )
                result = await terminal.get_acp_run_command_tool_handler()(
                    command="synthetic-command argument",
                    working_dir="/workspace/offline-fixture",
                    env_vars={"SYNTHETIC": "value"},
                )
                assert "synthetic output" in result and "exit code: 0" in result
                assert ctx.active_terminals == {}
                assert ("read", sid, path, 2, 3) in client.effects
                assert ("release", sid, "terminal-fixed") in client.effects
                assert (
                    "blocked by security policy"
                    in await terminal.get_acp_run_command_tool_handler()(
                        command="synthetic-command",
                        working_dir="/workspace/offline-fixture",
                        env_vars={"PATH": "blocked"},
                    )
                )
                state.tool_state.acp_active_terminals["cmd-fixed"] = "terminal-left"
                await host.cancel(sid)
                assert ("kill", sid, "terminal-left") in client.effects
                assert ("release", sid, "terminal-left") in client.effects
            finally:
                _current_acp_session.reset(token)
            await conn.close_session(session_id=sid)
            assert "write_file" in agents["Offline"].tool_definitions
            assert "acp_write_file" not in agents["Offline"].tool_definitions


@pytest.mark.asyncio
async def test_mcp_generated_models_normalization_and_cleanup(tmp_path):
    servers = [
        s.McpServerStdio(
            name="offline",
            command="never-execute",
            args=["synthetic"],
            env=[s.EnvVariable(name="SYNTHETIC", value="value")],
        ),
        s.HttpMcpServer(
            type="http",
            name="http",
            url="https://offline.invalid/mcp",
            headers=[s.HttpHeader(name="X-Synthetic", value="value")],
        ),
        s.SseMcpServer(
            type="sse", name="sse", url="https://offline.invalid/sse", headers=[]
        ),
    ]
    configs = normalize_acp_mcp_servers("agentcrew-fixed", "Offline", servers)
    assert len(configs) == 3
    assert configs[0].env == {"SYNTHETIC": "value"}
    assert configs[1].headers == {"X-Synthetic": "value"}
    with offline_host(tmp_path) as (host, _, service):
        async with connected(host, OfflineClient()) as conn:
            await conn.initialize(protocol_version=1)
            sid = (
                await conn.new_session(cwd=str(tmp_path), mcp_servers=servers)
            ).session_id
            assert service.register_tools_for_agent.await_count == 3
            assert len(service._acp_server_configs) == 3
            await conn.close_session(session_id=sid)
            assert service.deregister_server_tools.await_count == 3
            assert service._acp_server_configs == {}
    with pytest.raises(ValidationError):
        s.NewSessionRequest(
            cwd=str(tmp_path),
            mcp_servers=[{"name": "bad", "command": 123, "args": [], "env": []}],
        )


@pytest.mark.asyncio
async def test_usage_and_content_wire_aliases():
    client = OfflineClient()
    comm = ClientCommunication()
    comm.conn = client
    await comm.send_agent_message("session-fixed", "answer")
    await comm.send_thought_chunk("session-fixed", "thought")
    await comm.send_tool_started("session-fixed", TOOL)
    await comm.send_tool_completed("session-fixed", TOOL, {"ok": False}, True)
    await comm.send_usage_update(
        "session-fixed", TokenUsage(input_tokens=2), 0.0, 1024, 2
    )
    for sid, update in client.updates:
        payload = {"sessionId": sid, "update": update}
        assert wire(s.SessionNotification.model_validate(payload)) == payload
        assert "session_update" not in update and "tool_call_id" not in update
    assert client.updates[-1][1]["_meta"]["input_tokens"] == 2


@pytest.mark.asyncio
async def test_entrypoint_owns_cleanup_without_changing_transport(tmp_path):
    with (
        offline_host(tmp_path) as (host, _, _),
        patch("AgentCrew.modules.acp.agent.AgentCrewAcpAgent", return_value=host),
        patch("acp.run_agent", new_callable=AsyncMock) as runner,
    ):
        await run_acp_agent(host.agent_manager)
        runner.assert_awaited_once_with(host, use_unstable_protocol=True)
        assert host._closing and host._sessions == {}


@pytest.mark.parametrize(
    "client_python, expected_sdk_version",
    [
        pytest.param(sys.executable, "1.1.0", id="target"),
        pytest.param(os.environ.get("ACP_OLD_CLIENT_PYTHON"), "0.12.1", id="legacy"),
    ],
)
def test_isolated_stdio_client_roundtrip(tmp_path, client_python, expected_sdk_version):
    if client_python is None:
        pytest.fail(
            "Set ACP_OLD_CLIENT_PYTHON to an isolated actual 0.12.1 SDK environment"
        )
    env = {
        "PATH": os.environ.get("PATH", ""),
        "HOME": str(tmp_path),
        "PYTHONPATH": str(ROOT),
        "PYTHON_DOTENV_DISABLED": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
    }
    result = subprocess.run(
        [
            client_python,
            "-B",
            str(Path(__file__).with_name("acp_compat_client.py")),
            sys.executable,
            str(Path(__file__)),
            str(tmp_path),
        ],
        env=env,
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    expected_marker = f"ACP {expected_sdk_version} stdio v1 compatibility passed"
    assert expected_marker in result.stdout.splitlines(), (
        f"ACP client SDK version mismatch: expected {expected_sdk_version}; "
        f"probe output: {result.stdout!r}"
    )


@pytest.mark.asyncio
async def test_stdio_stdout_contains_only_valid_jsonrpc_and_wire_aliases(tmp_path):
    env = {
        "PATH": os.environ.get("PATH", ""),
        "HOME": str(tmp_path),
        "PYTHONPATH": str(ROOT),
        "PYTHON_DOTENV_DISABLED": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
    }
    process = await asyncio.create_subprocess_exec(
        sys.executable,
        "-B",
        str(Path(__file__)),
        str(tmp_path),
        cwd=tmp_path,
        env=env,
        stdin=asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )

    async def send(payload):
        process.stdin.write((json.dumps(payload) + "\n").encode())
        await process.stdin.drain()

    async def receive():
        line = await asyncio.wait_for(process.stdout.readline(), 5)
        assert line, "Unexpected protocol EOF"
        frame = json.loads(line)
        assert frame["jsonrpc"] == "2.0"
        return frame

    try:
        await send(
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "initialize",
                "params": {"protocolVersion": 1},
            }
        )
        assert (await receive())["result"]["protocolVersion"] == 1
        await send(
            {
                "jsonrpc": "2.0",
                "id": 2,
                "method": "session/new",
                "params": {"cwd": str(tmp_path), "mcpServers": []},
            }
        )
        sid = (await receive())["result"]["sessionId"]
        await send(
            {
                "jsonrpc": "2.0",
                "id": 3,
                "method": "session/prompt",
                "params": {
                    "sessionId": sid,
                    "prompt": [{"type": "text", "text": "hello"}],
                },
            }
        )
        updates = []
        while True:
            frame = await receive()
            if frame.get("method") == "session/request_permission":
                assert frame["params"]["sessionId"] == sid
                await send(
                    {
                        "jsonrpc": "2.0",
                        "id": frame["id"],
                        "result": {
                            "outcome": {"outcome": "selected", "optionId": "allow_once"}
                        },
                    }
                )
            elif frame.get("method") == "session/update":
                assert frame["params"]["sessionId"] == sid
                updates.append(frame["params"]["update"])
            elif frame.get("id") == 3:
                assert frame["result"]["stopReason"] == "end_turn"
                break
        start = next(u for u in updates if u["sessionUpdate"] == "tool_call")
        assert start["toolCallId"] == "call-fixed" and "rawInput" in start
        process.stdin.close()
        assert await asyncio.wait_for(process.wait(), 5) == 0
        assert await process.stdout.read() == b""
    finally:
        if process.returncode is None:
            process.kill()
            await process.wait()


async def serve(root):
    logger.remove()
    with (
        offline_host(root) as (host, _, _),
        patch("AgentCrew.modules.acp.agent.AgentCrewAcpAgent", return_value=host),
    ):
        await run_acp_agent(host.agent_manager)


if __name__ == "__main__":
    asyncio.run(serve(Path(sys.argv[1])))
