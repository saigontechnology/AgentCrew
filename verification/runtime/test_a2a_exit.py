"""Offline A2A exit-status checks using real Click commands and host cleanup."""

import asyncio
import builtins
import inspect
import os
import socket
import sys
from importlib import import_module
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import click
import pytest
from click.testing import CliRunner
from loguru import logger

ROOT = Path(__file__).resolve().parents[2]
DIAGNOSTIC = (
    "Error: A2A server failed (RuntimeError). Check the server configuration.\n"
)
MISSING_PROVIDER_DIAGNOSTIC = (
    "Error: A2A server failed. Configure an LLM provider and its API key.\n"
)
PRIVATE_DETAIL = "untrusted provider detail\nsynthetic-private-value"


@pytest.fixture
def runtime(tmp_path, monkeypatch):
    for name in tuple(os.environ):
        if name not in {"PATH", "SYSTEMROOT", "WINDIR"}:
            monkeypatch.delenv(name)
    home = tmp_path / "home"
    home.mkdir()
    for name, value in {
        "HOME": home,
        "USERPROFILE": home,
        "XDG_CONFIG_HOME": home / "config",
        "XDG_DATA_HOME": home / "data",
        "XDG_CACHE_HOME": home / "cache",
        "AGENTCREW_CONFIG_PATH": home / "config.json",
        "AGENTCREW_PERSISTENCE_DIR": home / "persistents",
        "MEMORYDB_PATH": home / "memory",
        "MCP_CONFIG_PATH": home / "mcp.json",
        "SW_AGENTS_CONFIG": home / "agents.toml",
        "PYTHON_DOTENV_DISABLED": "1",
    }.items():
        monkeypatch.setenv(name, str(value))
    monkeypatch.chdir(tmp_path)
    monkeypatch.syspath_prepend(str(ROOT))
    network = Mock(side_effect=AssertionError("Network access is forbidden"))
    for method in ("connect", "connect_ex"):
        monkeypatch.setattr(socket.socket, method, network)
    monkeypatch.setattr(
        socket.socket,
        "bind",
        Mock(side_effect=AssertionError("Socket binding is forbidden")),
    )
    monkeypatch.setattr(socket, "create_connection", network)
    monkeypatch.setattr(socket, "getaddrinfo", network)
    original_import = builtins.__import__

    def import_without_gui(name, *args, **kwargs):
        if name == "PySide6" or name.startswith("PySide6."):
            raise AssertionError("A2A commands must not import the optional GUI")
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", import_without_gui)
    monkeypatch.setattr(sys, "unraisablehook", sys.unraisablehook)
    handlers = logger._core.handlers.copy()
    monkeypatch.setattr(logger, "remove", Mock())
    monkeypatch.setattr(logger, "add", Mock())
    app_code = import_module("AgentCrew.app")
    setup_code = import_module("AgentCrew.setup")
    server_code = import_module("AgentCrew.modules.a2a.server")
    mcp_code = import_module("AgentCrew.modules.mcpclient")
    for module in (app_code, setup_code, server_code, mcp_code):
        assert Path(module.__file__).resolve().is_relative_to(ROOT / "AgentCrew")
    events = []

    async def shutdown():
        events.append("shutdown")

    async def serve():
        events.append("serve")

    setup = SimpleNamespace(
        services={"llm": Mock()},
        agent_manager=SimpleNamespace(
            agents={"test-agent": Mock()}, enforce_transfer=True
        ),
        load_api_keys_from_config=Mock(),
        resolve_runtime_model=Mock(return_value=SimpleNamespace(provider="openai")),
        setup_services=Mock(return_value={"llm": Mock()}),
        setup_agents=Mock(),
        shutdown=AsyncMock(side_effect=shutdown),
    )
    config_factory = Mock()
    setup_factory = Mock(return_value=setup)
    server = SimpleNamespace(serve=AsyncMock(side_effect=serve))
    server_factory = Mock(return_value=server)
    cleanup = Mock(side_effect=lambda: events.append("mcp-cleanup"))
    logs = Mock()
    a2a_server_cls = server_code.A2AServer
    monkeypatch.setattr(app_code, "logger", logs)
    monkeypatch.setattr(app_code, "ConfigManagement", config_factory)
    monkeypatch.setattr(app_code, "ApplicationSetup", setup_factory)
    monkeypatch.setattr(server_code, "A2AServer", server_factory)
    monkeypatch.setattr(
        mcp_code.MCPSessionManager,
        "get_instance",
        Mock(return_value=SimpleNamespace(cleanup=cleanup)),
    )
    yield SimpleNamespace(
        app_code=app_code,
        setup=setup,
        config_factory=config_factory,
        setup_factory=setup_factory,
        server=server,
        server_factory=server_factory,
        a2a_server_cls=a2a_server_cls,
        cleanup=cleanup,
        events=events,
        logs=logs,
        handlers=handlers,
    )
    assert logger._core.handlers == handlers
    network.assert_not_called()


@pytest.fixture(params=["AgentCrew.main", "AgentCrew.main_docker"])
def cli_module(request, runtime):
    module = import_module(request.param)
    assert Path(module.__file__).resolve() == ROOT / "AgentCrew" / (
        request.param.split(".")[-1] + ".py"
    )
    return module


def fail_at(runtime, phase, error):
    if phase == "missing-provider":
        runtime.setup.resolve_runtime_model.return_value.provider = None
    elif phase == "resolve":
        runtime.setup.resolve_runtime_model.side_effect = error
    elif phase == "services":
        runtime.setup.setup_services.side_effect = error
    elif phase == "agents":
        runtime.setup.setup_agents.side_effect = error
    elif phase == "manager":
        runtime.setup.agent_manager = None
    elif phase == "server":
        runtime.server_factory.side_effect = error
    elif phase == "serve":
        runtime.server.serve.side_effect = error
    elif phase == "shutdown":
        runtime.setup.shutdown.side_effect = error
    elif phase == "mcp-cleanup":
        runtime.cleanup.side_effect = error
    else:
        raise AssertionError(phase)


@pytest.mark.parametrize(
    "phase",
    [
        "missing-provider",
        "resolve",
        "services",
        "agents",
        "manager",
        "server",
        "serve",
        "shutdown",
        "mcp-cleanup",
    ],
)
def test_cli_failure_exits_one_after_cleanup(cli_module, runtime, phase):
    fail_at(runtime, phase, RuntimeError(PRIVATE_DETAIL))
    result = CliRunner().invoke(cli_module.cli, ["a2a-server"])
    runtime.setup.shutdown.assert_awaited_once()
    runtime.cleanup.assert_called_once()
    assert result.exit_code == 1, f"{phase}: observed exit {result.exit_code}"
    if phase == "missing-provider":
        diagnostic = MISSING_PROVIDER_DIAGNOSTIC
    elif phase == "manager":
        diagnostic = DIAGNOSTIC.replace("RuntimeError", "ValueError")
    else:
        diagnostic = DIAGNOSTIC
    assert result.stderr == diagnostic
    assert PRIVATE_DETAIL not in result.output
    assert "Traceback" not in result.output
    if phase == "missing-provider":
        runtime.setup.setup_services.assert_not_called()
    if phase in {
        "missing-provider",
        "resolve",
        "services",
        "agents",
        "manager",
        "server",
    }:
        runtime.server.serve.assert_not_awaited()


@pytest.mark.parametrize("phase", ["config", "setup", "keys"])
def test_cli_constructor_failure_is_safe(cli_module, runtime, phase):
    if phase == "config":
        runtime.config_factory.side_effect = RuntimeError(PRIVATE_DETAIL)
    elif phase == "setup":
        runtime.setup_factory.side_effect = RuntimeError(PRIVATE_DETAIL)
    else:
        runtime.setup.load_api_keys_from_config.side_effect = RuntimeError(
            PRIVATE_DETAIL
        )
    result = CliRunner().invoke(cli_module.cli, ["a2a-server"])
    assert result.exit_code == 1
    assert result.stderr == DIAGNOSTIC
    assert PRIVATE_DETAIL not in result.output
    if phase == "config":
        runtime.setup_factory.assert_not_called()
    runtime.setup.shutdown.assert_not_awaited()
    runtime.cleanup.assert_not_called()


@pytest.mark.parametrize("standalone", [True, False])
@pytest.mark.parametrize(
    "error_type", [RuntimeError, ValueError, OSError, click.ClickException]
)
def test_cli_failure_preserves_safe_category_and_cause(
    cli_module, runtime, standalone, error_type
):
    error = error_type(PRIVATE_DETAIL)
    runtime.server.serve.side_effect = error
    result = CliRunner().invoke(
        cli_module.cli, ["a2a-server"], standalone_mode=standalone
    )
    diagnostic = DIAGNOSTIC.replace("RuntimeError", error_type.__name__)
    assert result.exit_code == 1
    assert PRIVATE_DETAIL not in result.output
    assert "Traceback" not in result.output
    if standalone:
        assert result.stderr == diagnostic
    else:
        assert result.stderr == ""
        assert isinstance(result.exception, click.ClickException)
        assert result.exception.__cause__ is error
        assert f"Error: {result.exception.format_message()}\n" == diagnostic
    runtime.setup.shutdown.assert_awaited_once()
    runtime.cleanup.assert_called_once()


def test_cli_missing_provider_preserves_typed_cause(cli_module, runtime):
    runtime.setup.resolve_runtime_model.return_value.provider = None
    result = CliRunner().invoke(cli_module.cli, ["a2a-server"], standalone_mode=False)
    assert result.exit_code == 1
    assert result.stderr == ""
    assert isinstance(result.exception, click.ClickException)
    cause = result.exception.__cause__
    assert isinstance(cause, runtime.app_code._MissingA2AProviderError)
    assert isinstance(cause, ValueError)
    assert (
        f"Error: {result.exception.format_message()}\n" == MISSING_PROVIDER_DIAGNOSTIC
    )
    runtime.setup.setup_services.assert_not_called()
    runtime.setup.shutdown.assert_awaited_once()
    runtime.cleanup.assert_called_once()


def test_cli_logging_setup_is_isolated(cli_module, runtime):
    result = CliRunner().invoke(cli_module.cli, ["a2a-server"])
    assert result.exit_code == 0, result.output
    assert result.stderr == ""
    logger.remove.assert_called_once_with(0)
    logger.add.assert_called_once()
    assert logger._core.handlers == runtime.handlers


def test_cli_success_preserves_options_and_cleanup_order(cli_module, runtime, tmp_path):
    memory_path = str(tmp_path / "memory-override")
    result = CliRunner().invoke(
        cli_module.cli,
        [
            "a2a-server",
            "--host",
            "127.0.0.1",
            "--port",
            "42123",
            "--provider",
            "openai",
            "--model-id",
            "test-model",
            "--agent-config",
            "test-agents.toml",
            "--mcp-config",
            "test-mcp.json",
            "--memory-llm",
            "openai",
            "--memory-path",
            memory_path,
            "--api-key",
            "synthetic-auth",
            "--store-type",
            "file",
            "--store-option",
            " base_dir = isolated ",
            "--store-option",
            "unused",
            "--reason-effort",
            "low",
            "--no-trusted-project",
        ],
    )
    assert result.exit_code == 0, result.output
    assert result.stderr == ""
    assert "Starting A2A server on 127.0.0.1:42123" in result.stdout
    assert "Available agents: test-agent" in result.stdout
    assert runtime.events == ["serve", "shutdown", "mcp-cleanup"]
    runtime.setup_factory.assert_called_once_with(
        runtime.config_factory.return_value, False
    )
    runtime.setup.resolve_runtime_model.assert_called_once_with("openai", "test-model")
    runtime.setup.setup_services.assert_called_once_with(
        runtime.setup.resolve_runtime_model.return_value,
        memory_llm="openai",
        need_memory=True,
        reason_effort="low",
        application_owned_llms=True,
        run_async=runtime.setup.setup_services.call_args.kwargs["run_async"],
    )
    runtime.setup.setup_agents.assert_called_once_with(
        runtime.setup.setup_services.return_value,
        "test-agents.toml",
        use_standalone_provider="openai",
        runtime_model=runtime.setup.resolve_runtime_model.return_value,
        reason_effort="low",
    )
    runtime.server_factory.assert_called_once_with(
        agent_manager=runtime.setup.agent_manager,
        host="127.0.0.1",
        port=42123,
        base_url="http://127.0.0.1:42123",
        api_key="synthetic-auth",
        store_type="file",
        store_options={"base_dir": "isolated"},
    )
    assert not runtime.setup.agent_manager.enforce_transfer
    assert os.environ["MEMORYDB_PATH"] == memory_path


@pytest.mark.parametrize(
    "phase",
    ["resolve", "services", "agents", "server", "serve", "shutdown", "mcp-cleanup"],
)
def test_application_propagates_original_failure_after_cleanup(runtime, phase):
    error = RuntimeError(PRIVATE_DETAIL)
    fail_at(runtime, phase, error)
    app = runtime.app_code.AgentCrewApplication()
    with pytest.raises(RuntimeError) as caught:
        app.run_server()
    assert caught.value is error
    runtime.setup.shutdown.assert_awaited_once()
    runtime.cleanup.assert_called_once()


@pytest.mark.parametrize("standalone", [True, False])
def test_primary_error_survives_both_cleanup_failures(cli_module, runtime, standalone):
    primary = RuntimeError("primary-private-value")
    runtime.server.serve.side_effect = primary
    runtime.setup.shutdown.side_effect = ValueError("secondary-private-value")
    runtime.cleanup.side_effect = OSError("manager-private-value")
    result = CliRunner().invoke(
        cli_module.cli, ["a2a-server"], standalone_mode=standalone
    )
    assert result.exit_code == 1
    if standalone:
        assert isinstance(result.exception, SystemExit)
        assert result.stderr == DIAGNOSTIC
    else:
        assert result.stderr == ""
        assert isinstance(result.exception, click.ClickException)
        assert result.exception.__cause__ is primary
    for detail in (
        "primary-private-value",
        "secondary-private-value",
        "manager-private-value",
    ):
        assert detail not in result.output
    runtime.logs.exception.assert_any_call(
        "Host shutdown failed after an operation error"
    )
    runtime.logs.exception.assert_any_call(
        "Host manager cleanup failed after an operation error"
    )
    assert runtime.logs.exception.call_count == 2
    runtime.setup.shutdown.assert_awaited_once()
    runtime.cleanup.assert_called_once()


@pytest.mark.parametrize(
    "error,code,diagnostic",
    [
        (KeyboardInterrupt(), 1, "\nAborted!\n"),
        (EOFError(), 1, "\nAborted!\n"),
        (click.Abort(), 1, "Aborted!\n"),
        (SystemExit(0), 0, ""),
        (SystemExit(7), 7, ""),
        (click.exceptions.Exit(0), 0, ""),
        (click.exceptions.Exit(7), 7, ""),
    ],
)
def test_cli_preserves_interrupt_and_exit_semantics(
    cli_module, runtime, error, code, diagnostic
):
    runtime.server.serve.side_effect = error
    result = CliRunner().invoke(cli_module.cli, ["a2a-server"])
    assert result.exit_code == code
    assert result.stderr == diagnostic
    runtime.setup.shutdown.assert_awaited_once()
    runtime.cleanup.assert_called_once()


@pytest.mark.parametrize("fails", [False, True])
def test_cli_cancels_pending_work_before_cleanup(cli_module, runtime, fails):
    tasks = []

    async def serve():
        started = asyncio.Event()

        async def pending_work():
            try:
                started.set()
                await asyncio.Event().wait()
            finally:
                runtime.events.append("pending-cancelled")

        tasks.append(asyncio.create_task(pending_work()))
        await started.wait()
        if fails:
            raise RuntimeError(PRIVATE_DETAIL)

    runtime.server.serve.side_effect = serve
    result = CliRunner().invoke(cli_module.cli, ["a2a-server"])
    assert result.exit_code == int(fails)
    assert result.stderr == (DIAGNOSTIC if fails else "")
    assert tasks[0].cancelled()
    assert runtime.events == ["pending-cancelled", "shutdown", "mcp-cleanup"]


def test_cli_preserves_cancellation(cli_module, runtime):
    cancelled = asyncio.CancelledError()
    runtime.server.serve.side_effect = cancelled
    with pytest.raises(asyncio.CancelledError) as caught:
        CliRunner().invoke(cli_module.cli, ["a2a-server"])
    assert caught.value is cancelled
    runtime.setup.shutdown.assert_awaited_once()
    runtime.cleanup.assert_called_once()


def test_a2a_host_defaults(cli_module, runtime):
    host_option = next(
        param
        for param in cli_module.a2a_server.params
        if isinstance(param, click.Option) and param.name == "host"
    )
    expected = {
        "AgentCrew.main": "127.0.0.1",
        "AgentCrew.main_docker": "0.0.0.0",
    }[cli_module.__name__]
    assert host_option.opts == ["--host"]
    assert host_option.default == expected
    assert (
        inspect.signature(runtime.app_code.AgentCrewApplication.run_server)
        .parameters["host"]
        .default
        == "127.0.0.1"
    )
    assert (
        inspect.signature(runtime.a2a_server_cls.__init__).parameters["host"].default
        == "127.0.0.1"
    )
