"""Job mode must be a machine interface: result or one stderr error, nothing else."""

from __future__ import annotations

import importlib
import os
import sys
from urllib.parse import urlparse

import pytest
from click.testing import CliRunner
from loguru import logger

from AgentCrew.modules.agents.manager import AgentManager
from AgentCrew.modules.config import ConfigManagement
from AgentCrew.modules.config.global_config import GlobalConfig
from AgentCrew.modules.llm.model_registry import ModelRegistry
from AgentCrew.modules.llm.model_selection import RuntimeModelInput
from AgentCrew.modules.llm.service_manager import ServiceManager
from AgentCrew.setup import (
    OUTPUT_MODE_ENV,
    ApplicationSetup,
    _begin_job_output_mode,
    _end_job_output_mode,
    job_output_mode,
)
from tests.test_model_selection_precedence import (
    OPENAI_DEFAULT,
    _failing_service_fakes,
    _FakeLlmManager,
    _FakeRegistry,
    _install_fake_modules,
)


def _runtime() -> RuntimeModelInput:
    return RuntimeModelInput(
        provider="openai",
        explicit_provider=True,
        explicit_model_id=None,
        detected_model_id=None,
    )


@pytest.fixture
def job_setup(monkeypatch):
    AgentManager._instance = None
    registry = _FakeRegistry([OPENAI_DEFAULT])
    llm_manager = _FakeLlmManager(registry)
    monkeypatch.setattr(ModelRegistry, "get_instance", staticmethod(lambda: registry))
    monkeypatch.setattr(
        ServiceManager, "get_instance", staticmethod(lambda: llm_manager)
    )
    monkeypatch.setattr(GlobalConfig, "get_last_used_model", lambda self=None: None)
    monkeypatch.setattr(GlobalConfig, "get_last_used_provider", lambda self=None: None)
    monkeypatch.setattr(
        GlobalConfig, "set_last_used_model", lambda self, model_id, provider: None
    )
    monkeypatch.delenv("TAVILY_API_KEY", raising=False)
    monkeypatch.delenv("FIRECRAWL_API_KEY", raising=False)
    monkeypatch.delenv("KEENABLE_API_KEY", raising=False)
    monkeypatch.delenv("TINYFISH_API_KEY", raising=False)
    monkeypatch.setenv("WEB_SEARCH_PROVIDER", "tavily")
    monkeypatch.delenv(OUTPUT_MODE_ENV, raising=False)

    import AgentCrew.modules.web_search.service as web_search_service
    from AgentCrew.modules import web_search

    monkeypatch.setattr(
        web_search_service, "load_dotenv", lambda *args, **kwargs: False
    )
    fakes = _failing_service_fakes()
    fakes.pop("AgentCrew.modules.web_search", None)
    _install_fake_modules(monkeypatch, fakes)
    monkeypatch.setitem(sys.modules, "AgentCrew.modules.web_search", web_search)

    setup = ApplicationSetup(ConfigManagement(), trusted_project_plugins=False)
    yield setup
    AgentManager._instance = None


def _capture_logs():
    logged: list[str] = []

    def _record(message):
        logged.append(str(message))

    memory_sink = logger.add(_record, level="WARNING", format="{message}")
    stderr_sink = logger.add(sys.stderr, level="WARNING", format="{message}")
    return logged, memory_sink, stderr_sink


def test_missing_tavily_key_is_silent_on_stdio_in_job_mode(
    job_setup, monkeypatch, capsys
):
    logged, memory_sink, stderr_sink = _capture_logs()
    monkeypatch.setenv(OUTPUT_MODE_ENV, "job")
    try:
        services = job_setup.setup_services(_runtime(), need_memory=False)
        captured = capsys.readouterr()
    finally:
        logger.remove(memory_sink)
        logger.remove(stderr_sink)

    assert services["web_search"] is None
    assert "Web search tools not available" not in captured.out
    assert "TAVILY_API_KEY" not in captured.out
    assert "Web search tools not available" not in captured.err
    assert "TAVILY_API_KEY" not in captured.err
    assert any("TAVILY_API_KEY not found" in message for message in logged)


def test_missing_tavily_key_outside_job_mode_goes_to_stderr(job_setup, capsys):
    services = job_setup.setup_services(_runtime(), need_memory=False)
    captured = capsys.readouterr()

    assert services["web_search"] is None
    assert "Web search tools not available" not in captured.out
    assert "TAVILY_API_KEY not found" in captured.err
    reported = [
        urlparse(token.rstrip(".,;:)"))
        for token in captured.err.split()
        if "://" in token
    ]
    assert any(
        parsed.scheme == "https"
        and parsed.hostname == "app.tavily.com"
        and parsed.path in {"", "/"}
        for parsed in reported
    )


def test_job_output_mode_restores_previous_value(monkeypatch):
    monkeypatch.setenv(OUTPUT_MODE_ENV, "console")
    with job_output_mode():
        assert os.environ[OUTPUT_MODE_ENV] == "job"
    assert os.environ[OUTPUT_MODE_ENV] == "console"

    monkeypatch.delenv(OUTPUT_MODE_ENV, raising=False)
    previous, restore_logs = _begin_job_output_mode()
    try:
        assert os.environ[OUTPUT_MODE_ENV] == "job"
        assert previous is None
    finally:
        _end_job_output_mode(previous, restore_logs)
    assert OUTPUT_MODE_ENV not in os.environ


def test_run_job_sets_output_mode_before_service_setup(monkeypatch):
    from AgentCrew.app import AgentCrewApplication

    seen = {}

    def resolve_runtime_model(self, provider, model_id):
        return RuntimeModelInput(
            provider="openai",
            explicit_provider=True,
            explicit_model_id=None,
            detected_model_id=None,
        )

    def setup_services(self, runtime, **kwargs):
        seen["mode"] = os.environ.get(OUTPUT_MODE_ENV)
        raise RuntimeError("stop after setup")

    monkeypatch.delenv(OUTPUT_MODE_ENV, raising=False)
    monkeypatch.setenv(
        "AGENTCREW_CONFIG_PATH", "/tmp/agentcrew-job-output-missing-config.json"
    )
    monkeypatch.setattr(
        ApplicationSetup, "resolve_runtime_model", resolve_runtime_model
    )
    monkeypatch.setattr(ApplicationSetup, "setup_services", setup_services)

    app = AgentCrewApplication(False)
    with pytest.raises(RuntimeError, match="stop after setup"):
        app.run_job(task="do it", provider="openai")

    assert seen["mode"] == "job"
    assert OUTPUT_MODE_ENV not in os.environ


def _patch_job_result(monkeypatch, result):
    def run_job(self, *args, **kwargs):
        if isinstance(result, BaseException):
            raise result
        return result

    monkeypatch.setattr("AgentCrew.app.AgentCrewApplication.run_job", run_job)
    monkeypatch.delenv(OUTPUT_MODE_ENV, raising=False)
    monkeypatch.setenv(
        "AGENTCREW_CONFIG_PATH", "/tmp/agentcrew-job-output-missing-config.json"
    )


@pytest.mark.parametrize("cli_module", ["AgentCrew.main", "AgentCrew.main_docker"])
def test_job_success_stdout_is_only_the_result(cli_module, monkeypatch):
    _patch_job_result(monkeypatch, '{"ok": true}')
    module = importlib.import_module(cli_module)
    result = CliRunner().invoke(module.job, ["do it"])

    assert result.exit_code == 0
    assert result.stdout == '{"ok": true}\n'
    assert result.stderr == ""
    assert OUTPUT_MODE_ENV not in os.environ


@pytest.mark.parametrize("cli_module", ["AgentCrew.main", "AgentCrew.main_docker"])
def test_job_failure_emits_one_stderr_error_without_traceback(cli_module, monkeypatch):
    _patch_job_result(monkeypatch, RuntimeError("job exploded"))
    module = importlib.import_module(cli_module)
    result = CliRunner().invoke(module.job, ["do it"])

    assert result.exit_code == 1
    assert result.stdout == ""
    assert "Traceback" not in result.stdout
    assert "Traceback" not in result.stderr
    assert result.stderr == "❌ Error: job exploded\n"
    assert OUTPUT_MODE_ENV not in os.environ
