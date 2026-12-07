"""Offline regressions for model-aware startup reasoning fallback."""

import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

import pytest

from AgentCrew import setup
from AgentCrew.modules.agents import AgentManager, LocalAgent
from AgentCrew.modules.llm.model_registry import ModelRegistry
from AgentCrew.modules.llm.model_selection import RuntimeModelInput
from AgentCrew.modules.llm.reasoning_selection import (
    ReasoningSelection,
    ReasoningSource,
    apply_reasoning_to_service,
    apply_startup_reasoning,
    resolve_reasoning_selection,
)
from AgentCrew.modules.llm.service_manager import ServiceManager
from AgentCrew.modules.llm.types import Model


class ReasoningService:
    """Model provider acceptance and record reasoning requests without I/O."""

    def __init__(self, model, accepted=("low",), rejection="false", strict=False):
        self.provider_name = model.provider
        self.model = model.id
        self.accepted = accepted
        self.rejection = rejection
        self.strict_reasoning_selection = strict
        self.allow_unconfigured_reasoning = strict and not model.capabilities
        self.reasoning_effort = model.default_reasoning
        self.calls = []
        self.set_system_prompt = Mock()

    def set_think(self, value):
        self.calls.append(value)
        if value not in self.accepted:
            if self.rejection == "value_error":
                raise ValueError("Fictional unsupported effort")
            return False
        self.reasoning_effort = value
        return True


@pytest.fixture
def models(monkeypatch):
    definitions = {
        name: Model(
            id=name,
            provider="fictional",
            name=name,
            description="Offline startup fixture",
            capabilities=["thinking"] if default else [],
            default_reasoning=default,
        )
        for name, default in (("limited", "low"), ("full", "high"), ("plain", None))
    }
    registry = SimpleNamespace(
        get_model=lambda key: definitions.get(key.removeprefix("fictional/"))
    )
    monkeypatch.setattr(ModelRegistry, "get_instance", lambda: registry)
    return definitions


@pytest.mark.parametrize("rejection", ["false", "value_error"])
@pytest.mark.parametrize(
    "source", [ReasoningSource.RUNTIME_ARGS, ReasoningSource.AGENT_CONFIG]
)
def test_unsupported_high_uses_declared_default(models, rejection, source):
    service = ReasoningService(models["limited"], rejection=rejection)
    selection = apply_startup_reasoning(service, ReasoningSelection("high", source))
    assert selection == ReasoningSelection("low", ReasoningSource.MODEL_DEFAULT)
    assert service.calls == ["high", "low"]
    assert service.reasoning_effort == "low"
    assert not selection.is_forced


@pytest.mark.parametrize(
    "source", [ReasoningSource.RUNTIME_ARGS, ReasoningSource.AGENT_CONFIG]
)
def test_supported_override_is_unchanged(models, source):
    service = ReasoningService(models["full"], accepted=("low", "high"))
    original = ReasoningSelection("low", source)
    assert apply_startup_reasoning(service, original) is original
    assert service.calls == ["low"]
    assert service.reasoning_effort == "low"


@pytest.mark.parametrize("strict", [False, True])
def test_non_reasoning_model_keeps_absent_default(models, strict):
    service = ReasoningService(models["plain"], accepted=(), strict=strict)
    original = ReasoningSelection("high", ReasoningSource.AGENT_CONFIG)
    selection = apply_startup_reasoning(service, original)
    assert selection == ReasoningSelection(None, ReasoningSource.MODEL_DEFAULT)
    assert service.reasoning_effort is None
    assert service.calls == (["high"] if strict else ["high", "none"])


def test_raw_model_does_not_invent_a_default(models):
    model = models["limited"].model_copy(
        update={"id": "unregistered", "default_reasoning": None}
    )
    service = ReasoningService(model, accepted=("none",))
    selection = apply_startup_reasoning(
        service, ReasoningSelection("high", ReasoningSource.RUNTIME_ARGS)
    )
    assert selection == ReasoningSelection(None, ReasoningSource.MODEL_DEFAULT)
    assert service.calls == ["high", "none"]


def test_direct_explicit_rejection_remains_strict(models):
    service = ReasoningService(models["limited"])
    with pytest.raises(ValueError, match="not supported by the selected model"):
        apply_reasoning_to_service(service, "high", explicit=True)
    assert service.calls == ["high"]


def test_invalid_strict_model_default_is_not_retried(models):
    service = ReasoningService(models["limited"], accepted=(), strict=True)
    with pytest.raises(ValueError, match="not supported by the selected model"):
        apply_startup_reasoning(
            service, ReasoningSelection("low", ReasoningSource.MODEL_DEFAULT)
        )
    assert service.calls == ["low"]


def test_unrelated_provider_error_is_not_swallowed(models):
    service = ReasoningService(models["limited"])
    service.set_think = Mock(side_effect=RuntimeError("Fictional provider failure"))
    with pytest.raises(RuntimeError, match="Fictional provider failure"):
        apply_startup_reasoning(
            service, ReasoningSelection("high", ReasoningSource.AGENT_CONFIG)
        )
    service.set_think.assert_called_once_with("high")


def test_default_fallback_uses_existing_anthropic_adapter(models, monkeypatch):
    model = models["limited"].model_copy(update={"provider": "claude"})
    monkeypatch.setattr(
        ModelRegistry,
        "get_instance",
        lambda: SimpleNamespace(get_model=lambda _key: model),
    )
    service = ReasoningService(model, accepted=("2048",))
    selection = apply_startup_reasoning(
        service, ReasoningSelection("high", ReasoningSource.AGENT_CONFIG)
    )
    assert selection == ReasoningSelection("low", ReasoningSource.MODEL_DEFAULT)
    assert service.calls == ["8192", "2048"]


@pytest.fixture
def startup(monkeypatch, tmp_path, models):
    """Use real setup and agents, stubbing unrelated services and persistence."""
    settings = {"global_settings": {"auto_context_shrink": False}}
    monkeypatch.setattr(
        setup,
        "GlobalConfig",
        lambda: SimpleNamespace(
            read=lambda: settings,
            get_last_used_model=lambda: None,
            get_last_used_provider=lambda: None,
        ),
    )
    monkeypatch.delenv("SW_AGENTS_CONFIG", raising=False)
    monkeypatch.delenv("WEB_SEARCH_PROVIDER", raising=False)
    monkeypatch.chdir(tmp_path)

    class Empty:
        def __init__(self, *args, **kwargs):
            pass

        @staticmethod
        def get_instance():
            return Empty()

    for name, cls in (
        ("clipboard", "ClipboardService"),
        ("web_search", "TavilySearchService"),
        ("code_analysis", "CodeAnalysisService"),
        ("browser_automation", "BrowserAutomationService"),
        ("file_editing", "FileEditingService"),
        ("command_execution", "CommandExecutionService"),
        ("skills", "SkillsService"),
        ("image_generation", "ImageGenerationService"),
    ):
        name = f"AgentCrew.modules.{name}"
        module = ModuleType(name)
        setattr(module, cls, Empty)
        monkeypatch.setitem(sys.modules, name, module)
    mcp = ModuleType("AgentCrew.modules.mcpclient.tool")
    mcp.register = Mock()
    monkeypatch.setitem(sys.modules, mcp.__name__, mcp)
    manager = SimpleNamespace(agents={})
    manager.register_agent = lambda agent: manager.agents.update({agent.name: agent})
    manager.get_remote_system_prompt = lambda: "Offline remote prompt"
    monkeypatch.setattr(AgentManager, "get_instance", lambda: manager)
    monkeypatch.setattr(LocalAgent, "activate", Mock(return_value=True))
    llms = SimpleNamespace(initialize_auxiliary_service=lambda *_args: None)
    monkeypatch.setattr(ServiceManager, "get_instance", lambda: llms)
    instance = setup.ApplicationSetup.__new__(setup.ApplicationSetup)
    instance.agent_manager = manager
    instance._project_root = Path(tmp_path)
    instance._trusted_project = False
    instance._standalone_llm_services = []
    return instance, manager, llms


@pytest.mark.parametrize("model_name", ["limited", "full", "plain"])
@pytest.mark.parametrize("rejection", ["false", "value_error"])
@pytest.mark.parametrize("cli_effort", [None, "high"])
@pytest.mark.parametrize("standalone", [False, True])
def test_setup_reaches_agent_registration_with_effective_reasoning(
    startup, models, monkeypatch, model_name, rejection, cli_effort, standalone
):
    instance, manager, llms = startup
    model = models[model_name]
    accepted = (
        ("low", "high")
        if model_name == "full"
        else ("low",)
        if model_name == "limited"
        else ()
    )
    created = []

    def bind(*_args, **_kwargs):
        service = ReasoningService(model, accepted=accepted, rejection=rejection)
        created.append(service)
        return service

    llms.get_service_for_selection = bind
    definitions = [
        {
            "name": "worker",
            "description": "Offline agent",
            "system_prompt": "Offline prompt",
            "tools": [],
            "reason_effort": "high",
        }
    ]
    monkeypatch.setattr(
        AgentManager, "load_agents_from_config", lambda _uri: definitions
    )
    runtime = RuntimeModelInput("fictional", True, model.id, None)
    services = instance.setup_services(
        runtime, reason_effort=cli_effort, need_memory=False
    )
    instance.setup_agents(
        services,
        "offline-agents.toml",
        use_standalone_provider="fictional" if standalone else None,
        runtime_model=runtime,
        reason_effort=cli_effort,
    )
    agent = manager.agents["worker"]
    assert isinstance(agent, LocalAgent)
    source = (
        ReasoningSource.RUNTIME_ARGS if cli_effort else ReasoningSource.AGENT_CONFIG
    )
    expected = (
        ReasoningSelection("high", source)
        if model_name == "full"
        else ReasoningSelection(model.default_reasoning, ReasoningSource.MODEL_DEFAULT)
    )
    assert agent.reasoning_selection == expected
    assert agent.llm.reasoning_effort == model.default_reasoning
    assert agent.llm is not services["llm"]
    assert all(
        service.reasoning_effort == model.default_reasoning for service in created
    )
    assert len(created) == 2
    if cli_effort and model_name != "full":
        assert created[0].calls[0] == "high"
    assert definitions[0]["reason_effort"] == "high"


def test_real_openai_non_reasoning_model_starts_without_high(monkeypatch):
    from AgentCrew.modules.llm.model_definitions.openai import OPENAI_MODELS
    from AgentCrew.modules.openai.response_service import OpenAIResponseService

    model = next(
        model for model in OPENAI_MODELS if "thinking" not in model.capabilities
    )
    monkeypatch.setattr(
        ModelRegistry,
        "get_instance",
        lambda: SimpleNamespace(get_model=lambda _key: model),
    )
    service = OpenAIResponseService.__new__(OpenAIResponseService)
    service._provider_name = model.provider
    service._model = model.id
    service.reasoning_effort = None
    selection = apply_startup_reasoning(
        service, ReasoningSelection("high", ReasoningSource.AGENT_CONFIG)
    )
    assert selection == ReasoningSelection(None, ReasoningSource.MODEL_DEFAULT)
    assert service.reasoning_effort is None


def test_absent_override_uses_model_default(models):
    service = ReasoningService(models["limited"])
    selection = resolve_reasoning_selection(
        None, None, models["limited"].default_reasoning
    )
    assert apply_startup_reasoning(service, selection) is selection
    assert service.calls == ["low"]
