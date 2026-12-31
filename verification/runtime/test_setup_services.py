"""Offline characterization of real setup orchestration with synthetic services."""

from __future__ import annotations

import asyncio
import builtins
import json
import socket
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest


@pytest.fixture
def startup(monkeypatch, tmp_path):
    def deny_network(*args, **kwargs):
        raise AssertionError("Setup verification must remain offline")

    monkeypatch.setattr(socket, "create_connection", deny_network)
    monkeypatch.setattr(socket, "getaddrinfo", deny_network)
    monkeypatch.setattr(socket.socket, "connect", deny_network)
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2]))
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("AGENTCREW_CONFIG_PATH", str(tmp_path / "config.json"))
    monkeypatch.setenv("MEMORYDB_PATH", str(tmp_path / "memory"))
    monkeypatch.setenv("AGENTCREW_PERSISTENCE_DIR", str(tmp_path / "persistents"))
    for key in (
        "WEB_SEARCH_PROVIDER", "TAVILY_API_KEY", "FIRECRAWL_API_KEY",
        "KEENABLE_API_KEY", "SEARCHAPI_API_KEY", "OPENAI_API_KEY", "GEMINI_API_KEY",
        "DEEPINFRA_API_KEY", "ELEVENLABS_API_KEY",
    ):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", "fictional-offline-key")
    requests = ModuleType("requests")
    requests.post = deny_network
    monkeypatch.setitem(sys.modules, "requests", requests)

    from AgentCrew import setup
    from AgentCrew.modules.agents.manager import AgentMode
    from AgentCrew.modules.llm.model_selection import RuntimeModelInput

    assert Path(setup.__file__).resolve() == (
        Path(__file__).resolve().parents[2] / "AgentCrew/setup.py"
    )
    h = SimpleNamespace(
        events=[], errors={}, objects={}, factories={}, imports=[], notices=[],
        settings={"auto_context_shrink": True, "tool_result_summary_enabled": True,
                  "shrink_excluded": ["fictional"], "agent_mode": "delegate"},
        auxiliary=[], last_model=None, fail_last=False, mode=AgentMode,
    )
    modules = {}

    def module(name, **attributes):
        result = ModuleType(f"AgentCrew.modules.{name}")
        result.__dict__.update(attributes)
        modules[result.__name__] = result
        monkeypatch.setitem(sys.modules, result.__name__, result)
        return result

    def factory(name):
        def create(*args, **kwargs):
            h.events.append(name)
            if name in h.errors:
                raise h.errors[name]
            result = SimpleNamespace(
                name=name, args=args, kwargs=kwargs,
                audio_handler=SimpleNamespace(run_async=None),
                enable_action_trace=Mock(side_effect=lambda *_: h.events.append("trace")),
                shutdown=Mock(), cleanup=Mock(), close=Mock(return_value=True),
            )
            h.objects[name] = result
            return result

        result = Mock(side_effect=create)
        h.factories[name] = result
        return result

    for name, attribute in (
        ("clipboard", "ClipboardService"),
        ("code_analysis", "CodeAnalysisService"),
        ("browser_automation", "BrowserAutomationService"),
        ("file_editing", "FileEditingService"),
        ("skills", "SkillsService"),
        ("image_generation", "ImageGenerationService"),
        ("memory.context_persistent", "ContextPersistenceService"),
        ("memory.sqlite_service", "SQLiteMemoryService"),
        ("memory.chroma_service", "ChromaMemoryService"),
        ("agents.tool_result_summary", "ToolResultSummaryService"),
        ("voice.elevenlabs_service", "ElevenLabsVoiceService"),
        ("voice.deepinfra_service", "DeepInfraVoiceService"),
    ):
        module(name, **{attribute: factory(name)})
    module("web_search", **{
        f"{provider}SearchService": factory(f"search.{provider.lower()}")
        for provider in ("Tavily", "Keenable", "Firecrawl", "SearchApi")
    })
    module("command_execution", CommandExecutionService=SimpleNamespace(
        get_instance=factory("command_execution")
    ))
    module("voice", AUDIO_AVAILABLE=True)
    module("browser_automation.file_transfers", CapturedProjectRoot=lambda root, identity:
           SimpleNamespace(root=root, identity=identity))
    h.roots = [tmp_path / "project-skills"]
    h.load_roots = Mock(side_effect=lambda *_a, **_kw:
                        h.events.append("skill_roots") or h.roots)
    module("config.project_config", load_project_skill_roots=h.load_roots)
    h.ensure_store = Mock(return_value=tmp_path / "fictional.sqlite3")
    module(
        "memory.engine_selection", resolve_memory_engine=lambda _settings: "sqlite",
        ensure_sqlite_store=h.ensure_store, sqlite_store_path=lambda: tmp_path / "db",
        chroma_source_path=lambda: tmp_path / "chroma",
        sqlite_migration_work_path=lambda: tmp_path / "migration",
    )
    h.hooks = object()
    module("events.hooks", HookRegistry=SimpleNamespace(get_instance=lambda: h.hooks))
    h.main = SimpleNamespace(name="primary")

    def select(selection, *, standalone):
        h.events.append("llm")
        if h.fail_last and selection.source is setup.ModelSelectionSource.LAST_USED:
            raise ValueError("fictional saved model unavailable")
        return h.main

    def auxiliary(*args):
        h.events.append("auxiliary")
        result = SimpleNamespace(name=f"auxiliary-{len(h.auxiliary)}")
        h.auxiliary.append(result)
        return result

    h.manager = SimpleNamespace(
        get_service_for_selection=Mock(side_effect=select),
        initialize_auxiliary_service=Mock(side_effect=auxiliary),
        close_service=Mock(), drain_pending_closes=AsyncMock(),
    )
    module("llm.service_manager", ServiceManager=SimpleNamespace(
        get_instance=lambda: h.manager
    ))
    h.agents = SimpleNamespace(
        agents={}, close_all_remote_agents=AsyncMock(), close_all_cursor_agents=AsyncMock(),
    )
    module("agents.manager", AgentMode=AgentMode, AgentManager=SimpleNamespace(
        get_instance=lambda: h.events.append("agent_manager") or h.agents
    ))
    monkeypatch.setattr(setup, "GlobalConfig", lambda: SimpleNamespace(
        read=lambda: {"global_settings": h.settings},
        get_last_used_model=lambda: h.last_model,
        get_last_used_provider=lambda: "fictional",
    ))
    monkeypatch.setattr(setup, "default_reasoning_for_service", lambda _svc: "low")
    h.reasoning = Mock(side_effect=lambda *_: h.events.append("reasoning"))
    monkeypatch.setattr(setup, "apply_startup_reasoning", h.reasoning)
    h.logs = Mock()
    monkeypatch.setattr(setup, "logger", h.logs)
    h.app = setup.ApplicationSetup.__new__(setup.ApplicationSetup)
    h.app.services = None
    h.app.agent_manager = None
    h.app._memory_service = h.app._memory_llm_service = None
    h.app._memory_shutdown_task = None
    h.app._standalone_llm_services = []
    h.app._project_root = tmp_path
    h.app._project_root_identity = (123, 456)
    h.app._trusted_project = False
    h.app.plugin_manager = SimpleNamespace(unload_all=AsyncMock())
    h.app._plugins_initialized = False
    h.app._notify = h.notices.append
    h.runtime = RuntimeModelInput("fictional", False, None, None)
    h.run = lambda **kwargs: h.app.setup_services(h.runtime, **kwargs)
    original_import = builtins.__import__

    def record_import(name, *args, **kwargs):
        if name in modules:
            h.imports.append(name)
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", record_import)
    h.modules = modules
    return h


@pytest.mark.parametrize("trusted", [False, True])
@pytest.mark.parametrize("interactive,owned", [(False, False), (True, False), (False, True)])
def test_success_preserves_order_registration_trust_and_ownership(
    startup, monkeypatch, trusted, interactive, owned
):
    h = startup
    h.app._trusted_project = trusted
    monkeypatch.setenv("ELEVENLABS_API_KEY", "fictional-offline-key")
    run_async = Mock()
    services = h.run(interactive=interactive, application_owned_llms=owned,
                     with_voice=True, run_async=run_async, memory_llm="aux-provider")
    assert h.events == [
        "llm", "reasoning", "auxiliary", "memory.sqlite_service", "trace",
        "memory.context_persistent", "auxiliary", "agents.tool_result_summary",
        "clipboard", "search.firecrawl", "auxiliary", "code_analysis",
        "browser_automation", "file_editing", "command_execution", "skill_roots",
        "skills", "image_generation", "voice.elevenlabs_service", "agent_manager",
    ]
    expected = {
        "llm": h.main, "memory": h.objects["memory.sqlite_service"],
        "tool_result_summary": h.objects["agents.tool_result_summary"],
        "llm_service_status": {"Memory extraction": "active", "Tool-result summary": "active"},
        "clipboard": h.objects["clipboard"], "code_analysis": h.objects["code_analysis"],
        "web_search": h.objects["search.firecrawl"],
        "context_persistent": h.objects["memory.context_persistent"],
        "browser": h.objects["browser_automation"], "file_editing": h.objects["file_editing"],
        "command_execution": h.objects["command_execution"], "skills": h.objects["skills"],
        "voice": h.objects["voice.elevenlabs_service"],
        "image_generation": h.objects["image_generation"], "agent_manager": h.agents,
    }
    assert services == expected and list(services) == list(expected)
    assert h.app.services is services
    assert h.app._memory_service is services["memory"]
    assert h.app._memory_llm_service is h.auxiliary[0]
    assert h.app._standalone_llm_services == ([h.main, h.auxiliary[2]] if interactive or owned else [])
    assert h.manager.get_service_for_selection.call_args.kwargs == {"standalone": interactive or owned}
    assert all(call.args == (h.main, "aux-provider")
               for call in h.manager.initialize_auxiliary_service.call_args_list)
    assert services["code_analysis"].kwargs == {"llm_service": h.auxiliary[2]}
    assert services["tool_result_summary"].args == (h.auxiliary[1], services["context_persistent"])
    assert h.ensure_store.call_args.kwargs == {"interactive": interactive}
    services["memory"].enable_action_trace.assert_called_once_with(h.hooks)
    h.load_roots.assert_called_once_with(h.app._project_root, trusted_project=trusted)
    assert services["skills"].kwargs == {
        "project_root": h.app._project_root, "trusted_project": trusted, "project_roots": h.roots,
    }
    captured = services["browser"].kwargs["project_root"]
    assert (captured.root, captured.identity) == (h.app._project_root, (123, 456))
    assert services["voice"].audio_handler.run_async is run_async
    assert h.app._run_async is run_async
    assert h.agents.context_shrink_enabled is True
    assert h.agents.shrink_excluded_list == ["fictional"]
    assert h.agents.agent_mode is h.mode.DELEGATE
    h.logs.info.assert_called_once_with("SQLite memory service initialized")
    h.manager.close_service.assert_not_called()
    assert not h.notices


@pytest.mark.parametrize("provider", ["tavily", "keenable", "firecrawl", "searchapi"])
def test_search_provider_selection(startup, monkeypatch, provider):
    monkeypatch.setenv("WEB_SEARCH_PROVIDER", provider)
    services = startup.run(need_memory=False)
    assert services["web_search"] is startup.objects[f"search.{provider}"]
    assert [event for event in startup.events if event.startswith("search.")] == [f"search.{provider}"]


@pytest.mark.parametrize("keys,expected", [
    ((), "firecrawl"),
    (("SEARCHAPI_API_KEY",), "searchapi"),
    (("KEENABLE_API_KEY", "SEARCHAPI_API_KEY"), "keenable"),
    (("FIRECRAWL_API_KEY", "SEARCHAPI_API_KEY"), "firecrawl"),
    (("TAVILY_API_KEY", "SEARCHAPI_API_KEY"), "tavily"),
])
def test_search_key_priority(startup, monkeypatch, tmp_path, keys, expected):
    for key in keys:
        monkeypatch.setenv(key, "")
    (tmp_path / "config.json").write_text(json.dumps({"api_keys": dict.fromkeys(keys, "fictional-offline-key")}))
    startup.app.load_api_keys_from_config()
    startup.run(need_memory=False)
    assert [event for event in startup.events if event.startswith("search.")] == [f"search.{expected}"]


@pytest.mark.parametrize("error", [ValueError("fictional optional failure"), RuntimeError("fictional optional failure")])
@pytest.mark.parametrize("name,key,notice", [
    ("search.firecrawl", "web_search", "Web search tools"),
    ("code_analysis", "code_analysis", "Code analysis tool"),
    ("browser_automation", "browser", "Browser automation service"),
    ("file_editing", "file_editing", "File editing service"),
    ("command_execution", "command_execution", "Command execution service"),
    ("skills", "skills", "Skills service"),
    ("image_generation", "image_generation", "Image generation service"),
    ("voice.elevenlabs_service", "voice", "Voice service"),
])
def test_optional_failures_do_not_stop_other_services(startup, monkeypatch, name, key, notice, error):
    h = startup
    monkeypatch.setenv("ELEVENLABS_API_KEY", "fictional-offline-key")
    h.errors[name] = error
    services = h.run(need_memory=False, with_voice=True, application_owned_llms=True)
    assert services[key] is None
    assert len(h.notices) == 1
    assert f"{notice} not available: fictional optional failure" in h.notices[0]
    assert ("https://app.tavily.com/" in h.notices[0]) == (name == "search.firecrawl" and isinstance(error, ValueError))
    assert h.events[-1] == "agent_manager"
    for other in ("web_search", "code_analysis", "browser", "file_editing", "command_execution", "skills", "image_generation", "voice"):
        assert (services[other] is None) == (other == key)
    if key == "code_analysis":
        h.manager.close_service.assert_called_once_with(h.auxiliary[-1])
        assert h.app._standalone_llm_services == [h.main]
    else:
        h.manager.close_service.assert_not_called()


@pytest.mark.parametrize("shrink,summary", [(False, True), (True, False), (False, False)])
def test_disabled_optional_work_is_not_imported(startup, monkeypatch, shrink, summary):
    h = startup
    h.settings.update(auto_context_shrink=shrink, tool_result_summary_enabled=summary, agent_mode="invalid")
    monkeypatch.delenv("OPENAI_API_KEY")
    services = h.run(need_memory=False, with_voice=False)
    assert services["memory"] is services["context_persistent"] is services["voice"] is None
    assert services["image_generation"] is services["tool_result_summary"] is None
    assert services["llm_service_status"] == {"Memory extraction": "disabled", "Tool-result summary": "disabled"}
    assert not any(name.startswith(("AgentCrew.modules.memory.", "AgentCrew.modules.voice"))
                   or name.endswith("tool_result_summary") for name in h.imports)
    assert len(h.auxiliary) == 1
    assert "No image generation provider found." in h.notices[0]
    assert h.agents.agent_mode is h.mode.TRANSFER


@pytest.mark.parametrize("audio,keys,expected", [
    (True, (), None), (False, ("ELEVENLABS_API_KEY",), None),
    (True, ("DEEPINFRA_API_KEY",), "voice.deepinfra_service"),
    (True, ("ELEVENLABS_API_KEY", "DEEPINFRA_API_KEY"), "voice.elevenlabs_service"),
])
def test_voice_availability_and_provider_priority(startup, monkeypatch, audio, keys, expected):
    h = startup
    h.modules["AgentCrew.modules.voice"].AUDIO_AVAILABLE = audio
    for key in keys:
        monkeypatch.setenv(key, "fictional-offline-key")
    services = h.run(need_memory=False, with_voice=True)
    assert services["voice"] is (h.objects[expected] if expected else None)
    assert [event for event in h.events if event.startswith("voice.")] == ([expected] if expected else [])
    assert not h.notices


@pytest.mark.parametrize("provider", ["OPENAI_API_KEY", "GEMINI_API_KEY", "DEEPINFRA_API_KEY", "codex"])
def test_image_provider_availability_without_sdk_initialization(startup, monkeypatch, provider):
    h = startup
    monkeypatch.delenv("OPENAI_API_KEY")
    if provider == "codex":
        auth = h.app._project_root / ".codex/auth.json"
        auth.parent.mkdir()
        auth.write_text("{}")
    else:
        monkeypatch.setenv(provider, "fictional-offline-key")
    services = h.run(need_memory=False)
    assert services["image_generation"] is h.objects["image_generation"]
    assert not h.notices


def test_published_services_retain_application_cleanup_ownership(startup):
    h = startup
    services = h.run(application_owned_llms=True)
    memory = services["memory"]
    asyncio.run(h.app.shutdown())
    services["browser"].cleanup.assert_called_once_with()
    memory.shutdown.assert_called_once_with()
    services["tool_result_summary"].close.assert_called_once_with()
    assert h.app._memory_service is h.app._memory_llm_service is services["memory"] is None
    assert h.app._standalone_llm_services == []
    assert [call.args[0] for call in h.manager.close_service.call_args_list] == [
        h.auxiliary[0], h.main, h.auxiliary[2],
    ]
    h.agents.close_all_remote_agents.assert_awaited_once_with()
    h.agents.close_all_cursor_agents.assert_awaited_once_with()


def test_saved_model_and_summary_failures_retain_fallback_and_close_unclaimed_llm(startup):
    h = startup
    h.last_model, h.fail_last = "fictional/saved", True
    h.errors["agents.tool_result_summary"] = RuntimeError("fictional summary failure")
    services = h.run(need_memory=False)
    selections = [call.args[0] for call in h.manager.get_service_for_selection.call_args_list]
    assert [selection.source.value for selection in selections] == ["last_used", "default"]
    assert services["llm"] is h.main and services["tool_result_summary"] is None
    assert services["llm_service_status"]["Tool-result summary"] == "not configured"
    h.manager.close_service.assert_called_once_with(h.auxiliary[0])
    h.logs.warning.assert_called_once_with("Tool-result summaries unavailable: fictional summary failure")
    assert h.notices == ["⚠️  Could not restore last used model: fictional saved model unavailable"]


def test_memory_failure_closes_auxiliary_before_optional_initialization(startup):
    h = startup
    h.errors["memory.sqlite_service"] = RuntimeError("fictional memory failure")
    with pytest.raises(RuntimeError, match="fictional memory failure"):
        h.run(application_owned_llms=True)
    assert h.app._memory_service is h.app._memory_llm_service is None
    assert h.app.services == {}
    assert h.app._standalone_llm_services == [h.main]
    h.manager.close_service.assert_called_once_with(h.auxiliary[0])
    assert "clipboard" not in h.events


def test_owned_memory_prevents_repeated_setup(startup):
    h = startup
    h.run()
    events = list(h.events)
    with pytest.raises(RuntimeError, match="Shut down owned memory"):
        h.run()
    assert h.events == events
