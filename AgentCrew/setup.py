from __future__ import annotations

import asyncio
import functools
import json
import os
import stat
import sys
import time
import webbrowser
from collections.abc import Callable
from contextlib import contextmanager
from typing import TYPE_CHECKING, Any

import click
import requests
from loguru import logger

from AgentCrew.modules.agents.example import (
    DEFAULT_DESCRIPTION,
    DEFAULT_NAME,
    DEFAULT_PROMPT,
)
from AgentCrew.modules.config.global_config import GlobalConfig
from AgentCrew.modules.llm.model_selection import (
    ModelSelection,
    ModelSelectionSource,
    RuntimeModelInput,
    resolve_model_selection,
)
from AgentCrew.modules.llm.reasoning_selection import (
    REASONING_LEVELS,
    apply_startup_reasoning,
    default_reasoning_for_service,
    resolve_reasoning_selection,
    validate_reason_effort,
)

if TYPE_CHECKING:
    from AgentCrew.modules.agents import AgentManager
    from AgentCrew.modules.config import ConfigManagement

PROVIDER_LIST = [
    "claude",
    "openai",
    "openai_codex",
    "xai",
    "google",
    "deepinfra",
    "together",
    "opencode_go",
    "commandcode",
    "fireworks",
    "refuseless",
    "github_copilot",
]


def resolve_web_search_provider() -> str:
    """Resolve the active web search provider from environment configuration.

    An explicit ``WEB_SEARCH_PROVIDER`` value (``tavily``, ``firecrawl``,
    ``keenable``, or ``tinyfish``) always takes precedence. Otherwise, configured
    API keys are checked in priority order: Tavily -> Firecrawl -> Keenable ->
    TinyFish. When no search API key is configured, Firecrawl is used as the
    keyless default.
    """
    explicit = os.getenv("WEB_SEARCH_PROVIDER", "").strip().lower()
    if explicit in {"tavily", "firecrawl", "keenable", "tinyfish"}:
        return explicit
    if os.getenv("TAVILY_API_KEY", "").strip():
        return "tavily"
    if os.getenv("FIRECRAWL_API_KEY", "").strip():
        return "firecrawl"
    if os.getenv("KEENABLE_API_KEY", "").strip():
        return "keenable"
    if os.getenv("TINYFISH_API_KEY", "").strip():
        return "tinyfish"
    return "firecrawl"


def common_options(func):
    @click.option(
        "--provider",
        type=click.Choice(PROVIDER_LIST),
        default=None,
        help="LLM provider to use (claude, openai, google, github_copilot, deepinfra, together, fireworks, refuseless, opencode_go, commandcode, openai_codex, or xai)",
    )
    @click.option(
        "--agent-config",
        default=None,
        help="Path/URL to the agent configuration file.",
    )
    @click.option(
        "--mcp-config", default=None, help="Path to the mcp servers configuration file."
    )
    @click.option(
        "--memory-llm",
        type=click.Choice(
            [
                "claude",
                "openai",
                "openai_codex",
                "xai",
                "google",
                "deepinfra",
                "fireworks",
                "together",
                "opencode_go",
                "commandcode",
                "refuseless",
                "github_copilot",
                "copilot_response",
            ]
        ),
        default=None,
        help="Provider for LLM-backed background services (memory extraction, tool summaries, and code analysis). Uses a lightweight registered model; defaults to the primary provider.",
    )
    @click.option(
        "--browser-cdp-url",
        default=None,
        envvar="AGENTCREW_BROWSER_CDP_URL",
        help="HTTP(S) discovery URL of an externally managed Chromium CDP browser.",
    )
    @click.option(
        "--memory-path", default=None, help="Path to the memory database location"
    )
    @click.option(
        "--trusted-project/--no-trusted-project",
        "trusted_project_plugins",
        default=None,
        help="One-launch trust override for project plugins and skills (plugins can run local code).",
    )
    @click.option(
        "--reason-effort",
        type=click.Choice(list(REASONING_LEVELS)),
        default=None,
        help="Reasoning effort level (none, minimal, low, medium, high)",
    )
    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        browser_cdp_url = kwargs.pop("browser_cdp_url", None)
        if browser_cdp_url is None:
            return func(*args, **kwargs)
        previous_url = os.environ.get("AGENTCREW_BROWSER_CDP_URL")
        os.environ["AGENTCREW_BROWSER_CDP_URL"] = browser_cdp_url
        try:
            return func(*args, **kwargs)
        finally:
            if previous_url is None:
                os.environ.pop("AGENTCREW_BROWSER_CDP_URL", None)
            else:
                os.environ["AGENTCREW_BROWSER_CDP_URL"] = previous_url

    return wrapper


OUTPUT_MODE_ENV = "AGENTCREW_OUTPUT_MODE"
JOB_OUTPUT_MODE = "job"


def _in_job_output_mode() -> bool:
    return os.environ.get(OUTPUT_MODE_ENV) == JOB_OUTPUT_MODE


def _is_stdio_stream(stream: object) -> bool:
    if stream is None:
        return False
    for candidate in (sys.stdout, sys.stderr, sys.__stdout__, sys.__stderr__):
        if candidate is not None and stream is candidate:
            return True
    return False


def _drop_stdio_record(_record: object) -> bool:
    return False


def _block_stdio_log_sinks() -> Callable[[], None]:
    patched: list[tuple[Any, Any]] = []
    handlers = getattr(getattr(logger, "_core", None), "handlers", None)
    if handlers:
        for handler in list(handlers.values()):
            stream = getattr(getattr(handler, "_sink", None), "_stream", None)
            if not _is_stdio_stream(stream):
                continue
            patched.append((handler, handler._filter))
            handler._filter = _drop_stdio_record

    def restore() -> None:
        for handler, original_filter in patched:
            handler._filter = original_filter

    return restore


def _begin_job_output_mode() -> tuple[str | None, Callable[[], None]]:
    previous = os.environ.get(OUTPUT_MODE_ENV)
    os.environ[OUTPUT_MODE_ENV] = JOB_OUTPUT_MODE
    return previous, _block_stdio_log_sinks()


def _end_job_output_mode(
    previous: str | None, restore_logs: Callable[[], None]
) -> None:
    try:
        restore_logs()
    finally:
        if previous is None:
            os.environ.pop(OUTPUT_MODE_ENV, None)
        else:
            os.environ[OUTPUT_MODE_ENV] = previous


@contextmanager
def job_output_mode():
    previous, restore_logs = _begin_job_output_mode()
    try:
        yield
    finally:
        _end_job_output_mode(previous, restore_logs)


class ApplicationSetup:
    def __init__(
        self,
        config_manager: ConfigManagement | None = None,
        trusted_project_plugins: bool | None = None,
    ):
        from AgentCrew.modules.config import ConfigManagement
        from AgentCrew.modules.events import PluginManager

        self.config_manager = config_manager or ConfigManagement()
        self.services: dict[str, Any] | None = None
        self._memory_service: Any = None
        self._memory_llm_service: Any = None
        self._memory_shutdown_task: asyncio.Task | None = None
        self.agent_manager: AgentManager | None = None

        from AgentCrew.modules.config.project_trust import (
            ProjectTrustResolver,
            canonical_project_root,
        )

        self._project_root = canonical_project_root()
        self._project_root_identity = None
        try:
            root_info = os.stat(self._project_root, follow_symlinks=False)
            if stat.S_ISDIR(root_info.st_mode):
                self._project_root_identity = (root_info.st_dev, root_info.st_ino)
        except (OSError, NotImplementedError):
            pass
        self._project_trust_resolver = ProjectTrustResolver(
            self._project_root, trusted_project_plugins
        )
        self._trusted_project = trusted_project_plugins is True
        if (
            GlobalConfig()
            .read()
            .get("global_settings", {})
            .get("trusted_project_plugins")
        ):
            logger.warning(
                "The legacy trusted_project_plugins config setting is ignored. "
                "Use interactive project consent or an explicit one-launch trust flag."
            )
        self.plugin_manager = PluginManager(
            project_plugins_dir=str(self._project_root / ".agentcrew" / "plugins"),
            trusted_project_plugins=self._trusted_project,
        )
        self._plugins_initialized = False
        self._standalone_llm_services: list[Any] = []
        self._run_async = None

    def resolve_interactive_project_trust(self, *, interactive, prompt, diagnostic):
        """Resolve launch consent before project-sensitive services or plugins start."""
        from AgentCrew.modules.config.project_trust import project_root_is_unchanged

        if self.services is not None or self._plugins_initialized:
            raise RuntimeError("Project trust must be resolved before startup services")
        trusted = self._project_trust_resolver.resolve(
            interactive=interactive, prompt=prompt, diagnostic=diagnostic
        )
        if not project_root_is_unchanged(self._project_root):
            raise RuntimeError(
                "Launch project path changed; restart from the intended directory"
            )
        if trusted != self._trusted_project:
            from AgentCrew.modules.events import PluginManager

            self._trusted_project = trusted
            self.plugin_manager = PluginManager(
                project_plugins_dir=str(self._project_root / ".agentcrew" / "plugins"),
                trusted_project_plugins=trusted,
            )
        return trusted

    async def initialize_plugins(self) -> None:
        """Discover and load all plugins transactionally."""
        if self._plugins_initialized:
            return
        try:
            await self.plugin_manager.load_all()
        except BaseException:
            try:
                await self.plugin_manager.unload_all()
            except BaseException:
                logger.exception(
                    "Failed to roll back plugins after initialization error"
                )
            finally:
                self._plugins_initialized = False
            raise
        self._plugins_initialized = True

    async def shutdown_plugins(self) -> None:
        """Unload active plugins idempotently, including partial startup state."""
        try:
            await self.plugin_manager.unload_all()
        finally:
            self._plugins_initialized = False

    async def shutdown(self) -> None:
        """Release application-owned plugin, remote-agent, and dedicated LLM resources."""
        try:
            try:
                await self.shutdown_plugins()
            finally:
                if self.services and self.services.get("browser") is not None:
                    await asyncio.to_thread(self.services["browser"].cleanup)
        finally:
            try:
                await self._close_memory_service()
            finally:
                try:
                    await self._close_tool_result_summary_service()
                finally:
                    if self.agent_manager is not None:
                        try:
                            await self.agent_manager.close_all_remote_agents()
                        finally:
                            try:
                                await self.agent_manager.close_all_cursor_agents()
                            finally:
                                try:
                                    await self._close_dedicated_llm_services()
                                finally:
                                    await self._close_app_owned_standalone_llms()
                    else:
                        from AgentCrew.modules.llm.service_manager import ServiceManager

                        await self._close_app_owned_standalone_llms()
                        await ServiceManager.get_instance().drain_pending_closes()

    async def _close_memory_service(self) -> None:
        """Close owned memory even before publication, off the event-loop thread."""
        memory_service = getattr(self, "_memory_service", None)
        memory_llm = getattr(self, "_memory_llm_service", None)
        if memory_service is not None or memory_llm is not None:
            self._memory_service = None
            self._memory_llm_service = None
            if self.services and self.services.get("memory") is memory_service:
                self.services["memory"] = None

            async def close() -> None:
                try:
                    if memory_service is not None:
                        await asyncio.to_thread(memory_service.shutdown)
                finally:
                    if memory_llm is not None:
                        from AgentCrew.modules.llm.service_manager import ServiceManager

                        manager = ServiceManager.get_instance()
                        manager.close_service(memory_llm)
                        await manager.drain_pending_closes()

            self._memory_shutdown_task = asyncio.create_task(close())
        task = getattr(self, "_memory_shutdown_task", None)
        if task is not None:
            try:
                await asyncio.shield(task)
            except asyncio.CancelledError:
                await task
                raise

    async def _close_tool_result_summary_service(self) -> None:
        if not self.services:
            return
        summary_service = self.services.get("tool_result_summary")
        if summary_service is None:
            return
        stopped = await asyncio.to_thread(summary_service.close)
        if not stopped:
            logger.warning(
                "Tool-result summary worker is still stopping after shutdown"
            )

    async def _close_dedicated_llm_services(self) -> None:
        """Close all dedicated LocalAgent LLM services, deduplicated by identity.

        Individual close failures are logged by ServiceManager and do not stop
        the remaining agents from being cleaned up. Cached ServiceManager
        services are intentionally left open (the manager owns them).
        """
        from AgentCrew.modules.agents import LocalAgent
        from AgentCrew.modules.llm.service_manager import ServiceManager

        llm_manager = ServiceManager.get_instance()
        seen: set[int] = set()
        agents = getattr(self.agent_manager, "agents", None)
        if agents:
            for agent in agents.values():
                if not isinstance(agent, LocalAgent) or agent.llm is None:
                    continue
                if id(agent.llm) in seen:
                    continue
                seen.add(id(agent.llm))
                llm_manager.close_service(agent.llm)
        # Drain any scheduled async close tasks so clients are released before
        # the process exits.
        await llm_manager.drain_pending_closes()

    async def _close_app_owned_standalone_llms(self) -> None:
        """Close uncached LLM services owned by application setup."""
        if not self._standalone_llm_services:
            return
        from AgentCrew.modules.llm.service_manager import ServiceManager

        llm_manager = ServiceManager.get_instance()
        seen: set[int] = set()
        for service in self._standalone_llm_services:
            if id(service) in seen:
                continue
            seen.add(id(service))
            llm_manager.close_service(service)
        self._standalone_llm_services.clear()
        await llm_manager.drain_pending_closes()

    def _track_standalone_llm(self, service: Any) -> Any:
        if service is not None:
            self._standalone_llm_services.append(service)
        return service

    @staticmethod
    def _notify(message: str) -> None:
        if _in_job_output_mode():
            restore_logs = _block_stdio_log_sinks()
            try:
                logger.warning(message)
            finally:
                restore_logs()
            return
        logger.warning(message)
        click.echo(message, err=True)

    def load_api_keys_from_config(self) -> None:
        config_file_path = os.getenv("AGENTCREW_CONFIG_PATH")
        if not config_file_path:
            config_file_path = "./config.json"
        config_file_path = os.path.expanduser(config_file_path)

        api_keys_config = {}
        if os.path.exists(config_file_path):
            try:
                with open(config_file_path, "r", encoding="utf-8") as f:
                    loaded_config = json.load(f)
                    if isinstance(loaded_config, dict) and isinstance(
                        loaded_config.get("api_keys"), dict
                    ):
                        api_keys_config = loaded_config["api_keys"]
                    else:
                        self._notify(
                            f"\u26a0\ufe0f  API keys in {config_file_path} are not in the expected format."
                        )
            except json.JSONDecodeError:
                self._notify(
                    f"\u26a0\ufe0f  Error decoding API keys from {config_file_path}."
                )
            except Exception as e:
                self._notify(
                    f"\u26a0\ufe0f  Could not load API keys from {config_file_path}: {e}"
                )

        keys_to_check = [
            "ANTHROPIC_API_KEY",
            "GEMINI_API_KEY",
            "OPENAI_API_KEY",
            "DEEPINFRA_API_KEY",
            "TOGETHER_API_KEY",
            "OPENCODE_API_KEY",
            "COMMAND_CODE_API_KEY",
            "GITHUB_COPILOT_API_KEY",
            "FIREWORKS_API_KEY",
            "REFUSELESS_API_KEY",
            "TAVILY_API_KEY",
            "KEENABLE_API_KEY",
            "FIRECRAWL_API_KEY",
            "TINYFISH_API_KEY",
            "VOYAGE_API_KEY",
            "ELEVENLABS_API_KEY",
            "CURSOR_API_KEY",
        ]

        for key_name in keys_to_check:
            if api_keys_config.get(key_name):
                os.environ[key_name] = str(api_keys_config[key_name]).strip()

    def detect_provider(self) -> str | None:
        env_provider = os.getenv("AGENTCREW_PROVIDER")
        if env_provider:
            if env_provider in PROVIDER_LIST:
                return env_provider
            custom_providers = GlobalConfig().read_custom_llm_providers_config()
            if any(p["name"] == env_provider for p in custom_providers):
                return env_provider

        try:
            last_provider = GlobalConfig().get_last_used_provider()
            if last_provider:
                if last_provider in PROVIDER_LIST:
                    api_key_map = {
                        "claude": "ANTHROPIC_API_KEY",
                        "google": "GEMINI_API_KEY",
                        "openai": "OPENAI_API_KEY",
                        "deepinfra": "DEEPINFRA_API_KEY",
                        "together": "TOGETHER_API_KEY",
                        "opencode_go": "OPENCODE_API_KEY",
                        "commandcode": "COMMAND_CODE_API_KEY",
                        "github_copilot": "GITHUB_COPILOT_API_KEY",
                        "fireworks": "FIREWORKS_API_KEY",
                        "refuseless": "REFUSELESS_API_KEY",
                    }
                    if last_provider == "openai_codex":
                        from AgentCrew.modules.openai_codex.oauth import (
                            OpenAICodexOAuth,
                        )

                        if OpenAICodexOAuth().has_valid_tokens:
                            return last_provider
                    elif last_provider == "xai":
                        from AgentCrew.modules.xai.oauth import XAIOAuth

                        if XAIOAuth.is_available():
                            return last_provider
                    elif os.getenv(api_key_map.get(last_provider, "")):
                        return last_provider
                else:
                    custom_providers = GlobalConfig().read_custom_llm_providers_config()
                    if any(p["name"] == last_provider for p in custom_providers):
                        return last_provider
        except Exception as e:
            self._notify(f"\u26a0\ufe0f  Could not restore last used provider: {e}")

        if os.getenv("GITHUB_COPILOT_API_KEY"):
            return "github_copilot"
        elif os.getenv("ANTHROPIC_API_KEY"):
            return "claude"
        elif os.getenv("GEMINI_API_KEY"):
            return "google"
        elif os.getenv("OPENAI_API_KEY"):
            return "openai"
        elif os.getenv("DEEPINFRA_API_KEY"):
            return "deepinfra"
        elif os.getenv("TOGETHER_API_KEY"):
            return "together"
        elif os.getenv("OPENCODE_API_KEY"):
            return "opencode_go"
        elif os.getenv("COMMAND_CODE_API_KEY"):
            return "commandcode"
        elif os.getenv("FIREWORKS_API_KEY"):
            return "fireworks"
        elif os.getenv("REFUSELESS_API_KEY"):
            return "refuseless"
        else:
            custom_providers = GlobalConfig().read_custom_llm_providers_config()
            if len(custom_providers) > 0:
                return custom_providers[0]["name"]

        return None

    def detect_model_id(self) -> str | None:
        return os.getenv("AGENTCREW_MODEL_ID")

    def resolve_runtime_model(
        self, provider: str | None, model_id: str | None
    ) -> RuntimeModelInput:
        """Fill in missing provider/model values via detection.

        Captures explicitness before detection so auto-detected values
        (environment, persisted last-used) never masquerade as explicit
        runtime arguments in the precedence chain.
        """
        explicit_provider = provider is not None
        explicit_model = model_id is not None
        if provider is None:
            provider = self.detect_provider()
        detected_model_id = None
        if not model_id:
            detected_model_id = self.detect_model_id()
        return RuntimeModelInput(
            provider=provider,
            explicit_provider=explicit_provider,
            explicit_model_id=model_id if explicit_model else None,
            detected_model_id=detected_model_id,
        )

    def setup_services(
        self,
        runtime: RuntimeModelInput,
        reason_effort: str | None = None,
        memory_llm: str | None = None,
        need_memory: bool = True,
        with_voice: bool = False,
        interactive: bool = False,
        run_async=None,
        *,
        application_owned_llms: bool = False,
    ) -> dict[str, Any]:
        from AgentCrew.modules.llm.service_manager import ServiceManager

        pending_close = getattr(self, "_memory_shutdown_task", None)
        if getattr(self, "_memory_service", None) is not None or (
            pending_close is not None and not pending_close.done()
        ):
            raise RuntimeError(
                "Shut down owned memory before setting up services again"
            )
        self._run_async = run_async
        own_llms = interactive or application_owned_llms
        if own_llms:
            self.services = {}
        llm_manager = ServiceManager.get_instance()

        provider = runtime.provider
        if provider is None:
            raise ValueError("Provider must be resolved before setting up services")

        try:
            last_full_qualified_model = GlobalConfig().get_last_used_model()
            last_provider = GlobalConfig().get_last_used_provider()
        except Exception as e:
            self._notify(f"\u26a0\ufe0f  Could not restore last used model: {e}")
            last_full_qualified_model = None
            last_provider = None

        selection = resolve_model_selection(
            runtime,
            agent_model_id=None,
            last_used_model=last_full_qualified_model,
            last_used_provider=last_provider,
        )
        if selection.source is ModelSelectionSource.LAST_USED:
            try:
                llm_service = llm_manager.get_service_for_selection(
                    selection, standalone=own_llms
                )
            except Exception as e:
                self._notify(f"\u26a0\ufe0f  Could not restore last used model: {e}")
                llm_service = None
        else:
            llm_service = llm_manager.get_service_for_selection(
                selection, standalone=own_llms
            )

        if llm_service is None:
            llm_service = llm_manager.get_service_for_selection(
                ModelSelection(
                    provider=provider,
                    model_id=None,
                    source=ModelSelectionSource.DEFAULT,
                ),
                standalone=own_llms,
            )
        if own_llms:
            self._track_standalone_llm(llm_service)

        # Apply base reasoning: explicit CLI effort > selected model default.
        base_reasoning = resolve_reasoning_selection(
            validate_reason_effort(reason_effort),
            None,
            default_reasoning_for_service(llm_service),
        )
        apply_startup_reasoning(llm_service, base_reasoning)

        memory_service = None
        context_service = None
        global_config = GlobalConfig().read()
        global_settings = global_config.get("global_settings", {})
        if need_memory:
            from AgentCrew.modules.memory.context_persistent import (
                ContextPersistenceService,
            )
            from AgentCrew.modules.memory.engine_selection import resolve_memory_engine

            memory_llm_svc = llm_manager.initialize_auxiliary_service(
                llm_service, memory_llm
            )

            self._memory_llm_service = memory_llm_svc
            try:
                memory_engine = resolve_memory_engine(global_settings)
                if memory_engine == "sqlite":
                    from AgentCrew.modules.memory.engine_selection import (
                        chroma_source_path,
                        ensure_sqlite_store,
                        sqlite_migration_work_path,
                        sqlite_store_path,
                    )

                    memory_db_path = ensure_sqlite_store(
                        sqlite_store_path(),
                        chroma_source_path(),
                        sqlite_migration_work_path(),
                        interactive=interactive,
                    )
                    from AgentCrew.modules.memory.sqlite_service import (
                        SQLiteMemoryService,
                    )

                    memory_service = self._memory_service = SQLiteMemoryService(
                        db_path=memory_db_path, llm_service=memory_llm_svc
                    )
                    from AgentCrew.modules.events.hooks import HookRegistry

                    memory_service.enable_action_trace(HookRegistry.get_instance())
                    logger.info("SQLite memory service initialized")
                else:
                    from AgentCrew.modules.memory.engine_selection import (
                        require_chromadb,
                    )

                    require_chromadb()
                    from AgentCrew.modules.memory.chroma_service import (
                        ChromaMemoryService,
                    )

                    memory_service = self._memory_service = ChromaMemoryService(
                        llm_service=memory_llm_svc
                    )
                    logger.info("Chroma memory service initialized")

            except BaseException:
                if self._memory_service is None:
                    self._memory_llm_service = None
                    llm_manager.close_service(memory_llm_svc)
                raise

            context_service = ContextPersistenceService()
        context_shrink_enabled = global_settings.get("auto_context_shrink", True)
        tool_result_summary_enabled = global_settings.get(
            "tool_result_summary_enabled", True
        )
        tool_result_summary_service = None
        if context_shrink_enabled and tool_result_summary_enabled:
            from AgentCrew.modules.agents.tool_result_summary import (
                ToolResultSummaryService,
            )

            summary_llm = None
            try:
                summary_llm = llm_manager.initialize_auxiliary_service(
                    llm_service, memory_llm
                )
                tool_result_summary_service = ToolResultSummaryService(
                    summary_llm, context_service
                )
            except Exception as exc:
                llm_manager.close_service(summary_llm)
                logger.warning(f"Tool-result summaries unavailable: {exc}")

        if own_llms:
            self.services = {"tool_result_summary": tool_result_summary_service}

        from AgentCrew.modules.clipboard import ClipboardService

        clipboard_service = ClipboardService()

        search_service = self._setup_web_search()

        try:
            from AgentCrew.modules.code_analysis import CodeAnalysisService

            code_analysis_llm = llm_manager.initialize_auxiliary_service(
                llm_service, memory_llm
            )
            try:
                code_analysis_service = CodeAnalysisService(
                    llm_service=code_analysis_llm
                )
            except Exception:
                llm_manager.close_service(code_analysis_llm)
                raise
            if own_llms:
                self._track_standalone_llm(code_analysis_llm)
        except Exception as e:
            self._notify(f"\u26a0\ufe0f Code analysis tool not available: {e!s}")
            code_analysis_service = None

        project_tools = self._setup_project_tools()

        image_generation_service, voice_service = self._setup_media_services(
            with_voice, run_async
        )

        self.services = {
            "llm": llm_service,
            "memory": memory_service,
            "tool_result_summary": tool_result_summary_service,
            "llm_service_status": {
                "Memory extraction": "active" if need_memory else "disabled",
                "Tool-result summary": (
                    "disabled"
                    if not (context_shrink_enabled and tool_result_summary_enabled)
                    else "active"
                    if tool_result_summary_service is not None
                    else "not configured"
                ),
            },
            "clipboard": clipboard_service,
            "code_analysis": code_analysis_service,
            "web_search": search_service,
            "context_persistent": context_service,
            "browser": project_tools["browser"],
            "file_editing": project_tools["file_editing"],
            "command_execution": project_tools["command_execution"],
            "skills": project_tools["skills"],
            "voice": voice_service,
            "image_generation": image_generation_service,
        }

        from AgentCrew.modules.agents.manager import AgentManager, AgentMode

        self.agent_manager = AgentManager.get_instance()
        self.services["agent_manager"] = self.agent_manager

        self.agent_manager.context_shrink_enabled = global_config.get(
            "global_settings", {}
        ).get("auto_context_shrink", True)
        self.agent_manager.shrink_excluded_list = global_config.get(
            "global_settings", {}
        ).get("shrink_excluded", [])

        agent_mode_str = global_config.get("global_settings", {}).get(
            "agent_mode", "transfer"
        )
        try:
            self.agent_manager.agent_mode = AgentMode(agent_mode_str)
        except ValueError:
            self.agent_manager.agent_mode = AgentMode.TRANSFER

        return self.services

    def _setup_web_search(self) -> Any:
        """Initialize the selected web search provider with optional fallbacks."""
        web_search_provider = resolve_web_search_provider()
        try:
            if web_search_provider == "tavily":
                from AgentCrew.modules.web_search import TavilySearchService

                search_service = TavilySearchService()
            elif web_search_provider == "keenable":
                from AgentCrew.modules.web_search import KeenableSearchService

                search_service = KeenableSearchService()
            elif web_search_provider == "tinyfish":
                from AgentCrew.modules.web_search import TinyfishSearchService

                search_service = TinyfishSearchService()
            else:
                from AgentCrew.modules.web_search import FirecrawlSearchService

                search_service = FirecrawlSearchService()
        except ValueError as e:
            if web_search_provider == "tinyfish":
                self._notify(
                    f"\u26a0\ufe0f Web search tools not available: {e!s}\n"
                    "   Create a TinyFish API key at https://agent.tinyfish.ai/api-keys\n"
                    "   and set it via the TINYFISH_API_KEY environment variable or config.json."
                )
                return None
            self._notify(
                f"\u26a0\ufe0f Web search tools not available: {e!s}\n"
                "   Without web search, agents cannot look up current information, recent events,\n"
                "   documentation, or real-time data from the internet.\n"
                "   \U0001f4a1 Get a free Tavily API key (no credit card, 1,000 calls/month) at:\n"
                "   https://app.tavily.com/\n"
                "   Then set it via the TAVILY_API_KEY environment variable or config.json."
            )
            search_service = None
        except Exception as e:
            self._notify(f"\u26a0\ufe0f Web search tools not available: {e!s}")
            search_service = None

        return search_service

    def _setup_project_tools(self) -> dict[str, Any]:
        """Initialize optional project tools with the resolved launch trust."""
        try:
            from AgentCrew.modules.browser_automation import BrowserAutomationService
            from AgentCrew.modules.browser_automation.file_transfers import (
                CapturedProjectRoot,
            )

            browser_automation_service = BrowserAutomationService(
                project_root=CapturedProjectRoot(
                    self._project_root, self._project_root_identity
                )
            )
        except Exception as e:
            self._notify(
                f"\u26a0\ufe0f Browser automation service not available: {e!s}"
            )
            browser_automation_service = None

        try:
            from AgentCrew.modules.file_editing import FileEditingService

            file_editing_service = FileEditingService()
        except Exception as e:
            self._notify(f"\u26a0\ufe0f File editing service not available: {e!s}")
            file_editing_service = None

        try:
            from AgentCrew.modules.command_execution import CommandExecutionService

            command_execution_service = CommandExecutionService.get_instance()
        except Exception as e:
            self._notify(f"\u26a0\ufe0f Command execution service not available: {e!s}")
            command_execution_service = None

        try:
            from AgentCrew.modules.config.project_config import load_project_skill_roots
            from AgentCrew.modules.skills import SkillsService

            project_skill_roots = load_project_skill_roots(
                self._project_root, trusted_project=self._trusted_project
            )
            skills_service = SkillsService(
                project_root=self._project_root,
                trusted_project=self._trusted_project,
                project_roots=project_skill_roots,
            )
        except Exception as e:
            self._notify(f"\u26a0\ufe0f Skills service not available: {e!s}")
            skills_service = None

        return {
            "browser": browser_automation_service,
            "file_editing": file_editing_service,
            "command_execution": command_execution_service,
            "skills": skills_service,
        }

    def _setup_media_services(
        self, with_voice: bool, run_async=None
    ) -> tuple[Any, Any]:
        """Initialize image generation and optional voice services."""
        try:
            from AgentCrew.modules.image_generation import ImageGenerationService

            image_generation_service = ImageGenerationService()
            # Defer provider SDK imports — quick check using env vars and file existence
            _codex_auth_path = os.path.expanduser("~/.codex/auth.json")
            if not any(
                (
                    os.getenv("OPENAI_API_KEY"),
                    os.getenv("GEMINI_API_KEY"),
                    os.getenv("DEEPINFRA_API_KEY"),
                    os.path.isfile(_codex_auth_path),
                )
            ):
                self._notify(
                    "⚠️  Image generation tool not available:"
                    " No image generation provider found.\n"
                    "   Set OPENAI_API_KEY, GEMINI_API_KEY,"
                    " or DEEPINFRA_API_KEY to enable.\n"
                    "   Or run 'agentcrew chatgpt-auth' to use your"
                    " ChatGPT subscription for OpenAI gpt-image-2."
                )
                image_generation_service = None
        except Exception as e:
            self._notify(f"⚠️ Image generation service not available: {e!s}")
            image_generation_service = None

        voice_service = None
        if with_voice:
            try:
                from AgentCrew.modules.voice import AUDIO_AVAILABLE

                if AUDIO_AVAILABLE and os.getenv("ELEVENLABS_API_KEY"):
                    from AgentCrew.modules.voice.elevenlabs_service import (
                        ElevenLabsVoiceService,
                    )

                    voice_service = ElevenLabsVoiceService()
                elif AUDIO_AVAILABLE and os.getenv("DEEPINFRA_API_KEY"):
                    from AgentCrew.modules.voice.deepinfra_service import (
                        DeepInfraVoiceService,
                    )

                    voice_service = DeepInfraVoiceService()
            except Exception as e:
                self._notify(f"\u26a0\ufe0f Voice service not available: {e!s}")

        if voice_service is not None and run_async is not None:
            voice_service.audio_handler.run_async = run_async

        return image_generation_service, voice_service

    def setup_agents(
        self,
        services: dict[str, Any],
        config_uri: str | None = None,
        use_standalone_provider: str | None = None,
        runtime_model: RuntimeModelInput | None = None,
        reason_effort: str | None = None,
    ) -> AgentManager:
        from AgentCrew.modules.agents import AgentManager, LocalAgent
        from AgentCrew.modules.llm.service_manager import ServiceManager

        if self.agent_manager is None:
            raise ValueError("Agent manager is not initialized")
        llm_manager = ServiceManager.get_instance()
        self.agent_manager.cursor_services = services

        if runtime_model is None:
            raise ValueError("Runtime model input is required to set up agents")
        provider = runtime_model.provider
        if provider is None:
            raise ValueError("Provider must be resolved before setting up agents")

        try:
            last_used_model = GlobalConfig().get_last_used_model()
            last_used_provider = GlobalConfig().get_last_used_provider()
        except Exception as e:
            logger.warning(f"Could not read last used model: {e}")
            last_used_model = None
            last_used_provider = None

        if config_uri:
            config_uri = os.path.expanduser(config_uri)
            os.environ["SW_AGENTS_CONFIG"] = config_uri
        else:
            config_uri = os.getenv("SW_AGENTS_CONFIG")
            if not config_uri:
                config_uri = "./agents.toml"
            config_uri = os.path.expanduser(config_uri)

        agent_definitions: list = []
        try:
            agent_definitions = AgentManager.load_agents_from_config(config_uri)
        except FileNotFoundError:
            pass

        if not agent_definitions and not use_standalone_provider:
            from AgentCrew.modules.onboarding import OnboardingService

            onboarding = OnboardingService(
                services["llm"], services=services, run_async=self._run_async
            )
            if onboarding.should_run(config_uri) and onboarding.run():
                agent_definitions = AgentManager.load_agents_from_config(config_uri)

        if not agent_definitions:
            self._notify(
                f"Agent configuration not found at {config_uri}. Creating default configuration."
            )
            config_dir = os.path.dirname(config_uri)
            if config_dir:
                os.makedirs(config_dir, exist_ok=True)

            escaped_default_prompt = DEFAULT_PROMPT.replace('"""', '\\"\\"\\"')
            default_config = f'''
[[agents]]
name = "{DEFAULT_NAME}"
description = "{DEFAULT_DESCRIPTION}"
system_prompt = """{escaped_default_prompt}"""
tools = ["memory", "browser", "web_search", "code_analysis"]
'''

            with open(config_uri, "w+", encoding="utf-8") as f:
                f.write(default_config)

            self._notify(f"Created default agent configuration at {config_uri}")
            agent_definitions = AgentManager.load_agents_from_config(config_uri)

        base_selection = resolve_model_selection(
            runtime_model,
            agent_model_id=None,
            last_used_model=last_used_model,
            last_used_provider=last_used_provider,
        )

        for agent_def in agent_definitions:
            if agent_def.get("agent_type") == "cursor":
                from AgentCrew.modules.agents.cursor_agent import upsert_cursor_agent

                if not upsert_cursor_agent(self.agent_manager, agent_def, services):
                    self._notify(
                        f"⚠️  Cannot set up Cursor agent '{agent_def.get('name')}', skipping."
                    )
                continue
            if agent_def.get("base_url", ""):
                from AgentCrew.modules.agents.remote_agent import RemoteAgent

                try:
                    agent = RemoteAgent(
                        agent_def["name"],
                        agent_def.get("base_url"),
                        headers=agent_def.get("headers", {}),
                    )
                except Exception as e:
                    self._notify(
                        f"⚠️  Cannot connect to remote agent '{agent_def['name']}', skipping."
                    )
                    logger.warning(
                        f"Cannot connect to remote agent '{agent_def['name']}', skipping: {e}"
                    )
                    continue
            else:
                selection = resolve_model_selection(
                    runtime_model,
                    agent_model_id=agent_def.get("model_id"),
                    last_used_model=last_used_model,
                    last_used_provider=last_used_provider,
                )
                # Every local agent owns a dedicated uncached LLM service so
                # per-agent reasoning (CLI/config//think) never leaks to another
                # agent sharing a cached service instance.
                if selection.source is ModelSelectionSource.AGENT_CONFIG:
                    agent_llm = AgentManager.resolve_llm_service_from_config(agent_def)
                    if agent_llm is None:
                        agent_llm = llm_manager.get_service_for_selection(
                            base_selection, standalone=True
                        )
                        selection = base_selection
                else:
                    agent_llm = llm_manager.get_service_for_selection(
                        selection, standalone=True
                    )

                configured_effort = validate_reason_effort(
                    agent_def.get("reason_effort")
                )
                reasoning = resolve_reasoning_selection(
                    validate_reason_effort(reason_effort),
                    configured_effort,
                    default_reasoning_for_service(agent_llm),
                )
                reasoning = apply_startup_reasoning(agent_llm, reasoning)

                agent = LocalAgent(
                    name=agent_def["name"],
                    description=agent_def["description"],
                    llm_service=agent_llm,
                    services=services,
                    tools=agent_def["tools"],
                    temperature=agent_def.get("temperature", None),
                    voice_enabled=(
                        "enabled"
                        if agent_def.get("voice_enabled", "disabled")
                        in (True, "enabled", "full", "partial")
                        else "disabled"
                    ),
                    voice_id=agent_def.get("voice_id", None),
                )
                agent.set_system_prompt(agent_def["system_prompt"])
                agent.model_selection = selection
                agent.reasoning_selection = reasoning
                agent.configured_reason_effort = configured_effort
                if use_standalone_provider:
                    agent.set_custom_system_prompt(
                        self.agent_manager.get_remote_system_prompt()
                    )
                    agent.is_remoting_mode = True
            self.agent_manager.register_agent(agent)

        from AgentCrew.modules.mcpclient.tool import register as mcp_register

        mcp_register()

        if use_standalone_provider:
            for agent in self.agent_manager.agents.values():
                agent.activate()

        return self.agent_manager

    def restore_last_agent(self) -> None:
        initial_agent_selected = False
        try:
            last_agent = GlobalConfig().get_last_used_agent()

            if (
                last_agent
                and self.agent_manager
                and last_agent in self.agent_manager.agents
            ) and self.agent_manager.select_agent(last_agent):
                initial_agent_selected = True
        except Exception as e:
            self._notify(f"\u26a0\ufe0f  Could not restore last used agent: {e}")

        if not initial_agent_selected and self.agent_manager:
            first_agent_name = next(iter(self.agent_manager.agents.keys()))
            if not self.agent_manager.select_agent(first_agent_name):
                available_agents = ", ".join(self.agent_manager.agents.keys())
                self._notify(
                    f"\u26a0\ufe0f Unknown agent: {first_agent_name}. Using default agent. Available agents: {available_agents}"
                )

    @staticmethod
    def login() -> bool:
        try:
            click.echo("\U0001f510 Starting GitHub Copilot authentication...")

            resp = requests.post(
                "https://github.com/login/device/code",
                headers={
                    "accept": "application/json",
                    "editor-version": "vscode/1.100.3",
                    "editor-plugin-version": "GitHub.copilot/1.330.0",
                    "content-type": "application/json",
                    "user-agent": "GithubCopilot/1.330.0",
                    "accept-encoding": "gzip,deflate,br",
                },
                data='{"client_id":"Iv1.b507a08c87ecfe98","scope":"read:user"}',
            )

            if resp.status_code != 200:
                click.echo(
                    f"\u274c Failed to get device code: {resp.status_code}", err=True
                )
                return False

            resp_json = resp.json()
            device_code = resp_json.get("device_code")
            user_code = resp_json.get("user_code")
            verification_uri = resp_json.get("verification_uri")

            if not all([device_code, user_code, verification_uri]):
                click.echo("\u274c Invalid response from GitHub", err=True)
                return False

            click.echo(
                f"\U0001f4cb Please visit {verification_uri} and enter code: {user_code}"
            )
            click.echo("\u23f3 Waiting for authentication...")

            webbrowser.open(verification_uri)

            while True:
                time.sleep(5)

                resp = requests.post(
                    "https://github.com/login/oauth/access_token",
                    headers={
                        "accept": "application/json",
                        "editor-version": "vscode/1.100.3",
                        "editor-plugin-version": "GitHub.copilot/1.330.0",
                        "content-type": "application/json",
                        "user-agent": "GithubCopilot/1.330.0",
                        "accept-encoding": "gzip,deflate,br",
                    },
                    data=f'{{"client_id":"Iv1.b507a08c87ecfe98","device_code":"{device_code}","grant_type":"urn:ietf:params:oauth:grant-type:device_code"}}',
                )

                resp_json = resp.json()
                access_token = resp_json.get("access_token")
                error = resp_json.get("error")

                if access_token:
                    click.echo("\u2705 Authentication successful!")
                    break
                elif error == "authorization_pending":
                    continue
                elif error == "slow_down":
                    time.sleep(5)
                    continue
                elif error == "expired_token":
                    click.echo(
                        "\u274c Authentication expired. Please try again.", err=True
                    )
                    return False
                elif error == "access_denied":
                    click.echo("\u274c Authentication denied by user.", err=True)
                    return False
                else:
                    click.echo(f"\u274c Authentication error: {error}", err=True)
                    return False

            global_config = GlobalConfig().read()

            if "api_keys" not in global_config:
                global_config["api_keys"] = {}

            global_config["api_keys"]["GITHUB_COPILOT_API_KEY"] = access_token
            GlobalConfig().write(global_config)

            click.echo("\U0001f4be GitHub Copilot API key saved to config file!")
            click.echo(
                "\U0001f680 You can now use GitHub Copilot with --provider github_copilot"
            )
            return True

        except ImportError:
            click.echo(
                "\u274c Error: 'requests' package is required for authentication",
                err=True,
            )
            click.echo("Install it with: pip install requests")
            return False
        except Exception as e:
            click.echo(f"\u274c Authentication failed: {e!s}", err=True)
            return False

    @staticmethod
    def xai_logout() -> bool:
        """Delete only local AgentCrew-owned xAI OAuth credentials."""
        from AgentCrew.modules.xai.oauth import XAIAuthenticationError, XAIOAuth

        try:
            XAIOAuth(load_tokens=False).logout()
            click.echo(
                "Local xAI OAuth tokens deleted. Remote revocation is not supported."
            )
            return True
        except (XAIAuthenticationError, OSError):
            click.echo("Could not safely delete local xAI OAuth tokens.", err=True)
            return False

    @staticmethod
    def xai_login() -> bool:
        """Authorize AgentCrew with an xAI device code."""
        from AgentCrew.modules.xai.oauth import XAIAuthenticationError, XAIOAuth

        try:
            oauth = XAIOAuth()
            oauth.login(display=click.echo)
            click.echo(
                "xAI Subscription authentication successful. Select --provider xai."
            )
            return True
        except (XAIAuthenticationError, KeyboardInterrupt) as exc:
            message = (
                "Authentication cancelled"
                if isinstance(exc, KeyboardInterrupt)
                else str(exc)
            )
            click.echo(f"xAI Subscription authentication failed: {message}", err=True)
            return False

    @staticmethod
    def chatgpt_login() -> bool:
        try:
            click.echo("\U0001f510 Starting ChatGPT subscription authentication...")
            click.echo(
                "Use the link and one-time code below to sign in to ChatGPT "
                "from any browser."
            )
            click.echo("Your subscription (Plus/Pro) will be used for API access.\n")

            from AgentCrew.modules.openai_codex.oauth import OpenAICodexOAuth

            oauth = OpenAICodexOAuth()
            if oauth.login(display=click.echo):
                click.echo("\u2705 ChatGPT authentication successful!")
                click.echo(f"\U0001f4be OAuth tokens saved to {oauth.token_path}")
                click.echo(
                    "\U0001f680 You can now use ChatGPT with --provider openai_codex"
                )
                return True
            else:
                click.echo("\u274c ChatGPT authentication failed.", err=True)
                return False
        except Exception as e:
            click.echo(f"\u274c ChatGPT authentication failed: {e!s}", err=True)
            return False
