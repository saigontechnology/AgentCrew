import asyncio
import json
import os
import sys
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

import click
from loguru import logger

from AgentCrew.modules.config import ConfigManagement
from AgentCrew.modules.config.global_config import GlobalConfig
from AgentCrew.modules.llm.model_selection import RuntimeModelInput
from AgentCrew.modules.runtime import InteractiveAsyncRuntime
from AgentCrew.setup import (
    ApplicationSetup,
    _begin_job_output_mode,
    _end_job_output_mode,
)


def _gui_application():
    """Create the native application once, before trust or other startup windows."""
    from PySide6.QtCore import QCoreApplication, Qt
    from PySide6.QtWidgets import QApplication

    app = QApplication.instance()
    if app is not None:
        return app
    if sys.platform.startswith("linux") and not any(
        os.environ.get(key) for key in ("DISPLAY", "WAYLAND_DISPLAY", "QT_QPA_PLATFORM")
    ):
        raise RuntimeError(
            "GUI display unavailable; use --console. Project trust was not granted."
        )
    QCoreApplication.setAttribute(Qt.ApplicationAttribute.AA_UseOpenGLES)
    return QApplication(sys.argv)


class _MissingA2AProviderError(ValueError):
    """A2A startup requires a configured LLM provider and API key."""


def run_a2a_server_cli(
    trusted_project_plugins: bool | None = None, **server_options: Any
) -> None:
    """Apply the shared Click failure policy to A2A startup and execution."""
    try:
        app = AgentCrewApplication(trusted_project_plugins)
        app.run_server(**server_options)
    except (click.Abort, click.exceptions.Exit, EOFError):
        raise
    except _MissingA2AProviderError as error:
        raise click.ClickException(
            "A2A server failed. Configure an LLM provider and its API key."
        ) from error
    except Exception as error:
        raise click.ClickException(
            f"A2A server failed ({type(error).__name__}). Check the server configuration."
        ) from error


class AgentCrewApplication:
    def __init__(self, trusted_project_plugins: bool | None = None):
        self.config_manager = ConfigManagement()
        self.setup = ApplicationSetup(self.config_manager, trusted_project_plugins)
        self.setup.load_api_keys_from_config()

    @property
    def services(self) -> dict[str, Any] | None:
        return self.setup.services

    @property
    def agent_manager(self):
        return self.setup.agent_manager

    @contextmanager
    def _host_lifecycle(self) -> Iterator[asyncio.Runner]:
        from AgentCrew.modules.mcpclient import MCPSessionManager

        async def shutdown():
            failures = []
            current = asyncio.current_task()
            pending = asyncio.all_tasks() - {current}
            for task in pending:
                task.cancel()
            while pending:
                results = await asyncio.gather(*pending, return_exceptions=True)
                failures.extend(
                    result
                    for result in results
                    if isinstance(result, BaseException)
                    and not isinstance(result, asyncio.CancelledError)
                )
                pending = asyncio.all_tasks() - {current}
            try:
                await self.setup.shutdown()
            except BaseException as error:
                failures.append(error)
            if len(failures) == 1:
                raise failures[0]
            if failures:
                raise BaseExceptionGroup("Host shutdown failed", failures)

        primary_error = None
        try:
            with asyncio.Runner() as runner:
                try:
                    yield runner
                except BaseException as error:
                    primary_error = error
                    raise
                finally:
                    try:
                        runner.run(shutdown())
                    except BaseException:
                        if primary_error is None:
                            raise
                        logger.exception(
                            "Host shutdown failed after an operation error"
                        )
        except BaseException as error:
            primary_error = error
            raise
        finally:
            try:
                MCPSessionManager.get_instance().cleanup()
            except Exception:
                if primary_error is None:
                    raise
                logger.exception("Host manager cleanup failed after an operation error")

    def run_console(
        self,
        provider: str | None = None,
        agent_config: str | None = None,
        mcp_config: str | None = None,
        memory_llm: str | None = None,
        with_voice: bool = False,
        model_id: str | None = None,
        reason_effort: str | None = None,
    ) -> None:
        from AgentCrew.modules.chat import MessageHandler
        from AgentCrew.modules.console import ConsoleUI
        from AgentCrew.modules.mcpclient import MCPSessionManager

        self.interactive_runtime = InteractiveAsyncRuntime()
        interactive_runtime = self.interactive_runtime
        try:
            from AgentCrew.modules.config.project_trust import (
                confirm_project_trust_console,
                console_can_prompt,
            )

            self.setup.resolve_interactive_project_trust(
                interactive=console_can_prompt(),
                prompt=confirm_project_trust_console,
                diagnostic=lambda message: click.echo(message, err=True),
            )
            interactive_runtime.start()
            runtime_model = self.setup.resolve_runtime_model(provider, model_id)
            if runtime_model.provider is None:
                raise ValueError(
                    "No LLM API key found. Please set either ANTHROPIC_API_KEY, GEMINI_API_KEY, OPENAI_API_KEY, DEEPINFRA_API_KEY, TOGETHER_API_KEY, REFUSELESS_API_KEY, or OPENCODE_API_KEY"
                )

            services = self.setup.setup_services(
                runtime_model,
                memory_llm=memory_llm,
                with_voice=with_voice,
                reason_effort=reason_effort,
                interactive=True,
                run_async=interactive_runtime.run,
            )

            if mcp_config:
                os.environ["MCP_CONFIG_PATH"] = mcp_config

            self.setup.setup_agents(
                services,
                agent_config,
                runtime_model=runtime_model,
                reason_effort=reason_effort,
            )
            self.setup.restore_last_agent()

            # Initialize plugins (non-blocking — errors logged, not fatal)
            try:
                interactive_runtime.run(self.setup.initialize_plugins())
            except Exception:
                logger.exception("Failed to initialize plugins (continuing)")

            message_handler = MessageHandler(
                services["memory"],
                services["context_persistent"],
                with_voice,
                services.get("voice"),
            )
            global_config = GlobalConfig().read()

            ui = ConsoleUI(
                message_handler,
                global_config.get("global_settings", {}).get("swap_enter", False),
                runtime=interactive_runtime,
            )
            ui.start()
        except Exception as e:
            logger.exception("Failed to run console mode")
            click.echo(f"❌ Error: {e!s}", err=True)
        finally:
            try:
                if interactive_runtime.is_alive():
                    interactive_runtime.shutdown(self.setup.shutdown())
            except Exception:
                logger.exception("Failed to shut down application resources")
                raise
            finally:
                MCPSessionManager.get_instance().cleanup()

    def run_gui(
        self,
        provider: str | None = None,
        agent_config: str | None = None,
        mcp_config: str | None = None,
        memory_llm: str | None = None,
        with_voice: bool = False,
        model_id: str | None = None,
        reason_effort: str | None = None,
    ) -> None:
        import asyncio

        from AgentCrew.modules.chat import MessageHandler
        from AgentCrew.modules.config.project_trust import (
            confirm_project_trust_qt,
            report_project_trust_qt,
        )
        from AgentCrew.modules.gui import ChatWindow
        from AgentCrew.modules.mcpclient import MCPSessionManager

        try:
            app = _gui_application()
            self.setup.resolve_interactive_project_trust(
                interactive=True,
                prompt=confirm_project_trust_qt,
                diagnostic=report_project_trust_qt,
            )
            runtime_model = self.setup.resolve_runtime_model(provider, model_id)
            if runtime_model.provider is None:
                from AgentCrew.modules.gui.widgets.config_window import ConfigWindow

                config_window = ConfigWindow()
                config_window.tab_widget.setCurrentIndex(3)
                config_window.show()
                sys.exit(app.exec())

            services = self.setup.setup_services(
                runtime_model,
                memory_llm=memory_llm,
                with_voice=with_voice,
                reason_effort=reason_effort,
                interactive=True,
            )

            if mcp_config:
                os.environ["MCP_CONFIG_PATH"] = mcp_config

            self.setup.setup_agents(
                services,
                agent_config,
                runtime_model=runtime_model,
                reason_effort=reason_effort,
            )
            self.setup.restore_last_agent()

            # Initialize plugins in GUI mode (lazy — errors logged, not fatal)
            try:
                asyncio.run(self.setup.initialize_plugins())
            except Exception:
                logger.exception("Failed to initialize plugins (continuing)")

            message_handler = MessageHandler(
                services["memory"],
                services["context_persistent"],
                with_voice,
                services.get("voice"),
            )

            # Pre-initialize the ChromaDB memory collection on the main thread.
            # On macOS, NumPy's OpenBLAS backend crashes (SIGBUS) when first
            # loaded inside a QThread.  Eagerly initialising the collection here
            # ensures the heavy imports happen on the main thread while still
            # keeping the deferred pattern for the console / A2A codepaths.
            memory_service = services.get("memory")
            if memory_service is not None and hasattr(
                memory_service, "ensure_initialized"
            ):
                try:
                    memory_service.ensure_initialized()
                except Exception as e:
                    logger.warning(
                        f"Failed to pre-initialize memory service on main thread: {e}"
                    )

            chat_window = ChatWindow(message_handler)
            chat_window.show()
            sys.exit(app.exec())
        except Exception as e:
            logger.exception("Failed to run GUI mode")
            click.echo(f"❌ Error: {e!s}", err=True)
        finally:
            try:
                asyncio.run(self.setup.shutdown())
            except Exception:
                logger.exception("Failed to shut down application resources")
            MCPSessionManager.get_instance().cleanup()

    def run_server(
        self,
        host: str = "127.0.0.1",
        port: int = 41241,
        base_url: str | None = None,
        provider: str | None = None,
        model_id: str | None = None,
        agent_config: str | None = None,
        api_key: str | None = None,
        mcp_config: str | None = None,
        memory_llm: str | None = None,
        memory_path: str | None = None,
        store_type: str = "memory",
        store_options: dict | None = None,
        reason_effort: str | None = None,
    ) -> None:
        from AgentCrew.modules.a2a.server import A2AServer

        with self._host_lifecycle() as runner:
            if not base_url:
                base_url = f"http://{host}:{port}"

            runtime_model = self.setup.resolve_runtime_model(provider, model_id)
            if runtime_model.provider is None:
                raise _MissingA2AProviderError(
                    "No LLM API key found. Please set either ANTHROPIC_API_KEY, GEMINI_API_KEY, OPENAI_API_KEY, DEEPINFRA_API_KEY, TOGETHER_API_KEY, REFUSELESS_API_KEY, or OPENCODE_API_KEY"
                )

            need_memory = bool(memory_path)
            services = self.setup.setup_services(
                runtime_model,
                memory_llm=memory_llm,
                need_memory=need_memory,
                reason_effort=reason_effort,
                application_owned_llms=True,
                run_async=runner.run,
            )

            if mcp_config:
                os.environ["MCP_CONFIG_PATH"] = mcp_config

            os.environ["AGENTCREW_DISABLE_GUI"] = "true"

            self.setup.setup_agents(
                services,
                agent_config,
                use_standalone_provider=runtime_model.provider,
                runtime_model=runtime_model,
                reason_effort=reason_effort,
            )

            if self.agent_manager is None:
                raise ValueError("Agent manager is not initialized")

            self.agent_manager.enforce_transfer = False

            server = A2AServer(
                agent_manager=self.agent_manager,
                host=host,
                port=port,
                base_url=base_url,
                api_key=api_key,
                store_type=store_type,
                store_options=store_options,
            )

            click.echo(f"Starting A2A server on {host}:{port}")
            click.echo(
                f"Available agents: {', '.join(self.agent_manager.agents.keys())}"
            )
            runner.run(server.serve())

    def run_acp(
        self,
        provider: str | None = None,
        model_id: str | None = None,
        agent_config: str | None = None,
        mcp_config: str | None = None,
        memory_llm: str | None = None,
        agent: str | None = None,
        reason_effort: str | None = None,
    ) -> None:
        from AgentCrew.modules.acp import run_acp_agent

        try:
            with self._host_lifecycle() as runner:
                runtime_model = self.setup.resolve_runtime_model(provider, model_id)
                if runtime_model.provider is None:
                    runtime_model = RuntimeModelInput(
                        provider="opencode_go",
                        explicit_provider=False,
                        explicit_model_id=runtime_model.explicit_model_id,
                        detected_model_id=runtime_model.detected_model_id,
                    )
                    logger.error(
                        "No LLM API key found. Please set either ANTHROPIC_API_KEY, GEMINI_API_KEY, OPENAI_API_KEY, DEEPINFRA_API_KEY, TOGETHER_API_KEY, REFUSELESS_API_KEY, or OPENCODE_API_KEY"
                    )

                services = self.setup.setup_services(
                    runtime_model,
                    memory_llm=memory_llm,
                    reason_effort=reason_effort,
                    application_owned_llms=True,
                    run_async=runner.run,
                )

                if mcp_config:
                    os.environ["MCP_CONFIG_PATH"] = mcp_config

                os.environ["AGENTCREW_DISABLE_GUI"] = "true"

                self.setup.setup_agents(
                    services,
                    agent_config,
                    runtime_model=runtime_model,
                    reason_effort=reason_effort,
                )

                if self.agent_manager is None:
                    raise ValueError("Agent manager is not initialized")

                self.agent_manager.enforce_transfer = False
                if agent:
                    self.agent_manager.select_agent(agent)
                else:
                    self.setup.restore_last_agent()

                runner.run(run_acp_agent(self.agent_manager, agent))
        except Exception as e:
            logger.exception("Failed to run ACP agent")
            click.echo(f"❌ Error: {e!s}", err=True)

    def _parse_output_schema(self, schema_input: str) -> tuple[str, dict]:
        try:
            from AgentCrew.modules.prompts.constants import SCHEMA_ENFORCEMENT_PROMPT

            if os.path.exists(schema_input):
                with open(schema_input, "r", encoding="utf-8") as f:
                    schema_dict = json.load(f)
            else:
                schema_dict = json.loads(schema_input)

            schema_json = json.dumps(schema_dict, indent=2)

            enforcement_prompt = SCHEMA_ENFORCEMENT_PROMPT.replace(
                "{schema_json}", schema_json
            )
            return enforcement_prompt, schema_dict

        except json.JSONDecodeError as e:
            raise ValueError(f"Invalid JSON schema: {e}")
        except Exception as e:
            raise ValueError(f"Failed to load output schema: {e}")

    def _clean_json_response(self, response: str) -> str:
        import re

        cleaned = response.strip()
        pattern = r"^```(?:json)?\s*\n?(.*?)\n?```$"
        match = re.match(pattern, cleaned, re.DOTALL)
        if match:
            cleaned = match.group(1).strip()
        return cleaned

    def _validate_response_against_schema(
        self, response: str, schema_dict: dict[str, Any]
    ) -> tuple[bool, str | None]:
        from jsonschema import ValidationError, validate

        try:
            cleaned_response = self._clean_json_response(response)
            response_json = json.loads(cleaned_response)
        except json.JSONDecodeError as e:
            return (
                False,
                f"Response is not valid JSON: {e}\n\nResponse received:\n{response[:500]}",
            )

        try:
            validate(instance=response_json, schema=schema_dict)
            return True, None
        except ValidationError as e:
            error_details = (
                "JSON Schema Validation Error:\n"
                f"  - Path: {' -> '.join(str(p) for p in e.path) if e.path else 'root'}\n"
                f"  - Error: {e.message}\n"
                f"  - Failed value: {json.dumps(e.instance, indent=2)}\n"
            )
            if e.schema_path:
                error_details += (
                    f"  - Schema path: {' -> '.join(str(p) for p in e.schema_path)}\n"
                )
            return False, error_details

    def run_job(
        self,
        task: str,
        agent: str | None = None,
        files: list[str] | None = None,
        provider: str | None = None,
        model_id: str | None = None,
        agent_config: str | None = None,
        mcp_config: str | None = None,
        memory_llm: str | None = None,
        memory_path: str | None = None,
        output_schema: str | None = None,
        token_usage_file: str | None = None,
        reason_effort: str | None = None,
        events_file: str | None = None,
    ) -> str:
        from AgentCrew.modules.agents import LocalAgent, run_agent_loop
        from AgentCrew.modules.llm.model_registry import ModelRegistry

        previous_output_mode, restore_job_logs = _begin_job_output_mode()
        event_writer = None
        attempt = 0
        schema_valid = None
        try:
            if events_file:
                from AgentCrew.modules.agents.job_events import JobEventWriter

                event_writer = JobEventWriter(events_file, token_usage_file)
                event_writer("job.started", {"agent": agent or "job"})
            with self._host_lifecycle() as runner:
                runtime_model = self.setup.resolve_runtime_model(provider, model_id)

                if runtime_model.provider is None:
                    raise ValueError(
                        "No LLM API key found. Please set either ANTHROPIC_API_KEY, GEMINI_API_KEY, OPENAI_API_KEY, DEEPINFRA_API_KEY, TOGETHER_API_KEY, REFUSELESS_API_KEY, or OPENCODE_API_KEY"
                    )

                services = self.setup.setup_services(
                    runtime_model,
                    memory_llm=memory_llm,
                    need_memory=bool(memory_path),
                    application_owned_llms=True,
                    run_async=runner.run,
                    reason_effort=reason_effort,
                )

                if mcp_config:
                    os.environ["MCP_CONFIG_PATH"] = mcp_config

                os.environ["AGENTCREW_DISABLE_GUI"] = "true"

                if self.agent_manager is None:
                    raise ValueError("Agent manager is not initialized")

                self.agent_manager.enforce_transfer = False
                self.agent_manager.one_turn_process = True

                if agent:
                    self.setup.setup_agents(
                        services,
                        agent_config,
                        runtime_model=runtime_model,
                        reason_effort=reason_effort,
                    )
                    current_agent = self.agent_manager.get_local_agent(agent)
                else:
                    llm_service = services["llm"]
                    llm_service.clear_tools()
                    current_agent = LocalAgent(
                        name="job",
                        description="Lightweight job agent",
                        llm_service=llm_service,
                        services=services,
                        tools=[],
                    )
                    current_agent.set_system_prompt("you are a helpful AI assistant.")
                    self.agent_manager.register_agent(current_agent)

                async def execute_job() -> str:
                    from AgentCrew.modules.agents.tool_result_summary import (
                        bind_inference_scope,
                        reset_inference_scope,
                    )

                    nonlocal attempt, schema_valid
                    job_scope = f"job:{uuid.uuid4()}"
                    job_scope_token = bind_inference_scope(job_scope)
                    try:
                        if (
                            not isinstance(current_agent, LocalAgent)
                            or self.agent_manager is None
                            or not current_agent.llm
                        ):
                            raise ValueError(f"Agent '{agent}' not found")

                        schema_dict = None
                        if output_schema:
                            schema_prompt, schema_dict = self._parse_output_schema(
                                output_schema
                            )
                            schema_valid = False
                            if (
                                "structured_output"
                                in ModelRegistry.get_model_capabilities(
                                    f"{runtime_model.provider}/{runtime_model.model_id}"
                                )
                            ):
                                current_agent.llm.structured_output = schema_dict
                            else:
                                current_agent.set_custom_system_prompt(schema_prompt)

                        selected = await self.agent_manager.select_agent_async(
                            current_agent.name
                        )
                        if not selected:
                            raise RuntimeError(
                                f"Failed to select agent '{current_agent.name}'"
                            )

                        history: list[dict[str, Any]] = []

                        if files:
                            from AgentCrew.modules.utils.file_handler import FileHandler

                            file_handler = FileHandler()
                            all_file_contents: list[dict[str, Any]] = []
                            for file_path in files:
                                file_path = os.path.expanduser(file_path.strip())
                                file_content = await file_handler.async_process_file(
                                    file_path
                                )
                                if file_content:
                                    from AgentCrew.modules.memory.resources import (
                                        capture_attachment,
                                    )

                                    capture_attachment(
                                        file_path, os.path.basename(file_path)
                                    )
                                    all_file_contents.append(file_content)
                            if all_file_contents:
                                history.append(
                                    {
                                        "role": "user",
                                        "content": all_file_contents,
                                    }
                                )

                        history.append(
                            {
                                "role": "user",
                                "content": [{"type": "text", "text": task}],
                            }
                        )

                        from AgentCrew.modules.llm.token_usage import (
                            TokenUsage,
                            record_priced_request,
                        )

                        max_attempts = 4
                        attempt = 0
                        response = ""
                        token_usage = None
                        job_requests = []

                        def record_request_usage(request_usage: TokenUsage) -> None:
                            llm = current_agent.llm
                            record_priced_request(
                                job_requests,
                                request_usage,
                                llm.provider_name if llm else "",
                                llm.model if llm else "",
                            )

                        loop_events = {}
                        if event_writer is not None:

                            def on_event(event_type, fields):
                                event_writer(event_type, {**fields, "attempt": attempt})

                            loop_events["event_callback"] = on_event

                        while attempt < max_attempts:
                            attempt += 1
                            response, token_usage = await run_agent_loop(
                                agent=current_agent,
                                history=history,
                                scope_id=job_scope,
                                request_usage_callback=record_request_usage,
                                **loop_events,
                            )
                            if not output_schema or not schema_dict:
                                break

                            if response.strip() == "":
                                history.append(
                                    {
                                        "role": "user",
                                        "content": [
                                            {
                                                "type": "text",
                                                "text": "No response was generated. Please try again.",
                                            }
                                        ],
                                    }
                                )
                                if event_writer is not None and attempt < max_attempts:
                                    event_writer(
                                        "job.retry",
                                        {
                                            "attempt": attempt,
                                            "next_attempt": attempt + 1,
                                            "reason": "empty_response",
                                            "scope": "schema",
                                        },
                                    )
                                continue

                            success, retry_message = (
                                self._validate_response_against_schema(
                                    response, schema_dict
                                )
                            )
                            schema_valid = success
                            if success:
                                break
                            else:
                                if event_writer is not None and attempt < max_attempts:
                                    event_writer(
                                        "job.retry",
                                        {
                                            "attempt": attempt,
                                            "next_attempt": attempt + 1,
                                            "reason": "schema_validation",
                                            "scope": "schema",
                                        },
                                    )
                                if retry_message:
                                    history.append(
                                        {
                                            "role": "user",
                                            "content": [
                                                {"type": "text", "text": retry_message}
                                            ],
                                        }
                                    )

                        if token_usage_file and token_usage:
                            from AgentCrew.modules.llm.token_usage import (
                                build_token_usage_file_payload,
                            )

                            def write_token_usage():
                                if token_usage_file:
                                    token_usage_path = os.path.expanduser(
                                        token_usage_file
                                    )
                                    os.makedirs(
                                        os.path.dirname(token_usage_path) or ".",
                                        exist_ok=True,
                                    )
                                    with open(token_usage_path, "w") as f:
                                        json.dump(
                                            build_token_usage_file_payload(
                                                token_usage, job_requests
                                            ),
                                            f,
                                            indent=2,
                                        )

                            await asyncio.to_thread(write_token_usage)

                        if not output_schema or not schema_dict:
                            return response.strip()

                        return (
                            self._clean_json_response(response).strip()
                            if response
                            else ""
                        )
                    finally:
                        reset_inference_scope(job_scope_token)

                result = runner.run(execute_job())
            if event_writer is not None:
                event_writer(
                    "job.completed", {"attempt": attempt, "schema_valid": schema_valid}
                )
            return result
        except BaseException as error:
            if event_writer is not None:
                event_writer(
                    "job.failed",
                    {
                        "attempt": attempt,
                        "status": "cancelled"
                        if isinstance(
                            error, (asyncio.CancelledError, KeyboardInterrupt)
                        )
                        else "error",
                    },
                )
            if not isinstance(error, Exception):
                raise
            logger.exception("Failed to run job")
            raise
        finally:
            if event_writer is not None:
                event_writer.close()
            _end_job_output_mode(previous_output_mode, restore_job_logs)
