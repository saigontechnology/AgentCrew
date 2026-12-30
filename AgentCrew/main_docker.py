import os
import sys

import click

from AgentCrew.modules.config.project_trust import revoke_project_trust
from AgentCrew.modules.unraisable_hook import custom_unraisable_hook
from AgentCrew.setup import (
    _begin_job_output_mode,
    _end_job_output_mode,
    common_options,
)


def _custom_unraisable_hook(unraisable):
    """Suppress known unraisable cleanup errors; delegate everything else."""
    custom_unraisable_hook(unraisable)


sys.unraisablehook = _custom_unraisable_hook


@click.group()
def cli():
    """Agentcrew - AI Assistant and Agent Framework"""
    import logging

    from loguru import logger

    formatter = "{time} - {name} - {level} - {message}"
    log_level = os.getenv("AGENTCREW_LOG_LEVEL", "ERROR").upper()
    logger.remove(0)

    httpx_logger = logging.getLogger("httpx")
    httpx_logger.setLevel(logging.ERROR)

    httpcore_logger = logging.getLogger("httpcore")
    httpcore_logger.setLevel(logging.ERROR)

    httpx2_logger = logging.getLogger("httpx2")
    httpx2_logger.setLevel(logging.ERROR)

    httpcore2_logger = logging.getLogger("httpcore2")
    httpcore2_logger.setLevel(logging.ERROR)

    logger.add(
        sys.stderr,
        level=log_level,
        format=formatter,
    )


def cli_prod():
    if len(sys.argv) > 1 and sys.argv[1] == "--version":
        click.echo(f"AgentCrew version: {get_current_version()}")
        sys.exit(0)
    os.environ["AGENTCREW_LOG_PATH"] = os.getenv(
        "AGENTCREW_LOG_PATH", os.path.expanduser("~/.AgentCrew/logs")
    )
    os.environ["MEMORYDB_PATH"] = os.getenv(
        "MEMORYDB_PATH", os.path.expanduser("~/.AgentCrew/memorydb")
    )
    os.environ["MCP_CONFIG_PATH"] = os.getenv(
        "MCP_CONFIG_PATH", os.path.expanduser("~/.AgentCrew/mcp_servers.json")
    )
    os.environ["SW_AGENTS_CONFIG"] = os.getenv(
        "SW_AGENTS_CONFIG", os.path.expanduser("~/.AgentCrew/agents.toml")
    )
    os.environ["AGENTCREW_PERSISTENCE_DIR"] = os.getenv(
        "AGENTCREW_PERSISTENCE_DIR", os.path.expanduser("~/.AgentCrew/persistents")
    )
    os.environ["AGENTCREW_CONFIG_PATH"] = os.getenv(
        "AGENTCREW_CONFIG_PATH", os.path.expanduser("~/.AgentCrew/config.json")
    )
    os.environ["AGENTCREW_ENV"] = os.getenv("AGENTCREW_ENV", "production")
    os.environ["AGENTCREW_LOG_LEVEL"] = os.getenv("AGENTCREW_LOG_LEVEL", "ERROR")
    cli()


def get_current_version():
    """Get the current version of AgentCrew"""
    try:
        import AgentCrew

        if hasattr(AgentCrew, "__version__"):
            return AgentCrew.__version__

        return None
    except Exception:
        return None


@cli.command()
@common_options
@click.option("--model-id", default=None, help="Model ID from provider")
def chat(
    provider,
    agent_config,
    mcp_config,
    memory_llm,
    memory_path,
    model_id,
    reason_effort,
    trusted_project_plugins,
):
    """Start an interactive chat session with LLM"""
    from AgentCrew.app import AgentCrewApplication

    if memory_path:
        os.environ["MEMORYDB_PATH"] = memory_path

    app = AgentCrewApplication(trusted_project_plugins)
    app.run_console(
        provider,
        agent_config,
        mcp_config,
        memory_llm,
        model_id=model_id,
        reason_effort=reason_effort,
    )


# Docker CLI stays on 0.0.0.0 so published ports work, unlike the host CLI.
# Set --api-key when the port is reachable outside the container.
@cli.command()
@click.option(
    "--host",
    default="0.0.0.0",
    help=(
        "Host to bind the server to. Unlike the host CLI, the Docker CLI "
        "stays on 0.0.0.0 so published ports work. Set --api-key when the "
        "port is reachable outside the container."
    ),
)
@click.option("--port", default=41241, help="Port to bind the server to")
@click.option("--base-url", default=None, help="Base URL for agent endpoints")
@common_options
@click.option("--model-id", default=None, help="Model ID from provider")
@click.option("--api-key", default=None, help="API key for authentication (optional)")
@click.option(
    "--store-type",
    default="memory",
    type=click.Choice(["memory", "file", "redis"]),
    help="Task store backend: memory, file, or redis",
)
@click.option(
    "--store-option",
    multiple=True,
    help="Store options as key=value pairs (e.g. --store-option base_dir=./data)",
)
def a2a_server(
    host,
    port,
    base_url,
    provider,
    agent_config,
    mcp_config,
    memory_llm,
    memory_path,
    model_id,
    reason_effort,
    api_key,
    store_type,
    store_option,
    trusted_project_plugins,
):
    """Start an A2A server exposing all SwissKnife agents"""
    from AgentCrew.app import run_a2a_server_cli

    if memory_path:
        os.environ["MEMORYDB_PATH"] = memory_path

    store_options = {}
    for opt in store_option:
        if "=" in opt:
            k, v = opt.split("=", 1)
            store_options[k.strip()] = v.strip()

    run_a2a_server_cli(
        trusted_project_plugins=trusted_project_plugins,
        host=host,
        port=port,
        base_url=base_url,
        provider=provider,
        model_id=model_id,
        agent_config=agent_config,
        api_key=api_key,
        mcp_config=mcp_config,
        memory_llm=memory_llm,
        memory_path=memory_path,
        store_type=store_type,
        store_options=store_options if store_options else None,
        reason_effort=reason_effort,
    )


@cli.command("acp")
@click.option(
    "--agent", type=str, default=None, help="Name of the local agent to expose"
)
@common_options
@click.option("--model-id", default=None, help="Model ID from provider")
def acp_agent(
    agent,
    provider,
    agent_config,
    mcp_config,
    memory_llm,
    memory_path,
    model_id,
    reason_effort,
    trusted_project_plugins,
):
    """Start an ACP stdio agent exposing a local AgentCrew agent"""
    from AgentCrew.app import AgentCrewApplication

    if memory_path:
        os.environ["MEMORYDB_PATH"] = memory_path

    app = AgentCrewApplication(trusted_project_plugins)
    app.run_acp(
        provider=provider,
        model_id=model_id,
        agent_config=agent_config,
        mcp_config=mcp_config,
        memory_llm=memory_llm,
        agent=agent,
        reason_effort=reason_effort,
    )


@cli.command()
@click.option("--agent", type=str, help="Name of the agent to run")
@common_options
@click.option("--model-id", default=None, help="Model ID from provider")
@click.option(
    "--output-schema",
    default=None,
    help="JSON schema (file path or JSON string) to enforce structured output format",
)
@click.option(
    "--token-usage-file",
    default=None,
    type=click.Path(),
    help="Write token usage as JSON to this file",
)
@click.option(
    "--events-file",
    default=None,
    type=click.Path(),
    help="Unredacted live job text; use a fresh private file and drain/delete promptly",
)
@click.argument(
    "task",
    nargs=1,
    type=str,
)
@click.argument(
    "files",
    nargs=-1,
    type=click.Path(),
)
def job(
    agent,
    provider,
    model_id,
    reason_effort,
    agent_config,
    mcp_config,
    memory_llm,
    memory_path,
    output_schema,
    token_usage_file,
    events_file,
    task,
    files,
    trusted_project_plugins,
):
    """Run a single job/task with an agent"""
    from loguru import logger

    from AgentCrew.app import AgentCrewApplication

    if memory_path:
        os.environ["MEMORYDB_PATH"] = memory_path

    previous_output_mode, restore_job_logs = _begin_job_output_mode()
    try:
        app = AgentCrewApplication(trusted_project_plugins)
        response = app.run_job(
            task=task,
            agent=agent,
            files=list(files) if files else None,
            provider=provider,
            model_id=model_id,
            agent_config=agent_config,
            mcp_config=mcp_config,
            memory_llm=memory_llm,
            memory_path=memory_path,
            output_schema=output_schema,
            token_usage_file=token_usage_file,
            events_file=events_file,
            reason_effort=reason_effort,
        )
        click.echo(response)
    except Exception as e:
        logger.exception("Job command failed")
        click.echo(f"❌ Error: {e!s}", err=True)
        raise SystemExit(1) from e
    finally:
        _end_job_output_mode(previous_output_mode, restore_job_logs)


@cli.command()
def copilot_auth():
    """Authenticate with GitHub Copilot and save the API key to config"""
    from AgentCrew.setup import ApplicationSetup

    ApplicationSetup.login()


cli.add_command(revoke_project_trust)


if __name__ == "__main__":
    """Check for updates and update AgentCrew if a new version is available"""
    cli()
