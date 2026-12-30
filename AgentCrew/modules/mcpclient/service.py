from __future__ import annotations

import asyncio
import base64
import os
import random
import sys
import tempfile
import threading
from typing import TYPE_CHECKING
from urllib.parse import unquote, urlparse

from loguru import logger
from mcp import ClientSession, StdioServerParameters
from mcp.client.sse import sse_client
from mcp.client.stdio import stdio_client
from mcp.client.streamable_http import streamable_http_client
from mcp.types import (
    BlobResourceContents,
    CallToolResult,
    ImageContent,
    PaginatedRequestParams,
    Resource,
    ResourceLink,
    TextContent,
    TextResourceContents,
)

from AgentCrew.modules import FileLogIO
from AgentCrew.modules.agents import AgentManager, LocalAgent
from AgentCrew.modules.utils.file_handler import optimize_image_data_uri

from .auth import FileTokenStorage, InlineTokenStorage, OAuthClientResolver

if TYPE_CHECKING:
    from collections.abc import Callable
    from typing import Any

    from mcp.types import ContentBlock, Prompt, Tool

    from AgentCrew.modules.utils.file_handler import FileHandler

    from .config import MCPConfigManager, MCPServerConfig

# Initialize the logger
mcp_log_io = FileLogIO("mcpclient_agentcrew")


class MCPToolError(Exception):
    """MCP tool-call failure surfaced through AgentCrew's tool error path.

    Raised when an MCP server reports ``CallToolResult.is_error=True`` or
    returns an unsupported response type (e.g. ``InputRequiredResult``).
    Carries the formatted MCP-provided content so the shared execution
    layers can surface the server's message (including the generic 2.1
    ``Error executing tool`` text) to the model.
    """

    def __init__(
        self,
        message: str,
        content: list[dict[str, Any]] | None = None,
    ):
        super().__init__(message)
        self.content = content or []

    def __str__(self) -> str:
        if not self.content:
            return super().__str__()
        rendered = "\n".join(
            block.get("text", "")
            for block in self.content
            if isinstance(block, dict) and block.get("type") == "text"
        ).strip()
        return rendered or super().__str__()


class _MCPSessionScope:
    """Owns the resources of one temporary MCP connection.

    Entering opens resources in order (http client -> transport -> session);
    :meth:`aclose` closes them in reverse order (session -> transport ->
    http client), exactly once. Cleanup failures are logged and never mask a
    primary error, and cleanup still runs on cancellation.
    """

    __slots__ = ("http_client", "server_name", "session", "transport_ctx")

    def __init__(self, server_name: str):
        self.server_name = server_name
        self.http_client = None
        self.transport_ctx = None
        self.session: ClientSession | None = None

    async def enter_http_client(self, http_client) -> None:
        """Enter the supplied HTTP client (httpx2.AsyncClient for Streamable HTTP)."""
        await http_client.__aenter__()
        self.http_client = http_client

    async def enter_transport(self, transport_ctx):
        """Enter the transport context and return its (read_stream, write_stream)."""
        streams = await transport_ctx.__aenter__()
        self.transport_ctx = transport_ctx
        return streams

    async def enter_session(self, session: ClientSession) -> None:
        """Enter the ClientSession."""
        await session.__aenter__()
        self.session = session

    async def aclose(self, primary_error: BaseException | None = None) -> None:
        """Close session, transport, and http client in strict reverse order.

        Every acquired resource is closed exactly once, even when an exit
        raises; ownership fields are cleared in ``finally`` blocks. Teardown
        failures are logged and never mask an already-propagating primary
        operation/auth/cancellation error. When no primary error is
        propagating, a CancelledError observed during teardown is re-raised
        after all exits complete so original task cancellation still
        propagates (historical regression: an OAuth registration failure was
        followed by an AnyIO cancel-scope cleanup failure that left A2A
        callers awaiting indefinitely).
        """
        teardown_cancel: asyncio.CancelledError | None = None
        if self.session is not None:
            try:
                await self.session.__aexit__(None, None, None)
            except asyncio.CancelledError as e:
                teardown_cancel = teardown_cancel or e
            except Exception as e:
                logger.warning(
                    f"MCPService: Error closing session for '{self.server_name}': {e}"
                )
            finally:
                self.session = None
        if self.transport_ctx is not None:
            try:
                await self.transport_ctx.__aexit__(None, None, None)
            except asyncio.CancelledError as e:
                teardown_cancel = teardown_cancel or e
            except Exception as e:
                logger.warning(
                    f"MCPService: Error closing transport for '{self.server_name}': {e}"
                )
            finally:
                self.transport_ctx = None
        if self.http_client is not None:
            try:
                await self.http_client.aclose()
            except asyncio.CancelledError as e:
                teardown_cancel = teardown_cancel or e
            except Exception as e:
                logger.warning(
                    f"MCPService: Error closing HTTP client for '{self.server_name}': {e}"
                )
            finally:
                self.http_client = None
        if teardown_cancel is not None and primary_error is None:
            raise teardown_cancel


_EXTERNAL_SCHEMA_REF_MESSAGE = (
    "external JSON reference is not allowed in MCP tool schemas"
)
_INVALID_TOOL_SCHEMA_LOG = (
    "MCPService: Skipping invalid tool schema '{}' on server '{}'"
)


def _reject_external_schema_loader(_uri: str, **_kwargs: Any) -> Any:
    raise ValueError(_EXTERNAL_SCHEMA_REF_MESSAGE)


def _assert_same_document_schema_refs(schema: Any) -> None:
    seen: set[int] = set()

    def walk(node: Any) -> None:
        if not isinstance(node, dict) and not isinstance(node, list):
            return
        node_id = id(node)
        if node_id in seen:
            return
        seen.add(node_id)
        if isinstance(node, dict):
            ref = node.get("$ref")
            if isinstance(ref, str) and ref != "#" and not ref.startswith("#/"):
                raise ValueError(_EXTERNAL_SCHEMA_REF_MESSAGE)
            for value in node.values():
                walk(value)
            return
        for value in node:
            walk(value)

    walk(schema)


class _ServerDiscoveryLock:
    """Process-wide lock for one MCP server's cache check and first discovery.

    Cross-thread waiters block until the owner finishes, then reuse
    ``tools_cache`` instead of opening another session. The owning thread is
    recorded explicitly so a same-thread re-entry never waits on this lock
    across ``await`` (that would deadlock the owner). Failed discovery is not
    cached; the next non-reentrant caller may try again.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._state = threading.Lock()
        self._owner: int | None = None

    def try_acquire(self) -> str:
        ident = threading.get_ident()
        with self._state:
            if self._owner == ident:
                return "reentrant"
        if not self._lock.acquire(blocking=False):
            return "contended"
        with self._state:
            self._owner = ident
        return "owner"

    def acquire_for(self, ident: int) -> None:
        self._lock.acquire()
        with self._state:
            self._owner = ident

    def release(self) -> None:
        with self._state:
            self._owner = None
        self._lock.release()


class MCPService:
    """Stateless service for interacting with Model Context Protocol (MCP) servers.

    Each tool call creates a temporary MCP session, executes the tool, and tears
    down the connection immediately. No persistent event loop thread, no
    keepalive workers, no eager server startup. Tool definitions are discovered
    once (brief connect → list → disconnect) and cached so the LLM knows what
    tools exist, but handlers are lazy — each invocation creates a fresh
    connection.
    """

    def __init__(self):
        """Initialize the stateless MCP service."""
        self.tools_cache: dict[str, dict[str, Tool]] = {}
        self.server_prompts: dict[str, list[Prompt]] = {}
        self.server_resources: dict[str, list[dict[str, Any]]] = {}
        self.tokens_storage_cache: dict[str, FileTokenStorage] = {}
        self.file_handler: FileHandler | None = None
        self._config_manager: MCPConfigManager | None = None
        self._acp_server_configs: dict[str, MCPServerConfig] = {}
        self._oauth_locks: dict[tuple[str, int], asyncio.Lock] = {}
        self._server_discovery_locks: dict[str, _ServerDiscoveryLock] = {}
        self._server_discovery_locks_guard = threading.Lock()

    def get_server_statuses(self) -> dict[str, str]:
        """Describe known servers from in-memory configuration and discovery caches.

        Discovery is cached even when a server exposes no tools. These labels
        are not live health checks: sessions are on-demand, and a server with
        no cached discovery may be unattempted or may have failed discovery.
        No configuration reload or connection is performed.
        """
        configs: dict[str, MCPServerConfig] = {}
        if self._config_manager is not None:
            configs.update(
                (config.name, config)
                for config in self._config_manager.configs.copy().values()
            )
        configs.update(
            (config.name, config) for config in self._acp_server_configs.copy().values()
        )
        discovered = (
            set(self.tools_cache)
            | set(self.server_prompts)
            | set(self.server_resources)
        )
        statuses: dict[str, str] = {}
        for name in sorted(configs.keys() | discovered):
            config = configs.get(name)
            if config is not None and not config.enabledForAgents:
                statuses[name] = "disabled"
            elif name in discovered:
                statuses[name] = "discovered (on-demand)"
            else:
                statuses[name] = "not discovered"
        return statuses

    def _get_file_handler(self) -> FileHandler:
        if self.file_handler is None:
            from AgentCrew.modules.utils.file_handler import FileHandler

            self.file_handler = FileHandler()
        return self.file_handler

    def _get_server_config(
        self, server_name: str, agent_name: str | None = None
    ) -> MCPServerConfig | None:
        """Look up a server config by name from the config manager or ACP cache."""
        if self._config_manager is not None:
            for config in self._config_manager.configs.values():
                if config.name == server_name and (
                    agent_name is None or agent_name in config.enabledForAgents
                ):
                    return config
        for config in self._acp_server_configs.values():
            if config.name == server_name:
                return config
        return None

    def _get_oauth_lock(self, server_name: str) -> asyncio.Lock:
        """Get or create a per-server per-event-loop asyncio.Lock for OAuth flows.

        The lock is keyed by ``(server_name, event loop id)`` so each event
        loop gets its own lock. ``asyncio.Lock`` binds lazily to the loop
        that first acquires it; a single cached lock shared across loops
        (e.g. the A2A server loop and a background-thread ``asyncio.run()``
        loop) raises "bound to a different event loop".
        """
        key = (server_name, id(asyncio.get_running_loop()))
        if key not in self._oauth_locks:
            self._oauth_locks[key] = asyncio.Lock()
        return self._oauth_locks[key]

    async def _create_session(
        self, server_config: MCPServerConfig
    ) -> tuple[ClientSession, Any]:
        """Create a temporary MCP client session.

        For streaming (HTTP/SSE) servers, session creation is serialized per
        server per event loop via an asyncio.Lock. This prevents concurrent
        OAuth flows from conflicting on the same callback port: the first
        call triggers OAuth and saves the token, while subsequent calls on
        the same event loop wait for the lock, then find a valid token and
        skip OAuth entirely.

        Returns ``(session, scope)`` where ``scope`` is the transport scope
        owning the http client, transport context, and session. The caller
        must call :meth:`_close_session` when done.
        """
        if server_config.streaming_server:
            lock = self._get_oauth_lock(server_config.name)
            async with lock:
                return await self._create_session_impl(server_config)
        return await self._create_session_impl(server_config)

    async def _create_session_impl(
        self, server_config: MCPServerConfig
    ) -> tuple[ClientSession, _MCPSessionScope]:
        """Internal session creation (called under the per-server per-loop OAuth lock for streaming servers).

        Returns ``(session, scope)`` where ``scope`` owns the http client,
        transport context, and session. On error or cancellation the scope is
        closed before the exception propagates.
        """
        scope = _MCPSessionScope(server_config.name)
        try:
            if server_config.streaming_server:
                headers = server_config.headers or {}
                token_storage = self._build_token_storage(server_config)
                client_info = await token_storage.get_client_info()
                if client_info and client_info.redirect_uris:
                    port = client_info.redirect_uris[0].port
                else:
                    port = random.randint(14100, 14200)
                oauth_resolver = OAuthClientResolver(port=port)

                if server_config.url.endswith("/sse"):
                    ctx = sse_client(
                        server_config.url,
                        headers=headers,
                        auth=oauth_resolver.get_oauth_client_provider(
                            server_config.url, token_storage
                        ),
                        sse_read_timeout=60 * 60 * 24,
                    )
                else:
                    from httpx2 import AsyncClient, Timeout

                    http_client = AsyncClient(
                        headers=headers,
                        auth=oauth_resolver.get_oauth_client_provider(
                            server_config.url, token_storage
                        ),
                        timeout=Timeout(60, read=60 * 60 * 24),
                        follow_redirects=True,
                    )
                    await scope.enter_http_client(http_client)
                    ctx = streamable_http_client(
                        server_config.url, http_client=http_client
                    )
            else:
                server_params = StdioServerParameters(
                    command=server_config.command,
                    args=server_config.args,
                    env=server_config.env,
                )
                ctx = stdio_client(server_params, errlog=mcp_log_io)

            streams = await scope.enter_transport(ctx)
            read_stream, write_stream = streams[0], streams[1]
            session = ClientSession(read_stream, write_stream)
            await scope.enter_session(session)

            retried = 0
            while retried < 3:
                try:
                    await session.initialize()
                    break
                except Exception:
                    retried += 1
                    if retried >= 3:
                        raise
                    logger.warning(
                        f"MCPService: Retrying connection to '{server_config.name}' "
                        f"(attempt {retried + 1}/3)"
                    )
                    await asyncio.sleep(retried * 2)

            logger.info(
                f"MCPService: Connected to '{server_config.name}' using protocol "
                f"'{session.protocol_version}'"
            )
            return session, scope
        except BaseException as primary_error:
            await scope.aclose(primary_error=primary_error)
            raise

    async def _close_session(self, session: ClientSession, ctx: Any) -> None:
        """Close a temporary session and its transport scope (reverse order, exactly once).

        ``ctx`` is the :class:`_MCPSessionScope` returned by
        :meth:`_create_session`; it owns the session, transport context, and
        http client. Teardown failures are logged and never mask an
        already-propagating primary error; task cancellation still propagates
        after cleanup completes.
        """
        await ctx.aclose(primary_error=sys.exc_info()[1])

    async def discover_server_tools(
        self, server_config: MCPServerConfig, agent_name: str
    ) -> list[Tool]:
        """One-time discovery: connect, list tools + resources + prompts, cache, disconnect.

        Briefly connects to the server, discovers all tools, resources, and
        prompts, caches them, and disconnects. Does **not** register tools on
        agents — the caller does that separately via
        :meth:`register_tools_for_agent`.
        """
        try:
            session, ctx = await self._create_session(server_config)
            try:
                response = await session.list_tools()
                self.tools_cache[server_config.name] = {
                    tool.name: tool for tool in response.tools
                }

                try:
                    resources = await self._list_all_resources(session)
                    self.server_resources[server_config.name] = [
                        self._format_resource_for_agent(r) for r in resources
                    ]
                except Exception:
                    logger.debug(
                        f"MCPService: No resources from '{server_config.name}'"
                    )

                try:
                    prompts_response = await session.list_prompts()
                    self.server_prompts[server_config.name] = prompts_response.prompts
                except Exception:
                    logger.debug(f"MCPService: No prompts from '{server_config.name}'")

                logger.info(
                    f"MCPService: Discovery complete for '{server_config.name}': "
                    f"{len(response.tools)} tools, "
                    f"{len(self.server_resources.get(server_config.name, []))} resources, "
                    f"{len(self.server_prompts.get(server_config.name, []))} prompts"
                )
                return response.tools
            finally:
                await self._close_session(session, ctx)
        except Exception:
            logger.warning(
                "MCPService: Discovery failed for server '{}'", server_config.name
            )
            return []

    def _server_discovery_lock(self, server_name: str) -> _ServerDiscoveryLock:
        with self._server_discovery_locks_guard:
            lock = self._server_discovery_locks.get(server_name)
            if lock is None:
                lock = _ServerDiscoveryLock()
                self._server_discovery_locks[server_name] = lock
            return lock

    def _copied_cached_tools(self, server_name: str) -> list[Tool] | None:
        if server_name not in self.tools_cache:
            return None
        return list(self.tools_cache[server_name].values())

    async def _get_or_discover_tools(
        self, server_config: MCPServerConfig, agent_name: str
    ) -> tuple[list[Tool], bool]:
        """Return cached tools or run one process-wide discovery.

        The second value is True only when this caller performed discovery.
        A cache hit, including a successful empty discovery, does not open
        another session. Failure is not written to ``tools_cache``.
        """
        server_name = server_config.name
        cached = self._copied_cached_tools(server_name)
        if cached is not None:
            return cached, False

        lock = self._server_discovery_lock(server_name)
        status = lock.try_acquire()
        if status == "reentrant":
            cached = self._copied_cached_tools(server_name)
            return (cached if cached is not None else []), False
        if status == "contended":
            await asyncio.to_thread(lock.acquire_for, threading.get_ident())
        try:
            cached = self._copied_cached_tools(server_name)
            if cached is not None:
                return cached, False
            tools = await self.discover_server_tools(server_config, agent_name)
            if server_name in self.tools_cache:
                return list(self.tools_cache[server_name].values()), True
            return tools, True
        finally:
            lock.release()

    def _resolve_registration_agent(
        self, agent_name: str | None, agent: LocalAgent | None
    ) -> LocalAgent | None:
        if agent is not None:
            return agent
        if not agent_name:
            return None
        return AgentManager.get_instance().get_local_agent(agent_name)

    async def register_tools_for_agent(
        self,
        server_config: MCPServerConfig,
        agent_name: str,
        *,
        require_active: bool = False,
        agent: LocalAgent | None = None,
    ) -> None:
        """Discover tools and register definitions + lazy handlers on the agent.

        Uses cached tool definitions when available to avoid repeated MCP
        discovery calls on re-activation. Tracks loading state in
        ``agent.mcps_loading`` (try/finally cleanup preserved).

        With ``require_active=True`` (used by background discovery), registry
        mutation is skipped when the agent is no longer active, so a stale
        background completion can never repopulate a deactivated agent.
        ``require_active`` checks the instance being registered, not the
        name-matched singleton. Pass ``agent`` to register that object and
        skip ``AgentManager.get_local_agent``. Omitted ``agent`` keeps the
        name lookup used by ACP and existing callers.

        ``mcp_resources``/MCP ``tool_definitions`` mutations and the loading
        marker are guarded by the agent's ``_mcp_registry_lock``, which
        serializes them against activation/deactivation registry clearing;
        network discovery itself never holds that lock. The first discovery
        for a server name is serialized process-wide so a second waiter reuses
        ``tools_cache`` instead of opening another session.
        """
        combined_server_id = self._get_server_id_format(server_config.name, agent_name)

        agent = self._resolve_registration_agent(agent_name, agent)
        if not agent:
            return

        is_cached = server_config.name in self.tools_cache

        if not is_cached:
            with agent._mcp_registry_lock:
                if require_active and not agent.is_active:
                    return  # stale discovery after deactivation
                agent.mcps_loading.append(combined_server_id)

        try:
            tools, discovered_now = await self._get_or_discover_tools(
                server_config, agent_name
            )
            if not discovered_now:
                logger.info(
                    f"MCPService: Using cached tool definitions for "
                    f"'{server_config.name}' ({len(tools)} tools)"
                )

            if not tools:
                logger.warning(
                    f"MCPService: No tools discovered for '{server_config.name}'"
                )
                return

            filtered_tools = self._filter_tools_for_registration(
                tools, server_config.includeTools, server_config.name
            )

            with agent._mcp_registry_lock:
                if require_active and not agent.is_active:
                    return  # agent deactivated during discovery — no mutation

                if self.server_resources.get(server_config.name):
                    agent.mcp_resources[server_config.name] = self.server_resources[
                        server_config.name
                    ]
                    self._register_get_resource_tool(
                        agent, combined_server_id, server_config.name
                    )
                    self._register_refresh_resources_tool(
                        agent,
                        server_config.name,
                        require_active=require_active,
                    )

                for tool in filtered_tools:

                    def tool_definition_factory(
                        tool_info=tool, srv_name=server_config.name
                    ):
                        def get_definition():
                            return self._format_tool_definition(tool_info, srv_name)

                        return get_definition

                    try:
                        handler_factory = self._create_stateless_tool_handler(
                            server_config, tool.name
                        )
                        agent.register_tool(
                            tool_definition_factory(), handler_factory, self
                        )
                    except Exception:
                        logger.warning(
                            _INVALID_TOOL_SCHEMA_LOG,
                            tool.name,
                            server_config.name,
                        )

                logger.info(
                    f"MCPService: Registered {len(filtered_tools)} tools for "
                    f"'{server_config.name}' on agent '{agent_name}'"
                )
        finally:
            with agent._mcp_registry_lock:
                if combined_server_id in agent.mcps_loading:
                    agent.mcps_loading.remove(combined_server_id)

    async def get_cursor_tool_definitions(
        self, server_config: MCPServerConfig, agent_name: str
    ) -> list[tuple[str, dict[str, Any]]]:
        """Return permitted namespaced schemas without local-LLM registration."""
        tools, _discovered_now = await self._get_or_discover_tools(
            server_config, agent_name
        )
        filtered = self._filter_tools_for_registration(
            tools, server_config.includeTools, server_config.name
        )
        definitions = []
        for tool in filtered:
            try:
                definitions.append(
                    (tool.name, self._format_tool_definition(tool, server_config.name))
                )
            except Exception:
                logger.warning(
                    _INVALID_TOOL_SCHEMA_LOG,
                    tool.name,
                    server_config.name,
                )
        return definitions

    def _create_stateless_tool_handler(
        self, server_config: MCPServerConfig, tool_name: str
    ) -> Callable:
        """Create a lazy tool handler that connects, executes, and disconnects per call."""

        def handler_factory(service_instance=None):
            async def actual_tool_executor(
                **params,
            ) -> list[dict[str, Any]]:
                session = None
                ctx = None
                try:
                    session, ctx = await self._create_session(server_config)
                    result = await session.call_tool(tool_name, params)
                    formatted, is_error = await self._normalize_call_tool_result(
                        result, tool_name, server_config, session
                    )
                    if is_error:
                        raise MCPToolError(
                            f"MCP tool '{tool_name}' on '{server_config.name}' "
                            "returned an error result",
                            content=formatted,
                        )
                    return formatted
                except MCPToolError:
                    raise
                except Exception as e:
                    logger.error(
                        f"MCPService: Stateless tool call failed for "
                        f"'{tool_name}' on '{server_config.name}': {e}"
                    )
                    return [
                        {
                            "type": "text",
                            "text": f"Error calling MCP tool '{tool_name}': {e!s}",
                        }
                    ]
                finally:
                    if session and ctx:
                        await self._close_session(session, ctx)

            return actual_tool_executor

        return handler_factory

    async def call_tool_stateless(
        self,
        server_config: MCPServerConfig,
        tool_name: str,
        tool_args: dict[str, Any],
    ) -> dict[str, Any]:
        """Stateless tool call for direct API usage: connect, call, disconnect."""
        try:
            session, ctx = await self._create_session(server_config)
            try:
                result = await session.call_tool(tool_name, tool_args)
                formatted, is_error = await self._normalize_call_tool_result(
                    result, tool_name, server_config, session
                )
                return {
                    "content": formatted,
                    "status": "error" if is_error else "success",
                }
            finally:
                await self._close_session(session, ctx)
        except Exception as e:
            return {"content": f"Error: {e!s}", "status": "error"}

    async def _normalize_call_tool_result(
        self,
        result: Any,
        tool_name: str,
        server_config: MCPServerConfig,
        session: ClientSession | None = None,
    ) -> tuple[list[dict[str, Any]], bool]:
        """Normalize an MCP tool-call response into formatted content and an error flag.

        Shared by the registered tool handler and the direct API so both
        paths treat MCP results identically:

        - formats ``result.content`` with the existing async content formatter;
        - honors ``CallToolResult.is_error`` (server-side tool failure);
        - rejects non-``CallToolResult`` responses (e.g. ``InputRequiredResult``)
          with a clear :class:`MCPToolError` instead of crashing later on a
          missing ``.content``.

        Returns ``(formatted_content, is_error)``.
        """
        if not isinstance(result, CallToolResult):
            raise MCPToolError(
                f"Unsupported MCP tool response for '{tool_name}' on "
                f"'{server_config.name}': {type(result).__name__}. "
                "Input-required/elicitation results are not supported."
            )
        formatted = await self._format_contents_async(result.content, session)
        return formatted, bool(result.is_error)

    async def get_prompt_stateless(
        self,
        server_config: MCPServerConfig,
        prompt_name: str,
        arguments: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Stateless prompt fetch: connect, get prompt, disconnect."""
        try:
            session, ctx = await self._create_session(server_config)
            try:
                result = await session.get_prompt(prompt_name, arguments)
                return {"content": result.messages, "status": "success"}
            finally:
                await self._close_session(session, ctx)
        except Exception as e:
            return {"content": f"Error: {e!s}", "status": "error"}

    def _get_server_id_format(
        self, server_name: str, agent_name: str | None = None
    ) -> str:
        """Format server ID with optional agent name prefix."""
        return f"{agent_name}__{server_name}" if agent_name else server_name

    def _target_agent_names(
        self, agent_name: str | None, server_config: MCPServerConfig
    ) -> list[str]:
        if agent_name:
            return [agent_name]
        return list(server_config.enabledForAgents)

    async def _list_all_resources(self, session: ClientSession) -> list[Resource]:
        resources: list[Resource] = []
        cursor = None
        for _ in range(50):
            response = await session.list_resources(
                params=PaginatedRequestParams(cursor=cursor)
            )
            resources.extend(response.resources)
            cursor = response.next_cursor
            if not cursor:
                return resources
        return resources

    def _format_resource_for_agent(self, resource: Resource) -> dict[str, Any]:
        data = {"uri": str(resource.uri), "name": resource.name}
        if resource.title:
            data["title"] = resource.title
        if resource.description:
            data["description"] = resource.description
        if resource.mime_type:
            data["mimeType"] = resource.mime_type
        return data

    def _get_resource_tool_definition(self, server_name: str) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": f"{server_name}__get_resource",
                "description": f"Fetch the content of an available MCP resource from server '{server_name}' by URI.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "uri": {
                            "type": "string",
                            "description": "The exact MCP resource URI to fetch.",
                        }
                    },
                    "required": ["uri"],
                },
            },
        }

    def _register_get_resource_tool(
        self, agent: LocalAgent, combined_server_id: str, server_name: str
    ) -> None:
        from AgentCrew.modules.memory.resources import register_resource_tool

        register_resource_tool(f"{server_name}__get_resource")
        agent.register_tool(
            lambda: self._get_resource_tool_definition(server_name),
            self._create_get_resource_handler(combined_server_id, server_name),
            self,
        )

    def _get_refresh_resources_tool_definition(self, server_name: str) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": f"{server_name}__refresh_resources",
                "description": (
                    "Call this when the injected MCP resource list for server "
                    f"'{server_name}' may be stale. Then call "
                    f"{server_name}__get_resource with an exact uri from the "
                    "refreshed result."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {},
                    "required": [],
                },
            },
        }

    def _register_refresh_resources_tool(
        self,
        agent: LocalAgent,
        server_name: str,
        *,
        require_active: bool,
    ) -> None:
        agent.register_tool(
            lambda: self._get_refresh_resources_tool_definition(server_name),
            self._create_refresh_resources_handler(
                server_name,
                agent,
                require_active=require_active,
            ),
            self,
        )

    def _create_refresh_resources_handler(
        self,
        server_name: str,
        agent: LocalAgent,
        *,
        require_active: bool,
    ) -> Callable:
        """Create a lazy handler that re-lists resources and replaces cached snapshots."""

        def handler_factory(service_instance=None):
            async def refresh_resources(**_params) -> list[dict[str, Any]]:
                server_config = self._get_server_config(server_name)
                if not server_config:
                    raise ValueError(
                        f"Cannot find config for MCP server '{server_name}'"
                    )

                session = None
                ctx = None
                try:
                    session, ctx = await self._create_session(server_config)
                    listed = await self._list_all_resources(session)
                    refreshed = [
                        self._format_resource_for_agent(resource)
                        for resource in listed
                    ]
                except Exception as error:
                    logger.warning(
                        "MCPService: Resource refresh failed for '{}': {}",
                        server_name,
                        error,
                    )
                    raise ValueError(
                        "Failed to refresh MCP resources for server "
                        f"'{server_name}': {error}"
                    ) from error
                finally:
                    if session and ctx:
                        await self._close_session(session, ctx)

                await self._replace_server_resources(server_name, refreshed)
                self._publish_refreshed_mcp_resources(
                    server_name,
                    refreshed,
                    agent,
                    require_active=require_active,
                )
                logger.info(
                    "MCPService: Refreshed {} resources for '{}'",
                    len(refreshed),
                    server_name,
                )
                lines = [f"### Server: `{server_name}`", ""]
                for resource in refreshed:
                    lines.extend(["- Resource", f"  - **uri**: `{resource['uri']}`"])
                    for key in ("name", "title", "description", "mimeType"):
                        value = resource.get(key)
                        if value is not None and value != "":
                            text = str(value).replace("\n", "\n    ")
                            lines.append(f"  - **{key}**: {text}")
                if not refreshed:
                    lines.append("No resources available.")
                return [{"type": "text", "text": "\n".join(lines)}]

            return refresh_resources

        return handler_factory

    async def _replace_server_resources(
        self, server_name: str, resources: list[dict[str, Any]]
    ) -> None:
        """Swap one server's resource snapshot without interleaving discovery writes."""
        lock = self._server_discovery_lock(server_name)
        status = lock.try_acquire()
        acquired = status == "owner"
        if status == "contended":
            await asyncio.to_thread(lock.acquire_for, threading.get_ident())
            acquired = True
        try:
            self.server_resources[server_name] = resources
        finally:
            if acquired:
                lock.release()

    def _publish_refreshed_mcp_resources(
        self,
        server_name: str,
        resources: list[dict[str, Any]],
        registering_agent: LocalAgent,
        *,
        require_active: bool,
    ) -> None:
        self._assign_refreshed_mcp_resources(
            registering_agent,
            server_name,
            resources,
            require_active=require_active,
            only_if_present=False,
        )
        for other in list(AgentManager.get_instance().agents.values()):
            if other is registering_agent or not isinstance(other, LocalAgent):
                continue
            self._assign_refreshed_mcp_resources(
                other,
                server_name,
                resources,
                require_active=True,
                only_if_present=True,
            )

    def _assign_refreshed_mcp_resources(
        self,
        agent: LocalAgent,
        server_name: str,
        resources: list[dict[str, Any]],
        *,
        require_active: bool,
        only_if_present: bool,
    ) -> None:
        with agent._mcp_registry_lock:
            if require_active and not agent.is_active:
                return
            if only_if_present and server_name not in agent.mcp_resources:
                return
            agent.mcp_resources[server_name] = resources

    def _create_get_resource_handler(
        self, combined_server_id: str, server_name: str
    ) -> Callable:
        """Create a lazy resource handler that connects on-demand per call."""

        def handler_factory(service_instance=None):
            async def get_resource(uri: str) -> list[dict[str, Any]]:
                resource_uri = uri.strip() if uri else ""
                if not resource_uri:
                    raise ValueError("Resource URI is required")

                resource = next(
                    (
                        res
                        for res in self.server_resources.get(server_name, [])
                        if res.get("uri") == resource_uri
                    ),
                    None,
                )
                if not resource:
                    raise ValueError(
                        f"Resource URI is not available on MCP server '{server_name}': {resource_uri}"
                    )

                server_config = self._get_server_config(server_name)
                if not server_config:
                    raise ValueError(
                        f"Cannot find config for MCP server '{server_name}'"
                    )

                resource_link = ResourceLink(
                    type="resource_link",
                    uri=resource_uri,
                    name=resource.get("name", resource_uri),
                    description=resource.get("description"),
                    mime_type=resource.get("mimeType"),
                )

                session = None
                ctx = None
                try:
                    session, ctx = await self._create_session(server_config)
                    from AgentCrew.modules.memory.resources import ResourceToolResult

                    try:
                        resource_result = await session.read_resource(resource_uri)
                    except Exception as error:
                        return ResourceToolResult(
                            [self._resource_link_fallback(resource_link, str(error))],
                            accessed=False,
                        )
                    return ResourceToolResult(
                        await self._format_resource_result(
                            resource_link, resource_result
                        ),
                        accessed=True,
                    )
                finally:
                    if session and ctx:
                        await self._close_session(session, ctx)

            return get_resource

        return handler_factory

    def _get_or_create_token_storage(self, server_name: str) -> FileTokenStorage:
        """
        Get or create a FileTokenStorage instance for a specific server.

        Args:
            server_name: Name of the MCP server

        Returns:
            FileTokenStorage instance for the server
        """
        if server_name not in self.tokens_storage_cache:
            self.tokens_storage_cache[server_name] = FileTokenStorage(server_name)
            logger.info(
                f"MCPService: Created new FileTokenStorage for server '{server_name}'"
            )
        return self.tokens_storage_cache[server_name]

    def _build_token_storage(self, server_config: MCPServerConfig):
        """Build effective token storage using cached file storage plus optional config overrides."""
        base_storage = self._get_or_create_token_storage(server_config.name)
        oauth_override = getattr(server_config, "oauth", None)
        if not oauth_override:
            return base_storage

        return InlineTokenStorage(
            base_storage=base_storage,
            tokens_override=oauth_override.tokens,
            client_info_override=oauth_override.client_info,
        )

    def _filter_tools_for_registration(
        self,
        tools: list[Tool],
        include_tools: list[str] | None,
        combined_server_id: str,
    ) -> list[Tool]:
        if not include_tools:
            return tools

        tool_map = {tool.name: tool for tool in tools}
        filtered_tools = [tool_map[name] for name in include_tools if name in tool_map]
        unmatched_tools = [name for name in include_tools if name not in tool_map]

        if unmatched_tools:
            logger.warning(
                f"MCPService: MCP server '{combined_server_id}' includeTools contains unknown tools: {', '.join(unmatched_tools)}"
            )

        if not filtered_tools:
            logger.warning(
                f"MCPService: MCP server '{combined_server_id}' matched 0 tools from includeTools filter. No tools will be registered."
            )

        return filtered_tools

    def _remove_agent_server_tool_definitions(
        self, local_agent: LocalAgent, server_name: str
    ) -> None:
        namespaced_prefix = f"{server_name}__"
        tool_names_to_remove = [
            tool_name
            for tool_name in local_agent.tool_definitions
            if tool_name.startswith(namespaced_prefix)
        ]

        if not tool_names_to_remove:
            return

        if local_agent.is_active:
            local_agent.clear_tools_from_llm()

        for tool_name in tool_names_to_remove:
            local_agent.tool_definitions.pop(tool_name, None)
        local_agent.mcp_resources.pop(server_name, None)

        if local_agent.is_active:
            local_agent.resync_tools_to_llm()

    async def deregister_server_tools(
        self,
        server_name: str,
        agent_name: str | None = None,
        *,
        agent: LocalAgent | None = None,
    ):
        """Remove one server's namespaced tools from an agent.

        Pass ``agent`` to mutate only that instance. Omitted ``agent`` keeps
        the name lookup, including the all-agents path when ``agent_name`` is
        omitted. Shared ``tools_cache`` and token storage are left intact.
        """
        if agent is not None:
            if server_name in self.tools_cache:
                self._remove_agent_server_tool_definitions(agent, server_name)
            return

        agent_manager = AgentManager.get_instance()
        if agent_name:
            local_agent = agent_manager.get_local_agent(agent_name)
            if not local_agent:
                return
            if server_name in self.tools_cache:
                self._remove_agent_server_tool_definitions(local_agent, server_name)
        else:
            for current_agent_name in agent_manager.agents:
                local_agent = agent_manager.get_local_agent(current_agent_name)
                if not local_agent:
                    continue

                if server_name in self.tools_cache:
                    self._remove_agent_server_tool_definitions(local_agent, server_name)

    def _format_tool_definition(self, tool: Tool, server_id: str) -> dict[str, Any]:
        """
        Format a tool definition for the tool registry.

        Args:
            tool: Tool information from the server
            server_id: ID of the server the tool belongs to
            provider: LLM provider to format for (if None, uses default format)

        Returns:
            Formatted tool definition
        """
        # Create namespaced tool name
        namespaced_name = f"{server_id}__{tool.name}"

        import json

        from jsonref import replace_refs

        _assert_same_document_schema_refs(tool.input_schema)
        merged_inputSchema_string = json.dumps(
            replace_refs(
                tool.input_schema,
                base_uri="",
                loader=_reject_external_schema_loader,
                jsonschema=True,
                merge_props=True,
                proxies=False,
                lazy_load=False,
                load_on_repr=False,
            ),
            indent=2,
        )
        merged_inputSchema = json.loads(merged_inputSchema_string)
        if "$defs" in merged_inputSchema:
            del merged_inputSchema["$defs"]

        # Format for different providers
        return {
            "type": "function",
            "function": {
                "name": namespaced_name,
                "description": tool.description,
                "parameters": merged_inputSchema,
            },
        }

    async def list_tools(self, server_id: str | None = None) -> list[dict[str, Any]]:
        """List tools from cache (populated during one-time discovery).

        Args:
            server_id: Optional ID of the server to list tools from.
                If None, lists tools from all cached servers.

        Returns:
            List of tools with their metadata.
        """
        if server_id is not None:
            if server_id not in self.tools_cache:
                return []
            return [
                {
                    "name": f"{server_id}.{tool.name}",
                    "description": tool.description,
                    "input_schema": tool.input_schema,
                }
                for tool in self.tools_cache[server_id].values()
            ]
        else:
            all_tools = []
            for srv_id in list(self.tools_cache.keys()):
                all_tools.extend(await self.list_tools(srv_id))
            return all_tools

    async def get_prompt(
        self,
        server_id: str,
        prompt_name: str,
        arguments: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Get a prompt from an MCP server (stateless: connect, fetch, disconnect).

        Args:
            server_id: Name of the server to get the prompt from
            prompt_name: Name of the prompt to retrieve
            arguments: Optional arguments for the prompt

        Returns:
            Dict with ``content`` and ``status`` keys.
        """
        server_config = self._get_server_config(server_id)
        if not server_config:
            return {
                "content": f"Server '{server_id}' not found in config",
                "status": "error",
            }

        try:
            session, ctx = await self._create_session(server_config)
            try:
                result = await session.get_prompt(prompt_name, arguments)
                return {"content": result.messages, "status": "success"}
            finally:
                await self._close_session(session, ctx)
        except Exception as e:
            logger.error(
                f"Error retrieving prompt '{prompt_name}' from server '{server_id}': {e!s}"
            )
            return {
                "content": f"Error retrieving prompt '{prompt_name}' on server '{server_id}': {e!s}",
                "status": "error",
            }

    async def _format_contents_async(
        self,
        content: list[ContentBlock],
        session: ClientSession | None = None,
    ) -> list[dict[str, Any]]:
        result = []
        for c in content:
            if isinstance(c, TextContent):
                result.append(
                    {
                        "type": "text",
                        "text": c.text,
                    }
                )
            elif isinstance(c, ImageContent):
                data_uri = optimize_image_data_uri(
                    f"data:{c.mime_type};base64,{c.data}"
                )
                result.append(
                    {
                        "type": "image_url",
                        "image_url": {"url": data_uri},
                    }
                )
            elif isinstance(c, ResourceLink):
                result.extend(await self._format_resource_link_async(c, session))

        return result

    async def _format_resource_link_async(
        self, resource_link: ResourceLink, session: ClientSession | None
    ) -> list[dict[str, Any]]:
        """Format a resource link using the active session (no cross-loop bridge)."""
        if session is None:
            return [
                self._resource_link_fallback(resource_link, "No MCP session available")
            ]

        try:
            resource_result = await session.read_resource(resource_link.uri)
        except Exception as e:
            return [self._resource_link_fallback(resource_link, str(e))]

        return await self._format_resource_result(resource_link, resource_result)

    async def _format_resource_result(
        self, resource_link: ResourceLink, resource_result
    ) -> list[dict[str, Any]]:
        formatted = []
        for resource_content in resource_result.contents:
            error_str = None
            try:
                processed = await self._process_resource_content(
                    resource_link, resource_content
                )
            except Exception as e:
                processed = None
                error_str = str(e)

            if processed:
                formatted.append(processed)
            else:
                image_fallback = self._resource_image_fallback(
                    resource_link, resource_content
                )
                formatted.append(
                    image_fallback
                    or self._resource_link_fallback(
                        resource_link,
                        error_str
                        or f"Unsupported MIME type: {self._resource_mime_type(resource_link, resource_content)}",
                    )
                )
        return formatted

    async def _process_resource_content(
        self,
        resource_link: ResourceLink,
        resource_content: TextResourceContents | BlobResourceContents,
    ) -> dict[str, Any] | None:
        suffix = self._resource_temp_suffix(resource_link, resource_content)
        temp_path = None

        try:
            if isinstance(resource_content, TextResourceContents):
                with tempfile.NamedTemporaryFile(
                    mode="w", encoding="utf-8", suffix=suffix, delete=False
                ) as temp_file:
                    temp_file.write(resource_content.text)
                    temp_path = temp_file.name
            elif isinstance(resource_content, BlobResourceContents):
                with tempfile.NamedTemporaryFile(
                    mode="wb", suffix=suffix, delete=False
                ) as temp_file:
                    temp_file.write(base64.b64decode(resource_content.blob))
                    temp_path = temp_file.name

            return await self._get_file_handler().async_process_file(temp_path)
        finally:
            if temp_path and os.path.exists(temp_path):
                os.unlink(temp_path)

    def _resource_temp_suffix(
        self,
        resource_link: ResourceLink,
        resource_content: TextResourceContents | BlobResourceContents,
    ) -> str:
        uri_path = unquote(urlparse(str(resource_link.uri)).path)
        _, ext = os.path.splitext(uri_path)

        if not ext:
            name = getattr(resource_link, "name", "")
            _, ext = os.path.splitext(name)

        if not ext:
            mime_type = self._resource_mime_type(resource_link, resource_content)
            if mime_type.startswith("text/"):
                ext = ".txt"

        return ext

    def _resource_mime_type(
        self,
        resource_link: ResourceLink,
        resource_content: TextResourceContents | BlobResourceContents,
    ) -> str:
        return (
            getattr(resource_content, "mime_type", None)
            or getattr(resource_link, "mime_type", None)
            or "unknown"
        )

    def _resource_image_fallback(
        self,
        resource_link: ResourceLink,
        resource_content: TextResourceContents | BlobResourceContents,
    ) -> dict[str, Any] | None:
        mime_type = self._resource_mime_type(resource_link, resource_content)
        if not mime_type.startswith("image/") or not isinstance(
            resource_content, BlobResourceContents
        ):
            return None

        data_uri = optimize_image_data_uri(
            f"data:{mime_type};base64,{resource_content.blob}"
        )
        return {
            "type": "image_url",
            "image_url": {"url": data_uri},
        }

    def _resource_link_fallback(
        self, resource_link: ResourceLink, reason: str
    ) -> dict[str, Any]:
        name = getattr(resource_link, "name", "resource")
        uri = str(getattr(resource_link, "uri", ""))
        mime_type = getattr(resource_link, "mime_type", None) or "unknown"
        return {
            "type": "text",
            "text": (
                f"MCP resource link could not be processed: {name}\n"
                f"URI: {uri}\n"
                f"MIME type: {mime_type}\n"
                f"Reason: {reason}"
            ),
        }

    async def call_tool(
        self, server_id: str, tool_name: str, tool_args: dict[str, Any]
    ) -> dict[str, Any]:
        """Call a tool on an MCP server (stateless).

        Args:
            server_id: Name of the server to call the tool on
            tool_name: Name of the tool to call
            tool_args: Arguments to pass to the tool

        Returns:
            Dict containing the tool's response.
        """
        server_config = self._get_server_config(server_id)
        if not server_config:
            return {
                "content": f"Server '{server_id}' not found in config",
                "status": "error",
            }
        return await self.call_tool_stateless(server_config, tool_name, tool_args)
