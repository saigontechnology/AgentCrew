"""Instance-targeted MCP registration for delegated agent clones.

Covers registration and deregistration of an unregistered same-name clone
without mutating the live agent, plus process-wide discovery sharing.
"""

import asyncio
import threading
import time
from types import SimpleNamespace

import pytest
from mcp.types import Tool

from AgentCrew.modules.agents.local_agent import LocalAgent
from AgentCrew.modules.agents.manager import AgentManager
from AgentCrew.modules.mcpclient import MCPSessionManager
from AgentCrew.modules.mcpclient.config import MCPServerConfig
from AgentCrew.modules.mcpclient.service import MCPService

SERVER_NAME = "docs"
TOOL_NAME = "search"
NAMESPACED_TOOL = "docs__search"


class FakeLLM:
    provider_name = "test"
    model = "test-model"

    def __init__(self):
        self.temperature = None
        self.system_prompt = ""
        self.cleared = 0
        self.registered = []

    def set_system_prompt(self, prompt):
        self.system_prompt = prompt

    def get_system_prompt(self):
        return self.system_prompt or ""

    def clear_tools(self):
        self.cleared += 1
        self.registered = []

    def register_tool(self, tool_def, handler):
        self.registered.append(tool_def)

    def set_tools(self, tools):
        pass


def _tool() -> Tool:
    return Tool(
        name=TOOL_NAME,
        description="Search documents",
        input_schema={"type": "object"},
    )


def _config() -> MCPServerConfig:
    return MCPServerConfig(
        name=SERVER_NAME,
        command="python",
        args=["server.py"],
        enabledForAgents=["Specialist", "Other"],
    )


def _make_agent(name: str) -> LocalAgent:
    return LocalAgent(
        name=name,
        description=f"{name} agent",
        llm_service=FakeLLM(),
        services={},
        tools=[],
    )


def _seed_namespaced_tool(agent: LocalAgent) -> None:
    def definition():
        return {
            "type": "function",
            "function": {
                "name": NAMESPACED_TOOL,
                "description": "Search documents",
                "parameters": {"type": "object"},
            },
        }

    agent.tool_definitions[NAMESPACED_TOOL] = (definition, lambda: None, None)
    agent.mcp_resources[SERVER_NAME] = [
        {"uri": "file:///tmp/guide.md", "name": "guide"}
    ]
    agent.is_active = True


@pytest.fixture
def agent_manager():
    manager = AgentManager.get_instance()
    previous_agents = dict(manager.agents)
    previous_current = manager.current_agent
    manager.agents.clear()
    manager.current_agent = None
    try:
        yield manager
    finally:
        manager.agents.clear()
        manager.agents.update(previous_agents)
        manager.current_agent = previous_current


def _warm_service() -> MCPService:
    service = MCPService()
    tool = _tool()
    service.tools_cache[SERVER_NAME] = {tool.name: tool}
    service.tokens_storage_cache[SERVER_NAME] = object()
    return service


class TestInstanceRegistration:
    @pytest.mark.asyncio
    async def test_register_clone_keeps_registered_agent_unchanged(
        self, agent_manager, monkeypatch
    ):
        live = _make_agent("Specialist")
        clone = _make_agent("Specialist")
        live.is_active = False
        clone.is_active = True
        agent_manager.register_agent(live)
        lookups = []

        def track_lookup(self, name):
            lookups.append(name)
            return live if name == live.name else None

        monkeypatch.setattr(AgentManager, "get_local_agent", track_lookup)
        service = _warm_service()

        await service.register_tools_for_agent(
            _config(), "Specialist", require_active=True, agent=clone
        )

        assert NAMESPACED_TOOL in clone.tool_definitions
        assert NAMESPACED_TOOL not in live.tool_definitions
        assert lookups == []
        assert live.llm.cleared == 0

    @pytest.mark.asyncio
    async def test_inactive_clone_is_not_filled_from_active_singleton(
        self, agent_manager
    ):
        live = _make_agent("Specialist")
        clone = _make_agent("Specialist")
        live.is_active = True
        clone.is_active = False
        agent_manager.register_agent(live)
        service = _warm_service()

        await service.register_tools_for_agent(
            _config(), "Specialist", require_active=True, agent=clone
        )

        assert NAMESPACED_TOOL not in clone.tool_definitions
        assert NAMESPACED_TOOL not in live.tool_definitions

    @pytest.mark.asyncio
    async def test_omitted_agent_still_registers_named_singleton(self, agent_manager):
        live = _make_agent("Specialist")
        live.is_active = True
        agent_manager.register_agent(live)
        service = _warm_service()

        await service.register_tools_for_agent(_config(), "Specialist")

        assert NAMESPACED_TOOL in live.tool_definitions


class TestInstanceDeregistration:
    @pytest.mark.asyncio
    async def test_deregister_clone_does_not_strip_active_registered_agent(
        self, agent_manager
    ):
        live = _make_agent("Specialist")
        other = _make_agent("Other")
        clone = _make_agent("Specialist")
        for agent in (live, other, clone):
            _seed_namespaced_tool(agent)
        agent_manager.register_agent(live)
        agent_manager.register_agent(other)
        service = _warm_service()
        token_storage = service.tokens_storage_cache[SERVER_NAME]

        await service.deregister_server_tools(SERVER_NAME, "Specialist", agent=clone)

        assert NAMESPACED_TOOL not in clone.tool_definitions
        assert SERVER_NAME not in clone.mcp_resources
        assert NAMESPACED_TOOL in live.tool_definitions
        assert NAMESPACED_TOOL in other.tool_definitions
        assert live.llm.cleared == 0
        assert service.tools_cache[SERVER_NAME][TOOL_NAME].name == TOOL_NAME
        assert service.tokens_storage_cache[SERVER_NAME] is token_storage

    @pytest.mark.asyncio
    async def test_manager_deregister_instance_does_not_expand_or_strip_live(
        self, agent_manager
    ):
        live = _make_agent("Specialist")
        other = _make_agent("Other")
        clone = _make_agent("Specialist")
        for agent in (live, other, clone):
            _seed_namespaced_tool(agent)
        agent_manager.register_agent(live)
        agent_manager.register_agent(other)

        service = _warm_service()
        session = MCPSessionManager()
        session.initialized = True
        session.mcp_service = service
        session.config_manager.configs = {SERVER_NAME: _config()}

        await session.deregister_tools_for_agent("Specialist", agent=clone)

        assert NAMESPACED_TOOL not in clone.tool_definitions
        assert NAMESPACED_TOOL in live.tool_definitions
        assert NAMESPACED_TOOL in other.tool_definitions
        assert SERVER_NAME in service.tools_cache
        assert SERVER_NAME in service.tokens_storage_cache


class TestSharedDiscovery:
    @pytest.mark.asyncio
    async def test_warm_cache_does_not_open_another_session(self, agent_manager):
        live = _make_agent("Specialist")
        clone = _make_agent("Specialist")
        live.is_active = True
        clone.is_active = True
        agent_manager.register_agent(live)
        service = _warm_service()
        sessions = []
        discoveries = []

        async def reject_session(server_config):
            sessions.append(server_config.name)
            raise AssertionError("MCP session opened for warm cache")

        async def reject_discover(server_config, agent_name):
            discoveries.append((server_config.name, agent_name))
            raise AssertionError("discovery ran for warm cache")

        service._create_session = reject_session
        service.discover_server_tools = reject_discover

        await service.register_tools_for_agent(
            _config(), "Specialist", require_active=True, agent=clone
        )

        assert sessions == []
        assert discoveries == []
        assert NAMESPACED_TOOL in clone.tool_definitions
        assert NAMESPACED_TOOL not in live.tool_definitions

    def test_cold_server_discovery_is_shared_by_two_instances(self):
        service = MCPService()
        live = _make_agent("Specialist")
        clone = _make_agent("Specialist")
        live.is_active = True
        clone.is_active = True
        config = _config()
        calls = []
        entered = threading.Event()
        release = threading.Event()

        async def fake_discover(server_config, agent_name):
            calls.append(threading.get_ident())
            entered.set()
            await asyncio.to_thread(release.wait, 5)
            tool = _tool()
            service.tools_cache[server_config.name] = {tool.name: tool}
            return [tool]

        service.discover_server_tools = fake_discover
        errors = {}

        def run(label, agent):
            async def scenario():
                await service.register_tools_for_agent(
                    config, agent.name, require_active=True, agent=agent
                )

            try:
                asyncio.run(scenario())
            except Exception as exc:
                errors[label] = exc

        owner = threading.Thread(target=run, args=("live", live))
        waiter = threading.Thread(target=run, args=("clone", clone))
        try:
            owner.start()
            assert entered.wait(5)
            waiter.start()
            time.sleep(0.2)
            assert len(calls) == 1
            release.set()
            owner.join(5)
            waiter.join(5)
        finally:
            release.set()

        assert not owner.is_alive()
        assert not waiter.is_alive()
        assert errors == {}
        assert len(calls) == 1
        assert NAMESPACED_TOOL in live.tool_definitions
        assert NAMESPACED_TOOL in clone.tool_definitions

    @pytest.mark.asyncio
    async def test_failed_discovery_is_not_cached(self):
        service = MCPService()
        agent = _make_agent("Specialist")
        agent.is_active = True
        calls = {"n": 0}

        async def fake_discover(server_config, agent_name):
            calls["n"] += 1
            if calls["n"] == 1:
                return []
            tool = _tool()
            service.tools_cache[server_config.name] = {tool.name: tool}
            return [tool]

        service.discover_server_tools = fake_discover

        await service.register_tools_for_agent(
            _config(), agent.name, require_active=True, agent=agent
        )
        assert NAMESPACED_TOOL not in agent.tool_definitions
        assert SERVER_NAME not in service.tools_cache

        await service.register_tools_for_agent(
            _config(), agent.name, require_active=True, agent=agent
        )
        assert calls["n"] == 2
        assert NAMESPACED_TOOL in agent.tool_definitions


class TestDiscoveryRouting:
    @pytest.mark.asyncio
    async def test_discover_forwards_instance_without_expanding_names(self):
        session = MCPSessionManager()
        session.initialized = True
        session.config_manager.configs = {SERVER_NAME: _config()}
        session.config_manager.load_config = lambda: session.config_manager.configs
        recorded = []
        clone = object()

        async def deregister(agent_name=None, *, agent=None):
            recorded.append(("deregister", agent_name, agent))

        async def register(config, agent_name, *, require_active=False, agent=None):
            recorded.append(
                ("register", config.name, agent_name, require_active, agent)
            )

        session.deregister_tools_for_agent = deregister
        session.mcp_service.register_tools_for_agent = register

        await session.discover_mcps_for_agent("Specialist", agent=clone)

        assert recorded == [
            ("deregister", "Specialist", clone),
            ("register", SERVER_NAME, "Specialist", True, clone),
        ]

    def test_background_discovery_keys_instances_separately(self, monkeypatch):
        session = MCPSessionManager()
        session.initialized = True
        session.config_manager = SimpleNamespace(
            load_config=lambda: None,
            get_enabled_servers=lambda agent_name: {"s1": SimpleNamespace(name="s1")},
        )
        started = threading.Event()
        release = threading.Event()
        seen = []

        async def fake_discover(agent_name, *, agent=None):
            seen.append(agent if agent is not None else agent_name)
            started.set()
            await asyncio.to_thread(release.wait, 5)

        monkeypatch.setattr(session, "discover_mcps_for_agent", fake_discover)
        live = object()
        clone = object()

        live_future = session.discover_mcps_for_agent_background(
            "Specialist", agent=live
        )
        try:
            assert started.wait(5)
            same_instance = session.discover_mcps_for_agent_background(
                "Specialist", agent=live
            )
            clone_future = session.discover_mcps_for_agent_background(
                "Specialist", agent=clone
            )
            name_future = session.discover_mcps_for_agent_background("Specialist")

            assert same_instance is live_future
            assert clone_future is not live_future
            assert name_future is not live_future
            assert name_future is not clone_future
        finally:
            release.set()

        assert live_future.result(timeout=5) is None
        assert clone_future.result(timeout=5) is None
        assert name_future.result(timeout=5) is None
        assert live in seen
        assert clone in seen
        assert "Specialist" in seen

    def test_deactivate_async_deregisters_the_instance(self, monkeypatch):
        seen = {}

        class Manager:
            initialized = True

            async def deregister_tools_for_agent(self, agent_name=None, *, agent=None):
                seen["name"] = agent_name
                seen["agent"] = agent

        agent = _make_agent("Specialist")
        monkeypatch.setattr(MCPSessionManager, "get_instance", lambda: Manager())

        async def scenario():
            return await agent.deactivate_async()

        assert asyncio.run(scenario()) is True
        assert seen == {"name": "Specialist", "agent": agent}
