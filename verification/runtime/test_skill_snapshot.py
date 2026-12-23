"""Offline discovery-count checks through real LocalAgent preprocessing."""

import copy
import importlib
from concurrent.futures import Future
from dataclasses import FrozenInstanceError
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

import pytest

from AgentCrew.modules.agents import AgentMode
from AgentCrew.modules.agents.local_agent import LocalAgent
from AgentCrew.modules.skills import SkillsService
from AgentCrew.modules.skills.service import CATALOG_POLICY
from AgentCrew.modules.skills.tool import (
    bind_skill_history,
    craft_skill_instruction_prompt,
    get_activate_skill_tool_definition,
    get_activate_skill_tool_handler,
    register,
)
from verification.skills.test_craft_guidance import RecordingLLM
from verification.skills.test_skills import write_skill


class SnapshotLLM(RecordingLLM):
    def __init__(self):
        super().__init__()
        self.schemas = {}

    def register_tool(self, definition, handler):
        super().register_tool(definition, handler)
        self.schemas[definition["function"]["name"]] = copy.deepcopy(definition)

    def clear_tools(self):
        super().clear_tools()
        self.schemas.clear()


@pytest.fixture
def agent(tmp_path, monkeypatch):
    project = tmp_path / "project"
    project.mkdir()
    monkeypatch.chdir(project)
    service = SkillsService(
        project_root=project, user_root=tmp_path / "home", trusted_project=True
    )
    manager = SimpleNamespace(
        agent_mode=AgentMode.NONE,
        one_turn_process=True,
        context_shrink_enabled=False,
        shrink_excluded_list=[],
    )
    target = LocalAgent(
        "SnapshotVerifier",
        "Offline verification",
        SnapshotLLM(),
        {"skills": service, "agent_manager": manager},
        [],
    )
    hooks = SimpleNamespace(
        get_hooks=lambda _point: [],
        run_before=AsyncMock(side_effect=lambda _point, **payload: payload),
        run_after=AsyncMock(side_effect=lambda _point, result, **_kw: result),
    )
    with (
        patch(
            "AgentCrew.modules.events.hooks.HookRegistry.get_instance",
            return_value=hooks,
        ),
        patch(
            "AgentCrew.modules.utils.VisionPreprocessingUtils.preprocess_messages",
            new=AsyncMock(),
        ),
        patch(
            "AgentCrew.modules.llm.model_registry.ModelRegistry.get_model_limit",
            return_value=10000,
        ),
        patch.object(
            target._context_manager, "_get_directory_structure", return_value=""
        ),
    ):
        yield target


def messages():
    return [{"role": "user", "content": [{"type": "text", "text": "task"}]}]


def schema_names(agent):
    definition = agent._tool_registrar.get_tool_definition("activate_skill")
    if definition is None:
        assert "activate_skill" not in agent.llm.schemas
        return []
    assert definition == agent.llm.schemas["activate_skill"]
    return definition["function"]["parameters"]["properties"]["name"]["enum"]


def catalog_text(inference):
    for message in inference:
        for part in message.get("content", []):
            if isinstance(part, dict) and CATALOG_POLICY in part.get("text", ""):
                start = part["text"].index(CATALOG_POLICY)
                return part["text"][start:].split("\n\n", 1)[0].rstrip("\n") + "\n"
    return ""


async def preprocess_once(agent):
    service = agent.services["skills"]
    source = messages()
    with patch.object(service, "_discover", wraps=service._discover) as discover:
        inference = await agent.pre_process_message(source)
        agent._tool_registrar.get_tool_definition("activate_skill")
    assert discover.call_count == 1
    assert source == messages()
    return inference


def test_imports_resolve_to_this_worktree():
    root = Path(__file__).resolve().parents[2]
    for name in (
        "AgentCrew.modules.agents.local_agent",
        "AgentCrew.modules.agents.context_manager",
        "AgentCrew.modules.skills.service",
        "AgentCrew.modules.skills.tool",
    ):
        assert (
            Path(importlib.import_module(name).__file__).resolve().is_relative_to(root)
        )


@pytest.mark.asyncio
@pytest.mark.parametrize("names", [(), ("stable",), ("alpha", "beta")])
async def test_stable_preprocessing_discovers_once(agent, names):
    service = agent.services["skills"]
    for name in names:
        write_skill(service.project_root, name)
    first = await preprocess_once(agent)
    second = await preprocess_once(agent)
    assert first == second
    assert schema_names(agent) == list(names)
    assert bool(catalog_text(second)) is bool(names)


@pytest.mark.asyncio
async def test_add_remove_description_and_body_edits_visible_next_pass(agent):
    service = agent.services["skills"]
    assert catalog_text(await preprocess_once(agent)) == ""
    first = write_skill(service.project_root, "alpha", description="First description")
    assert "First description" in catalog_text(await preprocess_once(agent))
    assert schema_names(agent) == ["alpha"]
    second = write_skill(service.project_root, "beta", body="PRIVATE-BODY")
    await preprocess_once(agent)
    assert schema_names(agent) == ["alpha", "beta"]
    definition = agent.tool_definitions["activate_skill"]
    write_skill(service.project_root, "alpha", description="Edited description")
    inference = await preprocess_once(agent)
    assert "Edited description" in catalog_text(inference)
    assert "First description" not in catalog_text(inference)
    assert agent.tool_definitions["activate_skill"] is definition
    write_skill(service.project_root, "beta", body="EDITED-PRIVATE-BODY")
    assert await preprocess_once(agent) == inference
    assert "PRIVATE-BODY" not in catalog_text(inference)
    first.unlink()
    await preprocess_once(agent)
    assert schema_names(agent) == ["beta"]
    second.unlink()
    assert catalog_text(await preprocess_once(agent)) == ""
    assert schema_names(agent) == []
    write_skill(service.project_root, "again")
    await preprocess_once(agent)
    assert schema_names(agent) == ["again"]


@pytest.mark.asyncio
@pytest.mark.parametrize("initially_empty", [False, True])
async def test_mid_pass_changes_wait_until_next_pass(agent, initially_empty):
    service = agent.services["skills"]
    if not initially_empty:
        write_skill(
            service.project_root, "original", description="Original description"
        )
    original_enhance = agent._context_manager.enhance_messages

    def edit_then_enhance(final_messages, **kwargs):
        write_skill(service.project_root, "added", description="New description")
        if not initially_empty:
            write_skill(
                service.project_root, "original", description="Changed description"
            )
        return original_enhance(final_messages, **kwargs)

    with patch.object(
        agent._context_manager, "enhance_messages", side_effect=edit_then_enhance
    ):
        inference = await preprocess_once(agent)
    assert "New description" not in catalog_text(inference)
    assert "Changed description" not in catalog_text(inference)
    assert schema_names(agent) == ([] if initially_empty else ["original"])
    inference = await preprocess_once(agent)
    assert "New description" in catalog_text(inference)
    assert schema_names(agent) == (
        ["added"] if initially_empty else ["added", "original"]
    )
    if not initially_empty:
        assert "Changed description" in catalog_text(inference)


def test_snapshot_is_immutable_and_isolated_from_later_discovery(agent):
    service = agent.services["skills"]
    path = write_skill(service.project_root, "alpha", description="Original")
    with patch.object(service, "_discover", wraps=service._discover) as discover:
        snapshot = service.get_catalog_snapshot()
    assert discover.call_count == 1
    assert snapshot.entries == (("alpha", "Original"),)
    with pytest.raises(FrozenInstanceError):
        snapshot.entries = ()
    with pytest.raises(TypeError):
        snapshot.entries[0][0] = "changed"
    path.unlink()
    write_skill(service.project_root, "beta")
    assert service.get_skill_names() == ["beta"]
    with patch.object(service, "_discover", wraps=service._discover) as discover:
        assert snapshot.names == ("alpha",)
        assert (
            service.catalog_prompt(snapshot=snapshot)
            == CATALOG_POLICY + "- alpha: Original\n"
        )
        assert get_activate_skill_tool_definition(service, snapshot=snapshot)[
            "function"
        ]["parameters"]["properties"]["name"]["enum"] == ["alpha"]
    assert discover.call_count == 0


def test_snapshot_discovery_and_metadata_copy_hold_existing_lock(agent):
    service = agent.services["skills"]
    write_skill(service.project_root, "alpha")
    original_catalog = service._catalog
    original_discover = service._discover

    def locked_discover():
        assert service._lock.file_locked
        return original_discover()

    def locked_catalog():
        assert service._lock.file_locked
        return original_catalog()

    with (
        patch.object(service, "_discover", side_effect=locked_discover) as discover,
        patch.object(service, "_catalog", side_effect=locked_catalog) as catalog,
    ):
        assert service.get_catalog_snapshot().names == ("alpha",)
    assert discover.call_count == catalog.call_count == 1


@pytest.mark.asyncio
async def test_shared_service_agents_each_capture_once(agent):
    service = agent.services["skills"]
    other = LocalAgent(
        "Other", "Offline verification", SnapshotLLM(), agent.services, []
    )
    write_skill(service.project_root, "alpha")
    await preprocess_once(agent)
    await preprocess_once(other)
    write_skill(service.project_root, "beta")
    assert "- beta:" in catalog_text(await preprocess_once(agent))
    assert "- beta:" in catalog_text(await preprocess_once(other))
    assert schema_names(agent) == schema_names(other) == ["alpha", "beta"]


@pytest.mark.asyncio
async def test_failed_refresh_does_not_reuse_previous_request_snapshot(agent):
    service = agent.services["skills"]
    write_skill(service.project_root, "alpha")
    await preprocess_once(agent)
    with (
        patch.object(service, "_discover", side_effect=ValueError("Unsafe skill tree")),
        patch.object(agent._context_manager, "enhance_messages") as enhance,
        pytest.raises(ValueError, match="Unsafe skill tree"),
    ):
        await agent.pre_process_message(messages())
    enhance.assert_not_called()
    await preprocess_once(agent)


@pytest.mark.asyncio
async def test_catalog_and_schema_content_equivalence_and_budget(agent):
    service = agent.services["skills"]
    write_skill(service.user_root, "aaa-user", description="User\n  details")
    write_skill(service.project_root, "project-b", description="Project\n  details")
    write_skill(service.project_root, "project-z", description="x" * 1000)
    inference = await preprocess_once(agent)
    expected = (
        CATALOG_POLICY
        + "- project-b: Project details\n- aaa-user: User details\n"
        + "1 skills omitted (catalog character budget: 800).\n"
    )
    assert catalog_text(inference) == expected
    assert len(expected) <= 800
    assert schema_names(agent) == ["project-b", "project-z", "aaa-user"]
    snapshot = service.get_catalog_snapshot()
    for budget in (None, 0, 1, 10000, 1000000):
        assert service.catalog_prompt(
            budget, snapshot=snapshot
        ) == service.catalog_prompt(budget)
    assert service.catalog_prompt(1, snapshot=snapshot) == ""
    assert len(service.catalog_prompt(snapshot=snapshot)) <= 8000


@pytest.mark.parametrize(
    "getter",
    [
        lambda service: service.has_skills(),
        lambda service: service.get_catalog(),
        lambda service: service.get_skill_names(),
        lambda service: service.get_skill("new"),
        lambda service: service.catalog_prompt(),
        lambda service: get_activate_skill_tool_definition(service)["function"][
            "parameters"
        ]["properties"]["name"]["enum"],
    ],
    ids=["presence", "catalog", "names", "skill", "prompt", "schema"],
)
def test_standalone_getters_still_discover_live(agent, getter):
    service = agent.services["skills"]
    write_skill(service.project_root, "new")
    with patch.object(service, "_discover", wraps=service._discover) as discover:
        assert getter(service)
    assert discover.call_count == 1


def test_explicit_empty_snapshot_does_not_fallback_during_registration(agent):
    service = agent.services["skills"]
    snapshot = service.get_catalog_snapshot()
    write_skill(service.project_root, "later")
    with patch.object(service, "_discover", wraps=service._discover) as discover:
        register(service, agent, snapshot=snapshot)
        assert service.catalog_prompt(snapshot=snapshot) == ""
        assert (
            get_activate_skill_tool_definition(service, snapshot=snapshot)["function"][
                "parameters"
            ]["properties"]["name"]["enum"]
            == []
        )
        agent.resync_tools_to_llm()
    assert discover.call_count == 0
    assert "activate_skill" not in agent.tool_definitions


@pytest.mark.asyncio
async def test_activation_remains_live_and_rechecks_trust(agent):
    service = agent.services["skills"]
    path = write_skill(service.project_root, "alpha", body="OLD-BODY")
    await preprocess_once(agent)
    handler = agent.llm.tools["activate_skill"]
    write_skill(service.project_root, "alpha", body="NEW-BODY")
    bind_skill_history(agent, [])
    result = await handler(name="alpha")
    assert "NEW-BODY" in result and "OLD-BODY" not in result
    path.unlink()
    assert "not found or not trusted" in await handler(name="alpha")
    write_skill(service.project_root, "alpha")
    service.trusted_project = False
    bind_skill_history(agent, [])
    assert "not found or not trusted" in await handler(name="alpha")
    write_skill(service.user_root, "user-only")
    await preprocess_once(agent)
    assert schema_names(agent) == ["user-only"]
    assert 'scope="user"' in await get_activate_skill_tool_handler(service)(
        name="user-only"
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("excluded", [("skills",), ("activate_skill",)])
async def test_excluded_catalog_never_discovers_or_advertises(agent, excluded):
    service = agent.services["skills"]
    write_skill(service.project_root, "alpha")
    agent.excluded_tools = frozenset(excluded)
    with patch.object(service, "_discover", wraps=service._discover) as discover:
        inference = await agent.pre_process_message(messages())
        assert "activate_skill" not in agent.tool_definitions
    assert discover.call_count == 0
    assert catalog_text(inference) == ""


@pytest.mark.asyncio
@pytest.mark.parametrize("missing", ["skills", "llm"])
async def test_ineligible_preprocessing_does_not_discover(agent, missing):
    service = agent.services["skills"]
    if missing == "skills":
        agent.services.pop("skills")
    else:
        agent.llm = None
    with patch.object(service, "_discover", wraps=service._discover) as discover:
        inference = await agent.pre_process_message(messages())
    assert discover.call_count == 0
    if missing == "llm":
        assert inference is None
    else:
        assert catalog_text(inference) == ""


@pytest.mark.asyncio
@pytest.mark.parametrize("pending", [False, True])
@pytest.mark.parametrize("changed", [False, True])
async def test_deferred_mcp_sync_uses_snapshot_without_extra_discovery(
    agent, pending, changed
):
    service = agent.services["skills"]
    write_skill(service.project_root, "alpha")
    await preprocess_once(agent)
    if changed:
        write_skill(service.project_root, "beta")
    agent._defer_tool_registration = True
    agent._mcp_discovery_future = Future()
    agent.MCP_DISCOVERY_WAIT_SECONDS = 0.001
    if not pending:
        agent._mcp_discovery_future.set_result(None)
    inference = await preprocess_once(agent)
    assert agent._defer_tool_registration is pending
    assert not agent._mcp_discovery_future.cancelled()
    assert "- alpha:" in catalog_text(inference)
    if pending:
        agent._mcp_discovery_future.set_result(None)
        await preprocess_once(agent)
        assert agent._defer_tool_registration is False
    assert schema_names(agent) == (["alpha", "beta"] if changed else ["alpha"])


@pytest.mark.asyncio
async def test_crafting_and_last_removal_keep_authoring_registration(agent):
    service = agent.services["skills"]
    agent.services.update(command_execution=Mock(), file_editing=Mock())
    agent.tools = ["command_execution", "file_editing"]
    agent.register_tools()
    assert catalog_text(await preprocess_once(agent)) == ""
    assert "craft_skill" in agent.llm.tools
    result = await agent.llm.tools["craft_skill"](
        name="crafted",
        description="Synthetic reusable verification",
        instructions="Run scripts/check.py through the approved command tool.",
        scripts=[
            {
                "path": "scripts/check.py",
                "language": "python",
                "content": "raise RuntimeError('must not run')\n",
            }
        ],
    )
    assert result["operation"] == "create" and result["executed"] is False
    inference = await preprocess_once(agent)
    assert schema_names(agent) == ["crafted"]
    assert "Synthetic reusable verification" in catalog_text(inference)
    (service.project_root / ".agents/skills/crafted/SKILL.md").unlink()
    assert catalog_text(await preprocess_once(agent)) == ""
    assert schema_names(agent) == []
    assert "craft_skill" in agent.llm.tools
    assert agent.tool_prompts.count(craft_skill_instruction_prompt()) == 1
