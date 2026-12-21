"""Offline regressions for Codex reasoning in clarification and agent actions."""

import socket
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from AgentCrew.modules.agents.prompt_evolution_service import PromptEvolutionService
from AgentCrew.modules.agents.tools.ask import get_ask_tool_handler
from AgentCrew.modules.agents.tools.delegate import _ParentClarificationSession
from AgentCrew.modules.chat.consolidation import ConversationConsolidator
from AgentCrew.modules.llm.model_registry import ModelRegistry
from AgentCrew.modules.llm.service_manager import ServiceManager
from AgentCrew.modules.openai_codex.service import OpenAICodexService


class FictionalStream:
    def __init__(self, text="Clarified"):
        self.events = iter(
            [
                SimpleNamespace(type="response.output_text.delta", delta=text),
                SimpleNamespace(
                    type="response.completed", response=SimpleNamespace(usage=None)
                ),
            ]
        )
        self.closed = False

    def __aiter__(self):
        return self

    async def __anext__(self):
        try:
            return next(self.events)
        except StopIteration:
            raise StopAsyncIteration from None

    async def close(self):
        self.closed = True


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    def reject(*args, **kwargs):
        raise AssertionError("Network access is forbidden in this verification")

    monkeypatch.setattr(socket.socket, "connect", reject)
    monkeypatch.setattr(socket.socket, "connect_ex", reject)
    monkeypatch.setattr(socket, "create_connection", reject)


@pytest.fixture
def codex(monkeypatch):
    service = object.__new__(OpenAICodexService)
    service.provider_name = "openai_codex"
    service.model = "gpt-6.1-sol"
    service.system_prompt = "Fictional parent instructions"
    service.reasoning_effort = "high"
    service._extra_headers = None
    service._ensure_valid_token = Mock()
    service._codex_service_tier = Mock(return_value="auto")
    service.calculate_cost = Mock(return_value=0.0)
    service.close = AsyncMock()
    service.client = SimpleNamespace(
        responses=SimpleNamespace(create=AsyncMock(side_effect=lambda **_: FictionalStream()))
    )
    monkeypatch.setattr(
        ModelRegistry, "get_model_capabilities", lambda _: ["thinking"]
    )
    return service


@pytest.mark.asyncio
@pytest.mark.parametrize("effort", [None, "low", "medium", "high", "xhigh", "max"])
async def test_codex_process_message_uses_current_effort(codex, effort):
    codex.reasoning_effort = effort

    assert await codex.process_message("Fictional question") == "Clarified"

    request = codex.client.responses.create.call_args.kwargs
    if effort is None:
        assert "reasoning" not in request
    else:
        assert request["reasoning"] == {"effort": effort}
    assert codex.reasoning_effort == effort
    codex._ensure_valid_token.assert_called_once()


@pytest.mark.asyncio
async def test_non_thinking_model_omits_reasoning(codex, monkeypatch):
    monkeypatch.setattr(ModelRegistry, "get_model_capabilities", lambda _: [])

    assert await codex.process_message("Fictional question") == "Clarified"
    assert "reasoning" not in codex.client.responses.create.call_args.kwargs


@pytest.mark.asyncio
@pytest.mark.parametrize("effort", [None, "low", "high", "max"])
async def test_parent_clarification_inherits_and_refreshes_effort(
    codex, monkeypatch, effort
):
    source_llm = SimpleNamespace(
        model="gpt-6.1-sol", provider_name="openai_codex", reasoning_effort=effort
    )
    source = SimpleNamespace(
        name="Fictional parent",
        description="Offline fixture",
        llm=source_llm,
        history=[],
        temperature=0.7,
        custom_system_prompt="",
        get_model=lambda: "openai_codex/gpt-6.1-sol",
        get_system_prompt=lambda: "Fictional parent instructions",
    )
    factory = Mock(return_value=codex)
    monkeypatch.setattr(
        ModelRegistry, "get_instance", lambda: SimpleNamespace(get_model=lambda _: None)
    )
    monkeypatch.setattr(
        ServiceManager,
        "get_instance",
        lambda: SimpleNamespace(initialize_standalone_service=factory),
    )
    session = _ParentClarificationSession(source, "Fictional task/context")
    questions = [{"question": "Which option?", "guided_answers": ["A", "B"]}]

    handler = get_ask_tool_handler(responder=session.answer)
    assert await handler(questions=questions) == "Clarified"
    first_request = codex.client.responses.create.call_args.kwargs
    assert first_request.get("reasoning") == (
        {"effort": effort} if effort is not None else None
    )
    assert codex.reasoning_effort == effort
    assert source_llm.reasoning_effort == effort
    assert source.history == []
    assert session.llm is not source_llm

    source_llm.reasoning_effort = "medium"
    assert await handler(questions=questions) == "Clarified"
    assert codex.client.responses.create.call_args.kwargs["reasoning"] == {
        "effort": "medium"
    }
    factory.assert_called_once_with("openai_codex")
    assert len(session.messages) == 4
    assert source.history == []
    await session.close()
    codex.close.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.parametrize("effort", [None, "low", "high", "max"])
@pytest.mark.parametrize("action", ["consolidate", "evolve_analysis", "evolve_revision"])
async def test_codex_agent_actions_preserve_current_effort(codex, effort, action):
    codex.reasoning_effort = effort
    agent = SimpleNamespace(
        name="Fictional agent",
        description="Fictional validation specialist",
        llm=codex,
        get_system_prompt=lambda: "Fictional agent role: preserve {cwd} in revisions.",
    )
    evolution = PromptEvolutionService()
    if action == "consolidate":
        text = "Fictional conversation summary"
    elif action == "evolve_analysis":
        text = '{"summary": "Fictional improvement"}'
    else:
        text = "Fictional revised agent role: preserve {cwd} and validate inputs carefully."
    codex.client.responses.create.side_effect = lambda **_: FictionalStream(text)

    if action == "consolidate":
        result = await ConversationConsolidator(codex).generate_summary(
            [{"role": "user", "content": "Fictional conversation"}]
        )
        assert result == text
    elif action == "evolve_analysis":
        result = await evolution._run_analysis(
            agent,
            [{"id": "fictional", "document": "<MEMORY><NOTE>Validate inputs</NOTE></MEMORY>"}],
        )
        assert result == {"summary": "Fictional improvement"}
    else:
        result = await evolution.build_revised_prompt(agent, "Validate inputs")
        assert result == text

    request = codex.client.responses.create.call_args.kwargs
    assert request.get("reasoning") == (
        {"effort": effort} if effort is not None else None
    )
    assert codex.reasoning_effort == effort
    codex.client.responses.create.assert_awaited_once()
    codex.close.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("parent_effort", [None, "low", "high", "max"])
async def test_codex_auxiliary_request_uses_selected_model_default(
    codex, monkeypatch, parent_effort
):
    from AgentCrew.modules.llm.model_definitions.openai_codex import OPENAI_CODEX_MODELS

    model = next(model for model in OPENAI_CODEX_MODELS if model.id == "gpt-6-luna")
    registry = SimpleNamespace(
        get_model=lambda key: model if key == "openai_codex/gpt-6-luna" else None,
        get_models_by_provider=lambda provider: [model] if provider == "openai_codex" else [],
    )
    monkeypatch.setattr(ModelRegistry, "get_instance", lambda: registry)
    manager = ServiceManager.__new__(ServiceManager)
    manager.initialize_standalone_service_for_model = Mock(return_value=codex)
    parent = SimpleNamespace(provider_name="openai_codex", reasoning_effort=parent_effort)

    auxiliary = manager.initialize_auxiliary_service(parent)
    assert await auxiliary.process_message("Fictional background task") == "Clarified"

    request = codex.client.responses.create.call_args.kwargs
    assert request["model"] == "gpt-6-luna"
    assert request["reasoning"] == {"effort": model.default_reasoning}
    assert parent.reasoning_effort == parent_effort
