import asyncio
from importlib import import_module
from types import SimpleNamespace

import pytest

from AgentCrew.modules.agents.delegation_usage import (
    bind_delegated_usage,
    drain_delegated_usage,
    record_delegated_usage,
    reset_delegated_usage,
)
from AgentCrew.modules.agents.tools.delegate import get_delegate_tool_handler
from AgentCrew.modules.console.ui_effects import format_elapsed
from AgentCrew.modules.events import AppEvents, EventBus
from AgentCrew.modules.llm.token_usage import TokenUsage


def test_add_delegated_sums_components_without_changing_snapshot():
    base = TokenUsage(
        input_tokens=5,
        output_tokens=6,
        cached_tokens=1,
        cache_creation_tokens=2,
        total_input_tokens=20,
        delegated_tokens=3,
        delegated_cost=0.5,
    )
    usage = TokenUsage(
        input_tokens=10,
        output_tokens=4,
        cached_tokens=2,
        cache_creation_tokens=1,
        total_input_tokens=99,
        delegated_tokens=50,
    )

    result = base.add_delegated(usage, 1.25)

    assert result.input_tokens == 5
    assert result.output_tokens == 6
    assert result.cached_tokens == 1
    assert result.cache_creation_tokens == 2
    assert result.total_input_tokens == 20
    assert result.delegated_tokens == 3 + 10 + 2 + 1 + 4
    assert result.delegated_cost == pytest.approx(1.75)
    assert result.total_tokens == 20 + 6 + 20
    assert base.delegated_tokens == 3
    assert base.delegated_cost == 0.5


def test_merge_sums_delegated_fields_and_keeps_snapshot_rules():
    left = TokenUsage(
        input_tokens=5,
        output_tokens=6,
        cached_tokens=1,
        cache_creation_tokens=2,
        total_input_tokens=20,
        delegated_tokens=3,
        delegated_cost=0.5,
    )
    right = TokenUsage(
        input_tokens=0,
        output_tokens=7,
        cached_tokens=0,
        cache_creation_tokens=4,
        total_input_tokens=1,
        delegated_tokens=8,
        delegated_cost=1.25,
    )

    merged = left.merge(right)

    assert merged.input_tokens == 5
    assert merged.output_tokens == 7
    assert merged.cached_tokens == 1
    assert merged.cache_creation_tokens == 6
    assert merged.total_input_tokens == 20 + 4
    assert merged.delegated_tokens == 11
    assert merged.delegated_cost == pytest.approx(1.75)
    assert merged.total_tokens == 24 + 7 + 11

    overwritten = left.merge(
        TokenUsage(input_tokens=9, output_tokens=0, cached_tokens=3)
    )
    assert overwritten.input_tokens == 9
    assert overwritten.output_tokens == 6
    assert overwritten.cached_tokens == 3
    assert overwritten.delegated_tokens == 3
    assert overwritten.delegated_cost == 0.5


def test_drain_is_idempotent_after_clear():
    binding = bind_delegated_usage()
    try:
        record_delegated_usage(
            TokenUsage(input_tokens=4, output_tokens=1, cached_tokens=2), 0.2
        )
        first = drain_delegated_usage(TokenUsage(input_tokens=9))
        second = drain_delegated_usage(first)
    finally:
        reset_delegated_usage(binding)

    assert first.input_tokens == 9
    assert first.delegated_tokens == 7
    assert first.delegated_cost == pytest.approx(0.2)
    assert second.delegated_tokens == 7
    assert second.delegated_cost == pytest.approx(0.2)
    assert second.input_tokens == 9


def test_format_elapsed_boundaries():
    assert format_elapsed(0) == "0:00"
    assert format_elapsed(12) == "0:12"
    assert format_elapsed(65) == "1:05"
    assert format_elapsed(3600) == "1:00:00"
    assert format_elapsed(-5) == "0:00"


def _delegate_manager(recorded, priced, fresh):
    target = SimpleNamespace(
        name="Target",
        description="test",
        llm=SimpleNamespace(model="model", provider_name="provider"),
        services={},
        tools=[],
        temperature=0,
        system_prompt="",
        custom_system_prompt="",
        get_model=lambda: "model",
        record_conversation_usage=recorded.append,
    )
    return SimpleNamespace(
        agents={"Target": target},
        current_agent=SimpleNamespace(name="Source"),
        get_local_agent=lambda name: target,
    ), target


@pytest.mark.asyncio
async def test_delegate_handler_records_one_priced_rollup_of_raw_usages(monkeypatch):
    module = import_module("AgentCrew.modules.agents.tools.delegate")
    local_agent_module = import_module("AgentCrew.modules.agents.local_agent")
    llm_module = import_module("AgentCrew.modules.llm.service_manager")
    registry_module = import_module("AgentCrew.modules.llm.model_registry")
    recorded = []
    priced = []
    bus = EventBus()
    finished = asyncio.Event()

    async def subscriber(**data):
        if data["kind"] == "finish":
            finished.set()

    bus.on(AppEvents.DELEGATE_PROGRESS, subscriber)
    monkeypatch.setattr(module.EventBus, "get_instance", lambda: bus)

    class FreshLLM:
        model = "model"
        closed = False

        async def close(self):
            self.closed = True

    fresh = FreshLLM()

    class Clone:
        def __init__(self, **kwargs):
            self.llm = kwargs["llm_service"]

        def set_system_prompt(self, prompt):
            pass

        async def activate_async(self):
            pass

        async def deactivate_async(self):
            pass

        def calculate_usage_cost(self, input_tokens, output_tokens, cached_tokens=0):
            priced.append((input_tokens, output_tokens, cached_tokens, self.llm.closed))
            return 1.5

    monkeypatch.setattr(local_agent_module, "LocalAgent", Clone)
    monkeypatch.setattr(
        llm_module.ServiceManager,
        "get_instance",
        lambda: SimpleNamespace(initialize_standalone_service=lambda name: fresh),
    )
    monkeypatch.setattr(
        registry_module.ModelRegistry,
        "get_instance",
        lambda: SimpleNamespace(get_model=lambda name: None),
    )

    async def fake_run_agent_loop(**kwargs):
        callback = kwargs["request_usage_callback"]
        callback(
            TokenUsage(
                input_tokens=10,
                output_tokens=4,
                cached_tokens=2,
                cache_creation_tokens=1,
            )
        )
        callback(
            TokenUsage(
                input_tokens=3,
                output_tokens=5,
                cached_tokens=0,
                cache_creation_tokens=2,
            )
        )
        return "answer", TokenUsage(output_tokens=999)

    monkeypatch.setattr(module, "run_agent_loop", fake_run_agent_loop)
    manager, _target = _delegate_manager(recorded, priced, fresh)
    binding = bind_delegated_usage()
    try:
        result = await get_delegate_tool_handler(manager)(
            target_agent="Target", task_description="sum usage"
        )
        rolled = drain_delegated_usage(TokenUsage(input_tokens=7, output_tokens=1))
        again = drain_delegated_usage(rolled)
    finally:
        reset_delegated_usage(binding)

    assert "answer" in result
    assert len(recorded) == 2
    assert priced == [(13, 9, 2, False)]
    assert fresh.closed
    assert rolled.input_tokens == 7
    assert rolled.output_tokens == 1
    assert rolled.delegated_tokens == 27
    assert rolled.delegated_cost == pytest.approx(1.5)
    assert again.delegated_tokens == 27
    assert again.delegated_cost == pytest.approx(1.5)
    await asyncio.wait_for(finished.wait(), 1)


@pytest.mark.asyncio
async def test_delegate_handler_records_after_failure_and_ignores_missing_sink(
    monkeypatch,
):
    module = import_module("AgentCrew.modules.agents.tools.delegate")
    local_agent_module = import_module("AgentCrew.modules.agents.local_agent")
    llm_module = import_module("AgentCrew.modules.llm.service_manager")
    registry_module = import_module("AgentCrew.modules.llm.model_registry")
    recorded = []
    bus = EventBus()
    monkeypatch.setattr(module.EventBus, "get_instance", lambda: bus)

    class FreshLLM:
        model = "model"

        async def close(self):
            pass

    class Clone:
        def __init__(self, **kwargs):
            pass

        def set_system_prompt(self, prompt):
            pass

        async def activate_async(self):
            pass

        async def deactivate_async(self):
            pass

        def calculate_usage_cost(self, input_tokens, output_tokens, cached_tokens=0):
            return 0.4

    monkeypatch.setattr(local_agent_module, "LocalAgent", Clone)
    monkeypatch.setattr(
        llm_module.ServiceManager,
        "get_instance",
        lambda: SimpleNamespace(initialize_standalone_service=lambda name: FreshLLM()),
    )
    monkeypatch.setattr(
        registry_module.ModelRegistry,
        "get_instance",
        lambda: SimpleNamespace(get_model=lambda name: None),
    )

    async def failing_loop(**kwargs):
        kwargs["request_usage_callback"](
            TokenUsage(
                input_tokens=2,
                output_tokens=3,
                cached_tokens=1,
                cache_creation_tokens=4,
            )
        )
        raise RuntimeError("boom")

    monkeypatch.setattr(module, "run_agent_loop", failing_loop)
    manager, _target = _delegate_manager(recorded, [], FreshLLM())
    binding = bind_delegated_usage()
    try:
        with pytest.raises(RuntimeError, match="boom"):
            await get_delegate_tool_handler(manager)(
                target_agent="Target", task_description="fail after usage"
            )
        rolled = drain_delegated_usage(TokenUsage())
    finally:
        reset_delegated_usage(binding)

    assert len(recorded) == 1
    assert rolled.delegated_tokens == 10
    assert rolled.delegated_cost == pytest.approx(0.4)

    async def succeeding_loop(**kwargs):
        kwargs["request_usage_callback"](TokenUsage(input_tokens=6, output_tokens=1))
        return "ok", TokenUsage(output_tokens=999)

    monkeypatch.setattr(module, "run_agent_loop", succeeding_loop)
    await get_delegate_tool_handler(manager)(
        target_agent="Target", task_description="no sink"
    )
    untouched = drain_delegated_usage(TokenUsage(input_tokens=3))
    assert untouched.input_tokens == 3
    assert untouched.delegated_tokens == 0
    assert untouched.delegated_cost == 0
    assert len(recorded) == 2
