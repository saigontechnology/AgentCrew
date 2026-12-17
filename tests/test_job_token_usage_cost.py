import math
from dataclasses import asdict

import pytest

from AgentCrew.modules.llm.token_usage import (
    TokenUsage,
    build_token_usage_file_payload,
    lookup_catalog_model,
    price_request_usage,
    sum_request_usages,
)
from AgentCrew.modules.llm.types import Model


def _model(
    model_id: str = "priced",
    provider: str = "acme",
    *,
    input_token_price_1m: float = 2.0,
    output_token_price_1m: float = 8.0,
    cached_token_price_1m: float = 0.5,
) -> Model:
    return Model(
        id=model_id,
        provider=provider,
        name=model_id,
        description="",
        capabilities=["stream"],
        input_token_price_1m=input_token_price_1m,
        output_token_price_1m=output_token_price_1m,
        cached_token_price_1m=cached_token_price_1m,
    )


def _request(**counts: int) -> TokenUsage:
    return TokenUsage(
        input_tokens=counts.get("input_tokens", 0),
        output_tokens=counts.get("output_tokens", 0),
        cached_tokens=counts.get("cached_tokens", 0),
        cache_creation_tokens=counts.get("cache_creation_tokens", 0),
    )


def test_request_sum_is_not_merged_snapshot_price():
    model = _model()
    first = _request(
        input_tokens=1_000_000,
        output_tokens=500_000,
        cached_tokens=200_000,
        cache_creation_tokens=9_000_000,
    )
    second = _request(
        input_tokens=100_000,
        output_tokens=50_000,
        cache_creation_tokens=1,
    )
    requests = [(first, model), (second, model)]
    priced = sum_request_usages(requests)
    snapshot = first.merge(second)
    snapshot_cost = price_request_usage(snapshot, model)

    assert priced is not None
    assert priced.cost == pytest.approx(
        price_request_usage(first, model) + price_request_usage(second, model)
    )
    assert priced.cost == pytest.approx(6.7)
    assert snapshot_cost == pytest.approx(0.7)
    assert priced.cost != pytest.approx(snapshot_cost)
    assert priced.billed_input_tokens == 1_100_000
    assert priced.billed_output_tokens == 550_000
    assert priced.billed_cached_tokens == 200_000
    assert priced.billed_cache_creation_tokens == 9_000_001
    assert snapshot.input_tokens == 100_000
    assert snapshot.output_tokens == 50_000

    usage = replace_delegated(snapshot, 1.25)
    payload = build_token_usage_file_payload(usage, requests)
    assert payload["cost"] == pytest.approx(6.7)
    assert payload["cost"] != pytest.approx(payload["total_cost"])
    assert payload["total_cost"] == pytest.approx(6.7 + 1.25)
    assert payload["currency"] == "USD"
    assert payload["model"] == "acme/priced"
    assert "models" not in payload
    for field, value in asdict(usage).items():
        assert payload[field] == value


def test_cache_creation_tokens_do_not_change_cost():
    model = _model()
    plain = _request(input_tokens=1_000_000, output_tokens=250_000, cached_tokens=100_000)
    with_write = TokenUsage(
        input_tokens=plain.input_tokens,
        output_tokens=plain.output_tokens,
        cached_tokens=plain.cached_tokens,
        cache_creation_tokens=4_000_000,
    )
    assert price_request_usage(plain, model) == price_request_usage(with_write, model)

    payload = build_token_usage_file_payload(with_write, [(with_write, model)])
    assert payload["cost"] == pytest.approx(price_request_usage(plain, model))
    assert payload["billed_cache_creation_tokens"] == 4_000_000
    assert payload["total_cost"] == pytest.approx(payload["cost"])


def test_missing_model_omits_cost_fields_and_preserves_counts():
    model = _model()
    usage = _request(input_tokens=10, output_tokens=4, cached_tokens=2)
    usage = replace_delegated(usage, 3.5)
    missing = build_token_usage_file_payload(usage, [(usage, None)])
    partial = build_token_usage_file_payload(
        usage, [(usage, model), (usage, None)]
    )

    assert missing == asdict(usage)
    assert partial == asdict(usage)
    assert "cost" not in missing
    assert "currency" not in missing
    assert "model" not in missing
    assert "models" not in missing
    assert "total_cost" not in missing
    assert "billed_input_tokens" not in missing


def test_zero_prices_emit_zero_cost():
    model = _model(
        input_token_price_1m=0.0,
        output_token_price_1m=0.0,
        cached_token_price_1m=0.0,
    )
    usage = _request(
        input_tokens=1_000_000,
        output_tokens=1_000_000,
        cached_tokens=1_000_000,
        cache_creation_tokens=50,
    )
    payload = build_token_usage_file_payload(usage, [(usage, model)])

    assert payload["cost"] == 0.0
    assert payload["currency"] == "USD"
    assert payload["total_cost"] == 0.0
    assert payload["model"] == "acme/priced"
    assert payload["billed_input_tokens"] == 1_000_000
    assert payload["billed_cache_creation_tokens"] == 50


def test_non_finite_or_negative_prices_omit_cost_fields():
    usage = _request(input_tokens=1_000_000, output_tokens=1_000, cached_tokens=1_000)
    expected = asdict(usage)
    cases = (
        _model(input_token_price_1m=-1.0),
        _model(output_token_price_1m=math.nan),
        _model(cached_token_price_1m=math.inf),
        _model(cached_token_price_1m=-math.inf),
    )
    for model in cases:
        assert build_token_usage_file_payload(usage, [(usage, model)]) == expected

    negative_usage = _request(input_tokens=-1_000_000)
    assert build_token_usage_file_payload(
        negative_usage, [(negative_usage, _model())]
    ) == asdict(negative_usage)


def test_multiple_models_keep_last_request_and_first_seen_ids():
    first = _model("alpha")
    second = _model("beta", provider="other")
    requests = [
        (_request(input_tokens=1_000_000), first),
        (_request(output_tokens=1_000_000), second),
        (_request(cached_tokens=1_000_000), first),
    ]
    usage = TokenUsage(input_tokens=3, output_tokens=4, delegated_cost=0.25)
    payload = build_token_usage_file_payload(usage, requests)

    assert payload["model"] == "acme/alpha"
    assert payload["models"] == ["acme/alpha", "other/beta"]
    assert payload["cost"] == pytest.approx(2.0 + 8.0 + 0.5)
    assert payload["total_cost"] == pytest.approx(payload["cost"] + 0.25)
    assert payload["billed_input_tokens"] == 1_000_000
    assert payload["billed_output_tokens"] == 1_000_000
    assert payload["billed_cached_tokens"] == 1_000_000


def test_lookup_catalog_model_loads_provider_before_get():
    found = _model("haiku", provider="claude")

    class Registry:
        def __init__(self):
            self.calls = []

        def get_models_by_provider(self, provider):
            self.calls.append(("load", provider))
            return []

        def get_model(self, model_id):
            self.calls.append(("get", model_id))
            return found if model_id == "claude/haiku" else None

    registry = Registry()
    assert lookup_catalog_model("claude", "haiku", registry) is found
    assert registry.calls == [("load", "claude"), ("get", "claude/haiku")]
    assert lookup_catalog_model("claude", "missing", registry) is None
    assert lookup_catalog_model("", "haiku", registry) is None


def replace_delegated(usage: TokenUsage, delegated_cost: float) -> TokenUsage:
    return TokenUsage(
        input_tokens=usage.input_tokens,
        output_tokens=usage.output_tokens,
        cached_tokens=usage.cached_tokens,
        cache_creation_tokens=usage.cache_creation_tokens,
        total_input_tokens=usage.total_input_tokens,
        delegated_tokens=usage.delegated_tokens,
        delegated_cost=delegated_cost,
    )
