"""Refuseless OpenAI-compatible chat model definitions.

Prices per million tokens follow the 2026-12-15 pricing page
(https://refuseless.com/pricing) rather than a supplied table or stale API
cards. Effective context follows the input-price policy rather than the
provider maximum of 1,048,576 tokens. kimi-3.1-pro-fast is omitted because
the public retrieve endpoint did not return it.
"""

from AgentCrew.modules.llm.types import Model

REFUSELESS_MODELS = [
    Model(
        id="glm-5.3-abliterated",
        provider="refuseless",
        name="GLM 5.3 Abliterated",
        description="Refuseless GLM 5.3 for coding and cybersecurity.",
        capabilities=["tool_use", "thinking", "stream"],
        default=True,
        max_context_token=256_000,
        input_token_price_1m=1.00,
        output_token_price_1m=2.00,
        cached_token_price_1m=0.15,
    ),
    Model(
        id="glm-5.4-abliterated",
        provider="refuseless",
        name="GLM 5.4 Abliterated",
        description="Refuseless GLM 5.4 for coding and cybersecurity.",
        capabilities=["tool_use", "thinking", "stream"],
        max_context_token=256_000,
        input_token_price_1m=1.20,
        output_token_price_1m=2.20,
        cached_token_price_1m=0.16,
    ),
    Model(
        id="glm-5.3-flash-abliterated",
        provider="refuseless",
        name="GLM 5.3 Flash Abliterated",
        description="Refuseless GLM 5.3 Flash for cost-effective cyber intelligence.",
        capabilities=["tool_use", "thinking", "vision", "stream"],
        max_context_token=400_000,
        input_token_price_1m=0.12,
        output_token_price_1m=0.50,
        cached_token_price_1m=0.025,
    ),
    Model(
        id="deepseek-v4.1-flash-abliterated",
        provider="refuseless",
        name="DeepSeek V4.1 Flash 1214 Abliterated",
        description="Refuseless DeepSeek V4.1 Flash 1214 for coding and agent work.",
        capabilities=["tool_use", "thinking", "vision", "stream"],
        max_context_token=400_000,
        input_token_price_1m=0.11,
        output_token_price_1m=0.38,
        cached_token_price_1m=0.019,
    ),
    Model(
        id="deepseek-v4.1-flash-abliterated-fast",
        provider="refuseless",
        name="DeepSeek V4.1 Flash 1017 Fast Abliterated",
        description="Refuseless DeepSeek V4.1 Flash 1017 Fast for faster responses.",
        capabilities=["tool_use", "thinking", "vision", "stream"],
        max_context_token=400_000,
        input_token_price_1m=0.12,
        output_token_price_1m=0.45,
        cached_token_price_1m=0.025,
    ),
    Model(
        id="kimi-k3.1-pro-abliterated",
        provider="refuseless",
        name="Kimi K3.1 Pro Abliterated",
        description=(
            "Refuseless Kimi K3.1 Pro Abliterated for long-context work, "
            "including image input."
        ),
        capabilities=["tool_use", "thinking", "vision", "stream"],
        max_context_token=256_000,
        input_token_price_1m=1.40,
        output_token_price_1m=2.80,
        cached_token_price_1m=0.14,
    ),
    Model(
        id="qwen4-35b-abliterated",
        provider="refuseless",
        name="Qwen4 35B Abliterated",
        description="Refuseless Qwen4 35B Abliterated.",
        capabilities=["tool_use", "thinking", "vision", "stream"],
        max_context_token=400_000,
        input_token_price_1m=0.05,
        output_token_price_1m=0.16,
        cached_token_price_1m=0.0075,
    ),
    Model(
        id="deepseek-v4.1-flash-fast",
        provider="refuseless",
        name="DeepSeek V4.1 Flash 1017",
        description=(
            "Refuseless DeepSeek V4.1 Flash 1017 with original weights, "
            "for fast low-cost responses."
        ),
        capabilities=["tool_use", "thinking", "vision", "stream"],
        max_context_token=400_000,
        input_token_price_1m=0.014,
        output_token_price_1m=0.09,
        cached_token_price_1m=0.002,
    ),
    Model(
        id="minimax-m3.1-flash",
        provider="refuseless",
        name="Minimax M3.1 Flash",
        description="Refuseless Minimax M3.1 Flash with original weights.",
        capabilities=["tool_use", "thinking", "vision", "stream"],
        max_context_token=400_000,
        input_token_price_1m=0.02,
        output_token_price_1m=0.08,
        cached_token_price_1m=0.002,
    ),
    Model(
        id="kimi-k3.1-pro",
        provider="refuseless",
        name="Kimi K3.1 Pro",
        description="Refuseless Kimi K3.1 Pro with original weights.",
        capabilities=["tool_use", "thinking", "vision", "stream"],
        max_context_token=400_000,
        input_token_price_1m=0.25,
        output_token_price_1m=2.50,
        cached_token_price_1m=0.15,
    ),
    Model(
        id="ergo-1.0",
        provider="refuseless",
        name="Ergo 1.0",
        description="Refuseless Ergo 1.0 with original weights.",
        capabilities=["tool_use", "thinking", "vision", "stream"],
        max_context_token=256_000,
        input_token_price_1m=1.00,
        output_token_price_1m=3.00,
        cached_token_price_1m=0.04,
    ),
    Model(
        id="qwen4-35b",
        provider="refuseless",
        name="Qwen4 35B",
        description="Refuseless Qwen4 35B with original weights.",
        capabilities=["tool_use", "thinking", "vision", "stream"],
        max_context_token=400_000,
        input_token_price_1m=0.04,
        output_token_price_1m=0.14,
        cached_token_price_1m=0.007,
    ),
]
