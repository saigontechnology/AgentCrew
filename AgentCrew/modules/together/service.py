import os
from types import SimpleNamespace
from typing import Any

from dotenv import load_dotenv
from loguru import logger

from AgentCrew.modules.agents.message_metadata import strip_internal_metadata
from AgentCrew.modules.custom_llm.service import CustomLLMService
from AgentCrew.modules.llm.model_registry import ModelRegistry
from AgentCrew.modules.openai.service import OpenAIService


class TogetherAIService(CustomLLMService):
    """Together-hosted Chat Completions using the shared OpenAI-compatible client."""

    _non_stream_reasoning_effort = None

    def __init__(self, api_key: str | None = None):
        load_dotenv()
        api_key = api_key or os.getenv("TOGETHER_API_KEY")
        if not api_key:
            raise ValueError("TOGETHER_API_KEY not found in environment variables")
        super().__init__(
            api_key=api_key,
            base_url=os.getenv("TOGETHER_BASE_URL") or "https://api.together.ai/v1",
            provider_name="together",
        )
        self.model = "deepseek-ai/DeepSeek-V4.1-Flash-1017"
        self.system_prompt = ""
        logger.info("Initialized Together AI Service")

    def set_think(self, budget_tokens) -> bool:
        if "thinking" not in ModelRegistry.get_model_capabilities(
            f"{self._provider_name}/{self.model}"
        ):
            logger.info("Thinking mode is not supported for Together models.")
            return False
        self.reasoning_effort = (
            None if budget_tokens in ("0", "none") else budget_tokens
        )
        return True

    def _convert_internal_format(self, messages: list[dict[str, Any]]):
        copied = strip_internal_metadata(messages)
        for message in copied:
            if message.get("role") == "tool" and isinstance(
                message.get("content"), list
            ):
                message["content"] = [
                    part
                    if isinstance(part, dict)
                    else {"type": "text", "text": str(part)}
                    for part in message["content"]
                    if part is not None
                ]
        converted = super()._convert_internal_format(copied)
        for message in converted:
            for key in ("agent", "tool_name", "is_error", "is_rejected"):
                message.pop(key, None)
            if message.get("role") == "tool":
                content = message.get("content")
                if isinstance(content, list):
                    message["content"] = "\n".join(
                        part.get("text", "") if isinstance(part, dict) else str(part)
                        for part in content
                        if part is not None
                    )
                elif not isinstance(content, str):
                    message["content"] = str(content) if content is not None else ""
        return converted

    async def process_message(
        self, prompt: str | list, temperature: float = 0, model_id: str | None = None
    ) -> str:
        if isinstance(prompt, list):
            prompt = self._convert_internal_format(prompt)
        return await super().process_message(prompt, temperature, model_id)

    def _build_stream_params(self) -> tuple[dict[str, Any], bool]:
        params, _ = super()._build_stream_params()
        params["max_tokens"] = 20000
        sample = ModelRegistry.get_model_sample_params(
            f"{self._provider_name}/{self.model}"
        )
        if sample is None or sample.min_p is None:
            params["extra_body"].pop("min_p", None)
        effort = params.pop("reasoning_effort", None)
        if effort in ("low", "medium", "high"):
            params["reasoning_effort"] = effort
        elif effort:
            params["extra_body"]["reasoning"] = {"enabled": True}
        return params, True

    def process_stream_chunk(
        self,
        chunk,
        assistant_response: str,
        tool_uses: list[dict],
        stream_state: dict[str, Any] | None = None,
    ):
        """Adapt Together's optional reasoning/cache fields to the shared parsers."""
        normalized = chunk.model_copy(deep=True)
        usage = normalized.usage
        if usage and not usage.prompt_tokens_details:
            from openai.types.completion_usage import PromptTokensDetails

            usage.prompt_tokens_details = PromptTokensDetails(
                cached_tokens=getattr(usage, "cached_tokens", 0) or 0
            )
        delta = normalized.choices[0].delta if normalized.choices else None
        thinking = None
        if delta is not None:
            thinking = getattr(delta, "reasoning", None) or getattr(
                delta, "reasoning_content", None
            )
            for tool_call in delta.tool_calls or []:
                self._merge_stream_tool_call_delta(tool_uses, tool_call)
            if not delta.tool_calls and delta.function_call is not None:
                self._merge_stream_tool_call_delta(
                    tool_uses,
                    SimpleNamespace(
                        index=max(len(tool_uses) - 1, 0),
                        function=delta.function_call,
                    ),
                )
            delta.tool_calls = None
        response, tools, tokens, text, _ = OpenAIService.process_stream_chunk(
            self, normalized, assistant_response, tool_uses, stream_state
        )
        return response, tools, tokens, text, (thinking, None) if thinking else None
