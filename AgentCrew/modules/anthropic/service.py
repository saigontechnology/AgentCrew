import os
import re
from typing import Any

from anthropic import AsyncAnthropic
from anthropic.types import TextBlock, TextDelta
from dotenv import load_dotenv
from loguru import logger

from AgentCrew.modules.llm.base import (
    BaseLLMService,
)
from AgentCrew.modules.llm.model_registry import ModelRegistry
from AgentCrew.modules.llm.token_usage import TokenUsage


class AnthropicService(BaseLLMService):
    """Anthropic-specific implementation of the LLM service."""

    def __init__(self, api_key=None, base_url=None, provider_name="claude"):
        load_dotenv()
        api_key = api_key or os.getenv("ANTHROPIC_API_KEY")
        base_url = base_url or os.getenv("ANTHROPIC_BASE_URL")
        if not api_key:
            logger.error("ANTHROPIC_API_KEY not found in environment variables")
        self.client = AsyncAnthropic(
            api_key=api_key,
            base_url=base_url,
            default_headers={"anthropic-version": "2026-10-21"},
        )
        self.model = "claude-sonnet-5-5"
        self.tools = []  # Initialize empty tools list
        self.tool_handlers = {}  # Map tool names to handler functions
        self.thinking_enabled = False
        self.thinking_budget = 0
        self.reasoning_effort = "high"
        self.caching_blocks = 0
        self._provider_name = provider_name
        self.system_prompt = "You are a helful assistant"
        logger.info("Initialized Anthropic Service")

    @staticmethod
    def _uses_adaptive_thinking(model_id: str) -> bool:
        return model_id in {
            "claude-fable-5-2",
            "claude-opus-5-5",
            "claude-sonnet-5-5",
            "claude-haiku-5-5",
        }

    async def close(self):
        await self.client.close()

    def calculate_cost(
        self, input_tokens: int, output_tokens: int, cached_tokens: int = 0
    ) -> float:
        current_model = ModelRegistry.get_instance().get_model(
            f"{self._provider_name}/{self.model}"
        )
        if current_model:
            input_cost = (input_tokens / 1_000_000) * current_model.input_token_price_1m
            output_cost = (
                output_tokens / 1_000_000
            ) * current_model.output_token_price_1m
            cached_cost = (
                cached_tokens / 1_000_000
            ) * current_model.cached_token_price_1m
            return input_cost + output_cost + cached_cost
        return 0.0

    async def process_message(
        self,
        prompt: str | list,
        temperature: float = 0,
        model_id: str | None = None,
    ) -> str:
        """Summarize the provided content using Claude with streaming."""
        result_text = ""
        input_tokens = 0
        output_tokens = 0
        cached_tokens = 0

        async with self.client.messages.stream(
            model=model_id or self.model,
            thinking={"type": "adaptive"}
            if self._uses_adaptive_thinking(model_id or self.model)
            else {"type": "disabled"},
            max_tokens=3000,
            system=self.system_prompt,
            messages=(
                self._convert_internal_format(prompt)
                if isinstance(prompt, list)
                else [{"role": "user", "content": prompt}]
            ),
        ) as stream:
            async for event in stream:
                if event.type == "content_block_delta" and isinstance(
                    event.delta, TextDelta
                ):
                    result_text += event.delta.text
                elif (
                    event.type == "message_start"
                    and hasattr(event, "message")
                    and hasattr(event.message, "usage")
                ):
                    if hasattr(event.message.usage, "input_tokens"):
                        input_tokens = event.message.usage.input_tokens
                    if hasattr(event.message.usage, "cache_read_input_tokens"):
                        cached_tokens = event.message.usage.cache_read_input_tokens or 0
                elif (
                    event.type == "message_delta"
                    and hasattr(event, "usage")
                    and event.usage
                ) and hasattr(event.usage, "output_tokens"):
                    output_tokens = event.usage.output_tokens

        total_cost = self.calculate_cost(input_tokens, output_tokens, cached_tokens)

        logger.info("\nToken Usage Statistics:")
        logger.info(f"Input tokens: {input_tokens:,}")
        logger.info(f"Output tokens: {output_tokens:,}")
        if cached_tokens:
            logger.info(f"Cached tokens: {cached_tokens:,}")
        logger.info(f"Total tokens: {input_tokens + output_tokens + cached_tokens:,}")
        logger.info(f"Estimated cost: ${total_cost:.4f}")

        return result_text

    def _process_file(self, file_path, for_command=False):
        """
        Process a file and return the appropriate message content.

        Args:
            file_path: Path to the file to process
            for_command: If True, format for /file command with different text prefix

        Returns:
            Content object for the file or None if processing failed
        """

        return

    def process_file_for_message(self, file_path: str) -> dict[str, Any] | None:
        """Process a file and return the appropriate message content."""
        return self._process_file(file_path, for_command=False)

    def handle_file_command(self, file_path: str) -> list[dict[str, Any]] | None:
        """Handle the /file command and return message content."""
        content = self._process_file(file_path, for_command=True)
        if content:
            return [content]
        return None

    @staticmethod
    def _convert_tool_to_anthropic_format(
        tool_definition: dict[str, Any],
    ) -> dict[str, Any]:
        """Convert an OpenAI-format tool definition to Anthropic native format."""
        if tool_definition.get("type") == "function" and "function" in tool_definition:
            func = tool_definition["function"]
            return {
                "name": func.get("name", ""),
                "description": func.get("description", ""),
                "input_schema": func.get("parameters", {"type": "object"}),
            }
        return tool_definition

    def register_tool(self, tool_definition, handler_function):
        """
        Register a tool with its handler function.

        Args:
            tool_definition (dict): The tool definition following Anthropic's schema
            handler_function (callable): Function to call when tool is used
        """
        normalized = self._convert_tool_to_anthropic_format(tool_definition)
        self.tools.append(normalized)
        self.tool_handlers[normalized["name"]] = handler_function
        logger.info(f"🔧 Registered tool: {normalized['name']}")

    def _convert_content_to_claude_format(
        self,
        content: dict[str, Any] | list[dict[str, Any]] | str,
    ):
        new_content = None

        pattern = r"^data:([^;]+);base64,(.*)$"
        if isinstance(content, dict):
            if content.get("type", "text") == "image_url":
                data_url = content.get("image_url", {}).get("url", "")
                match = re.match(pattern, data_url, re.DOTALL)

                if match:
                    mime_type = match.group(1)
                    base64_data = match.group(2)
                    new_content = {
                        "type": "image",
                        "source": {
                            "media_type": mime_type,
                            "data": base64_data,
                            "type": "base64",
                        },
                    }
                    return new_content
            else:
                return content
        elif isinstance(content, list):
            new_content = []
            for c in content:
                new_content.append(self._convert_content_to_claude_format(c))
            return new_content
        else:
            return content
        return content

    @staticmethod
    def _validate_message_content(role: str, content: Any) -> None:
        """Reject history that API 2026-10-21 no longer accepts, without data loss."""
        if not isinstance(content, list):
            return
        for block in content:
            if not isinstance(block, dict):
                continue
            if role == "assistant" and block.get("type") == "document":
                raise ValueError(
                    "Anthropic API 2026-10-21 does not support document blocks "
                    "directly in assistant messages; supply documents in user messages."
                )
            if role == "user":
                if block.get("type") == "text" and block.get("citations"):
                    raise ValueError(
                        "Anthropic API 2026-10-21 does not support citations on "
                        "user text blocks; remove citations from the supplied history."
                    )
                AnthropicService._validate_message_content(role, block.get("content"))

    @staticmethod
    def _is_replayable_thinking(block: Any) -> bool:
        """A thinking block can only be replayed with its own text and signature."""
        if not isinstance(block, dict):
            return False
        if block.get("type") == "redacted_thinking":
            return bool(block.get("data"))
        return bool(
            str(block.get("thinking", "")).strip()
            and isinstance(block.get("signature"), str)
            and block["signature"]
        )

    @classmethod
    def _sanitize_thinking_blocks(
        cls, messages: list[dict[str, Any]]
    ) -> list[dict[str, Any]]:
        """Remove thinking blocks Anthropic would reject with an invalid signature.

        Signatures are bound to the exact thinking text, model and account, so
        blocks that are unsigned, empty, or produced by another provider or model
        cannot be validated. Thinking from turns before the latest user message is
        ignored by the API, so it is dropped. Only the current tool-use turn keeps
        its signed blocks.
        """
        last_user_idx = -1
        for idx, msg in enumerate(messages):
            if msg.get("role") in ("user", "consolidated"):
                last_user_idx = idx

        sanitized: list[dict[str, Any]] = []
        for idx, msg in enumerate(messages):
            content = msg.get("content")
            if msg.get("role") != "assistant" or not isinstance(content, list):
                sanitized.append(msg)
                continue
            kept = []
            for block in content:
                is_thinking = isinstance(block, dict) and block.get("type") in (
                    "thinking",
                    "redacted_thinking",
                )
                if is_thinking and (
                    idx < last_user_idx or not cls._is_replayable_thinking(block)
                ):
                    continue
                kept.append(block)
            if len(kept) != len(content):
                msg = {**msg, "content": kept}
            sanitized.append(msg)
        return sanitized

    def _convert_internal_format(self, messages: list[dict[str, Any]]) -> Any:
        claude_messages = []
        for msg in self._sanitize_thinking_blocks(messages):
            claude_msg = {"role": msg.get("role", "")}
            if claude_msg["role"] == "tool" or claude_msg["role"] == "consolidated":
                claude_msg["role"] = "user"
            # Handle content
            if "content" in msg:
                if msg.get("role") == "assistant" and "tool_calls" in msg:
                    if isinstance(msg["content"], list):
                        claude_msg["content"] = list(msg["content"])
                    else:
                        if msg["content"] == "":
                            msg["content"] = " "
                        claude_msg["content"] = [
                            {"type": "text", "text": msg["content"]}
                        ]

                    # Add tool use blocks
                    for tool_call in msg.get("tool_calls", []):
                        tool_use = {
                            "type": "tool_use",
                            "id": tool_call.get("id", ""),
                            "name": tool_call.get("name", ""),
                            "input": tool_call.get("arguments", {}),
                        }

                        claude_msg["content"].append(tool_use)
                elif msg.get("role") == "tool":
                    tool_result = {
                        "type": "tool_result",
                        "tool_use_id": msg.get("tool_call_id", ""),
                        "content": self._convert_content_to_claude_format(
                            msg.get("content", "")
                        ),
                    }

                    if msg.get("is_error", False):
                        tool_result["is_error"] = True

                    if isinstance(tool_result["content"], list):
                        for content_item in tool_result["content"]:
                            if (
                                isinstance(content_item, dict)
                                and "annotations" in content_item
                            ):
                                del content_item["annotations"]

                    claude_msg["content"] = [tool_result]
                else:
                    # Regular content
                    if isinstance(msg["content"], str):
                        claude_msg["content"] = [
                            {"type": "text", "text": msg["content"]}
                        ]
                    else:
                        claude_msg["content"] = self._convert_content_to_claude_format(
                            msg["content"]
                        )

            # Anthropic rejects empty/whitespace-only text blocks
            content = claude_msg.get("content")
            if isinstance(content, list):
                content = [
                    b
                    for b in content
                    if not (
                        isinstance(b, dict)
                        and b.get("type") == "text"
                        and not str(b.get("text", "")).strip()
                    )
                ]
                if not content:
                    content = [{"type": "text", "text": "(empty)"}]
                claude_msg["content"] = content
            elif isinstance(content, str) and not content.strip():
                claude_msg["content"] = [{"type": "text", "text": "(empty)"}]

            self._validate_message_content(
                claude_msg["role"], claude_msg.get("content")
            )
            claude_messages.append(claude_msg)
        return claude_messages

    @staticmethod
    def _format_refusal_message(message: Any) -> str:
        """Describe an API refusal, including the reason when the API provides one."""
        details = []
        stop_details = getattr(message, "stop_details", None)
        category = getattr(stop_details, "category", None)
        explanation = getattr(stop_details, "explanation", None)
        if category:
            details.append(f"category: {category}")
        if explanation:
            details.append(f"reason: {explanation}")
        message_id = getattr(message, "id", None)
        if isinstance(message_id, str) and message_id:
            details.append(f"message id: {message_id}")
        text = (
            "Request has been refused. Please create new conversation or "
            "rollback to older message."
        )
        if details:
            text += f" ({'; '.join(details)})"
        return text

    def process_stream_chunk(
        self,
        chunk,
        assistant_response: str,
        tool_uses: list[dict],
        stream_state: dict[str, Any] | None = None,
    ) -> tuple[str, list[dict], TokenUsage, str | None, tuple | None]:
        """
        Process a single chunk from the Anthropic streaming response.

        Args:
            chunk: The chunk from the stream
            assistant_response: Current accumulated assistant response
            tool_use: Current tool use information

        Returns:
            tuple: (
                updated_assistant_response (str),
                updated_tool_use (dict or None),
                input_tokens (int),
                output_tokens (int),
                chunk_text (str or None) - text to print for this chunk,
                thinking_data (tuple or None) - thinking content from this chunk
            )
        """
        chunk_text = None
        thinking_content = None
        thinking_signature = None
        input_tokens = 0
        output_tokens = 0
        cached_tokens = 0
        cache_creation_tokens = 0

        if chunk.type == "content_block_delta" and hasattr(chunk.delta, "text"):
            chunk_text = chunk.delta.text
            assistant_response += chunk_text
        elif chunk.type == "content_block_delta" and hasattr(chunk.delta, "thinking"):
            # Process thinking content
            thinking_content = chunk.delta.thinking
        elif chunk.type == "content_block_delta" and hasattr(chunk.delta, "signature"):
            # Capture thinking signature
            thinking_signature = chunk.delta.signature
        elif (
            chunk.type == "message_start"
            and hasattr(chunk, "message")
            and hasattr(chunk.message, "usage")
        ):
            if hasattr(chunk.message.usage, "input_tokens"):
                input_tokens = chunk.message.usage.input_tokens
            if hasattr(chunk.message.usage, "cache_read_input_tokens"):
                cached_tokens = chunk.message.usage.cache_read_input_tokens
            if hasattr(chunk.message.usage, "cache_creation_input_tokens"):
                cache_creation_tokens = chunk.message.usage.cache_creation_input_tokens
        elif chunk.type == "message_delta" and hasattr(chunk, "usage") and chunk.usage:
            if hasattr(chunk.usage, "output_tokens"):
                output_tokens = chunk.usage.output_tokens
        elif chunk.type == "message_stop" and hasattr(chunk, "message"):
            if (
                hasattr(chunk.message, "stop_reason")
                and chunk.message.stop_reason == "refusal"
            ):
                raise ValueError(self._format_refusal_message(chunk.message))

            elif (
                hasattr(chunk.message, "stop_reason")
                and chunk.message.stop_reason == "tool_use"
                and hasattr(chunk.message, "content")
            ):
                # Extract tool use information
                for content_block in chunk.message.content:
                    if (
                        hasattr(content_block, "type")
                        and content_block.type == "tool_use"
                    ):
                        if not tool_uses:
                            tool_uses = []
                        tool_uses.append(
                            {
                                "name": content_block.name,
                                "input": content_block.input,
                                "id": content_block.id,
                                "response": content_block,
                            }
                        )
                    # elif (
                    #     hasattr(content_block, "type")
                    #     and content_block.type == "thinking"
                    # ):
                    #     # Store thinking content and signature from final message
                    #     thinking_content = content_block.thinking
                    #     if hasattr(content_block, "signature"):
                    #         thinking_signature = content_block.signature

        # Return thinking_signature as part of the thinking_content
        # We'll use a tuple to return both thinking content and signature
        thinking_data = None
        if thinking_content is not None or thinking_signature is not None:
            thinking_data = (thinking_content, thinking_signature)

        return (
            assistant_response,
            tool_uses,
            TokenUsage(
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                cached_tokens=cached_tokens,
                cache_creation_tokens=cache_creation_tokens,
            ),
            chunk_text,
            thinking_data,
        )

    async def validate_spec(self, prompt: str) -> str:
        """
        Validate a specification prompt using Anthropic Claude.

        Args:
            prompt: The specification prompt to validate

        Returns:
            Validation result as a JSON string
        """

        message = await self.client.messages.create(
            model=self.model,
            max_tokens=4096,
            messages=[
                {
                    "role": "user",
                    "content": prompt,
                }
            ],
        )

        if self._uses_adaptive_thinking(self.model):
            text_blocks = [b.text for b in message.content if isinstance(b, TextBlock)]
            if not text_blocks:
                raise TypeError("Unexpected response type: message has no TextBlock")
            content_block = TextBlock(type="text", text="".join(text_blocks))
        else:
            content_block = message.content[0]
        if not isinstance(content_block, TextBlock):
            raise TypeError(
                "Unexpected response type: message content is not a TextBlock"
            )

        # Calculate and log token usage and cost
        input_tokens = message.usage.input_tokens
        output_tokens = message.usage.output_tokens
        cached_tokens = getattr(message.usage, "cache_read_input_tokens", 0) or 0
        total_cost = self.calculate_cost(input_tokens, output_tokens, cached_tokens)

        logger.info("\nSpec Validation Token Usage:")
        logger.info(f"Input tokens: {input_tokens:,}")
        logger.info(f"Output tokens: {output_tokens:,}")
        if cached_tokens:
            logger.info(f"Cached tokens: {cached_tokens:,}")
        logger.info(f"Total tokens: {input_tokens + output_tokens + cached_tokens:,}")
        logger.info(f"Estimated cost: ${total_cost:.4f}")

        return content_block.text

    def set_system_prompt(self, system_prompt: str):
        """
        Set the system prompt for the LLM service.

        Args:
            system_prompt: The system prompt to use
        """
        self.system_prompt = system_prompt

    def clear_tools(self):
        """
        Clear all registered tools from the LLM service.
        """
        self.tools = []
        self.tool_handlers = {}

    def set_think(self, budget_tokens) -> bool:
        """
        Enable or disable thinking mode with the specified token budget.

        Args:
            budget_tokens (int): Token budget for thinking. 0 to disable thinking mode.

        Returns:
            bool: True if thinking mode is supported and successfully set, False otherwise.
        """
        if self._uses_adaptive_thinking(self.model):
            if str(budget_tokens) in {"low", "medium", "high", "xhigh", "max"}:
                self.reasoning_effort = str(budget_tokens)
            else:
                try:
                    budget = int(budget_tokens)
                except (TypeError, ValueError):
                    return False
                if budget < 0:
                    return False
                self.reasoning_effort = (
                    "low" if budget <= 4096 else "medium" if budget <= 16384 else "high"
                )
            self.thinking_enabled = str(budget_tokens) != "0"
            self.thinking_budget = 0
            logger.info(f"Adaptive thinking effort set to {self.reasoning_effort}.")
            return True

        budget_tokens = int(budget_tokens)
        if budget_tokens == 0:
            self.thinking_enabled = False
            self.thinking_budget = 0
            logger.info("Thinking mode disabled.")
            return True
        if "thinking" not in ModelRegistry.get_model_capabilities(
            f"{self._provider_name}/{self.model}"
        ):
            logger.warning("Thinking mode is disabled for this model.")
            return False

        # Ensure minimum budget is 1024 tokens
        if budget_tokens < 1024:
            logger.warning("Minimum thinking budget is 1024 tokens. Setting to 1024.")
            budget_tokens = 1024

        self.thinking_enabled = True
        self.thinking_budget = budget_tokens
        logger.info(f"Thinking mode enabled with budget of {budget_tokens} tokens.")
        return True

    async def stream_assistant_response(self, messages, *, tools_enabled: bool = True):
        """Stream the assistant's response with tool support."""
        # first cache for system prompt and tool
        if self.caching_blocks == 0:
            messages[-1]["content"][-1]["cache_control"] = {"type": "ephemeral"}
            self.caching_blocks += 1
        stream_params = {
            "model": self.model,
            "max_tokens": 20000,
            "system": self.system_prompt,
            "messages": self._convert_internal_format(messages),
        }

        # Add thinking configuration if enabled
        if self._uses_adaptive_thinking(self.model):
            stream_params["thinking"] = {"type": "adaptive"}
            stream_params["output_config"] = {"effort": self.reasoning_effort}
        elif self.thinking_enabled:
            stream_params["thinking"] = {
                "type": "enabled",
                "budget_tokens": self.thinking_budget,
            }
        elif self.temperature != 1.0:
            logger.warning(
                "Anthropic API 2026-10-21 no longer supports temperature; "
                "the configured value cannot be applied. Provider sampling defaults are used."
            )

        # Add tools if available
        if (
            tools_enabled
            and self.tools
            and "tool_use"
            in ModelRegistry.get_model_capabilities(
                f"{self._provider_name}/{self.model}"
            )
        ):
            stream_params["tools"] = self.tools
        return self.client.messages.stream(**stream_params)
