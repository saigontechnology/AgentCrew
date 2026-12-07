import json
import os
import re
import traceback
from typing import Any

from dotenv import load_dotenv
from google import genai
from google.genai import types
from loguru import logger

from AgentCrew.modules.agents.message_metadata import get_google_provider_state
from AgentCrew.modules.llm.base import BaseLLMService, base64_to_bytes
from AgentCrew.modules.llm.model_registry import ModelRegistry
from AgentCrew.modules.llm.token_usage import TokenUsage


class GoogleStreamAdapter:
    """
    Adapter class that wraps Google GenAI streaming response to support async context manager protocol.
    """

    def __init__(self, stream_generator):
        """
        Initialize the adapter with a Google GenAI stream generator.

        Args:
            stream_generator: The generator returned by generate_content_stream
        """
        self.stream_generator = stream_generator

    async def __aenter__(self):
        """Enter the async context manager, returning self as the async iterable."""
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb):
        """Exit the async context manager, handling cleanup if needed."""
        # No specific cleanup needed for Google GenAI stream

    def __aiter__(self):
        """Return an async iterator for the stream."""
        return self

    async def __anext__(self):
        """Get the next chunk from the stream generator."""
        try:
            return await self.stream_generator.__anext__()
        except StopAsyncIteration:
            raise
        except StopIteration:
            raise StopAsyncIteration
        except Exception as e:
            # Handle any Google GenAI specific exceptions
            logger.error(f"Error in Google GenAI stream: {e!s}")
            traceback.print_exc()
            raise


class GoogleAINativeService(BaseLLMService):
    """
    Google GenAI service implementation using the native Python SDK.
    This service connects to Google's Gemini models using the official Google GenAI SDK.
    """

    def __init__(self, api_key=None, base_url=None):
        """Initialize the Google GenAI service."""
        load_dotenv()
        api_key = api_key or os.getenv("GEMINI_API_KEY")
        base_url = base_url or os.getenv("GEMINI_BASE_URL")
        if not api_key:
            logger.error("GEMINI_API_KEY not found in environment variables")

        # Initialize the Google GenAI client
        http_options = types.HttpOptions(api_version="v1", base_url=base_url)
        self.client = genai.Client(api_key=api_key, http_options=http_options)

        # Default model
        self.model = "gemini-3.6-flash"

        # Initialize tools and handlers
        self.tools = []
        self.tool_handlers = {}
        self.tool_definitions = []  # Keep original definitions for reference

        self.thinking_enabled = True
        self.reasoning_effort: types.ThinkingLevel = types.ThinkingLevel.HIGH

        # Provider name and system prompt
        self._provider_name = "google"
        self.system_prompt = ""
        logger.info("Initialized Google Service")

    async def close(self):
        self.client.close()

    def set_think(self, budget_tokens) -> bool:
        """
        Enable or disable thinking mode with the specified token budget.
        Known level-based models cannot fully disable thinking: a zero request
        selects their lowest supported level, warns, and returns False.

        Args:
            budget_tokens: minimal, low, medium, high, or 0/none for the lowest effort.

        Returns:
            bool: True if thinking mode is supported and successfully set, False otherwise.
        """
        if "thinking" not in ModelRegistry.get_model_capabilities(
            f"{self._provider_name}/{self.model}"
        ):
            logger.warning("Thinking mode is disabled for this model.")
            return False

        levels = self._thinking_levels(self.model)
        if str(budget_tokens) in {"0", "none"}:
            if levels:
                self.thinking_enabled = True
                self.reasoning_effort = types.ThinkingLevel(levels[0])
                logger.warning(
                    f"{self.model} cannot disable thinking; using {levels[0]} instead."
                )
                return False
            self.thinking_enabled = False
            return True
        level = str(budget_tokens).upper()
        if level not in (levels or ("MINIMAL", "LOW", "MEDIUM", "HIGH")):
            raise ValueError(f"Unsupported thinking level {level!r} for {self.model}")
        self.thinking_enabled = True
        self.reasoning_effort = types.ThinkingLevel(level)
        return True

    @staticmethod
    def _thinking_levels(model: str) -> tuple[str, ...]:
        if model in {"gemini-3.6-flash", "gemini-3.5-flash-lite"}:
            return ("MINIMAL", "LOW", "MEDIUM", "HIGH")
        if model in {
            "gemini-3.8-flash",
            "gemini-4-carbon",
            "gemini-4-argon",
            "gemini-4-hydrogen",
            "gemini-4-neon",
        }:
            return ("LOW", "MEDIUM", "HIGH")
        if model.startswith("gemma-4-"):
            return ("MINIMAL", "HIGH")
        return ()

    @staticmethod
    def _omit_sampling(model: str) -> bool:
        return model in {
            "gemini-3.6-flash",
            "gemini-3.8-flash",
            "gemini-4-carbon",
            "gemini-4-argon",
            "gemini-4-hydrogen",
            "gemini-4-neon",
        }

    def create_stream_state(self) -> dict[str, Any]:
        """Keep original ordered SDK parts local to one response stream."""
        return {"google_genai": {"model": self.model, "parts": []}}

    def calculate_cost(
        self, input_tokens: int, output_tokens: int, cached_tokens: int = 0
    ) -> float:
        """
        Calculate the cost based on token usage.

        Args:
            input_tokens (int): Number of input tokens
            output_tokens (int): Number of output tokens
            cached_tokens (int): Number of cached input tokens

        Returns:
            float: Estimated cost in USD
        """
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
        result_text = ""
        input_tokens = 0
        output_tokens = 0
        cached_tokens = 0

        selected_model = model_id or self.model
        levels = self._thinking_levels(selected_model)
        thinking_config = (
            types.ThinkingConfig(thinking_level=levels[0])
            if levels
            else types.ThinkingConfig(thinking_budget=0)
        )
        stream_generator = await self.client.aio.models.generate_content_stream(
            model=selected_model,
            contents=self._convert_internal_format(prompt, model=selected_model)
            if isinstance(prompt, list)
            else prompt,
            config=types.GenerateContentConfig(
                max_output_tokens=3000,
                temperature=None
                if self._omit_sampling(selected_model)
                else temperature,
                system_instruction=self.system_prompt,
                thinking_config=thinking_config,
            ),
        )
        async for chunk in stream_generator:
            if hasattr(chunk, "text") and chunk.text:
                result_text += chunk.text
            if hasattr(chunk, "usage_metadata") and chunk.usage_metadata:
                if hasattr(chunk.usage_metadata, "prompt_token_count"):
                    input_tokens = chunk.usage_metadata.prompt_token_count or 0
                if hasattr(chunk.usage_metadata, "candidates_token_count"):
                    output_tokens = chunk.usage_metadata.candidates_token_count or 0
                if hasattr(chunk.usage_metadata, "cached_content_token_count"):
                    cached_tokens = chunk.usage_metadata.cached_content_token_count or 0

        if cached_tokens:
            input_tokens = input_tokens - cached_tokens
        total_cost = self.calculate_cost(input_tokens, output_tokens, cached_tokens)
        logger.info("\nToken Usage Statistics:")
        logger.info(f"Input tokens: {input_tokens:,}")
        logger.info(f"Output tokens: {output_tokens:,}")
        if cached_tokens:
            logger.info(f"Cached tokens: {cached_tokens:,}")
        logger.info(f"Total tokens: {input_tokens + output_tokens + cached_tokens:,}")
        logger.info(f"Estimated cost: ${total_cost:.4f}")

        return result_text

    def process_file_for_message(self, file_path: str) -> dict[str, Any] | None:
        """
        Process a file and return the appropriate message content.

        Args:
            file_path (str): Path to the file

        Returns:
            dict[str, Any] | None: The message content or None if processing failed
        """
        return None

    def handle_file_command(self, file_path: str) -> list[dict[str, Any]] | None:
        """
        Handle the /file command and return message content.

        Args:
            file_path (str): Path to the file

        Returns:
            list[dict[str, Any]] | None: Message content or None if processing failed
        """
        return None

    def _build_schema(self, param_def):
        param_type = param_def.get("type", "STRING").upper()
        if param_type == "INTEGER":
            param_type = "NUMBER"

        schema = types.Schema(
            type=types.Type(param_type),
            description=param_def.get("description", None),
        )
        if "const" in param_def:
            schema.default = param_def.get("const", None)

        if "enum" in param_def:
            schema.enum = param_def.get("enum", [])

        if "anyOf" in param_def:
            schema.any_of = [
                self._build_schema(item) for item in param_def.get("anyOf", [])
            ]
        if param_type == "OBJECT":
            schema.properties = {}
            if "properties" in param_def:
                for key in param_def.get("properties", {}):
                    prop = param_def.get("properties").get(key, {})
                    schema.properties[key] = self._build_schema(prop)
        elif param_type == "ARRAY":
            itemsSchema = self._build_schema(param_def.get("items"))
            schema.items = itemsSchema

        return schema

    def register_tool(self, tool_definition, handler_function):
        """
        Register a tool with its handler function.

        Args:
            tool_definition (dict): The tool definition following OpenAI's function schema
            handler_function (callable): Function to call when tool is used
        """
        # Store original tool definition for reference
        self.tool_definitions.append(tool_definition)

        # Extract tool name from definition
        tool_name = self._extract_tool_name(tool_definition)

        # Extract parameters schema
        parameters = {}
        required = []

        if "function" in tool_definition:
            parameters = (
                tool_definition["function"].get("parameters", {}).get("properties", {})
            )
            required = (
                tool_definition["function"].get("parameters", {}).get("required", [])
            )
            description = tool_definition["function"].get("description", "")
            defs = tool_definition["function"].get("parameters", {}).get("$defs", {})
        else:
            parameters = tool_definition.get("parameters", {}).get("properties", {})
            required = tool_definition.get("parameters", {}).get("required", [])
            description = tool_definition.get("description", "")
            defs = tool_definition.get("parameters", {}).get("$defs", {})

        # Create a function declaration for Google GenAI
        function_declaration = types.FunctionDeclaration(
            name=tool_name,
            description=description,
        )

        # Convert parameters to Google GenAI format
        for param_name, param_def in parameters.items():
            if not function_declaration.parameters:
                function_declaration.parameters = types.Schema(
                    type=types.Type.OBJECT, properties={}
                )

            if (
                function_declaration.parameters is not None
                and function_declaration.parameters.properties is not None
            ):
                if param_def.get("$ref", ""):
                    ref_key = param_def["$ref"].removeprefix("#/$defs/")
                    if ref_key in defs:
                        function_declaration.parameters.properties[param_name] = (
                            self._build_schema(defs[ref_key])
                        )
                        continue

                function_declaration.parameters.properties[param_name] = (
                    self._build_schema(param_def)
                )
        # Add required parameters
        if required and function_declaration.parameters:
            function_declaration.parameters.required = required

        # Create a Tool object with the function declaration
        self.tools.append(types.Tool(function_declarations=[function_declaration]))

        # Store the handler function
        self.tool_handlers[tool_name] = handler_function

        logger.info(f"🔧 Registered tool: {tool_name}")

    async def stream_assistant_response(
        self, messages: list[dict[str, Any]], *, tools_enabled: bool = True
    ) -> Any:
        """
        Stream the assistant's response with tool support.
        Returns a context manager compatible adapter around the Google GenAI stream.

        Args:
            messages (list[dict[str, Any]]): The conversation messages

        Returns:
            GoogleStreamAdapter: A context manager compatible adapter
        """
        # Convert messages to Google GenAI format
        effective_model = self.model
        google_messages = self._convert_internal_format(messages, model=effective_model)
        full_model_id = f"{self._provider_name}/{effective_model}"

        # Create configuration with tools
        config = types.GenerateContentConfig(
            temperature=self.temperature,
            max_output_tokens=32768,
            top_p=0.95,
        )

        forced_sample_params = ModelRegistry.get_model_sample_params(full_model_id)
        if forced_sample_params:
            if forced_sample_params.temperature is not None:
                config.temperature = forced_sample_params.temperature
            if forced_sample_params.top_p is not None:
                config.top_p = forced_sample_params.top_p
            if forced_sample_params.top_k is not None:
                config.top_k = forced_sample_params.top_k
            if forced_sample_params.frequency_penalty is not None:
                config.frequency_penalty = forced_sample_params.frequency_penalty
            if forced_sample_params.presence_penalty is not None:
                config.presence_penalty = forced_sample_params.presence_penalty

        if self._omit_sampling(effective_model):
            config.temperature = None
            config.top_p = None
            config.top_k = None

        # Add system instruction if available
        if self.system_prompt:
            config.system_instruction = self.system_prompt

        # Add tools if available
        if (
            tools_enabled
            and self.tools
            and "tool_use" in ModelRegistry.get_model_capabilities(full_model_id)
        ):
            config.tools = self.tools
            # config.tools.append(types.Tool(google_search=types.GoogleSearch()))
            # config.tool_config = types.ToolConfig(
            #     include_server_side_tool_invocations=True
            # )

        levels = self._thinking_levels(effective_model)
        if self.thinking_enabled or levels:
            level = self.reasoning_effort if self.thinking_enabled else levels[0]
            if levels and level not in levels:
                raise ValueError(
                    f"Unsupported thinking level {level!r} for {effective_model}"
                )
            config.thinking_config = types.ThinkingConfig(
                include_thoughts=self.thinking_enabled, thinking_level=level
            )

        if (
            "structured_output" in ModelRegistry.get_model_capabilities(full_model_id)
            and self.structured_output
        ):
            config.response_mime_type = "application/json"
            config.response_json_schema = self.structured_output
            config.tools = None

        # Get the stream generator
        stream_generator = await self.client.aio.models.generate_content_stream(
            model=effective_model, contents=google_messages, config=config
        )

        # Wrap in adapter that supports context manager protocol
        return GoogleStreamAdapter(stream_generator)

    def _convert_internal_format(
        self, messages: list[dict[str, Any]], *, model: str | None = None
    ):
        """
        Convert standard messages to Google GenAI format.

        Args:
            messages (list[dict[str, Any]]): Standard message format

        Returns:
            list: Messages in Google GenAI format as Content or Part objects
        """
        from google.genai.types import Content, Part

        # Create a conversation in Google format
        google_messages = []

        selected_model = model or self.model
        call_names = {}
        last_user = max(
            (
                i
                for i, item in enumerate(messages)
                if item.get("role") in {"user", "consolidated"}
            ),
            default=-1,
        )
        for index, msg in enumerate(messages):
            role = msg.get("role", "")
            content = msg.get("content", "")
            if role == "user" or role == "consolidated":
                google_content = Content(role="user", parts=[])
                if isinstance(content, list):
                    for c in content:
                        if google_content.parts is not None:
                            if isinstance(c, dict):
                                if c.get("type", "") == "image_url":
                                    pattern = r"^data:([^;]+);base64,(.*)$"
                                    data_url = c.get("image_url", {}).get("url", "")
                                    match = re.match(pattern, data_url, re.DOTALL)
                                    if match:
                                        mime_type = match.group(1)
                                        base64_data = match.group(2)
                                        data = base64_to_bytes(base64_data)
                                        if data:
                                            google_content.parts.append(
                                                Part.from_bytes(
                                                    data=data,
                                                    mime_type=mime_type,
                                                )
                                            )
                                else:
                                    google_content.parts.append(
                                        Part.from_text(text=c.get("text", ""))
                                    )
                            else:
                                google_content.parts.append(Part.from_text(text=c))
                else:
                    if google_content.parts is not None:
                        google_content.parts.append(Part.from_text(text=content))
                # Create a user message
                google_messages.append(google_content)

            elif role == "assistant":
                state = get_google_provider_state(msg)
                if state and state.get("model") == selected_model:
                    parts = [Part.model_validate(part) for part in state["parts"]]
                    calls = [part.function_call for part in parts if part.function_call]
                    tools = msg.get("tool_calls", [])
                    matches = len(calls) == len(tools) and all(
                        call.name == tool.get("name")
                        and (not call.id or call.id == tool.get("id"))
                        for call, tool in zip(calls, tools)
                    )
                    if not matches and index > last_user:
                        raise ValueError(
                            "Google signed tool history no longer matches tool calls; "
                            "start a new conversation or restore complete signed history."
                        )
                    if matches:
                        first_call = next(
                            (part for part in parts if part.function_call), None
                        )
                        if (
                            first_call
                            and not first_call.thought_signature
                            and index > last_user
                            and selected_model.startswith(("gemini-3", "gemini-4"))
                        ):
                            raise ValueError(
                                "Google current-turn tool history is missing original thought signatures. "
                                "Start a new conversation or restore signed Google history."
                            )
                        for call, tool in zip(calls, tools):
                            call_names[tool["id"]] = (call.name, call.id)
                        google_messages.append(Content(role="model", parts=parts))
                        continue
                if (
                    msg.get("tool_calls")
                    and index > last_user
                    and selected_model.startswith(("gemini-3", "gemini-4"))
                ):
                    raise ValueError(
                        "Google current-turn tool history is missing original thought signatures. "
                        "Start a new conversation or restore signed Google history; "
                        "unsigned legacy/cross-provider tool calls cannot be repaired."
                    )
                if msg.get("tool_calls") and selected_model.startswith(
                    ("gemini-3", "gemini-4")
                ):
                    logger.warning(
                        "Retaining unsigned Google tool history from a completed turn. "
                        "If v1 rejects its missing thought signatures, start a new "
                        "conversation or restore signed Google history; no signatures "
                        "or fallback will be fabricated."
                    )
                parts = []
                if isinstance(content, list):
                    for c in content:
                        if c.get("type", "text") == "thinking":
                            parts.append(
                                Part(
                                    thought=True,
                                    text=c.get("thinking", ""),
                                    thought_signature=c.get("signature", None),
                                )
                            )
                        else:
                            parts.append(Part.from_text(text=c.get("text", "")))
                else:
                    parts.append(Part.from_text(text=content))

                # Add tool calls if present
                if "tool_calls" in msg:
                    for tool_call in msg["tool_calls"]:
                        call_names[tool_call["id"]] = (
                            tool_call.get("name", ""),
                            tool_call["id"],
                        )
                        parts.append(
                            Part(
                                function_call=types.FunctionCall(
                                    id=tool_call["id"],
                                    name=tool_call.get("name", ""),
                                    args=tool_call.get("arguments", {}),
                                )
                            )
                        )

                google_messages.append(Content(role="model", parts=parts))

            elif role == "tool":
                tool_id = msg.get("tool_call_id")
                if tool_id not in call_names:
                    raise ValueError(
                        f"Google tool result {tool_id!r} has no matching function call; restore complete history."
                    )
                name, native_id = call_names[tool_id]
                failed = isinstance(content, str) and content.startswith(
                    ("ERROR:", "DENIED:")
                )
                part = Part(
                    function_response=types.FunctionResponse(
                        name=name,
                        id=native_id,
                        response={"error" if failed else "output": content},
                    )
                )
                if index > 0 and messages[index - 1].get("role") == "tool":
                    google_messages[-1].parts.append(part)
                else:
                    google_messages.append(Content(role="user", parts=[part]))

        return google_messages

    def process_stream_chunk(
        self,
        chunk,
        assistant_response: str,
        tool_uses: list[dict],
        stream_state: dict[str, Any] | None = None,
    ) -> tuple[str, list[dict], TokenUsage, str | None, tuple | None]:
        """
        Process a single chunk from the streaming response.

        Args:
            chunk: The chunk from the stream
            assistant_response: Current accumulated assistant response
            tool_uses: Current tool use information

        Returns:
            tuple: (
                updated_assistant_response,
                updated_tool_uses,
                token_usage,
                chunk_text,
                thinking_data
            )
        """
        chunk_text = ""
        input_tokens = 0
        output_tokens = 0
        cached_tokens = 0
        thinking_content = ""
        stop_chunk = False

        if hasattr(chunk, "candidates") and chunk.candidates:
            for candidate in chunk.candidates:
                if (
                    hasattr(candidate, "content")
                    and candidate.content
                    and candidate.content.parts is not None
                ):
                    if stream_state is not None:
                        stream_state["google_genai"]["parts"].extend(
                            part.model_dump(mode="json", exclude_none=True)
                            for part in candidate.content.parts
                        )
                    # get chunk text
                    for part in candidate.content.parts:
                        # get the thinking data
                        if isinstance(part.text, str):
                            if part.thought:
                                thinking_content += part.text
                            else:
                                chunk_text += part.text

                        # Check if this part has a function call
                        if hasattr(part, "function_call") and part.function_call:
                            function_call = part.function_call

                            tool_id = (
                                function_call.id
                                or f"{function_call.name}_{len(tool_uses)}"
                            )
                            existing_tool = next(
                                (t for t in tool_uses if t["id"] == tool_id), None
                            )
                            if existing_tool is not None:
                                existing_tool["input"] = function_call.args or {}
                            else:
                                tool_uses.append(
                                    {
                                        "id": tool_id,
                                        "name": function_call.name,
                                        "input": function_call.args or {},
                                        "type": "function",
                                        "response": "",
                                    }
                                )
                if (
                    hasattr(candidate, "finish_reason")
                    and candidate.finish_reason is not None
                ):
                    stop_chunk = True

        assistant_response += chunk_text
        # Process tool usage information from text if present
        if assistant_response.rfind("Using tool") > -1:
            tool_pattern = r"Using tool: (\w+)\s*(?:\n)?Arguments: (\{[\s\S]*\})"
            tool_matches = re.findall(tool_pattern, assistant_response, re.MULTILINE)

            if assistant_response.count("{") == assistant_response.count("}"):
                ## ignore if curly brackets not close
                for tool_name, tool_args_str in tool_matches:
                    try:
                        # Parse the JSON arguments
                        tool_args = json.loads(tool_args_str)

                        # Create a unique ID for this tool call
                        tool_id = f"{tool_name}_{len(tool_uses)}"

                        # Check if this tool is already in tool_uses
                        existing_tool = next(
                            (t for t in tool_uses if t.get("name") == tool_name),
                            None,
                        )

                        if existing_tool:
                            # Update the existing tool
                            existing_tool["input"] = tool_args
                        else:
                            # Create a new tool use entry
                            tool_uses.append(
                                {
                                    "id": tool_id,
                                    "name": tool_name,
                                    "input": tool_args,
                                    "type": "function",
                                    "response": "",
                                }
                            )
                    except json.JSONDecodeError:
                        logger.error(f"Failed to parse tool arguments: {tool_args_str}")

                assistant_response = re.sub(tool_pattern, "", assistant_response)
        # Process usage information if available
        if stop_chunk and hasattr(chunk, "usage_metadata"):
            if hasattr(chunk.usage_metadata, "prompt_token_count"):
                input_tokens = chunk.usage_metadata.prompt_token_count or 0
            if hasattr(chunk.usage_metadata, "candidates_token_count"):
                output_tokens = chunk.usage_metadata.candidates_token_count or 0
            if hasattr(chunk.usage_metadata, "cached_content_token_count"):
                cached_tokens = chunk.usage_metadata.cached_content_token_count or 0

        return (
            assistant_response or " ",
            tool_uses,
            TokenUsage(
                input_tokens=input_tokens - cached_tokens,
                output_tokens=output_tokens,
                cached_tokens=cached_tokens,
            ),
            chunk_text,
            (thinking_content, None) if thinking_content.strip() else None,
        )

    async def validate_spec(self, prompt: str) -> str:
        """
        Validate a specification prompt using Google GenAI.

        Args:
            prompt: The specification prompt to validate

        Returns:
            Validation result as a JSON string
        """
        # Request JSON response
        response = await self.client.aio.models.generate_content(
            model=self.model,
            contents=prompt,
            config=types.GenerateContentConfig(response_mime_type="application/json"),
        )

        # Calculate and log token usage
        input_tokens = 0
        output_tokens = 0
        cached_tokens = 0
        if hasattr(response, "usage_metadata") and response.usage_metadata:
            if hasattr(response.usage_metadata, "prompt_token_count"):
                input_tokens = response.usage_metadata.prompt_token_count or 0
            if hasattr(response.usage_metadata, "candidates_token_count"):
                output_tokens = response.usage_metadata.candidates_token_count or 0
            if hasattr(response.usage_metadata, "cached_content_token_count"):
                cached_tokens = response.usage_metadata.cached_content_token_count or 0

        if cached_tokens:
            input_tokens = input_tokens - cached_tokens
        # Calculate cost
        total_cost = self.calculate_cost(input_tokens, output_tokens, cached_tokens)

        logger.info("\nSpec Validation Token Usage:")
        logger.info(f"Input tokens: {input_tokens:,}")
        logger.info(f"Output tokens: {output_tokens:,}")
        if cached_tokens:
            logger.info(f"Cached tokens: {cached_tokens:,}")
        logger.info(f"Total tokens: {input_tokens + output_tokens + cached_tokens:,}")
        logger.info(f"Estimated cost: ${total_cost:.4f}")

        # Return the response text (should be JSON)
        return response.text or ""

    def set_system_prompt(self, system_prompt: str):
        """
        Set the system prompt for the Google GenAI service.

        Args:
            system_prompt: The system prompt to use
        """
        self.system_prompt = system_prompt

    def clear_tools(self):
        """
        Clear all registered tools from the Google GenAI service.
        """
        self.tools = []
        self.tool_handlers = {}
        self.tool_definitions = []
