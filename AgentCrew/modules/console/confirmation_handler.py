"""
Confirmation handlers for console UI.
Handles tool confirmation requests and MCP prompt confirmations.
"""

from __future__ import annotations

import textwrap
import time
from typing import TYPE_CHECKING

from loguru import logger
from prompt_toolkit.formatted_text import HTML
from rich.box import HORIZONTALS
from rich.console import Group
from rich.panel import Panel
from rich.text import Text

from .constants import (
    RICH_STYLE_BLUE,
    RICH_STYLE_BLUE_BOLD,
    RICH_STYLE_GRAY,
    RICH_STYLE_GREEN,
    RICH_STYLE_RED,
    RICH_STYLE_WHITE,
    RICH_STYLE_YELLOW,
)
from .diff_display import DiffDisplay

if TYPE_CHECKING:
    from .console_ui import ConsoleUI


class ConfirmationHandler:
    """Handles confirmation dialogs for tools and MCP prompts."""

    def __init__(self, console_ui: ConsoleUI):
        """Initialize the confirmation handler."""
        self.console = console_ui.console
        self._ui = console_ui
        self.input_handler = console_ui.input_handler

    def display_browser_approval_request(self, request):
        """Collect explicit consent without session, global, or configuration changes."""
        action = "deny"
        input_stopped = False
        closing = getattr(self._ui, "_closing", None)
        try:
            if not request.is_pending() or (closing and closing.is_set()):
                return
            input_stopped = self.input_handler._stop_input_thread()
            if not input_stopped:
                return
            self.console.print(
                Panel(
                    Text(request.details_text),
                    title=Text(f"Allow once: {request.tool_name}"),
                    border_style=RICH_STYLE_YELLOW,
                )
            )
            response = self.input_handler.get_choice_input(
                "Allow only this exact browser operation?",
                ["Deny", "Allow once"],
                is_active=request.is_pending,
            )
            if response == "Allow once":
                action = "allow_once"
        except Exception:
            action = "deny"
        finally:
            request.respond("deny" if closing and closing.is_set() else action)
            if input_stopped and not (closing and closing.is_set()):
                try:
                    self._ui.start_loading_animation()
                finally:
                    self.input_handler._start_input_thread()

    def display_tool_confirmation_request(self, tool_info, message_handler):
        """Display tool confirmation request and get user response."""
        tool_use = tool_info.copy()
        confirmation_id = tool_use.pop("confirmation_id")

        # Special handling for 'ask' tool
        if tool_use["name"] == "ask":
            self._handle_ask_tool(tool_use, confirmation_id, message_handler)
            return

        # Special handling for 'write_file' tool with search/replace blocks
        if tool_use["name"] == "write_file":
            file_path = tool_use["input"].get("file_path", "")
            text_or_blocks = tool_use["input"].get("write_blocks", "")

            if DiffDisplay.has_search_replace_blocks(text_or_blocks):
                self._display_write_file_diff(tool_use, file_path, text_or_blocks)
                self._get_and_handle_tool_response(
                    tool_use, confirmation_id, message_handler
                )
                return

        tool_texts_group = []
        header = Text("🔧 Tool ", style=RICH_STYLE_YELLOW)
        header.append(tool_use["name"], style=RICH_STYLE_BLUE_BOLD)
        header.append(" execution requires your permission:", style=RICH_STYLE_YELLOW)

        # Display tool parameters
        if isinstance(tool_use["input"], dict):
            tool_texts_group.append(Text("Parameters:", style=RICH_STYLE_BLUE))
            for key, value in tool_use["input"].items():
                param_text = Text(f"  - {key}: ", style=RICH_STYLE_YELLOW)
                param_text.append(str(value), style=RICH_STYLE_WHITE)
                tool_texts_group.append(param_text)
        else:
            input_text = Text("Input: ", style=RICH_STYLE_YELLOW)
            input_text.append(str(tool_use["input"]))
            tool_texts_group.append(input_text)

        self.console.print(
            Panel(
                Group(*tool_texts_group),
                title=header,
                box=HORIZONTALS,
                title_align="left",
                border_style=RICH_STYLE_YELLOW,
            )
        )

        self._get_and_handle_tool_response(tool_use, confirmation_id, message_handler)

    def _handle_ask_tool(self, tool_use, confirmation_id, message_handler):
        """Handle the ask tool - display one question at a time with navigation."""
        response_payload = {"action": "answer", "answer": "Cancelled by user"}
        input_stopped = False
        try:
            questions = tool_use["input"].get("questions", [])
            if isinstance(questions, str):
                import json

                try:
                    questions = json.loads(questions)
                except (json.JSONDecodeError, TypeError):
                    questions = []

            if not questions or not isinstance(questions, list):
                questions = [
                    {"question": "(missing questions)", "guided_answers": ["OK"]}
                ]

            for q in questions:
                answers = q.get("guided_answers", [])
                if isinstance(answers, str):
                    q["guided_answers"] = answers.strip("\n ").splitlines()

            total = len(questions)
            current_idx = 0
            answers: dict[str, str] = {}

            input_stopped = self.input_handler._stop_input_thread()
            if not input_stopped:
                return

            while current_idx < total:
                q = questions[current_idx]
                question_text = q.get("question", "")
                guided_answers = list(q.get("guided_answers", []))

                nav_prefix = f"[{current_idx + 1}/{total}] " if total > 1 else ""

                guided_answers.append("Custom your answer")

                self.console.print(
                    Text(
                        f"\n❓ {nav_prefix}Agent is asking for clarification:",
                        style=RICH_STYLE_BLUE_BOLD,
                    ),
                    markup=False,
                )

                max_width = self.console.width - 20
                choices = [
                    "\n".join(textwrap.wrap(a, width=max_width)) for a in guided_answers
                ]
                choices.append("Submit all answers")

                has_next = total > 1 and current_idx < total - 1
                has_prev = total > 1 and current_idx > 0

                bottom_toolbar = None
                if has_next or has_prev:
                    parts = []
                    if has_next:
                        parts.append("<b>[Tab]</b> next")
                    if has_prev:
                        parts.append("<b>[Bksp]</b> back")
                    bottom_toolbar = HTML(", ".join(parts))

                wrapped = "\n".join(
                    textwrap.wrap(f"{nav_prefix}{question_text}", width=max_width)
                )

                response = self.input_handler.get_choice_input(
                    wrapped,
                    choices,
                    tab_forward="Next →" if has_next else None,
                    tab_backward="← Back" if has_prev else None,
                    bottom_toolbar=bottom_toolbar,
                )

                if response == "Custom your answer":
                    custom_answer = self.input_handler.get_prompt_input(
                        f"Input your answer {self.input_handler.prompt_submit_hint}:"
                    )
                    if not custom_answer:
                        return
                    answers[str(current_idx)] = custom_answer
                    current_idx += 1

                elif response == "← Back":
                    current_idx -= 1

                elif response == "Next →":
                    current_idx += 1

                elif response == "Submit all answers":
                    break

                elif response:
                    answers[str(current_idx)] = response
                    current_idx += 1

                else:
                    return

            answer_lines = []
            for i, q in enumerate(questions):
                idx_str = str(i)
                ans = answers.get(idx_str, "(skipped)")
                answer_lines.append(f"- {q['question']}: {ans}")

            result = "Answers:\n" + "\n".join(answer_lines)
            response_payload = {"action": "answer", "answer": result}
        except Exception:
            logger.exception("Failed to collect console ask response")
        finally:
            try:
                message_handler.resolve_tool_confirmation(
                    confirmation_id, response_payload
                )
            finally:
                if input_stopped:
                    try:
                        self._ui.start_loading_animation()
                    finally:
                        self.input_handler._start_input_thread()

    def _display_write_file_diff(self, tool_use, file_path, blocks):
        """Display split diff view for write_or_edit_file tool."""
        header = Text("📝 File Edit ", style=RICH_STYLE_YELLOW)
        header.append(file_path, style=RICH_STYLE_BLUE_BOLD)
        header.append(" - Search/Replace Blocks", style=RICH_STYLE_YELLOW)

        self.console.print(
            Panel(header, box=HORIZONTALS, border_style=RICH_STYLE_YELLOW)
        )

        parsed_blocks = DiffDisplay.parse_search_replace_blocks(blocks)

        if not parsed_blocks:
            self.console.print(
                Text("No valid search/replace blocks found", style=RICH_STYLE_RED)
            )
            return

        for block in parsed_blocks:
            diff_table = DiffDisplay.create_split_diff_table(
                block["search"], block["replace"], max_width=self.console.width - 4
            )
            self.console.print(diff_table)

    def _get_and_handle_tool_response(self, tool_use, confirmation_id, message_handler):
        """Get user response for tool confirmation and handle it."""
        self.input_handler._stop_input_thread()

        choices = [
            "yes",
            "no",
            "all in this session",
            "forever (this and future sessions)",
            "Enable YOLO for remaining tool approvals in this request",
        ]
        response = self.input_handler.get_choice_input(
            "Allow this tool to run?", choices
        )
        if not response:
            response = "no"

        if response == choices[0]:
            message_handler.resolve_tool_confirmation(
                confirmation_id, {"action": "approve"}
            )
        elif response == choices[1]:
            deny_reason = self.input_handler.get_prompt_input(
                f"Please tell me why you are denying this tool {self.input_handler.prompt_submit_hint}: "
            )
            message_handler.resolve_tool_confirmation(
                confirmation_id, {"action": "deny", "reason": deny_reason}
            )
        elif response == choices[2]:
            message_handler.resolve_tool_confirmation(
                confirmation_id, {"action": "approve_all"}
            )
            approved_text = Text(
                f"✓ Approved all future calls to '{tool_use['name']}' for this session.",
                style=RICH_STYLE_GREEN,
            )
            self.console.print(approved_text)
        elif response == choices[3]:
            from AgentCrew.modules.config.global_config import GlobalConfig

            GlobalConfig().write_auto_approval_tools(tool_use["name"], add=True)

            message_handler.resolve_tool_confirmation(
                confirmation_id, {"action": "approve_all"}
            )
            saved_text = Text(
                f"✓ Tool '{tool_use['name']}' will be auto-approved forever.",
                style=RICH_STYLE_YELLOW,
            )
            self.console.print(saved_text)
        elif response == choices[4]:
            message_handler.resolve_tool_confirmation(
                confirmation_id, {"action": "enable_yolo"}
            )
            self.console.print(
                Text(
                    "✓ YOLO mode enabled for this request; tool approvals resume with the next user request.",
                    style=RICH_STYLE_YELLOW,
                )
            )

        self._ui.start_loading_animation()
        self.input_handler._start_input_thread()
        time.sleep(0.2)

    def display_mcp_prompt_confirmation(self, prompt_data, input_queue):
        """Display MCP prompt confirmation request and get user response."""
        self.console.print(
            Text("\n🤖 MCP Tool wants to execute a prompt:", style=RICH_STYLE_YELLOW)
        )

        # Display the prompt content
        if isinstance(prompt_data, dict):
            if "name" in prompt_data:
                prompt_name = Text("Prompt: ", style=RICH_STYLE_YELLOW)
                prompt_name.append(prompt_data["name"])
                self.console.print(prompt_name)

            if "content" in prompt_data:
                self.console.print(Text("Content:", style=RICH_STYLE_YELLOW))
                # Display content with proper formatting
                content = str(prompt_data["content"])
                if len(content) > 1000:
                    self.console.print(f"  {content[:1000]}...")
                    self.console.print(
                        Text(
                            f"  (Content truncated, total length: {len(content)} characters)",
                            style=RICH_STYLE_GRAY,
                        )
                    )
                else:
                    self.console.print(f"  {content}")

        # Get user response
        self.input_handler._stop_input_thread()
        while True:
            self.console.print(
                Text(
                    "\nAllow this prompt to be executed? [y]es/[n]o: ",
                    style=RICH_STYLE_YELLOW,
                ),
                end="",
            )
            response = input().lower()

            if response in ["y", "yes"]:
                # User approved, put the prompt data in the input queue
                self.console.print(
                    Text(
                        "✓ MCP prompt approved and queued for execution.",
                        style=RICH_STYLE_GREEN,
                    )
                )
                input_queue.put(prompt_data["content"])
                break
            elif response in ["n", "no"]:
                # User denied, don't queue the prompt
                self.console.print(
                    Text("❌ MCP prompt execution denied.", style=RICH_STYLE_RED)
                )
                break
            else:
                self.console.print(
                    Text(
                        "Please enter 'y' for yes or 'n' for no.",
                        style=RICH_STYLE_YELLOW,
                    )
                )

        self.input_handler._start_input_thread()
