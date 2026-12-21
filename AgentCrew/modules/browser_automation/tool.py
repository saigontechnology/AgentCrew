from __future__ import annotations

from typing import TYPE_CHECKING

SCRIPT_RESULT_MAX_CHARS = 12000


def _truncate_text(text: str, max_chars: int) -> str:
    if len(text) <= max_chars:
        return text
    return (
        f"{text[:max_chars]}\n[truncated: showing first {max_chars}/{len(text)} chars]"
    )


def _target_id_argument() -> dict[str, Any]:
    return {
        "type": "string",
        "description": (
            "Optional page target id from list_browser_targets. "
            "Omit to use the active target. When set, the action applies only to that target "
            "and does not change the active target."
        ),
    }


def _target_suffix(browser_service: Any, explicit: str | None) -> str:
    target_id = explicit or None
    if not target_id:
        active = getattr(browser_service, "_active_session", None)
        target_id = getattr(active, "target_id", None)
    if not target_id:
        return ""
    return f"\ntarget_id={target_id}"


if TYPE_CHECKING:
    from collections.abc import Callable
    from typing import Any

    from .service import BrowserAutomationService


def browser_instruction_prompt() -> str:
    return """<Browser_Tools_Instruction>
  <Purpose>
    Use browser tools as a stateful, observe-then-act workflow. Prefer the smallest reliable action that moves the task forward.
  </Purpose>
  <Primary_Uses>
    - testing interactive web apps
    - completing multi-step browser tasks such as sign-in, sign-up, booking, checkout, and page-to-page navigation
    - capturing or scraping data from rendered pages
  </Primary_Uses>
  <Tool_Selection>
    - Use live browser interaction tools when the task depends on rendered UI, JavaScript execution, user state, authentication, modals, client-side routing, lazy-loaded content, or multi-step flows.
    - Use static webpage fetch tools only for non-interactive pages or when raw page content is enough. Do not rely on static fetch for SPA state, logged-in views, or dynamically rendered content.
    - Use mouse and keyboard tools for normal user interactions.
    - Use `execute_browser_script` to inspect DOM state, debug page behavior, verify values, and extract structured data from the rendered page.
    - Use browser log view when the page behaves unexpectedly, actions do nothing, content fails to render, or runtime errors may explain failures.
    - Use `chain_browser_actions` for a known sequence of 2 or more steps instead of one browser tool call per step.
    - Use a single browser tool when the next step depends on reading a new page or a new visual frame.
  </Tool_Selection>
  <Operating_Procedure>
    1. Inspect the current page before acting when the next control is not already known. Identify visible controls, labels, fields, errors, loading states, and likely next steps.
    2. Use `chain_browser_actions` for a known sequence of 2 or more steps instead of one browser tool call per step. Use a single browser tool when the next step depends on reading a new page or a new visual frame.
    3. Do not assume prior element references are still valid; page updates can invalidate existing element UUIDs even when stable mappings are preserved where possible. After `open_url` or `refresh`, do not reuse UUIDs from before that step.
    4. If the next step depends on navigation, modal changes, rerendering, or async loading, inspect again before continuing. Do not guess that result inside a chain.
    5. For failed or ambiguous interactions, use `execute_browser_script` to inspect DOM details and use browser logs to diagnose JS/runtime issues. Do not chain those tools.
    6. For scraping, wait until the target content is rendered, verify the page state, then extract only the needed data in a structured form.
  </Operating_Procedure>
  <Chain_Rules>
    - Text selectors must identify one visible control. Do not guess among duplicates.
    - Put `get_content` or `get_visual_context` only last, and only when the next decision needs it.
    - Visual coordinates still come from an earlier `get_browser_visual_context`. Do not chain a fresh visual capture and then click coordinates that have not been seen.
    - Do not chain target open/close/connect, `execute_browser_script`, console logs, or xpath lookup. Those stay separate tools.
    - `chain_browser_actions` stops on the first failed step and does not change the active target.
  </Chain_Rules>
  <Best_Practices>
    - Prefer stable UI targets: visible text, labels, roles, form context, and nearby headings.
    - Use keyboard actions for text entry, submit flows, tab navigation, and shortcut-driven interactions.
    - Use script execution for verification and extraction, not as a first choice to bypass normal UI behavior.
    - Confirm progress when the next step depends on a new page or visual frame.
    - When testing, validate both expected success states and visible error states.
  </Best_Practices>
  <Efficiency_And_Reliability_Rules>
    - Use `chain_browser_actions` for a known sequence of 2 or more steps instead of one browser tool call per step.
    - Do not reuse stale assumptions after DOM updates, route changes, or form submissions.
    - Do not overuse script execution when a normal click or typing action is sufficient.
    - Do not use static fetch tools to infer live UI state.
    - If the page is inconsistent, blocked, or failing silently, inspect DOM state and browser logs before retrying.
  </Efficiency_And_Reliability_Rules>
  <Visual_Surfaces>
    - Painted surfaces such as canvas, WebGL, and spreadsheet grids are not DOM controls. A UUID click can only hit the canvas element, not a cell or drawn widget.
    - When content mentions a painted surface, or the task is on a canvas UI, call `get_browser_visual_context` before acting. Keep UUID tools for real DOM controls around that surface.
    - Visual coordinates are integers 0-1000 on the latest frame, or grid cells `R1C1` through `R10C10`. `(0,0)` is the top-left of that frame. Do not send CSS pixels.
    - `perform_browser_visual_action` requires the `frame_id` from the latest visual context for that target. A stale frame is an error. Re-observe instead of guessing.
    - A confirmation crop shows where the action landed. It is not a new coordinate frame.
    - For spreadsheet-like grids, focus the grid once, then prefer keyboard actions for nearby cells. Use visual points for distant selection, charts, and drags.
    - Re-observe after navigation, scrolling, or any action that moves the painted surface.
  </Visual_Surfaces>
  <Targets>
    - Use list_browser_targets to see pages AgentCrew created and popups whose opener or parent chain proves ownership. Listing does not launch the browser or create a page.
    - Pass target_id to act on a specific page. Omitting target_id uses the active target. Passing target_id does not change the active target.
    - Re-read each target after actions. Element UUIDs belong to one target; if a UUID belongs to another target, pass that target_id explicitly instead of acting on it implicitly.
    - Popups appear only when ownership is proven. Unrelated existing tabs are never listed, attached, or closed.
    - OS windows are not separately controllable. Popup pages are ordinary page targets.
  </Targets>
</Browser_Tools_Instruction>"""


def get_browser_navigate_tool_definition() -> dict[str, Any]:
    """Get tool definition for browser navigation."""
    tool_description = "Navigate to a URL in the browser when you need a live rendered page for interaction, workflow testing, authenticated or session-specific access, JavaScript-rendered content, or inspection of page behavior."
    tool_arguments = {
        "url": {
            "type": "string",
            "description": "Valid HTTP/HTTPS URL to navigate to (e.g., 'https://example.com').",
        },
        "profile": {
            "type": "string",
            "description": "Chrome user profile directory name (default: 'Default'). Allows agent to choose which Chrome user profile to use.",
            "default": "Default",
        },
        "target_id": _target_id_argument(),
    }
    tool_required = ["url"]

    return {
        "type": "function",
        "function": {
            "name": "open_browser_url",
            "description": tool_description,
            "parameters": {
                "type": "object",
                "properties": tool_arguments,
                "required": tool_required,
            },
        },
    }


def get_browser_mouse_action_tool_definition() -> dict[str, Any]:
    tool_description = (
        "Perform a mouse action on a live browser element using its UUID. "
        "Use this for interaction and workflow testing on the rendered page: `action=click` clicks the target element, and `action=scroll_to` scrolls that element into view. "
        "Always get the `element_uuid` from `get_browser_content` or `get_browser_elements_by_text` first. "
        'Example: `{"action": "click", "element_uuid": "..."}` or `{"action": "scroll_to", "element_uuid": "..."}`.'
    )
    tool_arguments = {
        "action": {
            "type": "string",
            "enum": ["click", "scroll_to"],
            "description": "Mouse action to perform on the element.",
        },
        "element_uuid": {
            "type": "string",
            "description": "UUID of the target element from `get_browser_content` or `get_browser_elements_by_text`.",
        },
        "target_id": _target_id_argument(),
    }
    tool_required = ["action", "element_uuid"]

    return {
        "type": "function",
        "function": {
            "name": "perform_browser_mouse_action",
            "description": tool_description,
            "parameters": {
                "type": "object",
                "properties": tool_arguments,
                "required": tool_required,
            },
        },
    }


def get_browser_get_content_tool_definition() -> dict[str, Any]:
    """Get tool definition for browser content extraction."""
    tool_description = (
        "Extract live rendered page content as markdown with tables of clickable, input, and scrollable elements. Use this after opening a page when you need interactive element discovery, workflow testing, authenticated or session-specific content, or inspection of rendered output. UUIDs remain stable across repeated calls when the XPath stays the same, but may become invalid after page rerenders or element removal. If the result mentions a painted surface, use `get_browser_visual_context` instead of clicking the canvas UUID. "
        "get_browser_content tool's result is UNIQUE in whole conversation. Remember to summarize important information before calling again."
    )
    tool_arguments = {"target_id": _target_id_argument()}
    tool_required = []

    return {
        "type": "function",
        "function": {
            "name": "get_browser_content",
            "description": tool_description,
            "parameters": {
                "type": "object",
                "properties": tool_arguments,
                "required": tool_required,
            },
        },
    }


def get_browser_get_content_tool_handler(
    browser_service: BrowserAutomationService,
) -> Callable:
    """Get the handler function for the browser content extraction tool."""

    async def handle_browser_get_content(**params) -> list[dict[str, Any]] | str:
        target_id = params.get("target_id")
        content_kwargs = {"target_id": target_id} if target_id else {}
        screenshot_kwargs = {"format": "jpeg", "quality": 70}
        if target_id:
            screenshot_kwargs["target_id"] = target_id
        result = browser_service.get_page_content(**content_kwargs)
        if result.get("success"):
            browser_service.remember_page_content(result.get("content", ""), target_id)
        context_image = browser_service.capture_screenshot(**screenshot_kwargs)

        if result["success"]:
            text = (
                f"[UNIQUE]{result.get('content', 'Cannot get page content. Please try again.')}[/UNIQUE]"
                f"{_target_suffix(browser_service, target_id)}"
            )
            tool_result = [
                {
                    "type": "text",
                    "text": text,
                },
            ]
            if context_image.get("success", False):
                tool_result.append(context_image.get("screenshot", {}))
            return tool_result
        else:
            raise RuntimeError(f"Content extraction failed: {result['error']}")

    return handle_browser_get_content


def get_browser_navigate_tool_handler(
    browser_service: BrowserAutomationService,
) -> Callable:
    """Get the handler function for the browser navigate tool."""

    async def handle_browser_navigate(**params) -> str:
        url = params.get("url")
        profile = params.get("profile", "Default")

        if not url:
            return "Error: No URL provided for navigation."

        target_id = params.get("target_id")
        result = browser_service.navigate(url, profile=profile, target_id=target_id)

        if result.get("success", True):
            profile_info = (
                f"\nProfile: {result.get('profile', profile)}"
                if result.get("profile")
                else ""
            )
            return (
                f"{result.get('message', 'Success')}\nURL: {result.get('current_url', 'Unknown')}"
                f"{profile_info}{_target_suffix(browser_service, target_id)}"
            )
        else:
            raise RuntimeError(f"Navigation failed: {result['error']}")

    return handle_browser_navigate


def get_browser_mouse_action_tool_handler(
    browser_service: BrowserAutomationService,
) -> Callable:
    async def handle_browser_mouse_action(**params) -> str:
        action = params.get("action")
        element_uuid = params.get("element_uuid")

        if not action:
            raise RuntimeError("No action provided for browser mouse action.")
        if not element_uuid:
            raise RuntimeError("No element_uuid provided for browser mouse action.")

        target_id = params.get("target_id")
        if action == "click":
            result = browser_service.click_element(element_uuid, target_id=target_id)
            if result.get("success", True):
                return (
                    f"{result.get('message', 'Success')}\n"
                    f"action={action} uuid={element_uuid}\n"
                    f"element={result.get('elementInfo', {}).get('text', 'Unknown')}"
                    f"{_target_suffix(browser_service, target_id)}"
                )
            raise RuntimeError(
                f"Mouse action failed: {result['error']}\naction={action} uuid={element_uuid}"
            )

        if action == "scroll_to":
            result = browser_service.scroll_to_element(
                element_uuid, target_id=target_id
            )
            if result.get("success", True):
                return (
                    f"{result.get('message', 'Success')}\n"
                    f"action={action} uuid={element_uuid}"
                    f"{_target_suffix(browser_service, target_id)}"
                )
            raise RuntimeError(
                f"Mouse action failed: {result['error']}\nAction: {action}\nUUID: {element_uuid}"
            )

        raise RuntimeError("Invalid mouse action. Supported actions: click, scroll_to.")

    return handle_browser_mouse_action


def get_browser_keyboard_action_tool_definition() -> dict[str, Any]:
    tool_description = (
        "Perform a keyboard action in the browser for live-page interaction and workflow testing. "
        "Use `action=input_text` to type text into a specific input element, and use `action=send_key` to send a keyboard key or shortcut to the browser. "
        "Use the `value` field for both actions: for `input_text`, `value` is the text to type; for `send_key`, `value` is the key name such as `enter`, `escape`, `a`, or `f5`. "
        "`element_uuid` is required only for `input_text`. `modifiers` are only used with `send_key`. "
        'Examples: `{"action": "input_text", "element_uuid": "...", "value": "hello"}` and `{"action": "send_key", "value": "a", "modifiers": ["ctrl"]}`.'
    )
    tool_arguments = {
        "action": {
            "type": "string",
            "enum": ["input_text", "send_key"],
            "description": "Keyboard action to perform.",
        },
        "element_uuid": {
            "type": "string",
            "description": "UUID of the target input element. Required for `input_text`.",
        },
        "value": {
            "type": "string",
            "description": "For `input_text`, the text to type. For `send_key`, the key name to send such as `enter`, `escape`, `a`, or `f5`.",
        },
        "modifiers": {
            "type": "array",
            "items": {
                "type": "string",
                "enum": ["ctrl", "alt", "shift", "meta"],
            },
            "description": "Optional modifier keys used only with `send_key`.",
            "default": [],
        },
        "target_id": _target_id_argument(),
    }
    tool_required = ["action"]

    return {
        "type": "function",
        "function": {
            "name": "perform_browser_keyboard_action",
            "description": tool_description,
            "parameters": {
                "type": "object",
                "properties": tool_arguments,
                "required": tool_required,
            },
        },
    }


def get_browser_keyboard_action_tool_handler(
    browser_service: BrowserAutomationService,
) -> Callable:
    async def handle_browser_keyboard_action(**params) -> str:
        action = params.get("action")

        if not action:
            raise RuntimeError("No action provided for browser keyboard action.")

        if action == "input_text":
            element_uuid = params.get("element_uuid")
            value = params.get("value")

            if not element_uuid:
                raise RuntimeError(
                    "No element_uuid provided for input_text keyboard action."
                )
            if value is None:
                raise RuntimeError("No value provided for input_text keyboard action.")

            target_id = params.get("target_id")
            result = browser_service.input_data(
                element_uuid, str(value), target_id=target_id
            )
            if result.get("success", True):
                return (
                    f"{result.get('message', 'Success')}\n"
                    f"action={action} uuid={element_uuid} value={value}"
                    f"{_target_suffix(browser_service, target_id)}"
                )
            raise RuntimeError(
                f"Keyboard action failed: {result['error']}\n"
                f"action={action} uuid={element_uuid} value={value}"
            )

        if action == "send_key":
            value = params.get("value")
            modifiers = params.get("modifiers", [])

            if not value:
                raise RuntimeError("No value provided for send_key keyboard action.")

            target_id = params.get("target_id")
            result = browser_service.dispatch_key_event(
                value, modifiers, target_id=target_id
            )
            if result.get("success", False):
                key_info = f"Key: {result.get('key')} (Code: {result.get('key_code')})"
                modifiers_info = (
                    f"Modifiers: {result.get('modifiers')}"
                    if result.get("modifiers")
                    else ""
                )
                success_msg = (
                    f"{result.get('message', 'Success')} action={action} {key_info}"
                )
                if modifiers_info:
                    success_msg += f" {modifiers_info}"
                return f"{success_msg}{_target_suffix(browser_service, target_id)}"
            raise RuntimeError(
                f"Keyboard action failed: {result.get('error', 'Unknown error')}\n"
                f"Action: {action}\nValue: {value}"
            )

        raise RuntimeError(
            "Invalid keyboard action. Supported actions: input_text, send_key."
        )

    return handle_browser_keyboard_action


def get_browser_get_elements_by_text_tool_definition() -> dict[str, Any]:
    """Get tool definition for browser elements by text search."""
    tool_description = "Find div elements containing specific text in the currently rendered browser page. Use this to locate live page elements for interaction, navigation, or testing after loading the page. Returns UUID table for use with other browser tools."
    tool_arguments = {
        "text": {
            "type": "string",
            "description": "Text to search for in div elements (case-insensitive).",
        },
        "target_id": _target_id_argument(),
    }
    tool_required = ["text"]

    return {
        "type": "function",
        "function": {
            "name": "get_browser_elements_by_text",
            "description": tool_description,
            "parameters": {
                "type": "object",
                "properties": tool_arguments,
                "required": tool_required,
            },
        },
    }


def get_browser_get_elements_by_text_tool_handler(
    browser_service: BrowserAutomationService,
) -> Callable:
    """Get handler function for browser get elements by text tool."""

    async def handle_browser_get_elements_by_text(**params) -> str:
        text = params.get("text")
        if not text:
            return "Error: No text provided for element search."

        target_id = params.get("target_id")
        result = browser_service.get_elements_by_text(text, target_id=target_id)

        if result.get("success", False):
            elements_found = result.get("elements_found", 0)
            if elements_found == 0:
                return (
                    f"No elements found containing text: '{text}'"
                    f"{_target_suffix(browser_service, target_id)}"
                )

            content = result.get("content", "")
            return (
                f"Found {elements_found} elements containing text: '{text}'\n"
                + content
                + _target_suffix(browser_service, target_id)
            )
        else:
            raise RuntimeError(
                f"Search failed: {result.get('error', 'Unknown error')}\nSearch text: '{text}'"
            )

    return handle_browser_get_elements_by_text


def get_browser_refresh_tool_definition() -> dict[str, Any]:
    """Get tool definition for browser page refresh."""
    tool_description = "Refresh/reload the current browser page to re-check live rendered state during interaction or testing. Equivalent to pressing F5 or Ctrl+R."
    tool_arguments = {"target_id": _target_id_argument()}
    tool_required = []

    return {
        "type": "function",
        "function": {
            "name": "refresh_browser_content",
            "description": tool_description,
            "parameters": {
                "type": "object",
                "properties": tool_arguments,
                "required": tool_required,
            },
        },
    }


def get_browser_refresh_tool_handler(
    browser_service: BrowserAutomationService,
) -> Callable:
    """Get the handler function for the browser refresh tool."""

    async def handle_browser_refresh(**params) -> str:
        target_id = params.get("target_id")
        result = browser_service.refresh(target_id=target_id)

        if result.get("success", False):
            return (
                f"{result.get('message', 'Page refreshed')}. Current URL: {result.get('current_url', 'Unknown')}"
                f"{_target_suffix(browser_service, target_id)}"
            )
        else:
            raise RuntimeError(
                f"Refresh failed: {result.get('error', 'Unknown error')}"
            )

    return handle_browser_refresh


def get_browser_execute_script_tool_definition() -> dict[str, Any]:
    tool_description = (
        "Execute JavaScript in the current browser page context using CDP. "
        "Use this for runtime debugging, rendered DOM inspection, metadata or style extraction, or custom page queries when built-in browser tools are insufficient. "
        "The script body is wrapped in an async IIFE — use `return` to yield a value."
    )
    tool_arguments = {
        "script": {
            "type": "string",
            "description": "JavaScript code to execute. Use `return <expr>` to return a value.",
        },
        "await_promise": {
            "type": "boolean",
            "description": "Whether to await the result if it is a Promise. Defaults to true.",
            "default": True,
        },
        "target_id": _target_id_argument(),
    }
    tool_required = ["script"]

    return {
        "type": "function",
        "function": {
            "name": "execute_browser_script",
            "description": tool_description,
            "parameters": {
                "type": "object",
                "properties": tool_arguments,
                "required": tool_required,
            },
        },
    }


def get_browser_execute_script_tool_handler(
    browser_service: BrowserAutomationService,
) -> Callable:
    async def handle_execute_browser_script(**params) -> str:
        script = params.get("script", "")
        await_promise = params.get("await_promise", True)

        if not script or not script.strip():
            raise RuntimeError("No script provided for execution.")

        target_id = params.get("target_id")
        result = browser_service.execute_script(
            script, await_promise, target_id=target_id
        )

        if result.get("success", False):
            result_type = result.get("resultType", "unknown")
            result_value = result.get("result")
            import json

            if isinstance(result_value, (dict, list)):
                formatted = json.dumps(
                    result_value, separators=(",", ":"), ensure_ascii=False
                )
            else:
                formatted = (
                    str(result_value) if result_value is not None else "undefined"
                )
            formatted = _truncate_text(formatted, SCRIPT_RESULT_MAX_CHARS)
            return (
                f"script_ok type={result_type}\n{formatted}"
                f"{_target_suffix(browser_service, target_id)}"
            )
        else:
            error = result.get("error", "Unknown error")
            stack = result.get("stack", "")
            msg = f"Script execution failed: {error}"
            if stack:
                msg += f"\nStack:\n{stack}"
            raise RuntimeError(msg)

    return handle_execute_browser_script


def get_browser_view_console_log_tool_definition() -> dict[str, Any]:
    tool_description = (
        "View browser console/runtime log entries captured through CDP. "
        "Use this for testing and diagnosing live page behavior, including console.log/warn/error output, JavaScript exceptions, and network errors."
    )
    tool_arguments = {
        "limit": {
            "type": "integer",
            "description": "Maximum number of log entries to return. Defaults to 50.",
            "default": 50,
        },
        "levels": {
            "type": "array",
            "items": {
                "type": "string",
                "enum": ["error", "warn", "info", "log", "debug"],
            },
            "description": "Filter by log levels. If omitted, all levels are returned.",
        },
        "since_last_read": {
            "type": "boolean",
            "description": "If true, return only entries since last read. Defaults to true.",
            "default": True,
        },
        "target_id": _target_id_argument(),
    }
    tool_required: list = []

    return {
        "type": "function",
        "function": {
            "name": "view_browser_console_log",
            "description": tool_description,
            "parameters": {
                "type": "object",
                "properties": tool_arguments,
                "required": tool_required,
            },
        },
    }


def get_browser_view_console_log_tool_handler(
    browser_service: BrowserAutomationService,
) -> Callable:
    async def handle_view_browser_console_log(**params) -> str:
        limit = params.get("limit", 50)
        levels = params.get("levels", None)
        since_last_read = params.get("since_last_read", True)

        target_id = params.get("target_id")
        result = browser_service.get_console_logs(
            limit=limit,
            levels=levels,
            since_last_read=since_last_read,
            target_id=target_id,
        )

        if not result.get("success"):
            raise RuntimeError(result.get("error", "Failed to retrieve console logs"))

        logs = result.get("logs", [])
        count = result.get("count", 0)

        if count == 0:
            mode = "since last read" if since_last_read else "in buffer"
            return (
                f"No browser console log entries {mode}."
                f"{_target_suffix(browser_service, target_id)}"
            )

        lines = [f"Showing {count} browser console log entries:"]
        for entry in logs:
            ts = entry.get("timestamp", "")
            level = entry.get("level", "LOG")
            source = entry.get("source", "")
            url = entry.get("url", "")
            line_num = entry.get("lineNumber")
            text = entry.get("text", "")

            location = url
            if location and line_num is not None:
                location = f"{url}:{line_num}"

            parts = [f"[{ts}]", level, source]
            if location:
                parts.append(location)
            parts.append(text)
            lines.append(" ".join(parts))

        return "\n".join(lines) + _target_suffix(browser_service, target_id)

    return handle_view_browser_console_log


def get_browser_element_xpath_tool_definition() -> dict[str, Any]:
    tool_description = (
        "Get the XPath value for a browser element by its UUID. "
        "Use this for DOM metadata, selector inspection, or debugging on the live rendered page. UUIDs are obtained from get_browser_content or get_browser_elements_by_text."
    )
    tool_arguments = {
        "element_uuid": {
            "type": "string",
            "description": "UUID identifier of the element.",
        },
        "target_id": _target_id_argument(),
    }
    tool_required = ["element_uuid"]

    return {
        "type": "function",
        "function": {
            "name": "get_browser_element_xpath",
            "description": tool_description,
            "parameters": {
                "type": "object",
                "properties": tool_arguments,
                "required": tool_required,
            },
        },
    }


def get_browser_element_xpath_tool_handler(
    browser_service: BrowserAutomationService,
) -> Callable:
    async def handle_get_browser_element_xpath(**params) -> str:
        element_uuid = params.get("element_uuid", "")
        if not element_uuid:
            raise RuntimeError("No element_uuid provided.")

        target_id = params.get("target_id")
        result = browser_service.lookup_element_xpath(element_uuid, target_id=target_id)
        if not result.get("success"):
            raise RuntimeError(result.get("error", "Element UUID was not found."))

        return (
            f"UUID: {element_uuid}\nXPath: {result['xpath']}"
            f"{_target_suffix(browser_service, target_id)}"
        )

    return handle_get_browser_element_xpath


def get_browser_list_targets_tool_definition() -> dict[str, Any]:
    return {
        "type": "function",
        "function": {
            "name": "list_browser_targets",
            "description": (
                "List browser pages AgentCrew can connect to. Does not launch Chrome or create a page. "
                "Returns only pages AgentCrew created or adopted and popups whose opener or parent chain proves ownership. "
                "Empty before the first browser use. Unrelated existing tabs are omitted."
            ),
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    }


def get_browser_list_targets_tool_handler(
    browser_service: BrowserAutomationService,
) -> Callable:
    async def handle_list_browser_targets(**params) -> str:
        result = browser_service.list_targets()
        if not result.get("success", False):
            raise RuntimeError(result.get("error", "Could not list browser targets."))
        targets = result.get("targets", [])
        discovery = result.get("popup_discovery", "unavailable")
        if not targets:
            return f"No AgentCrew browser targets.\npopup_discovery={discovery}"
        lines = [f"Browser targets ({len(targets)}). popup_discovery={discovery}"]
        for target in targets:
            lines.append(
                "target_id={target_id} active={active} connected={connected} "
                "opener_id={opener_id} title={title} url={url}".format(
                    target_id=target.get("target_id"),
                    active=target.get("active"),
                    connected=target.get("connected"),
                    opener_id=target.get("opener_id"),
                    title=target.get("title") or "",
                    url=target.get("url") or "",
                )
            )
        return "\n".join(lines)

    return handle_list_browser_targets


def get_browser_open_target_tool_definition() -> dict[str, Any]:
    return {
        "type": "function",
        "function": {
            "name": "open_browser_target",
            "description": (
                "Open a new AgentCrew-owned browser page. Does not attach to an existing unrelated tab "
                "and does not control OS windows. Optional url defaults to about:blank. "
                "activate defaults to true and makes the new page the active target."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "url": {
                        "type": "string",
                        "description": "URL to open. Defaults to about:blank.",
                    },
                    "activate": {
                        "type": "boolean",
                        "description": "Make the new page the active target. Defaults to true.",
                        "default": True,
                    },
                },
                "required": [],
            },
        },
    }


def get_browser_open_target_tool_handler(
    browser_service: BrowserAutomationService,
) -> Callable:
    async def handle_open_browser_target(**params) -> str:
        result = browser_service.open_target(
            url=params.get("url"),
            activate=params.get("activate", True),
        )
        if not result.get("success", False):
            raise RuntimeError(result.get("error", "Could not open a browser target."))
        return (
            f"Opened browser target\ntarget_id={result.get('target_id')}\n"
            f"active={result.get('active')}"
        )

    return handle_open_browser_target


def get_browser_connect_target_tool_definition() -> dict[str, Any]:
    return {
        "type": "function",
        "function": {
            "name": "connect_browser_target",
            "description": (
                "Connect an AgentCrew-owned page or a proved popup and make it the active target. "
                "Does not navigate. Refuses unknown or unrelated target ids."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "target_id": {
                        "type": "string",
                        "description": "Page target id returned by list_browser_targets or open_browser_target.",
                    }
                },
                "required": ["target_id"],
            },
        },
    }


def get_browser_connect_target_tool_handler(
    browser_service: BrowserAutomationService,
) -> Callable:
    async def handle_connect_browser_target(**params) -> str:
        target_id = params.get("target_id")
        if not target_id:
            raise RuntimeError("No target_id provided.")
        result = browser_service.connect_target(target_id)
        if not result.get("success", False):
            raise RuntimeError(result.get("error", "Could not connect browser target."))
        return f"Connected browser target\ntarget_id={result.get('target_id')}"

    return handle_connect_browser_target


def get_browser_close_target_tool_definition() -> dict[str, Any]:
    return {
        "type": "function",
        "function": {
            "name": "close_browser_target",
            "description": (
                "Close one AgentCrew-owned page or a proved popup. "
                "Refuses unrelated target ids. Does not close the browser or other tabs."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "target_id": {
                        "type": "string",
                        "description": "Page target id to close.",
                    }
                },
                "required": ["target_id"],
            },
        },
    }


def get_browser_close_target_tool_handler(
    browser_service: BrowserAutomationService,
) -> Callable:
    async def handle_close_browser_target(**params) -> str:
        target_id = params.get("target_id")
        if not target_id:
            raise RuntimeError("No target_id provided.")
        result = browser_service.close_target(target_id)
        if not result.get("success", False):
            raise RuntimeError(result.get("error", "Could not close browser target."))
        return f"Closed browser target\ntarget_id={result.get('target_id')}"

    return handle_close_browser_target


def get_browser_visual_context_tool_definition() -> dict[str, Any]:
    tool_description = (
        "Capture a clean annotated screenshot of a painted browser surface such as "
        "a canvas, WebGL view, or spreadsheet grid. Returns frame_id and an image "
        "whose only legal coordinates are integers 0-1000 or grid cells R1C1 through "
        "R10C10. Optional x, y, width, and height zoom into a region of the current "
        "CSS viewport, also in 0-1000 units. Do not use this for normal DOM controls."
    )
    tool_arguments = {
        "x": {
            "type": "number",
            "description": "Optional zoom left edge, 0-1000 of the CSS viewport.",
        },
        "y": {
            "type": "number",
            "description": "Optional zoom top edge, 0-1000 of the CSS viewport.",
        },
        "width": {
            "type": "number",
            "description": "Optional zoom width, 0-1000 of the CSS viewport.",
        },
        "height": {
            "type": "number",
            "description": "Optional zoom height, 0-1000 of the CSS viewport.",
        },
        "target_id": _target_id_argument(),
    }
    return {
        "type": "function",
        "function": {
            "name": "get_browser_visual_context",
            "description": tool_description,
            "parameters": {
                "type": "object",
                "properties": tool_arguments,
                "required": [],
            },
        },
    }


def get_browser_visual_context_tool_handler(
    browser_service: BrowserAutomationService,
) -> Callable:
    async def handle_browser_visual_context(**params) -> list[dict[str, Any]]:
        target_id = params.get("target_id")
        result = browser_service.get_visual_context(
            target_id=target_id,
            x=params.get("x"),
            y=params.get("y"),
            width=params.get("width"),
            height=params.get("height"),
        )
        if not result.get("success"):
            raise RuntimeError(
                f"Visual context failed: {result.get('error', 'unknown error')}"
            )
        text = (
            f"[UNIQUE]{result.get('text', '')}[/UNIQUE]"
            f"{_target_suffix(browser_service, target_id)}"
        )
        tool_result: list[dict[str, Any]] = [{"type": "text", "text": text}]
        screenshot = result.get("screenshot")
        if isinstance(screenshot, dict):
            tool_result.append(screenshot)
        return tool_result

    return handle_browser_visual_context


def get_browser_visual_action_tool_definition() -> dict[str, Any]:
    tool_description = (
        "Act on a painted browser surface using the latest visual frame. "
        "Requires frame_id from get_browser_visual_context. Point with x and y "
        "from 0 to 1000, or grid_cell such as R4C7. Do not send CSS pixels. "
        "Actions: click, double_click, right_click, hover, drag, scroll, type_text. "
        "drag also needs to_x/to_y or to_grid_cell. scroll uses delta_x and delta_y "
        "in CSS pixels, defaulting delta_y to -240. type_text types into the focused "
        "surface and clicks first when a point is provided. A confirmation image is "
        "evidence only and is not a new frame."
    )
    tool_arguments = {
        "action": {
            "type": "string",
            "enum": [
                "click",
                "double_click",
                "right_click",
                "hover",
                "drag",
                "scroll",
                "type_text",
            ],
            "description": "Visual action to perform.",
        },
        "frame_id": {
            "type": "string",
            "description": "frame_id from the latest get_browser_visual_context for this target.",
        },
        "x": {
            "type": "number",
            "description": "Normalized x from 0 to 1000. Use with y, or use grid_cell instead.",
        },
        "y": {
            "type": "number",
            "description": "Normalized y from 0 to 1000. Use with x, or use grid_cell instead.",
        },
        "grid_cell": {
            "type": "string",
            "description": "Grid cell from R1C1 through R10C10. Do not combine with x and y.",
        },
        "to_x": {
            "type": "number",
            "description": "Drag end x, 0-1000. Required for drag when to_grid_cell is omitted.",
        },
        "to_y": {
            "type": "number",
            "description": "Drag end y, 0-1000. Required for drag when to_grid_cell is omitted.",
        },
        "to_grid_cell": {
            "type": "string",
            "description": "Drag end grid cell from R1C1 through R10C10.",
        },
        "delta_x": {
            "type": "number",
            "description": "Horizontal wheel delta in CSS pixels. Used only by scroll.",
        },
        "delta_y": {
            "type": "number",
            "description": "Vertical wheel delta in CSS pixels. Used only by scroll. Defaults to -240.",
        },
        "text": {
            "type": "string",
            "description": "Text to type. Required for type_text.",
        },
        "target_id": _target_id_argument(),
    }
    return {
        "type": "function",
        "function": {
            "name": "perform_browser_visual_action",
            "description": tool_description,
            "parameters": {
                "type": "object",
                "properties": tool_arguments,
                "required": ["action", "frame_id"],
            },
        },
    }


def get_browser_visual_action_tool_handler(
    browser_service: BrowserAutomationService,
) -> Callable:
    async def handle_browser_visual_action(**params) -> list[dict[str, Any]]:
        action = params.get("action")
        frame_id = params.get("frame_id")
        target_id = params.get("target_id")
        if not action:
            raise RuntimeError("No action provided for browser visual action.")
        if not frame_id:
            raise RuntimeError("No frame_id provided for browser visual action.")
        result = browser_service.perform_visual_action(
            action=str(action),
            frame_id=str(frame_id),
            target_id=target_id,
            x=params.get("x"),
            y=params.get("y"),
            grid_cell=params.get("grid_cell"),
            to_x=params.get("to_x"),
            to_y=params.get("to_y"),
            to_grid_cell=params.get("to_grid_cell"),
            delta_x=params.get("delta_x"),
            delta_y=params.get("delta_y"),
            text=params.get("text"),
        )
        if not result.get("success"):
            raise RuntimeError(
                f"Visual action failed: {result.get('error', 'unknown error')}\n"
                f"action={action} frame_id={frame_id}"
            )
        text = f"{result.get('text', 'Success')}{_target_suffix(browser_service, target_id)}"
        tool_result: list[dict[str, Any]] = [{"type": "text", "text": text}]
        confirmation = result.get("confirmation")
        if isinstance(confirmation, dict):
            tool_result.append(confirmation)
        return tool_result

    return handle_browser_visual_action


def get_chain_browser_actions_tool_definition() -> dict[str, Any]:
    tool_description = (
        "Run 1 to 12 known browser steps in one call. Use chain_browser_actions for a "
        "known sequence of 2 or more steps instead of one browser tool call per step. "
        "Use a single browser tool when the next step depends on reading a new page or "
        "a new visual frame. Allowed actions are open_url, wait, click, scroll_to, "
        "input_text, send_key, refresh, visual, and a final get_content or "
        "get_visual_context. Stops on the first failed step. Does not open, close, "
        "connect, or change the active target. Text must match one visible control. "
        "After open_url or refresh, do not reuse earlier element UUIDs. Visual steps "
        "require a frame_id already returned by get_browser_visual_context."
    )
    step_arguments = {
        "action": {
            "type": "string",
            "enum": [
                "open_url",
                "wait",
                "click",
                "scroll_to",
                "input_text",
                "send_key",
                "refresh",
                "visual",
                "get_content",
                "get_visual_context",
            ],
            "description": "Browser step to run.",
        },
        "url": {
            "type": "string",
            "description": "HTTP or HTTPS URL. Required for open_url.",
        },
        "profile": {
            "type": "string",
            "description": "Chrome profile for open_url. Defaults to Default.",
        },
        "ms": {
            "type": "integer",
            "description": "Wait duration in milliseconds, 50-2000. Defaults to 300.",
        },
        "element_uuid": {
            "type": "string",
            "description": "Element UUID. Use this or text, not both.",
        },
        "text": {
            "type": "string",
            "description": "Visible control text, or text for a visual type_text step.",
        },
        "value": {
            "type": "string",
            "description": "Text to input, or the key name for send_key.",
        },
        "modifiers": {
            "type": "array",
            "items": {
                "type": "string",
                "enum": ["ctrl", "alt", "shift", "meta"],
            },
            "description": "Optional send_key modifiers.",
        },
        "visual_action": {
            "type": "string",
            "enum": [
                "click",
                "double_click",
                "right_click",
                "hover",
                "drag",
                "scroll",
                "type_text",
            ],
            "description": "Visual action. Requires frame_id from an earlier visual context.",
        },
        "frame_id": {
            "type": "string",
            "description": "frame_id from an earlier get_browser_visual_context. Required for visual.",
        },
        "x": {"type": "number", "description": "Normalized x, 0-1000."},
        "y": {"type": "number", "description": "Normalized y, 0-1000."},
        "grid_cell": {"type": "string", "description": "Grid cell such as R4C7."},
        "to_x": {"type": "number", "description": "Drag end x, 0-1000."},
        "to_y": {"type": "number", "description": "Drag end y, 0-1000."},
        "to_grid_cell": {"type": "string", "description": "Drag end grid cell."},
        "delta_x": {"type": "number", "description": "Visual scroll horizontal delta."},
        "delta_y": {"type": "number", "description": "Visual scroll vertical delta."},
        "width": {"type": "number", "description": "Optional visual-context zoom width."},
        "height": {"type": "number", "description": "Optional visual-context zoom height."},
        "target_id": _target_id_argument(),
    }
    return {
        "type": "function",
        "function": {
            "name": "chain_browser_actions",
            "description": tool_description,
            "parameters": {
                "type": "object",
                "properties": {
                    "actions": {
                        "type": "array",
                        "minItems": 1,
                        "maxItems": 12,
                        "description": "Ordered browser steps. Observation steps must be last.",
                        "items": {
                            "type": "object",
                            "properties": step_arguments,
                            "required": ["action"],
                        },
                    },
                    "target_id": _target_id_argument(),
                },
                "required": ["actions"],
            },
        },
    }


def get_chain_browser_actions_tool_handler(
    browser_service: BrowserAutomationService,
) -> Callable:
    async def handle_chain_browser_actions(**params):
        from .chain import run_browser_action_chain

        return run_browser_action_chain(
            browser_service,
            params.get("actions"),
            params.get("target_id"),
        )

    return handle_chain_browser_actions


def register(service_instance=None, agent=None):
    """Register browser automation tools with the central registry or directly with an agent."""
    from AgentCrew.modules.tools.registration import register_tool

    register_tool(
        get_browser_list_targets_tool_definition,
        get_browser_list_targets_tool_handler,
        service_instance,
        agent,
    )
    register_tool(
        get_browser_open_target_tool_definition,
        get_browser_open_target_tool_handler,
        service_instance,
        agent,
    )
    register_tool(
        get_browser_connect_target_tool_definition,
        get_browser_connect_target_tool_handler,
        service_instance,
        agent,
    )
    register_tool(
        get_browser_close_target_tool_definition,
        get_browser_close_target_tool_handler,
        service_instance,
        agent,
    )
    register_tool(
        get_browser_navigate_tool_definition,
        get_browser_navigate_tool_handler,
        service_instance,
        agent,
    )
    register_tool(
        get_chain_browser_actions_tool_definition,
        get_chain_browser_actions_tool_handler,
        service_instance,
        agent,
    )
    register_tool(
        get_browser_mouse_action_tool_definition,
        get_browser_mouse_action_tool_handler,
        service_instance,
        agent,
    )
    register_tool(
        get_browser_visual_context_tool_definition,
        get_browser_visual_context_tool_handler,
        service_instance,
        agent,
    )
    register_tool(
        get_browser_visual_action_tool_definition,
        get_browser_visual_action_tool_handler,
        service_instance,
        agent,
    )
    register_tool(
        get_browser_get_content_tool_definition,
        get_browser_get_content_tool_handler,
        service_instance,
        agent,
    )
    register_tool(
        get_browser_keyboard_action_tool_definition,
        get_browser_keyboard_action_tool_handler,
        service_instance,
        agent,
    )
    register_tool(
        get_browser_get_elements_by_text_tool_definition,
        get_browser_get_elements_by_text_tool_handler,
        service_instance,
        agent,
    )
    # register_tool(
    #     get_browser_capture_screenshot_tool_definition,
    #     get_browser_capture_screenshot_tool_handler,
    #     service_instance,
    #     agent,
    # )
    register_tool(
        get_browser_refresh_tool_definition,
        get_browser_refresh_tool_handler,
        service_instance,
        agent,
    )
    register_tool(
        get_browser_execute_script_tool_definition,
        get_browser_execute_script_tool_handler,
        service_instance,
        agent,
    )
    register_tool(
        get_browser_view_console_log_tool_definition,
        get_browser_view_console_log_tool_handler,
        service_instance,
        agent,
    )
    register_tool(
        get_browser_element_xpath_tool_definition,
        get_browser_element_xpath_tool_handler,
        service_instance,
        agent,
    )
