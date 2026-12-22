"""
Web element extraction utilities for browser automation.

Provides functionality to extract clickable elements and page content
for browser automation operations.
"""

import json
import re
from collections.abc import Callable
from html import escape
from html.parser import HTMLParser
from typing import Any

from loguru import logger

from .js_loader import js_loader


def remove_duplicate_lines(content: str) -> str:
    """
    Remove consecutive duplicate lines from content while preserving structure.

    This function:
    1. Splits content into lines
    2. Removes consecutive duplicate lines (keeps first occurrence)
    3. Preserves empty lines and markdown structure
    4. Handles whitespace variations by stripping for comparison

    Args:
        content: The content to deduplicate

    Returns:
        Content with consecutive duplicate lines removed
    """
    if not content:
        return content

    lines = content.split("\n")
    if len(lines) <= 1:
        return content

    deduplicated_lines = []
    previous_line_stripped = None

    for line in lines:
        current_line_stripped = line.strip()
        if not current_line_stripped:
            continue

        if not current_line_stripped or current_line_stripped != previous_line_stripped:
            deduplicated_lines.append(line)
            previous_line_stripped = current_line_stripped

    return "\n".join(deduplicated_lines)


def clean_markdown_images(markdown_content: str) -> str:
    """
    Clean markdown output by:
    1. Replace data: format image URLs with REDACTED
    2. Handle both single and double quotes in image tags
    3. Reduce length of image links (truncate long URLs)
    4. Replace HTML img tags with alt text, or remove if no alt attribute

    Args:
        markdown_content: The markdown content to clean

    Returns:
        Cleaned markdown content
    """
    markdown_img_pattern = r"!?\[([^\]]*)\]\(([^)]+)\)"

    def replace_markdown_img(match):
        alt_text = match.group(1)
        url = match.group(2)

        if url.startswith("data:"):
            return f"![{alt_text}](REDACTED)"

        if len(url) > 50:
            url = url[:50] + "..."

        return f"![{alt_text}]({url})"

    cleaned_content = re.sub(
        markdown_img_pattern, replace_markdown_img, markdown_content
    )

    html_img_pattern = r"<img\s+([^>]*?)/?>"

    def replace_html_img(match):
        attributes = match.group(1)
        alt_match = re.search(r'alt\s*=\s*(["\'])([^"\']*?)\1', attributes)
        alt = alt_match.group(2) if alt_match else ""

        if alt:
            return f"<img alt='({alt})' /> "
        return ""

    cleaned_content = re.sub(html_img_pattern, replace_html_img, cleaned_content)

    return cleaned_content


def filter_hidden_elements(html_content: str) -> str:
    """Remove hidden content and sensitive attributes, failing closed on parse errors."""

    class HiddenElementFilter(HTMLParser):
        void_tags = frozenset(
            {
                "area",
                "base",
                "br",
                "col",
                "embed",
                "hr",
                "img",
                "input",
                "link",
                "meta",
                "param",
                "source",
                "track",
                "wbr",
            }
        )

        def __init__(self):
            super().__init__()
            self.filtered_html: list[str] = []
            self.hidden_stack: list[str] = []

        def handle_starttag(self, tag, attrs):
            if self.hidden_stack:
                if tag not in self.void_tags:
                    self.hidden_stack.append(tag)
                return

            attr_dict = dict(attrs)
            style = re.sub(r"\s+", "", (attr_dict.get("style") or "").lower())
            hidden = (
                tag in {"script", "style", "svg", "noscript", "template"}
                or "hidden" in attr_dict
                or (attr_dict.get("aria-hidden") or "").lower() == "true"
                or any(
                    value in style
                    for value in (
                        "display:none",
                        "display=none",
                        "visibility:hidden",
                    )
                )
                or (
                    tag == "input" and (attr_dict.get("type") or "").lower() == "hidden"
                )
            )
            if hidden:
                if tag not in self.void_tags:
                    self.hidden_stack.append(tag)
                return

            if tag == "input" and any(
                key == "type" and (value or "").strip().lower() == "password"
                for key, value in attrs
            ):
                attrs = [("type", "password")]
            else:
                attrs = [
                    (key, value)
                    for key, value in attrs
                    if not key.startswith(("on", "data-"))
                    and key not in {"srcdoc", "nonce"}
                ]
            attributes = " ".join(
                key if value is None else f'{key}="{escape(value, quote=True)}"'
                for key, value in attrs
            )
            self.filtered_html.append(
                f"<{tag}{' ' + attributes if attributes else ''}>"
            )

        def handle_startendtag(self, tag, attrs):
            self.handle_starttag(tag, attrs)
            if tag not in self.void_tags:
                self.handle_endtag(tag)

        def handle_endtag(self, tag):
            if self.hidden_stack:
                if tag in self.hidden_stack:
                    index = (
                        len(self.hidden_stack) - 1 - self.hidden_stack[::-1].index(tag)
                    )
                    del self.hidden_stack[index:]
            elif tag not in self.void_tags:
                self.filtered_html.append(f"</{tag}>")

        def handle_data(self, data):
            if not self.hidden_stack:
                self.filtered_html.append(escape(data, quote=False))

    try:
        parser = HiddenElementFilter()
        parser.feed(html_content)
        if parser.rawdata.strip():
            raise ValueError("Incomplete HTML")
        parser.close()
        return "".join(parser.filtered_html)
    except Exception:
        logger.warning("Could not filter page HTML safely.")
        return ""


def _extract_runtime_value(result: Any) -> Any:
    """Read only the matched command response, never incidental CDP events."""
    response = result[0] if isinstance(result, tuple) and result else result
    if not isinstance(response, dict) or "error" in response:
        raise RuntimeError("Could not extract browser observation.")
    payload = response.get("result")
    if not isinstance(payload, dict) or "exceptionDetails" in payload:
        raise RuntimeError("Could not extract browser observation.")
    remote_object = payload.get("result", payload)
    if not isinstance(remote_object, dict) or "value" not in remote_object:
        raise RuntimeError("Could not extract browser observation.")
    return remote_object["value"]


def _is_password_element(element: dict[str, Any]) -> bool:
    return (
        any(
            str(element.get(key, "")).strip().lower() == "password"
            for key in ("type", "inputType")
        )
        or element.get("isPassword") is True
    )


def _evaluate_elements(chrome_interface, js_code: str) -> list[dict[str, Any]]:
    result = chrome_interface.Runtime.evaluate(expression=js_code, returnByValue=True)
    elements = _extract_runtime_value(result)
    if not isinstance(elements, list) or any(
        not isinstance(row, dict) for row in elements
    ):
        raise RuntimeError("Could not extract browser observation.")
    return [
        {
            "xpath": row.get("xpath", ""),
            "type": "password",
            "description": "Password",
            "name": "",
            "value": "[REDACTED]",
            "required": bool(row.get("required")),
            "disabled": bool(row.get("disabled")),
        }
        if _is_password_element(row)
        else row
        for row in elements
    ]


def _without_password_matches_js(expression: str) -> str:
    return f"""(() => {{
      const elements = {expression};
      return elements.filter((item) => {{
        if (String(item.type || item.inputType || '').toLowerCase() === 'password' || item.isPassword) return false;
        if (!item.xpath) return false;
        const node = document.evaluate(item.xpath, document, null, XPathResult.FIRST_ORDERED_NODE_TYPE, null).singleNodeValue;
        return node && !(node.tagName.toLowerCase() === 'input' && node.type === 'password');
      }});
    }})()"""


def _table_cell(value: Any) -> str:
    return " ".join(str(value or "").split()).replace("|", "\\|")


def _checked_state(element: dict[str, Any]) -> str:
    return ("yes" if element["checked"] else "no") if "checked" in element else ""


def extract_visible_text(interface) -> str:
    """Return rendered body text without form-value reads or page mutation."""
    try:
        js_code = js_loader.load_js_file("extract_visible_text.js")
        result = interface.Runtime.evaluate(expression=js_code, returnByValue=True)
        text = _extract_runtime_value(result)
        if not isinstance(text, str):
            raise TypeError("Invalid rendered text")
        return text
    except Exception:
        logger.warning("Could not extract visible page text.")
        raise RuntimeError("Could not extract visible page text.") from None


def extract_clickable_elements(
    chrome_interface,
    resolve_uuid: Callable[[str], str],
    *,
    rows: list[dict[str, Any]] | None = None,
) -> tuple[str, set[str]]:
    """
    Extract all clickable elements from the current webpage in a concise format.

    Args:
        chrome_interface: ChromeInterface object with enabled DOM
        resolve_uuid: Callable that returns a stable UUID for a given XPath

    Returns:
        Tuple of markdown output and the set of active XPaths
    """
    try:
        js_code = js_loader.get_extract_clickable_elements_js()
        elements_data = (
            rows if rows is not None else _evaluate_elements(chrome_interface, js_code)
        )

        if not elements_data:
            return (
                "\n\n## Clickable Elements\n\nNo clickable elements found on this page.\n",
                set(),
            )

        markdown_output = []
        active_xpaths: set[str] = set()
        markdown_output.append(
            "\n\n## Clickable Elements\nUse perform_browser_mouse_action with action=click and UUID. "
            "Use action=set_checked and checked=true/false for checkboxes; "
            "use perform_browser_keyboard_action with action=select_option and a native value for selects.\n"
        )
        markdown_output.append("| UUID | Type | Text/Alt | Checked |\n")
        markdown_output.append("|------|------|----------|---------|\n")

        for element in elements_data:
            xpath = element.get("xpath", "")
            if not xpath or _is_password_element(element):
                continue

            active_xpaths.add(xpath)
            text = _table_cell(element.get("text", ""))
            element_type = _table_cell(element.get("type", ""))
            element_uuid = resolve_uuid(xpath)
            checked = _checked_state(element)
            markdown_output.append(
                f"| `{element_uuid}` | {element_type} | {text} | {checked} |\n"
            )

        return "".join(markdown_output), active_xpaths

    except Exception:
        logger.error("Error extracting clickable elements.")
        return (
            "\n\n## Clickable Elements\n\nError extracting clickable elements.\n",
            set(),
        )


def extract_elements_by_text(
    chrome_interface,
    resolve_uuid: Callable[[str], str],
    text: str,
    *,
    rows: list[dict[str, Any]] | None = None,
) -> tuple[str, int]:
    """Extract elements containing specified text using XPath."""
    try:
        js_code = js_loader.load_js_file("extract_elements_by_text.js")
        js_code += "\n" + _without_password_matches_js(
            f"extractElementsByText({json.dumps(text)})"
        )
        elements_data = [
            element
            for element in (
                rows
                if rows is not None
                else _evaluate_elements(chrome_interface, js_code)
            )
            if not _is_password_element(element)
        ]

        if not elements_data:
            return (
                "\n\n## Elements Containing Text\n\nNo elements found.\n",
                0,
            )

        markdown_output = [
            "\n\n## Elements Containing Text\n",
            "| UUID | Tag | Text | Class | ID |\n",
            "|------|-----|------|-------|----|\n",
        ]
        elements_found = 0

        for element in elements_data:
            xpath = element.get("xpath", "")
            if not xpath:
                continue

            element_uuid = resolve_uuid(xpath)
            tag_name = _table_cell(element.get("tagName", ""))
            element_text = _table_cell(element.get("text", ""))[:50]
            class_name = _table_cell(element.get("className", ""))[:30]
            element_id = _table_cell(element.get("id", ""))[:20]

            if len(element.get("text", "")) > 50:
                element_text += "..."
            if len(element.get("className", "")) > 30:
                class_name += "..."
            if len(element.get("id", "")) > 20:
                element_id += "..."

            markdown_output.append(
                f"| `{element_uuid}` | {tag_name} | {element_text} | {class_name} | {element_id} |\n"
            )
            elements_found += 1

        return "".join(markdown_output), elements_found

    except Exception:
        logger.error("Error extracting elements by text.")
        return (
            "\n\n## Elements Containing Text\n\nError extracting elements by text.\n",
            0,
        )


def extract_input_elements(
    chrome_interface,
    resolve_uuid: Callable[[str], str],
    *,
    rows: list[dict[str, Any]] | None = None,
) -> tuple[str, set[str]]:
    """
    Extract all input elements from the current webpage in a concise format.

    Args:
        chrome_interface: ChromeInterface object with enabled DOM
        resolve_uuid: Callable that returns a stable UUID for a given XPath

    Returns:
        Tuple of markdown output and the set of active XPaths
    """
    try:
        js_code = js_loader.get_extract_input_elements_js()
        elements_data = (
            rows if rows is not None else _evaluate_elements(chrome_interface, js_code)
        )

        if not elements_data:
            return (
                "\n\n## Input Elements\n\nNo input elements found on this page.\n",
                set(),
            )

        markdown_output = []
        active_xpaths: set[str] = set()
        markdown_output.append(
            "\n\n## Input Elements\nUse perform_browser_keyboard_action with action=input_text, UUID and value; "
            "use action=select_option with a native value for selects. "
            "Use perform_browser_mouse_action with action=set_checked, UUID and checked=true/false for checkboxes.\n"
        )
        markdown_output.append(
            "| UUID | Type | Description | Required | Disabled | Name | Value | Checked |\n"
        )
        markdown_output.append(
            "|------|------|-------------|----------|----------|------|-------|---------|\n"
        )

        for element in elements_data:
            xpath = element.get("xpath", "")
            if not xpath:
                continue

            active_xpaths.add(xpath)
            password = _is_password_element(element)
            element_type = (
                "password" if password else _table_cell(element.get("type", ""))
            )
            description = (
                "Password" if password else _table_cell(element.get("description", ""))
            )
            required = "yes" if element.get("required", False) else "no"
            disabled = "yes" if element.get("disabled", False) else "no"
            name = "" if password else _table_cell(element.get("name", ""))
            value = "[REDACTED]" if password else _table_cell(element.get("value", ""))
            checked = "" if password else _checked_state(element)
            element_uuid = resolve_uuid(xpath)
            description = description or "_no description_"
            if not password and element.get("type") == "select":
                options = []
                for option in element.get("options", []):
                    native_value = _table_cell(option.get("value", ""))
                    label = _table_cell(option.get("label", ""))
                    options.append(
                        f"{native_value} ({label})"
                        if label and label != native_value
                        else native_value
                    )
                if options:
                    description += ". Available values: " + ", ".join(options)

            if len(value) > 30:
                value = value[:27] + "..."

            markdown_output.append(
                f"| `{element_uuid}` | {element_type} | {description} | {required} | {disabled} | {name} | {value} | {checked} |\n"
            )

        return "".join(markdown_output), active_xpaths

    except Exception:
        logger.error("Error extracting input elements.")
        return (
            "\n\n## Input Elements\n\nError extracting input elements.\n",
            set(),
        )


def extract_scrollable_elements(
    chrome_interface,
    resolve_uuid: Callable[[str], str],
    *,
    rows: list[dict[str, Any]] | None = None,
) -> tuple[str, set[str]]:
    """
    Extract all scrollable elements from the current webpage.

    Args:
        chrome_interface: ChromeInterface object with enabled DOM
        resolve_uuid: Callable that returns a stable UUID for a given XPath

    Returns:
        Tuple of markdown output and the set of active XPaths
    """
    try:
        js_code = _without_password_matches_js(
            js_loader.get_extract_scrollable_elements_js()
        )
        elements_data = [
            element
            for element in (
                rows
                if rows is not None
                else _evaluate_elements(chrome_interface, js_code)
            )
            if not _is_password_element(element)
        ]

        if not elements_data:
            return (
                "\n\n## Scrollable Elements\n\nNo scrollable elements found on this page.\n",
                set(),
            )

        markdown_output = []
        active_xpaths: set[str] = set()
        markdown_output.append(
            "\n\n## Scrollable Elements\nUse perform_browser_mouse_action with action=scroll, direction and optional UUID; "
            "use action=scroll_to with UUID to reveal an element.\n"
        )
        markdown_output.append("| UUID | Tag | Scroll Direction | Description |\n")
        markdown_output.append("|------|-----|------------------|-------------|\n")

        for element in elements_data:
            xpath = element.get("xpath", "")
            if not xpath:
                continue

            active_xpaths.add(xpath)
            tag_name = _table_cell(element.get("tagName", ""))
            scroll_directions = _table_cell(element.get("scrollDirections", ""))
            description = _table_cell(element.get("description", ""))
            element_uuid = resolve_uuid(xpath)

            description = description or "_no description_"

            markdown_output.append(
                f"| `{element_uuid}` | {tag_name} | {scroll_directions} | {description} |\n"
            )

        return "".join(markdown_output), active_xpaths

    except Exception:
        logger.error("Error extracting scrollable elements.")
        return (
            "\n\n## Scrollable Elements\n\nError extracting scrollable elements.\n",
            set(),
        )


def legacy_semantic_rows(rows: list[dict[str, Any]], kind: str) -> list[dict[str, Any]]:
    """Adapt value-free discovery rows to the established full-mode tables."""
    result = []
    for row in rows:
        if kind not in row.get("kinds", []):
            continue
        label = (
            row.get("name")
            or row.get("label")
            or row.get("placeholder")
            or row.get("text", "")
        )
        context = row.get("context", "")
        description = f"{label} — {context}" if context else label
        result.append(
            {
                **row,
                "xpath": row["mapping_path"],
                "text": description,
                "description": description,
                "scrollDirections": "vertical/horizontal",
            }
        )
    return result
