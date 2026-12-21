"""Offline real-library checks for the browser HTML-to-Markdown boundary."""

import asyncio
import socket
import subprocess
from dataclasses import replace
from importlib.metadata import version
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from html_to_markdown import ConversionOptions, ConversionResult, convert

from AgentCrew.modules.browser_automation import service as browser
from AgentCrew.modules.browser_automation.tool import (
    get_browser_get_content_tool_handler,
)


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    guards = []
    for owner, attribute in (
        (socket.socket, "connect"),
        (socket, "create_connection"),
        (subprocess, "Popen"),
        (browser, "ChromeManager"),
        (browser.PyChromeDevTools, "ChromeInterface"),
    ):
        guard = Mock(side_effect=AssertionError("External operation forbidden"))
        monkeypatch.setattr(owner, attribute, guard)
        guards.append(guard)
    yield
    for guard in guards:
        guard.assert_not_called()


@pytest.fixture
def page(monkeypatch):
    instance = browser.BrowserAutomationService(cdp_url="http://offline.invalid")
    instance._cdp_url = None
    instance._is_initialized = True
    instance.cleanup = Mock()
    instance._ensure_chrome_running = Mock()
    instance._painted_surfaces = Mock(return_value=[])
    monkeypatch.setattr(
        browser.JavaScriptExecutor,
        "filter_hidden_elements",
        Mock(return_value={"success": False}),
    )
    real_convert = Mock(wraps=convert)
    monkeypatch.setattr(browser, "convert", real_convert)

    def render(html, *, clickable=(), inputs=(), scrollable=()):
        values = iter((list(clickable), list(inputs), list(scrollable)))

        def evaluate(*, expression, **kwargs):
            value = (
                "https://example.invalid/offline"
                if expression == "window.location.href"
                else next(values)
            )
            matched = {"id": 7, "result": {"result": {"value": value}}}
            return matched, [{"method": "Page.frameNavigated", "params": {}}, matched]

        instance.chrome_interface = SimpleNamespace(
            DOM=SimpleNamespace(
                getDocument=Mock(
                    return_value=(
                        {
                            "id": 6,
                            "result": {
                                "root": {
                                    "backendNodeId": 42,
                                    "children": [{"nodeName": "HTML", "nodeId": 1}],
                                }
                            },
                        },
                        [],
                    )
                ),
                getOuterHTML=Mock(return_value=({"result": {"outerHTML": html}}, [])),
            ),
            Runtime=SimpleNamespace(evaluate=Mock(side_effect=evaluate)),
        )
        return instance.get_page_content()

    return instance, render, real_convert


def body(result):
    assert result["success"] is True
    assert set(result) == {"success", "content", "url"}
    assert result["url"] == "https://example.invalid/offline"
    assert isinstance(result["content"], str)
    assert "ConversionResult" not in result["content"]
    return result["content"].split("\n\n## Clickable Elements", 1)[0]


def test_real_target_result_and_typed_options(page):
    assert version("html-to-markdown") == "3.24.0"
    assert isinstance(convert("<p>Real result</p>"), ConversionResult)
    _, render, spy = page
    assert body(render("<h1>Title</h1><p>Paragraph.</p>")) == "# Title\nParagraph."
    html, options = spy.call_args.args
    assert html == "<h1>Title</h1><p>Paragraph.</p>"
    assert isinstance(options, ConversionOptions)
    assert options.strip_newlines is True
    assert options.extract_metadata is False
    assert options.preprocessing.enabled is True
    assert options.preprocessing.preset == "minimal"
    assert options.preprocessing.remove_navigation is False
    assert options.preprocessing.remove_forms is False


@pytest.mark.parametrize(
    ("html", "expected"),
    [
        (
            "<h1>Title</h1><h2>Section</h2><p>Paragraph <strong>bold</strong> <em>em</em>.</p>",
            "# Title\n## Section\nParagraph **bold** *em*.",
        ),
        ("<ul><li>A<ul><li>B</li></ul></li><li>C</li></ul>", "- A\n  * B\n- C"),
        ("<ol><li>First</li><li>Second</li></ol>", "1. First\n2. Second"),
        (
            "<blockquote><p>Quoted <code>inline()</code></p></blockquote>",
            "> Quoted `inline()`",
        ),
        ("<p>Café 世界 &amp; tea &#169; &#x1F680;</p>", "Café 世界 & tea © 🚀"),
        ("<p>Unclosed <b>bold", "Unclosed **bold**"),
        (
            "<nav>Navigation</nav><form><label>Name</label><button>Send</button></form>",
            "Navigation\nName Send",
        ),
    ],
    ids=[
        "headings",
        "nested-list",
        "ordered-list",
        "inline-code",
        "unicode",
        "malformed",
        "navigation-form",
    ],
)
def test_browser_text_structures(page, html, expected):
    _, render, _ = page
    assert body(render(html)) == expected


def test_padded_gfm_table_is_not_flattened(page):
    _, render, _ = page
    assert (
        body(
            render(
                "<table><tr><th>Name</th><th>Value</th></tr><tr><td>X</td><td>42</td></tr></table>"
            )
        )
        == "| Name | Value |\n| ---- | ----- |\n| X    | 42    |"
    )


def test_code_fences_and_existing_strip_newlines_policy(page):
    _, render, _ = page
    assert (
        body(
            render(
                '<pre><code class="language-python">if True:\n    print("ok")\n</code></pre>'
            )
        )
        == '```python\nif True:     print("ok") \n```'
    )


def test_links_images_and_existing_cleanup_policy(page):
    _, render, _ = page
    html = (
        '<a href="https://example.invalid/path">Link</a>'
        '<img src="https://example.invalid/image.png" alt="External">'
        '<img src="data:image/png;base64,AAAA" alt="Inline">'
    )
    result = body(render(html))
    assert "![Link](https://example.invalid/path)" in result
    assert "![External](https://example.invalid/image.png)" in result
    assert "![Inline](REDACTED)" in result
    assert "AAAA" not in result
    assert "[Link](https://example.invalid/path)" in convert(html).content


def test_long_image_urls_keep_existing_truncation(page):
    _, render, _ = page
    url = "https://example.invalid/" + "x" * 80 + ".png"
    assert body(render(f'<img src="{url}" alt="Long">')) == f"![Long]({url[:50]}...)"


@pytest.mark.parametrize(
    "hidden",
    [
        '<div style="display: none"><span>Secret</span></div>',
        '<div style="visibility: hidden">Secret</div>',
        '<div aria-hidden="true">Secret</div>',
        "<div hidden>Secret</div>",
        "<script>Secret()</script><style>Secret { color: red }</style><svg><text>Secret</text></svg>",
    ],
)
def test_hidden_and_noisy_content_is_local_and_omitted(page, hidden):
    _, render, _ = page
    assert body(render(f"{hidden}<p>Visible</p>")) == "Visible"


def test_escaped_tag_text_remains_visible_not_markup():
    assert convert("<p>&lt;sub&gt;x&lt;/sub&gt;</p>").content == "\\<sub>x\\</sub>\n"


@pytest.mark.parametrize("html", [" ", "<div></div>", "<script>ignored()</script>"])
def test_empty_conversion_preserves_error_shape(page, html):
    _, render, _ = page
    assert render(html) == {
        "success": False,
        "error": "Could not convert HTML to markdown",
    }


def test_empty_dom_preserves_extraction_error(page):
    _, render, spy = page
    assert render("") == {"success": False, "error": "Could not extract HTML content"}
    spy.assert_not_called()


def test_native_conversion_failure_is_not_stringified(page, monkeypatch):
    _, render, _ = page

    def bounded_convert(html, options):
        return convert(html, replace(options, max_input_size=1))

    bounded = Mock(side_effect=bounded_convert)
    monkeypatch.setattr(browser, "convert", bounded)
    result = render("<p>Too large for the synthetic limit.</p>")
    bounded.assert_called_once()
    assert result == {
        "success": False,
        "error": page[0]._public_browser_error("content extraction", "page extraction"),
    }
    assert "Input size" not in result["error"]
    assert "maximum of 1 bytes" not in result["error"]
    assert "content" not in result


def test_initialization_failure_returns_without_conversion(page):
    instance, render, spy = page
    instance._ensure_chrome_running.side_effect = RuntimeError(
        "Synthetic initialization failure"
    )
    assert render("<p>Content</p>") == {
        "success": False,
        "error": instance._public_browser_error(
            "content extraction", "page extraction"
        ),
    }
    spy.assert_not_called()


def test_ui_sections_stable_ids_and_pruning(page):
    instance, render, _ = page
    fixtures = {
        "clickable": [{"xpath": "/html/body/button", "type": "button", "text": "Send"}],
        "inputs": [
            {
                "xpath": "/html/body/input",
                "type": "text",
                "description": "Name",
                "name": "name",
                "value": "Typed",
            }
        ],
        "scrollable": [
            {
                "xpath": "/html/body/main",
                "tagName": "main",
                "scrollDirections": "vertical",
                "description": "Article",
            }
        ],
    }
    first = render("<p>Content</p>", **fixtures)
    body(first)
    for heading in ("Clickable", "Input", "Scrollable"):
        assert f"## {heading} Elements" in first["content"]
    assert "Send" in first["content"] and "Typed" in first["content"]
    mappings = dict(instance.xpath_to_uuid_mapping)
    assert set(mappings) == {row["xpath"] for rows in fixtures.values() for row in rows}
    for uid in mappings.values():
        assert f"`{uid}`" in first["content"]
    assert render("<p>Content</p>", **fixtures) == first
    assert instance.xpath_to_uuid_mapping == mappings
    render("<p>Content</p>")
    assert instance.xpath_to_uuid_mapping == instance.uuid_to_xpath_mapping == {}


def test_tool_preserves_unique_text_blocks_and_cached_content(page):
    instance, render, _ = page
    result = render("<p>Content</p>")
    instance.get_page_content = Mock(return_value=result)
    instance.capture_screenshot = Mock(
        return_value={"success": False, "error": "Screenshot capture unavailable."}
    )
    output = asyncio.run(get_browser_get_content_tool_handler(instance)())
    assert output == [
        {
            "type": "text",
            "text": (
                f"[UNIQUE]{result['content']}[/UNIQUE]"
                "\nScreenshot unavailable: Screenshot capture unavailable."
            ),
        }
    ]
    assert instance._last_page_content == result["content"]
    instance.capture_screenshot.assert_called_once_with(format="jpeg", quality=70)


def test_tool_conversion_error_remains_runtime_error(page):
    instance, render, _ = page
    result = render("<div></div>")
    instance.get_page_content = Mock(return_value=result)
    instance.capture_screenshot = Mock(return_value={"success": False})
    with pytest.raises(RuntimeError, match="Could not convert HTML to markdown"):
        asyncio.run(get_browser_get_content_tool_handler(instance)())
    assert instance._last_page_content == ""


def test_computed_style_filtered_html_path(page, monkeypatch):
    instance, render, _ = page
    monkeypatch.setattr(
        browser.JavaScriptExecutor,
        "filter_hidden_elements",
        Mock(return_value={"success": True, "html": "<h2>Rendered content</h2>"}),
    )
    assert body(render("<p>Unused DOM fallback</p>")) == "## Rendered content"
    instance.chrome_interface.DOM.getOuterHTML.assert_not_called()
