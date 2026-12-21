"""Offline observation checks using synthetic DOM nodes and matched CDP replies."""

import json
import shutil
import socket
import subprocess
from pathlib import Path
from unittest.mock import Mock

import pytest

from AgentCrew.modules.browser_automation import element_extractor as extractor
from AgentCrew.modules.browser_automation.service import _select_action_target

JS_DIR = Path(extractor.__file__).parent / "js"
SECRET = "fixture-password-do-not-echo"
NODE = shutil.which("node")
DOM = r"""
const vm = require('node:vm');
function node(tag, attributes = {}, text = '') {
  const element = {
    nodeType: 1, tagName: tag.toUpperCase(), type: attributes.type || '',
    id: attributes.id || '', className: '', name: attributes.name || '',
    textContent: text, innerText: text, title: '', value: '', labels: [],
    children: [], childNodes: [], parentElement: null, previousElementSibling: null,
    checked: false, disabled: false, required: false,
    getAttribute(name) { return attributes[name] || null; },
    hasAttribute(name) { return name in attributes; },
    checkVisibility() { return true; },
    getBoundingClientRect() { return { top: 10, bottom: 30, left: 10, right: 110, width: 100, height: 20 }; },
    closest() { return null; },
    querySelectorAll() { return []; },
  };
  return element;
}
function append(parent, ...children) {
  for (const child of children) {
    child.parentElement = parent;
    child.parentNode = parent;
    child.previousElementSibling = parent.children.at(-1) || null;
    parent.children.push(child);
    parent.childNodes.push(child);
  }
}
function forbidden(element, fields) {
  for (const field of fields) Object.defineProperty(element, field, {
    get() { throw new Error('fixture-password-do-not-echo'); },
    set() { throw new Error('Unexpected mutation'); },
  });
}
const html = node('html');
const body = node('body');
append(html, body);
let selected = [];
const context = {
  window: { innerWidth: 1280, innerHeight: 720 },
  document: {
    documentElement: html, body,
    querySelectorAll() { return selected; },
  },
  XPathResult: { FIRST_ORDERED_NODE_TYPE: 9, ANY_TYPE: 0 },
  Node: { TEXT_NODE: 3 },
};
"""


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    for owner, name in ((socket.socket, "connect"), (socket, "create_connection")):
        monkeypatch.setattr(
            owner, name, Mock(side_effect=AssertionError("Offline only"))
        )


def run_js(source, setup="", checks=""):
    if NODE is None:
        pytest.skip("Node is required for synthetic DOM checks")
    program = (
        DOM
        + setup
        + "\nconst result = vm.runInNewContext("
        + json.dumps(source)
        + ", context);\n"
    )
    program += checks + "\nprocess.stdout.write(JSON.stringify(result));\n"
    completed = subprocess.run(
        [NODE, "-"],
        input=program,
        text=True,
        capture_output=True,
        check=True,
        timeout=10,
    )
    return json.loads(completed.stdout)


def response(value):
    return {"id": 7, "result": {"result": {"value": value}}}


def interface(value):
    result = Mock()
    result.Runtime.evaluate.return_value = (
        response(value),
        [
            {"method": "Runtime.consoleAPICalled", "params": {"text": SECRET}},
            response([SECRET]),
        ],
    )
    return result


def uuid(xpath):
    return "uuid-" + xpath.rsplit("/", 1)[-1]


def test_input_js_does_not_read_password_value_or_descriptive_attributes():
    setup = """
const password = node('input', { type: 'password' });
password.getAttribute = () => { throw new Error('fixture-password-do-not-echo'); };
forbidden(password, ['value', 'name', 'id', 'title', 'placeholder', 'textContent']);
append(body, password);
selected = [password];
"""
    rows = run_js((JS_DIR / "extract_input_elements.js").read_text(), setup)
    assert rows == [
        {
            "xpath": "/html[1]/body[1]/input[1]",
            "type": "password",
            "description": "Password",
            "required": False,
            "disabled": False,
            "name": "",
            "value": "[REDACTED]",
        }
    ]
    assert SECRET not in str(rows)


def test_clickable_js_omits_password_before_reading_attributes():
    setup = """
const password = node('input', { type: 'password', tabindex: '0' });
password.getAttribute = () => { throw new Error('fixture-password-do-not-echo'); };
forbidden(password, ['value', 'name', 'id', 'title', 'textContent']);
append(body, password);
selected = [password];
"""
    assert run_js((JS_DIR / "extract_clickable_elements.js").read_text(), setup) == []


CONTROL_SETUP = """
const label = node('label', {}, 'Account tier');
const select = node('select', { name: 'tier' });
select.labels = [label];
select.value = 'pro';
select.options = [
  { value: 'basic', text: 'Basic', label: 'Basic' },
  { value: 'pro', text: 'Professional', label: 'Professional' },
];
select.selectedOptions = [select.options[1]];
const checkbox = node('input', { type: 'checkbox', 'aria-label': 'Keep signed in' });
checkbox.checked = true;
forbidden(checkbox, ['value']);
const radio = node('input', { type: 'radio', 'aria-label': 'Monthly' });
forbidden(radio, ['value']);
append(body, select, checkbox, radio);
selected = [select, checkbox, radio];
"""


def test_native_select_checkbox_and_radio_input_metadata():
    rows = run_js((JS_DIR / "extract_input_elements.js").read_text(), CONTROL_SETUP)
    select, checkbox, radio = rows
    assert select["type"] == "select"
    assert select["description"] == "Account tier"
    assert select["name"] == "tier"
    assert select["options"] == [
        {"value": "basic", "label": "Basic", "disabled": False},
        {"value": "pro", "label": "Professional", "disabled": False},
    ]
    assert select["value"] == "pro (Professional)"
    assert checkbox["type"] == "checkbox" and checkbox["checked"] is True
    assert radio["type"] == "radio" and radio["checked"] is False
    assert checkbox["value"] == radio["value"] == ""


def test_native_control_uuids_match_in_both_tables():
    inputs = run_js((JS_DIR / "extract_input_elements.js").read_text(), CONTROL_SETUP)
    clickables = run_js(
        (JS_DIR / "extract_clickable_elements.js").read_text(), CONTROL_SETUP
    )
    input_table, input_paths = extractor.extract_input_elements(interface(inputs), uuid)
    clickable_table, clickable_paths = extractor.extract_clickable_elements(
        interface(clickables), uuid
    )
    assert input_paths == clickable_paths
    assert "basic (Basic)" in input_table and "pro (Professional)" in input_table
    competing = {
        "xpath": "//other",
        "description": "Account tier details",
        "name": "other",
    }
    resolved = _select_action_target("input", "Account tier", inputs + [competing])
    assert resolved["success"] is True and resolved["element"] is inputs[0]
    for row in inputs:
        assert f"`{uuid(row['xpath'])}`" in input_table
        assert f"`{uuid(row['xpath'])}`" in clickable_table
    assert "| checkbox | Keep signed in | yes |" in clickable_table
    assert "| radio | Monthly | no |" in clickable_table
    assert "perform_browser_keyboard_action" in input_table
    assert "action=select_option" in input_table
    assert "action=set_checked" in clickable_table
    assert _select_action_target("input", "Account tier", inputs)["success"]
    assert _select_action_target("clickable", "Keep signed in", clickables)["success"]


LABEL_SETUP = """
const label = node('label', { for: 'flag' }, 'Receive   summaries');
const control = CONTROL;
label.control = control;
control.labels = [label];
append(body, label, control);
selected = [label, control];
"""
CHECKBOX_LABEL_SETUP = LABEL_SETUP.replace(
    "CONTROL", "node('input', { id: 'flag', type: 'checkbox' })"
)


@pytest.mark.parametrize(
    "control,kind",
    [
        ("node('input', { type: 'checkbox' })", "checkbox"),
        ("node('input', { type: 'radio' })", "radio"),
        ("node('input', { type: 'submit' })", "submit"),
        ("node('select')", "select"),
        ("node('button')", "button"),
    ],
)
@pytest.mark.parametrize("reverse", [False, True])
def test_associated_label_prefers_existing_native_control(control, kind, reverse):
    setup = LABEL_SETUP.replace("CONTROL", control)
    if reverse:
        setup += "selected.reverse();"
    rows = run_js((JS_DIR / "extract_clickable_elements.js").read_text(), setup)
    assert len(rows) == 1
    assert rows[0]["type"] == kind
    assert rows[0]["text"] == "Receive summaries"
    assert "/label[" not in rows[0]["xpath"]
    assert _select_action_target("clickable", "Receive summaries", rows)["success"]


def test_associated_checkbox_retains_input_xpath_and_uuid():
    inputs = run_js(
        (JS_DIR / "extract_input_elements.js").read_text(),
        CHECKBOX_LABEL_SETUP + "selected = [control];",
    )
    clickables = run_js(
        (JS_DIR / "extract_clickable_elements.js").read_text(), CHECKBOX_LABEL_SETUP
    )
    input_table, input_paths = extractor.extract_input_elements(interface(inputs), uuid)
    clickable_table, clickable_paths = extractor.extract_clickable_elements(
        interface(clickables), uuid
    )
    assert input_paths == clickable_paths == {"/html[1]/body[1]/input[1]"}
    control_uuid = uuid(inputs[0]["xpath"])
    assert f"`{control_uuid}`" in input_table
    assert f"`{control_uuid}`" in clickable_table


@pytest.mark.parametrize(
    "change",
    [
        "label.control = null;",
        "label.control = node('input', { type: 'checkbox' });",
        "selected = [label];",
        "control.disabled = true;",
        "control.matches = (selector) => selector === ':disabled';",
        "control.checkVisibility = () => false;",
        "control.checkVisibility = (options) => !options?.opacityProperty;",
        "control.checkVisibility = (options) => !options?.visibilityProperty;",
        "control.getBoundingClientRect = () => ({ top: 900, bottom: 920, left: 10, right: 30, width: 20, height: 20 });",
        "control.getBoundingClientRect = () => ({ top: 10, bottom: 10, left: 10, right: 10, width: 0, height: 0 });",
        "control.getAttribute = (name) => name === 'aria-label' ? 'Other action' : null;",
        "label.getAttribute = (name) => name === 'aria-label' ? 'Other action' : null;",
        "label.innerText = label.textContent = '';",
        "label.onclick = () => {};",
        "label.hasAttribute = (name) => name === 'onclick';",
        "label.hasAttribute = (name) => name === 'role';",
        "label.hasAttribute = (name) => name === 'tabindex';",
        "control.tagName = 'CUSTOM-CONTROL';",
    ],
)
def test_labels_without_equivalent_visible_native_action_are_preserved(change):
    rows = run_js(
        (JS_DIR / "extract_clickable_elements.js").read_text(),
        CHECKBOX_LABEL_SETUP + change,
    )
    assert any(row["type"] == "label" for row in rows)


def test_associated_label_compares_full_names_before_truncating():
    setup = CHECKBOX_LABEL_SETUP + """
label.innerText = label.textContent = 'Shared prefix '.repeat(5) + 'label action';
control.getAttribute = (name) => name === 'aria-label' ? 'Shared prefix '.repeat(5) + 'control action' : null;
"""
    rows = run_js((JS_DIR / "extract_clickable_elements.js").read_text(), setup)
    assert [row["type"] for row in rows] == ["label", "checkbox"]
    assert rows[0]["text"] == rows[1]["text"]
    assert not _select_action_target("clickable", rows[0]["text"], rows)["success"]


def test_distinct_same_name_checkboxes_still_refuse_selection():
    setup = CHECKBOX_LABEL_SETUP + """
const secondLabel = node('label', { for: 'second' }, 'Receive summaries');
const secondControl = node('input', { id: 'second', type: 'checkbox' });
secondLabel.control = secondControl;
secondControl.labels = [secondLabel];
append(body, secondLabel, secondControl);
selected = [label, control, secondLabel, secondControl, control];
"""
    rows = run_js((JS_DIR / "extract_clickable_elements.js").read_text(), setup)
    assert len(rows) == 2
    assert all(row["type"] == "checkbox" for row in rows)
    assert rows[0]["xpath"] != rows[1]["xpath"]
    result = _select_action_target("clickable", "Receive summaries", rows)
    assert result["success"] is False
    assert "Multiple" in result["error"] and "Do not guess" in result["error"]


def test_independent_label_and_same_name_anchors_are_not_deduplicated():
    setup = CHECKBOX_LABEL_SETUP + """
const independent = node('label', { onclick: 'act()' }, 'Receive summaries');
const first = node('a', { href: '/same' }, 'Receive summaries');
const second = node('a', { href: '/same' }, 'Receive summaries');
append(body, independent, first, second);
selected.push(independent, first, second);
"""
    rows = run_js((JS_DIR / "extract_clickable_elements.js").read_text(), setup)
    assert [row["type"] for row in rows] == ["checkbox", "label", "a", "a"]
    assert len({row["xpath"] for row in rows}) == 4
    assert not _select_action_target("clickable", "Receive summaries", rows)["success"]


def test_password_association_preserves_label_without_reading_password_metadata():
    setup = LABEL_SETUP.replace("CONTROL", "node('input', { type: 'password' })")
    setup += """
control.getAttribute = () => { throw new Error('fixture-password-do-not-echo'); };
forbidden(control, ['value', 'name', 'id', 'title', 'textContent']);
"""
    rows = run_js((JS_DIR / "extract_clickable_elements.js").read_text(), setup)
    assert [row["type"] for row in rows] == ["label"]
    assert SECRET not in str(rows)


def test_same_href_anchors_remain_distinct_and_ambiguous():
    setup = """
const first = node('a', { href: '/same', id: 'duplicate' }, 'Open   account');
const second = node('a', { href: '/same', id: 'duplicate' }, 'Open account');
append(body, first, second);
selected = [first, second, first];
"""
    rows = run_js((JS_DIR / "extract_clickable_elements.js").read_text(), setup)
    assert len(rows) == 2
    assert rows[0]["xpath"] != rows[1]["xpath"]
    assert all(row["type"] == "a" and row["text"] == "Open account" for row in rows)
    result = _select_action_target("clickable", "Open account", rows)
    assert result["success"] is False
    assert "Multiple" in result["error"]


def test_clickable_image_alt_and_submit_value_stay_meaningful():
    setup = """
const link = node('a', { href: '/home' });
link.querySelectorAll = () => [node('img', { alt: 'Home' })];
const submit = node('input', { type: 'submit' });
submit.value = 'Save';
append(body, link, submit);
selected = [link, submit];
"""
    rows = run_js((JS_DIR / "extract_clickable_elements.js").read_text(), setup)
    assert [row["text"] for row in rows] == ["Home", "Save"]


@pytest.mark.parametrize(
    "filename", ["extract_input_elements.js", "extract_clickable_elements.js"]
)
def test_hidden_and_offscreen_controls_are_omitted(filename):
    setup = """
const hidden = node('select');
hidden.checkVisibility = () => false;
const offscreen = node('select');
offscreen.getBoundingClientRect = () => ({ top: 900, bottom: 930, left: 10, right: 100, width: 90, height: 30 });
append(body, hidden, offscreen);
selected = [hidden, offscreen];
"""
    assert run_js((JS_DIR / filename).read_text(), setup) == []


def test_python_renderer_defends_against_password_metadata_regressions(monkeypatch):
    rows = [
        {
            "xpath": "//input[1]",
            "type": " PASSWORD ",
            "description": SECRET,
            "name": SECRET,
            "value": SECRET,
            "text": SECRET,
            "checked": True,
        }
    ]
    monkeypatch.setattr(extractor, "_evaluate_elements", Mock(return_value=rows))
    table, active = extractor.extract_input_elements(Mock(), uuid)
    assert SECRET not in table
    assert "Password" in table and "[REDACTED]" in table
    assert active == {"//input[1]"}
    clickable, active = extractor.extract_clickable_elements(Mock(), uuid)
    assert SECRET not in clickable and active == set()
    found, count = extractor.extract_elements_by_text(Mock(), uuid, SECRET)
    assert SECRET not in found and count == 0
    scrollable, active = extractor.extract_scrollable_elements(Mock(), uuid)
    assert SECRET not in scrollable and active == set()


def test_shared_evaluation_sanitizes_passwords_before_resolution():
    row = {
        "xpath": "//input",
        "type": "password",
        "value": SECRET,
        "name": SECRET,
        "description": SECRET,
    }
    rows = extractor._evaluate_elements(interface([row]), "[]")
    assert SECRET not in str(rows)
    assert _select_action_target("input", SECRET, rows)["success"] is False
    assert _select_action_target("input", "Password", rows)["success"] is True


@pytest.mark.parametrize(
    "value",
    [
        [],
        [{"xpath": "//button", "type": "button", "text": "Submit"}],
        "Rendered text",
        "",
    ],
)
def test_matched_cdp_reply_wins_over_incidental_events(value):
    assert (
        extractor._extract_runtime_value(interface(value).Runtime.evaluate.return_value)
        == value
    )
    assert extractor._extract_runtime_value(response(value)) == value


@pytest.mark.parametrize(
    "failure",
    [
        (None, [response(SECRET)]),
        ({"error": {"message": SECRET}}, []),
        ({"result": {"exceptionDetails": {"text": SECRET}}}, []),
        ({"result": {"result": {"description": SECRET}}}, []),
        (None, []),
    ],
)
def test_cdp_failures_never_fall_back_to_events_or_descriptions(failure):
    with pytest.raises(
        RuntimeError, match="Could not extract browser observation"
    ) as error:
        extractor._extract_runtime_value(failure)
    assert SECRET not in str(error.value)


@pytest.mark.parametrize("value", [None, {}, ["invalid row"]])
def test_invalid_element_payload_fails_closed(value):
    table, active = extractor.extract_input_elements(interface(value), uuid)
    assert "Error extracting input elements" in table and active == set()


@pytest.mark.parametrize(
    "function,args",
    [
        (extractor.extract_input_elements, ()),
        (extractor.extract_clickable_elements, ()),
        (extractor.extract_scrollable_elements, ()),
        (extractor.extract_elements_by_text, (SECRET,)),
    ],
)
def test_observation_errors_do_not_echo_exception_or_query(function, args, monkeypatch):
    connection = interface([])
    connection.Runtime.evaluate.side_effect = RuntimeError(SECRET)
    messages = []
    monkeypatch.setattr(extractor.logger, "error", messages.append)
    result, _ = function(connection, uuid, *args)
    assert "Error" in result
    assert SECRET not in result + str(messages)


@pytest.mark.parametrize(
    "attribute",
    [
        "value",
        "name",
        "id",
        "title",
        "placeholder",
        "aria-label",
        "data-secret",
        "onclick",
    ],
)
def test_fallback_password_attributes_are_never_serialized(attribute):
    html = f'<p>Visible</p><INPUT TYPE="PASSWORD" {attribute}="{SECRET}"><p>After</p>'
    result = extractor.filter_hidden_elements(html)
    assert result == '<p>Visible</p><input type="password"><p>After</p>'
    assert SECRET not in result


def test_fallback_handles_entities_duplicate_types_hidden_nesting_and_quotes():
    html = (
        f'<input type="text" type="pass&#119;ord" value="{SECRET}"/>'
        f'<div hidden><span><input value="{SECRET}"></span>{SECRET}</div>'
        f"<script>{SECRET}</script><!--{SECRET}-->"
        f'<p data-secret="{SECRET}" onclick="{SECRET}" title="A &quot; B">A &amp; B</p>'
    )
    result = extractor.filter_hidden_elements(html)
    assert SECRET not in result
    assert '<input type="password">' in result
    assert '<p title="A &quot; B">A &amp; B</p>' in result


@pytest.mark.parametrize(
    "html", [None, f'<input type="password" value="{SECRET}', "<![invalid]>"]
)
def test_fallback_parse_failures_are_closed_and_do_not_log_html(html, monkeypatch):
    messages = []
    monkeypatch.setattr(extractor.logger, "warning", messages.append)
    assert extractor.filter_hidden_elements(html) == ""
    assert messages == ["Could not filter page HTML safely."]


def test_js_html_clone_scrubs_password_and_sensitive_attributes_without_mutation():
    setup = """
const original = { type: 'password', value: 'fixture-password-do-not-echo', 'aria-label': 'fixture-password-do-not-echo', name: 'fixture-password-do-not-echo' };
const clonedAttributes = { ...original };
const safeAttributes = { title: 'Visible', 'data-secret': 'fixture-password-do-not-echo', onclick: 'fixture-password-do-not-echo' };
function cloneElement(tagName, attributes) {
  return {
    tagName,
    get type() { return attributes.type; },
    get attributes() { return Object.keys(attributes).map((name) => ({ name, get value() { throw new Error('Unexpected attribute value read'); } })); },
    removeAttribute(name) { delete attributes[name]; },
    setAttribute(name, value) { attributes[name] = value; },
  };
}
const password = cloneElement('INPUT', clonedAttributes);
forbidden(password, ['value']);
const paragraph = cloneElement('P', safeAttributes);
const cloneDoc = {
  documentElement: { get outerHTML() { return JSON.stringify([clonedAttributes, safeAttributes]); } },
  replaceChild() {},
  querySelectorAll(selector) { return selector === '*' ? [password, paragraph] : []; },
};
html.cloneNode = () => ({});
context.document.implementation = { createHTMLDocument() { return cloneDoc; } };
"""
    source = (
        JS_DIR / "filter_hidden_elements.js"
    ).read_text() + "\nfilterHiddenElements();"
    result = run_js(
        source,
        setup,
        "if (original.value !== 'fixture-password-do-not-echo') throw new Error('Live DOM mutated');",
    )
    assert result["success"] is True
    assert SECRET not in result["html"]
    assert json.loads(result["html"]) == [{"type": "password"}, {"title": "Visible"}]


def test_js_html_filter_errors_have_no_raw_message_or_stack():
    setup = (
        "html.cloneNode = () => { throw new Error('fixture-password-do-not-echo'); };"
    )
    source = (
        JS_DIR / "filter_hidden_elements.js"
    ).read_text() + "\nfilterHiddenElements();"
    assert run_js(source, setup) == {
        "success": False,
        "error": "Could not filter page HTML safely.",
    }


def test_text_match_wrapper_omits_password_even_without_type_metadata():
    source = extractor._without_password_matches_js(
        "[{xpath: '//password', text: 'fixture-password-do-not-echo'}, {xpath: '//safe', text: 'Submit'}]"
    )
    setup = """
context.document.evaluate = (xpath) => ({ singleNodeValue: node('input', { type: xpath === '//password' ? 'password' : 'button' }) });
"""
    assert run_js(source, setup) == [{"xpath": "//safe", "text": "Submit"}]


def test_full_text_search_filters_password_rows_before_cdp_serialization():
    connection = interface([])
    extractor.extract_elements_by_text(connection, uuid, "Open")
    source = connection.Runtime.evaluate.call_args.kwargs["expression"]
    setup = """
const password = node('input', { type: 'password', id: 'password', 'aria-label': 'Open fixture-password-do-not-echo' });
const safe = node('button', { id: 'safe' }, 'Open');
safe.childNodes = [{ nodeType: 3, textContent: 'Open' }];
append(body, password, safe);
forbidden(password, ['value']);
context.document.evaluate = (xpath) => {
  if (xpath.startsWith('//*[')) {
    if (xpath.includes('contains')) {
      const matches = [password, safe];
      return { iterateNext() { return matches.shift() || null; } };
    }
    return { singleNodeValue: xpath.includes('password') ? password : safe };
  }
  throw new Error('Unexpected XPath');
};
"""
    rows = run_js(source, setup)
    assert len(rows) == 1 and rows[0]["text"] == "Open"
    assert SECRET not in str(rows)


def test_full_scroll_extraction_omits_explicit_password_matches():
    connection = interface([])
    extractor.extract_scrollable_elements(connection, uuid)
    source = connection.Runtime.evaluate.call_args.kwargs["expression"]
    setup = """
const password = node('input', { type: 'password', id: 'fixture-password-do-not-echo' });
const safe = node('main', { id: 'safe' }, 'Results panel');
for (const element of [password, safe]) {
  Object.assign(element, { scrollHeight: 500, clientHeight: 50, scrollWidth: 100, clientWidth: 100 });
}
forbidden(password, ['value']);
append(body, password, safe);
selected = [password, safe];
context.window.getComputedStyle = () => ({ overflow: 'auto', overflowX: 'auto', overflowY: 'auto' });
context.document.evaluate = (xpath) => ({ singleNodeValue: xpath.includes('safe') ? safe : password });
"""
    rows = run_js(source, setup)
    assert len(rows) == 1 and rows[0]["description"] == "Results panel"
    assert SECRET not in str(rows)


def test_python_password_defenses_do_not_read_sensitive_fields(monkeypatch):
    class PasswordRow(dict):
        def get(self, key, default=None):
            if key in {
                "value",
                "description",
                "name",
                "text",
                "className",
                "id",
                "options",
            }:
                raise AssertionError(SECRET)
            return super().get(key, default)

    row = PasswordRow(xpath="//input", type="password")
    assert (
        extractor._evaluate_elements(interface([row]), "[]")[0]["value"] == "[REDACTED]"
    )
    monkeypatch.setattr(extractor, "_evaluate_elements", Mock(return_value=[row]))
    rendered, active = extractor.extract_input_elements(Mock(), uuid)
    assert "[REDACTED]" in rendered and active == {"//input"}


def test_visible_text_uses_rendered_text_without_values_or_dom_mutation():
    source = (JS_DIR / "extract_visible_text.js").read_text()
    setup = """
body.innerText = 'Visible heading\\nButton label';
forbidden(body, ['textContent', 'value', 'outerHTML']);
Object.freeze(body);
"""
    assert run_js(source, setup) == "Visible heading\nButton label"
    assert ".value" not in source and "cloneNode" not in source
    connection = interface("Visible heading\nButton label")
    assert extractor.extract_visible_text(connection) == "Visible heading\nButton label"
    connection.Runtime.evaluate.assert_called_once_with(
        expression=source, returnByValue=True
    )


@pytest.mark.parametrize(
    "setup",
    [
        "context.document.body = null;",
        "body.checkVisibility = () => false;",
        "body.innerText = '';",
    ],
)
def test_absent_hidden_or_empty_body_is_valid_empty_text(setup):
    assert run_js((JS_DIR / "extract_visible_text.js").read_text(), setup) == ""
    assert extractor.extract_visible_text(interface("")) == ""


@pytest.mark.parametrize(
    "failure", [RuntimeError(SECRET), response(None), {"error": {"message": SECRET}}]
)
def test_visible_text_failure_raises_fixed_error(failure, monkeypatch):
    connection = Mock()
    if isinstance(failure, Exception):
        connection.Runtime.evaluate.side_effect = failure
    else:
        connection.Runtime.evaluate.return_value = (failure, [response(SECRET)])
    messages = []
    monkeypatch.setattr(extractor.logger, "warning", messages.append)
    with pytest.raises(
        RuntimeError, match=r"^Could not extract visible page text\.$"
    ) as error:
        extractor.extract_visible_text(connection)
    assert error.value.__suppress_context__ is True
    assert SECRET not in str(error.value) + str(messages)


def test_tables_escape_pipes_and_collapse_newlines():
    row = {
        "xpath": "//input",
        "type": "text",
        "description": "User|name\nfield",
        "name": "user",
        "value": "x" * 40,
    }
    table, _ = extractor.extract_input_elements(interface([row]), uuid)
    assert r"User\|name field" in table
    assert "x" * 27 + "..." in table
    assert "browser_input" not in table
    scrollable, _ = extractor.extract_scrollable_elements(
        interface(
            [
                {
                    "xpath": "//main",
                    "tagName": "main",
                    "description": "Panel|body\ntext",
                    "scrollDirections": "vertical",
                }
            ]
        ),
        uuid,
    )
    assert r"Panel\|body text" in scrollable
    assert (
        "perform_browser_mouse_action" in scrollable
        and "browser_scroll" not in scrollable
    )
