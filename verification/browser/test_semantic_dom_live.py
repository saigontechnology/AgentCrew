"""Opt-in, sandboxed Chromium checks using only disposable synthetic pages."""

from __future__ import annotations

import json
import os
import subprocess
import time
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock

import PyChromeDevTools
import pytest
import requests

from AgentCrew.modules.browser_automation import service as browser
from AgentCrew.modules.browser_automation.console_listener import connect_remote_tab


@pytest.fixture(scope="module")
def chromium():
    executable = os.environ.get("AGENTCREW_VERIFY_CHROME")
    if not executable:
        pytest.skip("Set AGENTCREW_VERIFY_CHROME to opt in to live Chromium checks")
    executable = Path(executable).expanduser().resolve()
    if not executable.is_file() or not os.access(executable, os.X_OK):
        pytest.skip(
            "AGENTCREW_VERIFY_CHROME must point to an executable Chromium binary"
        )
    with TemporaryDirectory(prefix="agentcrew-semantic-dom-") as profile:
        process = subprocess.Popen(
            [
                str(executable),
                "--headless=new",
                "--disable-gpu",
                "--disable-dev-shm-usage",
                "--disable-background-networking",
                "--no-first-run",
                "--no-default-browser-check",
                "--remote-debugging-address=127.0.0.1",
                "--remote-debugging-port=0",
                "--window-size=1100,900",
                f"--user-data-dir={profile}",
                "about:blank",
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        try:
            deadline = time.monotonic() + 15
            port_file = Path(profile) / "DevToolsActivePort"
            while not port_file.exists():
                if process.poll() is not None or time.monotonic() > deadline:
                    pytest.fail("Disposable Chromium did not become ready")
                time.sleep(0.05)
            port = int(port_file.read_text().splitlines()[0])
            yield port
        finally:
            if process.poll() is None:
                process.terminate()
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=5)


@pytest.fixture
def live(chromium, monkeypatch):
    monkeypatch.delenv("AGENTCREW_BROWSER_CDP_URL", raising=False)
    monkeypatch.setattr(browser, "ChromeManager", Mock())
    monkeypatch.setattr(browser, "ConsoleListener", Mock())
    endpoint = f"http://localhost:{chromium}"
    with ExitStack() as cleanup:
        tab = requests.put(endpoint + "/json/new?about:blank", timeout=5).json()
        cleanup.callback(requests.get, endpoint + f"/json/close/{tab['id']}", timeout=5)
        interface = PyChromeDevTools.ChromeInterface(
            host="localhost", port=chromium, auto_connect=False, suppress_origin=True
        )
        cleanup.callback(interface.close)
        connect_remote_tab(interface, tab)
        service = browser.BrowserAutomationService(debug_port=chromium)
        cleanup.callback(service.cleanup)
        session = browser.BrowserPageSession(
            target_id=tab["id"],
            tab=tab,
            websocket_url=tab["webSocketDebuggerUrl"],
            created_by_agentcrew=True,
            chrome_interface=interface,
            connected=True,
        )
        service._registry.add(session)
        service._activate(session)
        interface.Runtime.enable()
        interface.DOM.enable()
        yield service


def evaluate(service, expression):
    result = browser.JavaScriptExecutor.parse_cdp_response(
        service.chrome_interface.Runtime.evaluate(
            expression=expression, returnByValue=True
        )
    )
    return result["result"].get("value")


def page(service, html):
    evaluate(
        service,
        "document.open(); document.write("
        + json.dumps(html)
        + "); document.close(); true",
    )


def rows(service, frame=None, text=None):
    result = service._semantic_rows(frame, text)
    assert result["success"], result
    return result


def find(result, name):
    return next(row for row in result["rows"] if row.get("name") == name)


def test_native_metadata_contexts_and_privacy(live):
    page(
        live,
        """
      <section><h2>Account</h2><form aria-label="Settings">
      <label for="email">Work email</label><input id="email" placeholder="user@example.test" value="SECRET-VALUE">
      <label><input type="checkbox" checked> Receive alerts</label>
      <input type="password" value="PASSWORD-SECRET"><textarea>PRIVATE-TEXTAREA</textarea>
      <div contenteditable>PRIVATE-EDITABLE</div>
      <button disabled aria-expanded="false">Save</button></form></section>
      <table><tr data-record-id="alice"><td>Alice</td><td><button>Delete</button></td></tr></table>
      <div role="alert">Saved successfully</div><dialog open aria-label="Confirmation">Continue?</dialog>
    """,
    )
    result = rows(live)
    encoded = json.dumps(result)
    for secret in (
        "SECRET-VALUE",
        "PASSWORD-SECRET",
        "PRIVATE-TEXTAREA",
        "PRIVATE-EDITABLE",
    ):
        assert secret not in encoded
    email = find(result, "Work email")
    assert email["role"] == "textbox" and email["label"] == "Work email"
    assert email["placeholder"] == "user@example.test"
    assert [context["name"] for context in email["contexts"]] == ["Settings", "Account"]
    checkbox = find(result, "Receive alerts")
    assert checkbox["checked"] is True and checkbox["role"] == "checkbox"
    save = find(result, "Save")
    assert save["disabled"] is True and save["expanded"] is False
    delete = find(result, "Delete")
    assert (
        delete["contexts"][0]["role"] == "row"
        and "Alice" in delete["contexts"][0]["text"]
    )
    assert any(row["role"] == "alert" for row in result["rows"])
    assert any(row["role"] == "dialog" for row in result["rows"])
    assert all("value" not in row for row in result["rows"])


def test_uuid_stable_until_node_or_record_identity_changes(live):
    page(
        live,
        '<table><tr data-record-id="alice"><td id="record">Alice</td><td><button id="delete">Delete</button></td></tr></table>',
    )
    first = find(rows(live), "Delete")
    assert find(rows(live), "Delete")["uuid"] == first["uuid"]
    evaluate(live, "document.querySelector('#record').textContent = 'Bob'; true")
    refused = live.click_element(first["uuid"])
    assert not refused["success"] and refused["code"] == "target_changed"
    assert refused["candidates"][0]["uuid"] != first["uuid"]
    second = find(rows(live), "Delete")
    evaluate(
        live,
        "document.querySelector('#delete').outerHTML = '<button id=delete>Delete</button>'; true",
    )
    assert not live.click_element(second["uuid"])["success"]
    assert find(rows(live), "Delete")["uuid"] != second["uuid"]


def test_full_and_by_text_uuid_discovery_is_node_pinned(live):
    page(live, '<button id="action">Unique Action</button>')
    content = live.get_page_content(mode="full")
    assert content["success"] and "## Clickable Elements" in content["content"]
    first = find(rows(live), "Unique Action")
    assert first["uuid"] in content["content"]
    search = live.get_elements_by_text("Unique Action")
    assert search["success"] and first["uuid"] in search["content"]
    evaluate(
        live,
        "document.querySelector('button').outerHTML = '<button id=action>Unique Action</button>'; true",
    )
    assert not live.click_element(first["uuid"])["success"]


def test_open_shadow_root_focus_fill_checkbox_and_click(live):
    page(live, '<div id="host"></div><div id="closed"></div>')
    evaluate(
        live,
        """(() => {
      const root = document.querySelector('#host').attachShadow({mode:'open'});
      root.innerHTML = '<label>Name<input id=name></label><label><input type=checkbox> Agree</label><button>Shadow Save</button>';
      root.querySelector('button').onclick = () => document.body.dataset.clicked = 'yes';
      document.querySelector('#closed').attachShadow({mode:'closed'}).innerHTML = '<button>Closed Secret</button>';
      return true;
    })()""",
    )
    result = rows(live)
    assert all(row["name"] != "Closed Secret" for row in result["rows"])
    field = find(result, "Name")
    assert field["shadow"]
    assert live.input_data(field["uuid"], "typed privately")["success"]
    assert find(rows(live), "Name")["focused"] is True
    assert "typed privately" not in json.dumps(rows(live))
    assert live.set_checked(find(result, "Agree")["uuid"], True)["success"]
    assert live.click_element(find(result, "Shadow Save")["uuid"])["success"]
    assert evaluate(live, "document.body.dataset.clicked") == "yes"


def test_same_origin_nested_frames_route_and_use_top_viewport_geometry(live):
    page(
        live,
        '<iframe title="Editor" style="margin:40px;width:700px;height:400px"></iframe>',
    )
    evaluate(
        live,
        """(() => {
      const frame = document.querySelector('iframe');
      frame.contentDocument.body.innerHTML = '<label>Frame name<input id=name></label><button>Frame Save</button><iframe title=Nested></iframe>';
      frame.contentDocument.querySelector('button').onclick = () => document.body.dataset.saved = 'yes';
      frame.contentDocument.querySelector('iframe').contentDocument.body.innerHTML = '<button>Nested Save</button>';
      return true;
    })()""",
    )
    full = live.get_page_content()
    assert full["success"] and "Document Frames" in full["content"]
    inventory = rows(live)["frames"]
    assert len(inventory) == 2
    assert all(frame["document_frame_id"] in full["content"] for frame in inventory)
    outer = next(frame for frame in inventory if frame["name"] == "Editor")[
        "document_frame_id"
    ]
    inner = next(frame for frame in inventory if frame["name"] == "Nested")[
        "document_frame_id"
    ]
    controls = rows(live, outer)
    button = find(controls, "Frame Save")
    assert button["bounds"]["x"] > 40 and button["bounds"]["y"] > 40
    assert live.input_data(find(controls, "Frame name")["uuid"], "frame-private")[
        "success"
    ]
    assert find(rows(live, outer), "Frame name")["focused"] is True
    assert live.click_element(button["uuid"])["success"]
    assert evaluate(live, "document.body.dataset.saved") == "yes"
    assert live.click_element(find(rows(live, inner), "Nested Save")["uuid"])["success"]
    evaluate(
        live,
        "document.querySelector('iframe').contentDocument.open(); document.querySelector('iframe').contentDocument.write('<button>Frame Save</button>'); document.querySelector('iframe').contentDocument.close(); true",
    )
    assert not live.click_element(button["uuid"])["success"]
    assert not live._semantic_rows(outer)["success"]


def test_transformed_covered_unknown_and_cross_origin_frames_refuse(live):
    page(
        live,
        '<iframe title="Allowed"></iframe><iframe title="Opaque" sandbox srcdoc="<button>Forbidden</button>"></iframe>',
    )
    evaluate(
        live,
        "document.querySelector('iframe').contentDocument.body.innerHTML='<button>Frame Button</button>'; true",
    )
    inventory = rows(live)["frames"]
    outer = next(frame for frame in inventory if frame["name"] == "Allowed")[
        "document_frame_id"
    ]
    opaque = next(frame for frame in inventory if frame["name"] == "Opaque")
    assert not opaque["same_origin"] and not opaque["supported"]
    assert not live._semantic_rows(opaque["document_frame_id"])["success"]
    assert not live._semantic_rows("made-up-frame")["success"]
    button = find(rows(live, outer), "Frame Button")
    evaluate(
        live, "document.querySelector('iframe').style.transform='scale(1.2)'; true"
    )
    transformed = live.click_element(button["uuid"])
    assert not transformed["success"] and transformed["code"] == "frame_geometry"
    evaluate(
        live,
        "document.querySelector('iframe').style.transform='none'; document.body.insertAdjacentHTML('beforeend','<div style=\"position:fixed;inset:0;background:white;z-index:999\"></div>'); true",
    )
    assert not live.click_element(button["uuid"])["success"]


def test_unproven_xpath_uuid_is_not_dispatched(live):
    page(live, "<button>Do Not Click</button>")
    live.uuid_to_xpath_mapping["forged-uuid"] = "/html/body/button"
    assert not live.click_element("forged-uuid")["success"]


def test_identity_ignores_input_values_but_refuses_detach_reattach(live):
    page(live, "<label>Safe field<input></label><button>Keep</button>")
    result = rows(live)
    field = find(result, "Safe field")
    assert live.input_data(field["uuid"], "new-value")["success"]
    assert find(rows(live), "Safe field")["uuid"] == field["uuid"]
    keep = find(result, "Keep")
    evaluate(
        live,
        "const b=document.querySelector('button'); b.remove(); document.body.appendChild(b); true",
    )
    assert not live.click_element(keep["uuid"])["success"]


def test_contextual_selectors_and_snapshot_baselines(live):
    page(
        live,
        "<table><tr><td>Alice</td><td><button>Delete</button></td></tr><tr><td>Bob</td><td><button>Delete</button></td></tr></table><label><input type=checkbox> Notifications</label>",
    )
    ambiguous = live.resolve_action_target("clickable", text="Delete")
    assert not ambiguous["success"]
    selected = live.resolve_action_target(
        "clickable",
        selector={
            "role": "button",
            "name": "Delete",
            "within": {"role": "row", "text": "Bob"},
        },
    )
    assert selected["success"]
    selected_row = next(
        row for row in rows(live)["rows"] if row["uuid"] == selected["uuid"]
    )
    assert "Bob" in selected_row["context"]
    first = live.get_page_content(mode="interactive")
    assert first["success"] and first["snapshot_id"]
    assert "Fresh interactive observation" in first["content"]
    checkbox = find(rows(live), "Notifications")
    assert live.set_checked(checkbox["uuid"], True)["success"]
    changes = live.get_page_content(mode="changes")
    assert changes["success"] and "Changes since" in changes["content"]
    assert "Changed" in changes["content"]
    incompatible = live.get_page_content(mode="changes", since="unknown-snapshot")
    assert (
        incompatible["success"]
        and "Fresh interactive observation" in incompatible["content"]
    )
    page(live, "<button>New Document</button>")
    fresh = live.get_page_content(mode="changes", since=incompatible["snapshot_id"])
    assert fresh["success"] and "Fresh interactive observation" in fresh["content"]
    assert "screenshot" not in changes


def test_detached_shadow_host_cannot_reacquire_replacement(live):
    page(live, '<div id="host"></div>')
    evaluate(
        live,
        "document.querySelector('#host').attachShadow({mode:'open'}).innerHTML='<button>Shadow Delete</button>'; true",
    )
    first = find(rows(live), "Shadow Delete")
    evaluate(
        live,
        "document.querySelector('#host').remove(); document.body.innerHTML='<div id=host></div>'; document.querySelector('#host').attachShadow({mode:'open'}).innerHTML='<button>Shadow Delete</button>'; true",
    )
    refused = live.click_element(first["uuid"])
    assert not refused["success"] and refused["code"] == "target_changed"
    assert find(rows(live), "Shadow Delete")["uuid"] != first["uuid"]


def test_long_record_tail_and_restored_record_key_invalidate(live):
    page(
        live,
        '<table><tr data-record-id="a"><td>'
        + "Prefix " * 80
        + "<span id=tail>Alice</span></td><td><button>Delete</button></td></tr></table>",
    )
    first = find(rows(live), "Delete")
    evaluate(live, "document.querySelector('#tail').firstChild.data='Bob'; true")
    assert not live.click_element(first["uuid"])["success"]
    second = find(rows(live), "Delete")
    evaluate(
        live,
        "const row=document.querySelector('tr'); row.dataset.recordId='b'; row.dataset.recordId='a'; true",
    )
    assert not live.click_element(second["uuid"])["success"]


def test_main_world_registry_tampering_does_not_change_isolated_references(live):
    page(live, "<button>Original</button>")
    first = find(rows(live), "Original")
    evaluate(
        live,
        "globalThis.__agentcrewSemanticDOM={resolve:()=>document.querySelector('button'),check:()=>({success:true})}; document.querySelector('button').outerHTML='<button>Original</button>'; true",
    )
    assert not live.click_element(first["uuid"])["success"]


def test_file_input_reference_is_native_pinned_and_always_releases(live):
    page(
        live,
        '<label>Upload documents<input type=file multiple accept=".pdf"></label><button>Not a file</button>',
    )
    result = live.resolve_action_target("file", selector={"label": "Upload documents"})
    assert result["success"]
    with live.checked_file_input(
        result["uuid"], target_id=live.active_target_id
    ) as reference:
        assert reference.interface is live.chrome_interface
        assert reference.target_id == live.active_target_id
        assert reference.backend_node_id > 0 and reference.document_id > 0
        assert reference.multiple is True and reference.accept == ".pdf"
        assert live._operation_session is not None
    assert live._operation_session is None
    with (
        pytest.raises(RuntimeError, match="intentional integration failure"),
        live.checked_file_input(result["uuid"], target_id=live.active_target_id),
    ):
        raise RuntimeError("intentional integration failure")
    assert live._operation_session is None
    ordinary = find(rows(live), "Not a file")
    assert not live.resolve_file_input(ordinary["uuid"])["success"]
    evaluate(live, "document.querySelector('input').accept='.exe'; true")
    assert not live.resolve_file_input(result["uuid"])["success"]


def test_annotations_skip_stale_nodes_and_keep_valid_uuid(live):
    page(live, "<button id=first>First</button><button id=second>Second</button>")
    result = rows(live)
    first, second = find(result, "First"), find(result, "Second")
    evaluate(
        live,
        "document.querySelector('#first').outerHTML='<button id=first>First</button>'; true",
    )
    references, contexts = live._dom_state()
    annotation = browser.JavaScriptExecutor.draw_element_boxes(
        live.chrome_interface,
        {
            first["uuid"]: references.by_uuid[first["uuid"]].locator,
            second["uuid"]: references.by_uuid[second["uuid"]].locator,
        },
        context_id=contexts.execution_context_id,
    )
    assert annotation["success"] and annotation["count"] == 1
    browser.JavaScriptExecutor.remove_element_boxes(live.chrome_interface)
    assert live.click_element(second["uuid"])["success"]


def test_cross_target_uuid_and_inactive_file_input_routing(live):
    page(live, "<label>Upload<input type=file></label><button>First target</button>")
    first_session = live._active_session
    first_rows = rows(live)
    field = find(first_rows, "Upload")
    button = find(first_rows, "First target")
    tab = requests.put(
        f"http://localhost:{live.debug_port}/json/new?about:blank", timeout=5
    ).json()
    interface = PyChromeDevTools.ChromeInterface(
        host="localhost", port=live.debug_port, auto_connect=False, suppress_origin=True
    )
    connect_remote_tab(interface, tab)
    second_session = browser.BrowserPageSession(
        target_id=tab["id"],
        tab=tab,
        websocket_url=tab["webSocketDebuggerUrl"],
        created_by_agentcrew=True,
        chrome_interface=interface,
        connected=True,
    )
    live._registry.add(second_session)
    live._activate(second_session)
    page(live, "<button>Second target</button>")
    refused = live.click_element(button["uuid"])
    assert not refused["success"] and refused["target_id"] == first_session.target_id
    assert live.click_element(button["uuid"], target_id=first_session.target_id)[
        "success"
    ]
    assert live.active_target_id == second_session.target_id
    with live.checked_file_input(
        field["uuid"], target_id=first_session.target_id
    ) as reference:
        assert reference.interface is first_session.chrome_interface
        assert reference.interface is live.chrome_interface
        assert reference.target_id == first_session.target_id
        assert live.active_target_id == second_session.target_id
    assert (
        live._operation_session is None
        and live.chrome_interface is second_session.chrome_interface
    )


def test_replacement_during_input_refuses_without_replaying_into_candidate(live):
    page(live, "<label>Transient field<input></label>")
    field = find(rows(live), "Transient field")
    evaluate(
        live,
        "document.querySelector('input').oninput = function() { this.outerHTML = '<input>'; }; true",
    )
    result = live.input_data(field["uuid"], "private-entered-text")
    assert not result["success"] and result["code"] == "target_changed"
    assert "incomplete" in result["error"]
    assert result["candidates"][0]["uuid"] != field["uuid"]
    assert evaluate(live, "document.querySelector('input').value") == ""
    assert "private-entered-text" not in json.dumps(result)


def test_non_aria_record_container_reuse_is_not_silently_redirected(live):
    page(live, "<div><span id=record>Alice</span><button>Delete</button></div>")
    first = find(rows(live), "Delete")
    evaluate(live, "document.querySelector('#record').textContent='Bob'; true")
    result = live.click_element(first["uuid"])
    assert not result["success"] and result["code"] == "target_changed"
    assert result["candidates"][0]["uuid"] != first["uuid"]
