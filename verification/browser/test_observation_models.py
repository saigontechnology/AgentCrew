"""Offline contracts for semantic resolution, structured observations and bounded AX."""

from __future__ import annotations

import copy
import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from AgentCrew.modules.browser_automation import accessibility as ax
from AgentCrew.modules.browser_automation import observations as obs
from AgentCrew.modules.browser_automation.selectors import (
    resolve_selector,
    validate_selector,
)


def row(reference="ab12", **fields):
    return {
        "uuid": reference,
        "xpath": "//private/button",
        "role": "button",
        "name": "Save",
        **fields,
    }


def scope(reference="edit", **fields):
    return {
        "uuid": reference,
        "role": "dialog",
        "name": "Edit customer",
        "text": "Edit customer",
        **fields,
    }


def observe(rows, previous=None, *, changes=False, since=None):
    return obs.render_observation(rows, previous, changes=changes, since=since)


@pytest.mark.parametrize(
    "selector",
    [
        None,
        [],
        {},
        {"exact": True},
        {"within": {"name": "Edit"}},
        {"name": ""},
        {"text": " \t\n "},
        {"role": 1},
        {"name": False},
        {"name": "Save", "exact": 1},
        {"name": "x", "exact": "true"},
        {"name": "Save", "xpath": "//button"},
        {"name": "x", "value": "secret"},
        {"element_uuid": "ab12"},
        {"role": "button span"},
        {"text": "x\x00"},
        {"name": "x" * 1025},
        {"name": "Save", "within": None},
        {"name": "Save", "within": {}},
        {"name": "Save", "within": {"exact": True}},
        {"name": "Save", "within": {"label": "Edit"}},
        {"name": "Save", "within": {"element_uuid": "//private/id"}},
        {"name": "Save", "within": {"name": "Edit", "within": {"role": "dialog"}}},
        {"name": "Save", 4: "bad key"},
    ],
)
def test_invalid_selectors_fail_with_safe_errors(selector):
    with pytest.raises(ValueError):
        validate_selector(selector)
    result = resolve_selector(selector, [row()])
    assert result["success"] is False
    assert "//private" not in result["error"]
    assert "secret" not in result["error"]


@pytest.mark.parametrize(
    "selector",
    [
        {"role": "button"},
        {"name": "Save", "exact": True},
        {"label": "Email", "placeholder": "Enter email", "text": "Address"},
        {"role": "button", "within": {"element_uuid": "ab12", "exact": False}},
    ],
)
def test_valid_selector_contract(selector):
    assert validate_selector(selector) is None


def test_selector_prefers_exact_normalized_conjunction_and_retains_original():
    rows = [row("partial", name="Save copy"), row("exact", name="  ＳＡＶＥ\n ")]
    before = copy.deepcopy(rows)
    result = resolve_selector({"role": "BUTTON", "name": " save "}, rows)
    assert result == {"success": True, "element": rows[1]}
    assert result["element"] is rows[1]
    assert rows == before


def test_partial_matching_is_and_not_or_and_exact_true_disables_fallback():
    rows = [row(label="Customer", placeholder="Full name", text="Edit customer")]
    assert resolve_selector({"name": "sav", "label": "custom"}, rows)["success"]
    assert not resolve_selector({"name": "Save", "label": "Other"}, rows)["success"]
    assert not resolve_selector({"name": "sav", "exact": True}, rows)["success"]
    assert not resolve_selector({"role": "but"}, rows)["success"]


def test_identical_labels_and_duplicate_rows_never_choose_first():
    rows = [row("one"), row("two")]
    assert not resolve_selector({"name": "Save"}, rows)["success"]
    assert not resolve_selector({"name": "Save"}, [rows[0], rows[0]])["success"]


def test_ambiguity_has_only_five_bounded_sanitized_candidates():
    rows = [
        row(
            f"candidate-{index}",
            context="https://secret.test/token /home/private/file password=hunter2",
            value="hunter2",
        )
        for index in range(12)
    ]
    error = resolve_selector({"name": "Save"}, rows)["error"]
    assert error.count("UUID `candidate-") == 5
    assert "candidate-5" not in error
    assert len(error) < 1600
    for secret in ("https://", "secret.test", "/home", "hunter2", "xpath"):
        assert secret not in error


def test_ambiguity_uses_available_ancestor_context_when_summary_is_absent():
    rows = [
        row("one", contexts=[scope()]),
        row("two", contexts=[scope("other", name="Edit address")]),
    ]
    error = resolve_selector({"name": "Save"}, rows)["error"]
    assert "Edit customer" in error and "Edit address" in error


def test_within_matches_unique_ancestor_and_uses_uuid_exactly():
    rows = [
        row("customer", contexts=[scope()], context="Edit customer"),
        row(
            "address",
            contexts=[scope("address-scope", name="Edit address", text="Edit address")],
        ),
    ]
    result = resolve_selector(
        {"name": "Save", "within": {"role": "dialog", "name": "Edit customer"}}, rows
    )
    assert result["element"] is rows[0]
    assert (
        resolve_selector(
            {"name": "Save", "within": {"element_uuid": "address-scope"}}, rows
        )["element"]
        is rows[1]
    )
    assert not resolve_selector(
        {"name": "Save", "within": {"element_uuid": "address"}}, rows
    )["success"]


def test_scope_resolution_is_independent_of_control_and_precedes_partial_matches():
    rows = [
        row("cancel", name="Cancel", contexts=[scope()]),
        row(
            "save",
            contexts=[
                scope(
                    "other", name="Edit customer archive", text="Edit customer archive"
                )
            ],
        ),
    ]
    result = resolve_selector(
        {"name": "Save", "within": {"name": "Edit customer"}}, rows
    )
    assert not result["success"]
    rows[1]["contexts"] = [scope("other")]
    error = resolve_selector(
        {"name": "Save", "within": {"name": "Edit customer"}}, rows
    )["error"]
    assert "Multiple matching scopes" in error


def test_repeated_ancestor_deduplicates_scope_not_controls():
    rows = [row("one", contexts=[scope()]), row("two", contexts=[scope()])]
    result = resolve_selector(
        {"name": "Save", "within": {"name": "Edit customer"}}, rows
    )
    assert "Multiple matching elements" in result["error"]
    rows[1]["name"] = "Cancel"
    assert resolve_selector(
        {"name": "Save", "within": {"text": "Edit customer", "exact": True}}, rows
    )["success"]


def test_scope_missing_identity_or_inconsistent_metadata_fails_closed():
    rows = [row(contexts=[{"role": "dialog", "name": "Edit"}])]
    assert (
        "no public UUID"
        in resolve_selector({"name": "Save", "within": {"name": "Edit"}}, rows)["error"]
    )
    rows = [row("one", contexts=[scope()]), row("two", contexts=[scope(name="Other")])]
    assert (
        "inconsistent"
        in resolve_selector({"name": "Save", "within": {"role": "dialog"}}, rows)[
            "error"
        ]
    )


@pytest.mark.parametrize("rows", [[row(), {"truncated": True}], [row(truncated=True)]])
def test_selector_cannot_assert_uniqueness_on_truncated_extraction(rows):
    result = resolve_selector({"name": "Save", "exact": True}, rows)
    assert not result["success"]
    assert "truncated" in result["error"]


def test_selector_handles_absent_missing_uuid_and_malformed_rows():
    assert not resolve_selector({"name": "Save"}, [])["success"]
    assert not resolve_selector({"name": "Save"}, [row(reference="//bad")])["success"]
    assert not resolve_selector({"name": "Save"}, [None])["success"]
    assert not resolve_selector({"name": "Save"}, None)["success"]
    assert not resolve_selector(
        {"name": "Save", "within": {"name": "Edit"}}, [row(contexts=None)]
    )["success"]


def test_snapshot_is_data_only_bounded_and_input_is_not_mutated():
    rows = [row(context="Edit customer", disabled=False, focused=False)]
    before = copy.deepcopy(rows)
    text, snapshot = observe(rows)
    assert rows == before
    assert snapshot["version"] == 1
    assert snapshot["elements"]["ab12"]["name"] == "Save"
    assert snapshot["snapshot_id"] in text and "ab12" in text
    assert "[UNIQUE]" not in text
    assert not snapshot["truncated"]
    assert "xpath" not in json.dumps(snapshot)
    assert json.loads(json.dumps(snapshot)) == snapshot
    next_text, next_snapshot = observe(rows, snapshot)
    assert next_snapshot["snapshot_id"] != snapshot["snapshot_id"]
    assert "Fresh interactive" in next_text


@pytest.mark.parametrize(
    "field,old,new",
    [
        ("name", "Save", "Submit"),
        ("label", "Old label", "New label"),
        ("placeholder", "Type here", "Search here"),
        ("text", "Old text", "New text"),
        ("role", "button", "menuitem"),
        ("context", "Dialog one", "Dialog two"),
        ("enabled", True, False),
        ("disabled", False, True),
        ("expanded", False, True),
        ("selected", False, True),
        ("checked", False, "mixed"),
        ("focused", False, True),
        ("dialog", False, True),
        ("status", "Ready", "Saved"),
        ("alert", "Warning", "Failed"),
    ],
)
def test_structured_diff_tracks_semantic_and_state_changes(field, old, new):
    _, previous = observe([row(**{field: old})])
    text, snapshot = observe(
        [row(**{field: new})], previous, changes=True, since=previous["snapshot_id"]
    )
    assert "Changed UUID `ab12`" in text
    assert snapshot["elements"]["ab12"][field] == new
    assert snapshot["snapshot_id"] in text


def test_additions_removals_and_no_change_are_compared_as_data():
    _, previous = observe([row("old"), row("same")])
    text, snapshot = observe(
        [row("same"), row("new")], previous, changes=True, since=previous["snapshot_id"]
    )
    assert "Added UUID `new`" in text and "Removed UUID `old`" in text
    assert "UUID `same`" not in text
    text, _ = observe(
        [row("new"), row("same", xpath="//changed-private")],
        snapshot,
        changes=True,
        since=snapshot["snapshot_id"],
    )
    assert "No confirmed semantic or state changes" in text
    assert "UUIDs" in text and "same" in text and "new" in text


@pytest.mark.parametrize(
    "baseline", [None, {}, {"version": 2}, {"version": 1, "elements": []}]
)
def test_incompatible_baselines_fall_back_to_fresh_state(baseline):
    text, snapshot = observe([row()], baseline, changes=True, since="old")
    assert "Fresh interactive" in text and "instead of differences" in text
    assert "ab12" in text and snapshot["snapshot_id"] in text


def test_foreign_since_and_tampered_baseline_do_not_leak_prior_content():
    _, previous = observe([row()])
    text, _ = observe([row()], previous, changes=True, since="foreign-snapshot")
    assert "Fresh interactive" in text
    previous["elements"]["ab12"]["xpath"] = "/private/baseline"
    text, _ = observe([row()], previous, changes=True, since=previous["snapshot_id"])
    assert "Fresh interactive" in text and "/private/baseline" not in text


@pytest.mark.parametrize(
    "truncate_old,truncate_new", [(True, False), (False, True), (True, True)]
)
def test_truncated_snapshots_never_infer_removals(truncate_old, truncate_new):
    old_rows = [row("old")] + ([{"truncated": True}] if truncate_old else [])
    new_rows = [row("new")] + ([{"truncated": True}] if truncate_new else [])
    _, previous = observe(old_rows)
    text, snapshot = observe(
        new_rows, previous, changes=True, since=previous["snapshot_id"]
    )
    assert "Removed UUID" not in text
    assert "removals are not inferred" in text
    assert snapshot["truncated"] is truncate_new
    assert "truncated" not in snapshot["elements"]


def test_snapshot_element_text_and_rendering_limits_are_explicit():
    rows = [
        row(f"button-{index}", name="A useful button", context="Account form")
        for index in range(200)
    ]
    text, snapshot = observe(rows)
    assert snapshot["truncated"] and len(snapshot["elements"]) <= obs.MAX_ELEMENTS
    assert len(text) <= obs.MAX_OUTPUT_CHARS
    assert len(json.dumps(snapshot, ensure_ascii=False)) <= obs.MAX_SNAPSHOT_CHARS
    text, snapshot = observe([row(name="Long name " * 1000)])
    assert snapshot["truncated"] and "truncated" in text
    assert "Long name" not in text


def test_snapshots_drop_raw_values_paths_urls_passwords_and_unknown_metadata():
    rows = [
        row(
            "input",
            role="textbox",
            name="Email",
            text="editable-text-value",
            value="raw-input-secret",
            xpath="/home/private",
            url="https://private.test",
            backendNodeId=12345,
            metadata={"secret": "opaque-dom-secret"},
        ),
        row(
            "password",
            type="password",
            name="password-name-secret",
            text="password-text-secret",
            value="password-value-secret",
        ),
        row(
            "public",
            name="raw-input-secret",
            context="https://private.test/page?token=secret C:\\private\\file /home/private/file secret=hidden",
            contexts=[scope(text="password-value-secret")],
        ),
    ]
    text, snapshot = observe(rows)
    serialized = text + json.dumps(snapshot)
    for secret in (
        "editable-text-value",
        "raw-input-secret",
        "password-name-secret",
        "password-text-secret",
        "password-value-secret",
        "https://",
        "private.test",
        "C:\\",
        "/home",
        "hidden",
        "opaque-dom-secret",
        "backendNodeId",
        "xpath",
        "url",
        "metadata",
    ):
        assert secret not in serialized
    assert snapshot["elements"]["password"]["name"] == "[REDACTED]"
    assert "Email" in text and "input" in text


def test_short_known_values_are_redacted_as_tokens():
    rows = [
        row("input", role="textbox", value="pw"),
        row("status", role="status", name="Confirmation pw is ready"),
    ]
    text, snapshot = observe(rows)
    assert " pw " not in text + json.dumps(snapshot)
    assert "Confirmation [REDACTED] is ready" in text


def test_diff_text_truncation_never_emits_removals(monkeypatch):
    _, previous = observe(
        [row(f"old-{index}", context="Useful form context " * 6) for index in range(3)]
    )
    assert not previous["truncated"]
    monkeypatch.setattr(obs, "MAX_OUTPUT_CHARS", 800)
    text, snapshot = observe(
        [row(f"new-{index}", context="Useful form context " * 6) for index in range(3)],
        previous,
        changes=True,
        since=previous["snapshot_id"],
    )
    assert snapshot["truncated"] and "truncated" in text
    assert "Removed UUID" not in text and len(text) <= 800


def test_baseline_boolean_version_is_not_compatible():
    _, previous = observe([row()])
    previous["version"] = True
    text, _ = observe([row()], previous, changes=True, since=previous["snapshot_id"])
    assert "Fresh interactive" in text


def test_context_uuid_changes_are_semantic_changes():
    _, previous = observe([row(contexts=[scope("old-dialog")])])
    text, _ = observe(
        [row(contexts=[scope("new-dialog")])],
        previous,
        changes=True,
        since=previous["snapshot_id"],
    )
    assert "Changed UUID `ab12`" in text and "new-dialog" in text


def test_value_changes_alone_are_not_stored_or_diffed():
    _, previous = observe(
        [row(role="textbox", value="first-secret", text="first-secret")]
    )
    text, snapshot = observe(
        [row(role="textbox", value="second-secret", text="second-secret")],
        previous,
        changes=True,
        since=previous["snapshot_id"],
    )
    assert "No confirmed semantic or state changes" in text
    assert "value" not in snapshot["elements"]["ab12"]


def cdp(payload):
    return {"id": 7, "result": payload}, [
        {"method": "ignored", "params": {"secret": "event-secret"}}
    ]


def axnode(reference="root", role="RootWebArea", name="Customer form", **fields):
    return {
        "nodeId": reference,
        "role": {"value": role},
        "name": {"value": name},
        **fields,
    }


def session(nodes=None, *, enabled=False):
    domain = SimpleNamespace(
        getFullAXTree=Mock(
            return_value=cdp({"nodes": nodes if nodes is not None else [axnode()]})
        ),
        enable=Mock(),
        disable=Mock(),
        enabled=enabled,
    )
    return SimpleNamespace(
        DOM=SimpleNamespace(
            getDocument=Mock(
                return_value=cdp({"root": {"nodeId": 1, "frameId": "main-frame"}})
            )
        ),
        Accessibility=domain,
    )


@pytest.mark.parametrize("enabled", [False, True])
def test_accessibility_is_on_demand_depth_limited_and_preserves_prior_state(enabled):
    interface = session(
        [
            axnode(frameId="main-frame"),
            axnode("save", role="button", name="Save", parentId="root"),
        ],
        enabled=enabled,
    )
    text = ax.read_accessibility(interface)
    assert "Save" in text and "depth limit 4" in text
    interface.DOM.getDocument.assert_called_once_with(depth=0, pierce=False)
    interface.Accessibility.getFullAXTree.assert_called_once_with(
        depth=4, frameId="main-frame"
    )
    interface.Accessibility.enable.assert_not_called()
    interface.Accessibility.disable.assert_not_called()
    assert interface.Accessibility.enabled is enabled
    assert "main-frame" not in text and "event-secret" not in text


def test_accessibility_omits_editable_names_descendants_values_and_metadata():
    nodes = [
        axnode(childIds=["input", "public"]),
        axnode(
            "input",
            role="textbox",
            name="editable-name-secret",
            childIds=["content"],
            value={"value": "typed-value-secret"},
            backendDOMNodeId=9876,
            description={"value": "metadata-secret"},
        ),
        axnode(
            "content",
            role="StaticText",
            name="editable-descendant-secret",
            parentId="input",
        ),
        axnode(
            "public",
            role="status",
            name="typed-value-secret https://private.test /private/file",
            properties=[{"name": "focused", "value": {"value": True}}],
        ),
    ]
    text = ax.read_accessibility(session(nodes))
    for secret in (
        "editable-name-secret",
        "typed-value-secret",
        "editable-descendant-secret",
        "metadata-secret",
        "9876",
        "backendDOMNodeId",
        "https://",
        "/private",
        "private.test",
    ):
        assert secret not in text
    assert "editable text omitted" in text and '"focused": true' in text


def test_ax_contenteditable_and_protected_fields_are_suppressed():
    nodes = [
        axnode(),
        axnode(
            "rich",
            role="generic",
            name="richtext-secret",
            properties=[{"name": "editable", "value": {"value": "richtext"}}],
            childIds=["text"],
        ),
        axnode("text", role="StaticText", name="richtext-child-secret"),
        axnode(
            "protected",
            role="generic",
            name="protected-secret",
            properties=[{"name": "protected", "value": {"value": True}}],
        ),
    ]
    text = ax.read_accessibility(session(nodes))
    assert (
        "richtext-secret" not in text
        and "richtext-child-secret" not in text
        and "protected-secret" not in text
    )


def test_ax_omits_unsupported_frames_and_their_descendants():
    nodes = [
        axnode(frameId="main-frame"),
        axnode("frame", role="Iframe", name="foreign-frame-secret", childIds=["child"]),
        axnode("child", role="button", name="foreign-button-secret"),
        axnode("foreign-root", name="foreign-root-secret", frameId="other-frame"),
    ]
    text = ax.read_accessibility(session(nodes))
    assert "unsupported frame subtrees omitted" in text
    assert "foreign-" not in text


def test_ax_omits_unknown_ancestors_and_secondary_roots_without_frame_metadata():
    nodes = [
        axnode(),
        axnode(
            "orphan",
            role="StaticText",
            name="orphan-editable-secret",
            parentId="missing-parent",
        ),
        axnode("secondary", name="secondary-frame-secret"),
    ]
    text = ax.read_accessibility(session(nodes))
    assert "orphan-editable-secret" not in text and "secondary-frame-secret" not in text
    assert "truncated" in text and "unsupported frame" in text


def test_ax_bounds_nodes_and_text_and_drops_sources():
    nodes = [axnode()] + [
        axnode(
            f"node-{index}",
            role="button",
            name="A meaningful repeated button title " * 5,
            nameSources={"secret": "source-secret"},
        )
        for index in range(250)
    ]
    text = ax.read_accessibility(session(nodes))
    assert len(text) <= ax.MAX_AX_OUTPUT_CHARS
    assert "truncated" in text and "source-secret" not in text
    assert text.count('"role":') <= ax.MAX_AX_NODES


@pytest.mark.parametrize(
    "nodes",
    [
        None,
        [],
        "bad",
        [None],
        [{}],
        [{"nodeId": "root"}],
        [axnode(properties="bad")],
        [axnode(childIds=[{}])],
        [axnode(), axnode()],
        [axnode(parentId="root")],
        [
            axnode(childIds=["child"]),
            axnode("child", role="button", parentId="other-parent"),
        ],
    ],
)
def test_malformed_ax_responses_raise_safe_runtime_errors(nodes):
    interface = session()
    interface.Accessibility.getFullAXTree.return_value = cdp({"nodes": nodes})
    with pytest.raises(RuntimeError, match="malformed or unsupported"):
        ax.read_accessibility(interface)
    interface.Accessibility.enable.assert_not_called()
    interface.Accessibility.disable.assert_not_called()


def test_ax_unavailable_errors_never_expose_exception_or_toggle_state():
    interface = session(enabled=True)
    interface.Accessibility.getFullAXTree.side_effect = RuntimeError(
        "secret /private/path https://private.test"
    )
    with pytest.raises(RuntimeError) as caught:
        ax.read_accessibility(interface)
    assert "unsupported or failed" in str(caught.value)
    assert "secret" not in str(caught.value) and "/private" not in str(caught.value)
    interface.Accessibility.enable.assert_not_called()
    interface.Accessibility.disable.assert_not_called()
    assert interface.Accessibility.enabled is True


def test_ax_rejects_malformed_document_before_tree_read():
    interface = session()
    interface.DOM.getDocument.return_value = cdp({"root": {"nodeId": True}})
    with pytest.raises(RuntimeError, match="malformed"):
        ax.read_accessibility(interface)
    interface.Accessibility.getFullAXTree.assert_not_called()
