"""Focused identity, bounded-state, and semantic-service wire-contract checks."""

from __future__ import annotations

import json
from unittest.mock import Mock

import pytest

from AgentCrew.modules.browser_automation import element_identity
from AgentCrew.modules.browser_automation.document_contexts import DocumentContexts
from AgentCrew.modules.browser_automation.element_identity import (
    ElementReference,
    ElementReferences,
    reference_from_row,
)
from verification.browser import test_browser_service as service_checks

browser_service = service_checks.service


def test_reference_limit_refreshes_recency_and_discards_token_aliases(monkeypatch):
    monkeypatch.setattr(element_identity, "MAX_ELEMENT_REFERENCES", 3)
    references = ElementReferences()
    for index in range(3):
        references.remember(
            str(index), ElementReference(f"node-{index}", 1, 1, f"//node-{index}")
        )
    references.remember("0", references.by_uuid["0"])
    references.remember("new", ElementReference("new-node", 1, 1, "//new"))
    assert set(references.by_uuid) == {"0", "2", "new"}
    assert "node-1" not in references.by_token
    references.clear()
    assert not references.by_uuid and not references.by_token


@pytest.mark.parametrize(
    "context_id,document_id", [(None, 1), (True, 1), (1, None), (1, 0)]
)
def test_reference_requires_verified_execution_and_document_identity(
    context_id, document_id
):
    with pytest.raises(ValueError, match="Invalid DOM reference"):
        reference_from_row(
            {"reference": "node", "xpath": "/html/button"}, context_id, document_id
        )


def test_generation_change_clears_snapshot_baselines():
    contexts = DocumentContexts(
        document_id=1, execution_context_id=2, registry_generation="old"
    )
    contexts.snapshots = {
        None: {"snapshot_id": "top"},
        "old-frame": {"snapshot_id": "frame"},
    }
    contexts.evaluate = Mock(
        return_value={
            "success": True,
            "rows": [],
            "frames": [],
            "document_generation": "new",
        }
    )
    discovered = contexts.discover(Mock())
    assert discovered["document_changed"] and contexts.snapshots == {}
    assert contexts.registry_generation == "new"


def test_semantic_rows_strip_values_and_use_one_batched_runtime_call(browser_service):
    service = browser_service
    interface = service._registry.get("first").chrome_interface
    interface.Runtime.evaluate.return_value = (
        {
            "result": {
                "result": {
                    "value": {
                        "success": True,
                        "frames": [],
                        "document_generation": "doc-1",
                        "rows": [
                            {
                                "reference": "fresh-node",
                                "xpath": "//fresh",
                                "role": "button",
                                "name": "Save",
                                "kinds": ["clickable"],
                                "value": "PRIVATE-FIELD-VALUE",
                                "contexts": [
                                    {
                                        "reference": "row-node",
                                        "xpath": "//row",
                                        "role": "row",
                                        "text": "Record",
                                        "value": "PRIVATE-CONTEXT-VALUE",
                                    }
                                ],
                            }
                        ],
                    }
                }
            }
        },
        [],
    )
    service._begin_operation("first")
    try:
        discovered = service._semantic_rows()
    finally:
        service._end_operation()
    assert discovered["success"] and len(discovered["rows"]) == 1
    assert "PRIVATE-" not in json.dumps(discovered)
    row = discovered["rows"][0]
    assert row["uuid"] in service._registry.get("first").element_references.by_uuid
    assert row["contexts"][0]["uuid"]
    interface.Runtime.evaluate.assert_called_once()
    assert interface.DOM.getDocument.call_count == 2
    interface.DOM.describeNode.assert_not_called()
    interface.Runtime.callFunctionOn.assert_not_called()
    interface.Page.captureScreenshot.assert_not_called()


@pytest.mark.parametrize("mode", [[], {}, "snapshot", "unknown"])
def test_invalid_observation_mode_never_starts_extraction(browser_service, mode):
    assert not browser_service.get_page_content(mode=mode)["success"]
    browser_service.chrome_interface.Runtime.evaluate.assert_not_called()


@pytest.mark.parametrize("kind", [[], {}, None, "unknown"])
def test_invalid_resolver_kind_is_safe_refusal(browser_service, kind):
    assert not browser_service.resolve_action_target(kind, text="Save")["success"]
    browser_service.chrome_interface.Runtime.evaluate.assert_not_called()
