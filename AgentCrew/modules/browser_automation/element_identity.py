"""Bounded, target-local references to nodes captured in the isolated DOM world."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

REFERENCE_PREFIX = "agentcrew-ref:"
MAX_ELEMENT_REFERENCES = 4096


@dataclass(frozen=True)
class ElementReference:
    """A node token is never an XPath fallback or permission to reacquire a node."""

    token: str
    context_id: int
    document_id: int
    xpath: str
    document_frame_id: str | None = None
    shadow: bool = False

    @property
    def locator(self) -> str:
        return REFERENCE_PREFIX + self.token

    @property
    def mapping_path(self) -> str:
        return self.locator if self.document_frame_id or self.shadow else self.xpath


@dataclass
class ElementReferences:
    """Python UUID aliases; the isolated world retains and validates actual nodes."""

    by_uuid: dict[str, ElementReference] = field(default_factory=dict)
    by_token: dict[str, str] = field(default_factory=dict)

    def remember(self, element_uuid: str, reference: ElementReference) -> None:
        previous = self.by_uuid.pop(element_uuid, None)
        if previous is not None and previous.token != reference.token:
            self.by_token.pop(previous.token, None)
        self.by_uuid[element_uuid] = reference
        self.by_token[reference.token] = element_uuid
        while len(self.by_uuid) > MAX_ELEMENT_REFERENCES:
            self.discard(next(iter(self.by_uuid)))

    def discard(self, element_uuid: str) -> None:
        reference = self.by_uuid.pop(element_uuid, None)
        if reference is not None:
            self.by_token.pop(reference.token, None)

    def clear(self) -> None:
        self.by_uuid.clear()
        self.by_token.clear()


def reference_from_row(
    row: dict[str, Any], context_id: int, document_id: int
) -> ElementReference:
    """Validate the registry wire contract before allocating a public UUID."""
    token = row.get("reference")
    xpath = row.get("xpath")
    frame = row.get("document_frame_id")
    if (
        type(context_id) is not int
        or context_id <= 0
        or type(document_id) is not int
        or document_id <= 0
        or not isinstance(token, str)
        or not token
        or len(token) > 100
        or not isinstance(xpath, str)
        or not xpath.startswith("/")
        or (
            frame is not None
            and (not isinstance(frame, str) or not frame or len(frame) > 100)
        )
    ):
        raise ValueError("Invalid DOM reference metadata")
    return ElementReference(
        token, context_id, document_id, xpath, frame, bool(row.get("shadow"))
    )


@dataclass(frozen=True)
class CheckedFileInput:
    """A native input pinned only for the lifetime of checked_file_input()."""

    interface: Any
    target_id: str | None
    document_id: int
    backend_node_id: int
    multiple: bool
    accept: str
    uuid: str
    document_frame_id: str | None
