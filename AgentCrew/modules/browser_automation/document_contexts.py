"""Isolated execution-world and observation state for a single owned page."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from .js_loader import JavaScriptExecutor, js_loader


@dataclass
class DocumentContexts:
    """Top-world registry covers only accessible same-origin child documents."""

    document_id: int | None = None
    execution_context_id: int | None = None
    registry_generation: str | None = None
    frames: list[dict[str, Any]] = field(default_factory=list)
    snapshots: dict[str | None, Any] = field(default_factory=dict)

    def clear(self) -> None:
        self.document_id = None
        self.execution_context_id = None
        self.registry_generation = None
        self.frames.clear()
        self.snapshots.clear()

    def ensure(self, interface: Any, document_id: int) -> int:
        if self.document_id == document_id and self.execution_context_id is not None:
            return self.execution_context_id
        self.clear()
        tree = JavaScriptExecutor.parse_cdp_response(interface.Page.getFrameTree())
        frame_id = tree.get("frameTree", {}).get("frame", {}).get("id")
        if not isinstance(frame_id, str) or not frame_id:
            raise RuntimeError("Could not verify the top document frame")
        world = JavaScriptExecutor.parse_cdp_response(
            interface.Page.createIsolatedWorld(
                frameId=frame_id,
                worldName="AgentCrew.SemanticDOM",
                grantUniveralAccess=False,
            )
        )
        context_id = world.get("executionContextId")
        if type(context_id) is not int or context_id <= 0:
            raise RuntimeError("Could not create the isolated DOM execution context")
        self.document_id = document_id
        self.execution_context_id = context_id
        return context_id

    def evaluate(self, interface: Any, expression: str) -> Any:
        if self.execution_context_id is None:
            raise RuntimeError("DOM execution context is unavailable")
        payload = JavaScriptExecutor.parse_cdp_response(
            interface.Runtime.evaluate(
                expression=expression,
                contextId=self.execution_context_id,
                returnByValue=True,
                timeout=5000,
            )
        )
        remote = payload.get("result", {})
        if "value" not in remote:
            raise RuntimeError("Could not read the isolated DOM result")
        return remote["value"]

    def discover(
        self, interface: Any, frame_id: str | None = None, text: str | None = None
    ) -> dict[str, Any]:
        result = self.evaluate(
            interface, js_loader.get_semantic_discovery_js(frame_id, text)
        )
        if not isinstance(result, dict) or not isinstance(result.get("success"), bool):
            raise TypeError("Invalid DOM discovery result")
        if result["success"]:
            if not isinstance(result.get("rows"), list) or not isinstance(
                result.get("frames"), list
            ):
                raise RuntimeError("Invalid DOM discovery rows")
            generation = result.get("document_generation")
            if not isinstance(generation, str) or not generation:
                raise RuntimeError("DOM document generation could not be verified")
            result["document_changed"] = (
                self.registry_generation is not None
                and self.registry_generation != generation
            )
            if result["document_changed"]:
                self.snapshots.clear()
            self.registry_generation = generation
            self.frames = result["frames"]
            current_frames = {row.get("document_frame_id") for row in self.frames}
            for key in list(self.snapshots):
                if key is not None and key not in current_frames:
                    self.snapshots.pop(key, None)
        return result
