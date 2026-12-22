"""Target-pinned advanced browser operations and transient approval plans."""

from __future__ import annotations

import copy
import threading
from contextlib import suppress
from dataclasses import dataclass, field
from typing import Any
from urllib.parse import urlsplit

from loguru import logger

from .dialogs import MAX_DIALOG_MESSAGE_LENGTH, MAX_PROMPT_LENGTH
from .downloads import IsolatedDownloadManager
from .file_transfers import (
    CapturedProjectRoot,
    TransferError,
    UploadPreparation,
    VerifiedFileControl,
)

MAX_RETAINED_UPLOADS_PER_SESSION = 8
MAX_RETAINED_UPLOADS_TOTAL = 32


@dataclass(frozen=True, repr=False)
class UploadOperation:
    session: Any
    element_uuid: str
    preparation: UploadPreparation
    plan: Any
    binding: tuple
    details: dict
    cancelled: threading.Event = field(default_factory=threading.Event)


@dataclass(frozen=True, repr=False)
class DialogOperation:
    session: Any
    listener: Any
    dialog_id: str
    action: str
    prompt_text: str | None
    snapshot: dict
    details: dict
    cancelled: threading.Event = field(default_factory=threading.Event)


def _origin(url: Any) -> str:
    try:
        parsed = urlsplit(url)
        if parsed.scheme not in {"http", "https"} or not parsed.hostname:
            raise ValueError
        host = parsed.hostname
        host = f"[{host}]" if ":" in host else host
        port = parsed.port
        suffix = (
            f":{port}"
            if port and port != {"http": 80, "https": 443}[parsed.scheme]
            else ""
        )
        return f"{parsed.scheme}://{host}{suffix}"
    except (TypeError, ValueError):
        raise TransferError(
            "A verified HTTP(S) destination origin is required"
        ) from None


class AdvancedBrowserService:
    """Host integration only; model arguments never provide consent or identity."""

    def __init__(self, browser, project_root=None):
        self.browser = browser
        self.project_root = (
            project_root
            if project_root is None or isinstance(project_root, CapturedProjectRoot)
            else CapturedProjectRoot.capture(project_root)
        )
        self._preparation = None
        self._downloads = None
        self._operations = threading.RLock()

    def session(self, target_id=None, *, transfer=False):
        if transfer and self.browser._cdp_url is not None:
            raise TransferError("Remote browser transfers are not supported")
        if target_id is None:
            target_id = self.browser.active_target_id
        if not isinstance(target_id, str) or not target_id:
            raise TransferError("An existing owned browser target is required")
        session = self.browser._registry.get(target_id)
        if session is None or not (session.owned or session.discovered_descendant):
            raise TransferError("Browser target is unknown or not owned by AgentCrew")
        return session

    def _current(self, session, *, transfer=False):
        if self.session(session.target_id, transfer=transfer) is not session:
            raise TransferError("Browser target changed after approval")

    def _listener(self, session):
        listener = session.console_listener
        if not session.connected or listener is None:
            raise TransferError("The target listener is unavailable")
        return listener

    def network(
        self,
        limit=50,
        resource_types=None,
        status_min=None,
        since_last_read=True,
        target_id=None,
    ):
        session = self.session(target_id)
        rows = self._listener(session).get_network_logs(
            limit=limit,
            resource_types=resource_types,
            status_min=status_min,
            since_last_read=since_last_read,
        )
        return {"success": True, "target_id": session.target_id, "logs": rows}

    def inspect_dialog(self, target_id=None):
        session = self.session(target_id)
        return {
            "success": True,
            "target_id": session.target_id,
            "dialog": self._listener(session).pending_dialog(),
        }

    def prepare_dialog(self, action, dialog_id, prompt_text=None, target_id=None):
        if action not in {"accept", "dismiss", "prompt"}:
            raise TransferError("Use inspect, accept, dismiss, or prompt")
        if not isinstance(dialog_id, str) or not dialog_id:
            raise TransferError("A current dialog_id is required")
        if action == "prompt":
            if (
                not isinstance(prompt_text, str)
                or len(prompt_text) > MAX_PROMPT_LENGTH
                or (prompt_text and not prompt_text.isprintable())
            ):
                raise TransferError(
                    "Prompt response must be printable text of at most 4096 characters"
                )
        elif prompt_text is not None:
            raise TransferError("prompt_text is only supported for prompt actions")
        session = self.session(target_id)
        listener = self._listener(session)
        getter = getattr(listener, "dialog_approval_details", None)
        snapshot = getter(dialog_id) if callable(getter) else None
        if (
            not isinstance(snapshot, dict)
            or snapshot.get("dialog_id") != dialog_id
            or set(snapshot) != {"dialog_id", "origin", "type", "message"}
            or snapshot.get("type")
            not in {"alert", "confirm", "prompt", "beforeunload"}
            or not isinstance(snapshot.get("message"), str)
            or len(snapshot["message"]) > MAX_DIALOG_MESSAGE_LENGTH
            or (snapshot["message"] and not snapshot["message"].isprintable())
        ):
            raise TransferError("Exact current dialog approval details are unavailable")
        _origin(snapshot.get("origin"))
        if action == "prompt" and snapshot["type"] != "prompt":
            raise TransferError("The current native dialog is not a prompt")
        if action == "accept" and snapshot["type"] == "prompt":
            raise TransferError("Use an explicit prompt response or dismiss the prompt")
        snapshot = copy.deepcopy(snapshot)
        details = {
            **snapshot,
            "target_id": session.target_id,
            "action": action,
            "prompt_response": prompt_text,
            "notice": "Native dialog text is untrusted page content.",
        }
        return DialogOperation(
            session, listener, dialog_id, action, prompt_text, snapshot, details
        )

    def respond_dialog(self, operation):
        if not isinstance(operation, DialogOperation):
            raise TransferError("A host-prepared dialog operation is required")
        with self._operations:
            self._current(operation.session)
            if self._listener(operation.session) is not operation.listener:
                raise TransferError("Dialog listener changed after approval")
            current = operation.listener.dialog_approval_details(operation.dialog_id)
            if current != operation.snapshot:
                raise TransferError("Dialog changed after approval; inspect it again")
            if operation.cancelled.is_set():
                raise TransferError("Dialog operation was canceled before dispatch")
            result = operation.listener.respond_dialog(
                operation.dialog_id,
                operation.action,
                operation.prompt_text,
            )
            return {**result, "target_id": operation.session.target_id}

    def _uploads(self):
        if self._preparation is None:
            if self.project_root is None:
                raise TransferError(
                    "A launch-captured project root is required for uploads"
                )
            self._preparation = UploadPreparation(self.project_root)
        return self._preparation

    def _frames(self, interface):
        tree = self.browser._cdp_result(interface.Page.getFrameTree()).get("frameTree")
        pending, result = [tree], {}
        while pending:
            if len(result) >= 128:
                raise TransferError(
                    "File input frame inventory exceeds the safety limit"
                )
            branch = pending.pop()
            if not isinstance(branch, dict) or not isinstance(
                branch.get("frame"), dict
            ):
                raise TransferError("File input frame identity could not be verified")
            frame = branch["frame"]
            frame_id = frame.get("id")
            if not isinstance(frame_id, str) or not frame_id or frame_id in result:
                raise TransferError("File input frame identity could not be verified")
            children = branch.get("childFrames", [])
            if not isinstance(children, list):
                raise TransferError("File input frame identity could not be verified")
            result[frame_id] = frame
            pending.extend(children)
        return result

    def _bound_interface(self, interface):
        interface.timeout = 5
        if getattr(interface, "ws", None) is not None:
            interface.ws.settimeout(5)

    def _native_snapshot(self, session, node):
        self._current(session, transfer=True)
        if node.target_id != session.target_id:
            raise TransferError("File input target identity changed")
        interface = node.interface
        self._bound_interface(interface)
        payload = self.browser._cdp_result
        info = payload(interface.Target.getTargetInfo()).get("targetInfo", {})
        if info.get("targetId") != session.target_id or info.get("type") != "page":
            raise TransferError("File input page connection identity changed")
        frames = self._frames(interface)
        wanted = node.document_frame_id or next(iter(frames), None)
        frame = frames.get(wanted)
        if (
            frame is None
            or not isinstance(frame.get("loaderId"), str)
            or not frame["loaderId"]
        ):
            raise TransferError("File input frame identity could not be verified")
        origin = _origin(frame.get("url"))
        if (
            frame.get("securityOrigin") is not None
            and _origin(frame["securityOrigin"]) != origin
        ):
            raise TransferError("File input destination origin could not be verified")
        native = payload(
            interface.DOM.describeNode(backendNodeId=node.backend_node_id)
        ).get("node", {})
        attributes = native.get("attributes")
        if (
            native.get("nodeName") != "INPUT"
            or native.get("backendNodeId") != node.backend_node_id
            or not isinstance(attributes, list)
            or len(attributes) % 2
            or any(not isinstance(x, str) for x in attributes)
        ):
            raise TransferError("A verified native file control is required")
        attrs = dict(zip(attributes[::2], attributes[1::2]))
        if attrs.get("type", "").lower() != "file" or "disabled" in attrs:
            raise TransferError("A verified enabled native file control is required")
        control = VerifiedFileControl(
            session.target_id,
            wanted,
            node.document_id,
            node.backend_node_id,
            node.accept,
            node.multiple,
        )
        control.validate()
        binding = (control, origin, frame.get("loaderId"), tuple(sorted(attrs.items())))
        return control, binding

    def prepare_upload(self, element_uuid, files, target_id=None):
        with self._operations:
            session = self.session(target_id, transfer=True)
            if not isinstance(element_uuid, str) or not element_uuid:
                raise TransferError("An observed native file-input UUID is required")
            preparation = self._uploads()
            with self._transfer_manager().checked_target(session.target_id):
                self.browser._ensure_session_connected(session)
                self._bound_interface(session.chrome_interface)
                resolved = self.browser.resolve_file_input(
                    element_uuid, session.target_id
                )
                if not resolved.get("success"):
                    raise TransferError(
                        "The observed native file input is unavailable; refresh browser content"
                    )
                with self.browser.checked_file_input(
                    element_uuid, session.target_id
                ) as node:
                    control, binding = self._native_snapshot(session, node)
                    if (
                        resolved.get("backend_node_id") != control.backend_node_id
                        or resolved.get("accept") != control.accept
                        or resolved.get("multiple") != control.multiple
                    ):
                        raise TransferError("File input changed during preparation")
                self._check_upload_capacity(session)
                plan = preparation.prepare(files, control)
                details = {
                    "target_id": session.target_id,
                    "destination_origin": binding[1],
                    "frame_id": control.frame_id,
                    "document_id": control.document_id,
                    "backend_node_id": control.backend_node_id,
                    "element_uuid": element_uuid,
                    "accept": control.accept,
                    "multiple": control.multiple,
                    "files": [
                        {"relative_path": item.relative_path, "size_bytes": item.size}
                        for item in plan.files
                    ],
                    "action": "Select these exact project files in the native file input; never submit.",
                    "notice": "The destination page may read or transmit selected files immediately.",
                }
                return UploadOperation(
                    session, element_uuid, preparation, plan, binding, details
                )

    def discard_upload(self, operation):
        if isinstance(operation, UploadOperation):
            operation.cancelled.set()
            operation.preparation.discard(operation.plan)

    def upload(self, operation):
        if not isinstance(operation, UploadOperation):
            raise TransferError("A host-prepared upload operation is required")
        staged = None
        record = None
        retained = False
        with self._operations:
            try:
                session = operation.session
                self._current(session, transfer=True)
                if operation.cancelled.is_set():
                    raise TransferError("Upload operation was canceled before dispatch")
                transfers = self._transfer_manager()
                with transfers.checked_target(session.target_id) as (
                    connection,
                    transfer_session,
                ):
                    with self.browser.checked_file_input(
                        operation.element_uuid, session.target_id
                    ) as node:
                        control, binding = self._native_snapshot(session, node)
                        if binding != operation.binding:
                            raise TransferError(
                                "Upload destination or control changed after approval"
                            )
                        self._check_upload_capacity(session)
                        transfers._require_owned_process()
                        staged = operation.preparation.stage(
                            operation.plan, consent=True, control=control
                        )
                    paths = staged.paths_for(operation.plan.control)
                    self.reap_uploads(session)
                    with self.browser.checked_file_input(
                        operation.element_uuid, session.target_id
                    ) as node:
                        control, binding = self._native_snapshot(session, node)
                        if binding != operation.binding:
                            raise TransferError(
                                "Upload destination or control changed before selection"
                            )
                        if operation.cancelled.is_set():
                            raise TransferError(
                                "Upload operation was canceled before selection"
                            )
                        record = {
                            "prepared": staged,
                            "control": control,
                            "interface": node.interface,
                            "node": None,
                            "selection": None,
                            "frame_loader": operation.binding[2],
                        }
                        self._retain_upload_node(record)
                        session.staged_uploads.append(record)
                        retained = True
                        try:
                            if operation.cancelled.is_set():
                                raise TransferError(
                                    "Upload operation was canceled before selection"
                                )
                            self._current(session, transfer=True)
                            transfers._require_owned_process()
                        except BaseException:
                            session.staged_uploads.remove(record)
                            retained = False
                            raise
                        connection.command(
                            "DOM.setFileInputFiles",
                            {
                                "files": list(paths),
                                "backendNodeId": control.backend_node_id,
                            },
                            transfer_session,
                        )
                        self._verify_selection(record, operation.plan)
                        self.reap_uploads(session)
                        return {
                            "success": True,
                            "target_id": session.target_id,
                            "selected_count": len(operation.plan.files),
                            "verified": True,
                            "submitted": False,
                        }
            finally:
                operation.preparation.discard(operation.plan)
                if staged is not None and not retained:
                    if record is not None:
                        self._release_upload(record)
                    else:
                        staged.close()

    def _object(self, interface, raw):
        remote = self.browser._cdp_result(raw)
        if remote.get("exceptionDetails"):
            raise TransferError("Native file selection could not be verified")
        obj = remote.get("result", remote)
        if not isinstance(obj, dict):
            raise TransferError("Native file selection could not be verified")
        return obj

    def _retain_upload_node(self, record):
        interface = record["interface"]
        node = (
            self.browser._cdp_result(
                interface.DOM.resolveNode(
                    backendNodeId=record["control"].backend_node_id,
                )
            )
            .get("object", {})
            .get("objectId")
        )
        if not isinstance(node, str) or not node:
            raise TransferError("Native file selection could not be verified")
        record["node"] = node

    def _verify_selection(self, record, plan):
        interface = record["interface"]
        node = record["node"]
        selection = self._object(
            interface,
            interface.Runtime.callFunctionOn(
                objectId=node,
                functionDeclaration="function(){ return this.files; }",
                returnByValue=False,
            ),
        ).get("objectId")
        if not isinstance(selection, str) or not selection:
            raise TransferError("Native file selection could not be verified")
        record["selection"] = selection
        expected = [
            {"name": item.relative_path.rsplit("/", 1)[-1], "size": item.size}
            for item in plan.files
        ]
        result = self._object(
            interface,
            interface.Runtime.callFunctionOn(
                objectId=node,
                functionDeclaration=(
                    "function(files, expected){ return this.isConnected && "
                    "this.files === files && files.length === expected.length && "
                    "expected.every((f,i)=>files[i].name === f.name && files[i].size === f.size); }"
                ),
                arguments=[{"objectId": selection}, {"value": expected}],
                returnByValue=True,
            ),
        )
        if result.get("value") is not True:
            raise TransferError(
                "File selection was not verified; no submission was attempted"
            )

    def _check_upload_capacity(self, session):
        sessions = tuple(self.browser._registry.sessions.values())
        for current in sessions:
            self.reap_uploads(current)
        if (
            len(session.staged_uploads) >= MAX_RETAINED_UPLOADS_PER_SESSION
            or sum(len(current.staged_uploads) for current in sessions)
            >= MAX_RETAINED_UPLOADS_TOTAL
        ):
            raise TransferError(
                "Retained upload selection limit reached; clear selections or close their targets"
            )

    def reap_uploads(self, session):
        if not session.staged_uploads:
            return
        try:
            frames = self._frames(session.chrome_interface)
        except Exception:
            frames = None
        for record in tuple(session.staged_uploads):
            if frames is not None:
                frame = frames.get(record["control"].frame_id)
                if frame is None or frame.get("loaderId") != record["frame_loader"]:
                    session.staged_uploads.remove(record)
                    self._release_upload(record)
                    continue
            if not record["node"]:
                continue
            try:
                result = self._object(
                    record["interface"],
                    record["interface"].Runtime.callFunctionOn(
                        objectId=record["node"],
                        functionDeclaration=(
                            "function(files){ return this.isConnected && this.files === files && files.length > 0; }"
                            if record["selection"]
                            else "function(){ return this.isConnected && this.files !== null && this.files.length > 0; }"
                        ),
                        arguments=(
                            [{"objectId": record["selection"]}]
                            if record["selection"]
                            else []
                        ),
                        returnByValue=True,
                    ),
                )
                if result.get("value") is False:
                    session.staged_uploads.remove(record)
                    self._release_upload(record)
            except Exception:
                logger.debug(
                    "Retained upload staging: selection lifetime could not be verified"
                )

    def _release_upload(self, record):
        try:
            record["prepared"].close()
        finally:
            for key in ("selection", "node"):
                if record[key]:
                    with suppress(Exception):
                        record["interface"].Runtime.releaseObject(objectId=record[key])

    def release_uploads(self, session):
        records, session.staged_uploads = session.staged_uploads, []
        for record in records:
            with suppress(Exception):
                self._release_upload(record)

    def _transfer_manager(self):
        if self.browser._cdp_url is not None:
            raise TransferError("Remote browser transfers are not supported")
        owner = self.browser.chrome_manager
        process = getattr(owner, "chrome_process", None)
        try:
            self.browser._require_owned_local_browser(process)
        except (AttributeError, RuntimeError):
            raise TransferError(
                "Transfers require an AgentCrew-owned live local browser"
            ) from None
        if self._downloads is None:
            self._downloads = IsolatedDownloadManager(
                self.browser.debug_port,
                owned_process=process,
                current_process=lambda: (
                    owner.chrome_process
                    if self.browser.chrome_manager is owner
                    else None
                ),
            )
        self._downloads._require_owned_process()
        return self._downloads

    def open_isolated(self, url, activate):
        if self.browser._cdp_url is not None:
            raise TransferError("Remote browser transfers are not supported")
        result = self._transfer_manager().open_target(url, isolated_downloads=True)
        target_id = result["target_id"]
        previous = self.browser._registry.get(target_id)
        try:
            if previous is not None:
                raise TransferError("Isolated target identity was reused")
            tab = {
                "id": target_id,
                "type": "page",
                "url": url,
                "webSocketDebuggerUrl": result["websocket_url"],
            }
            session = self.browser._attach_created_page(tab, activate=False)
            info = self.browser._cdp_result(
                session.chrome_interface.Target.getTargetInfo()
            ).get("targetInfo", {})
            if (
                info.get("targetId") != target_id
                or info.get("type") != "page"
                or info.get("browserContextId") != result["browser_context_id"]
            ):
                raise TransferError("Isolated target attachment could not be verified")
            session.isolated_downloads = True
            if activate:
                self.browser._activate(session)
            return {
                "success": True,
                "target_id": target_id,
                "url": url,
                "active": session is self.browser._active_session,
                "isolated_downloads": True,
            }
        except BaseException:
            try:
                self._downloads.close_target(target_id)
            finally:
                if previous is None:
                    session = self.browser._registry.remove(target_id)
                    if session is not None:
                        self.browser._disconnect_session(session)
            raise

    def downloads(
        self, action="list", download_id=None, timeout_ms=10000, target_id=None
    ):
        session = self.session(target_id, transfer=True)
        if not session.isolated_downloads or self._downloads is None:
            raise TransferError(
                "This target was not opened with isolated_downloads=true"
            )
        if action not in {"list", "status", "wait", "cancel"}:
            raise TransferError("Use list, status, wait, or cancel")
        if type(timeout_ms) is not int or not 0 <= timeout_ms <= 30000:
            raise TransferError("timeout_ms must be between 0 and 30000")
        if action == "list":
            return {
                "success": True,
                "target_id": session.target_id,
                "downloads": self._downloads.list(session.target_id),
            }
        if not isinstance(download_id, str) or not download_id:
            raise TransferError("A download_id from this isolated target is required")
        if action == "wait":
            result = self._downloads.wait(
                session.target_id, download_id, timeout=timeout_ms / 1000
            )
        else:
            result = getattr(self._downloads, action)(session.target_id, download_id)
        return {"success": True, **result}

    def close_target(self, session):
        with self._operations:
            try:
                if session.isolated_downloads and self._downloads is not None:
                    try:
                        self._downloads.close_target(session.target_id)
                    except Exception:
                        logger.warning("Could not finish private browser target cleanup")
                    return self._downloads.is_disposed(session.target_id) is True
                return False
            finally:
                self.release_uploads(session)

    def cleanup(self):
        with self._operations:
            sessions = tuple(self.browser._registry.sessions.values())
            try:
                if self._downloads is None:
                    return set()
                try:
                    self._downloads.close()
                except Exception:
                    logger.warning("Could not finish advanced browser cleanup")
                return {
                    session.target_id
                    for session in sessions
                    if session.isolated_downloads
                    and self._downloads.is_disposed(session.target_id) is True
                }
            finally:
                self._downloads = None
                for session in sessions:
                    self.release_uploads(session)
