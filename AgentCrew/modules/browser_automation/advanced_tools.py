"""Normal tool registration for advanced target-scoped browser capabilities."""

from __future__ import annotations

import asyncio
import json
import threading

from .approval import can_request_once, request_once
from .file_transfers import TransferError


def _definition(name, description, properties, required=()):
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {
                "type": "object",
                "additionalProperties": False,
                "properties": {
                    **properties,
                    "target_id": {
                        "type": "string",
                        "minLength": 1,
                        "description": "Existing owned target; omitted uses the current active target without changing it.",
                    },
                },
                "required": list(required),
            },
        },
    }


def get_view_browser_network_log_tool_definition():
    return _definition(
        "view_browser_network_log",
        "Read bounded payload-free network metadata for an existing owned target. No URLs, headers, or bodies.",
        {
            "limit": {"type": "integer", "minimum": 1, "maximum": 500, "default": 50},
            "resource_types": {"type": "array", "items": {"type": "string"}},
            "status_min": {"type": "integer", "minimum": 100, "maximum": 599},
            "since_last_read": {"type": "boolean", "default": True},
        },
    )


def get_upload_browser_file_tool_definition():
    return _definition(
        "upload_browser_file",
        "Select approved project-relative regular files in an observed native file input. Local browser only; mandatory one-time human consent; never submits a form.",
        {
            "element_uuid": {"type": "string", "minLength": 1},
            "files": {
                "type": "array",
                "minItems": 1,
                "maxItems": 16,
                "uniqueItems": True,
                "items": {"type": "string", "minLength": 1},
            },
        },
        ("element_uuid", "files"),
    )


def get_handle_browser_dialog_tool_definition():
    return _definition(
        "handle_browser_dialog",
        "Inspect a native dialog read-only with redacted text, or respond after one-time human consent. Exact dialog text is shown only to the human. Use the current one-shot dialog_id. Prompts require action=prompt with explicit prompt_text (empty is allowed), or dismiss; accept never submits a default.",
        {
            "action": {
                "type": "string",
                "enum": ["inspect", "accept", "dismiss", "prompt"],
                "default": "inspect",
            },
            "dialog_id": {"type": "string", "minLength": 1},
            "prompt_text": {"type": "string", "maxLength": 4096},
        },
    )


def get_manage_browser_downloads_tool_definition():
    return _definition(
        "manage_browser_downloads",
        "Manage downloads only in a verified local target opened with isolated_downloads=true. Cancel requires one-time human consent for the exact in-progress download. Wait is bounded to 30 seconds; no remote transfers or default-context fallback.",
        {
            "action": {
                "type": "string",
                "enum": ["list", "status", "wait", "cancel"],
                "default": "list",
            },
            "download_id": {"type": "string", "minLength": 1},
            "timeout_ms": {
                "type": "integer",
                "minimum": 0,
                "maximum": 30000,
                "default": 10000,
            },
        },
    )


def _result(result):
    if not result.get("success"):
        raise RuntimeError(result.get("error", "Browser operation was refused"))
    return json.dumps(result, ensure_ascii=True)


async def _call(function, *args):
    try:
        return await asyncio.to_thread(function, *args)
    except TransferError as exc:
        raise RuntimeError(str(exc)) from None
    except Exception:
        raise RuntimeError(
            "Advanced browser operation failed; no retry or submission was attempted"
        ) from None


def get_view_browser_network_log_tool_handler(browser_service):
    async def view_browser_network_log(
        limit=50,
        resource_types=None,
        status_min=None,
        since_last_read=True,
        target_id=None,
    ):
        return _result(
            await _call(
                browser_service.view_browser_network_log,
                limit,
                resource_types,
                status_min,
                since_last_read,
                target_id,
            )
        )

    return view_browser_network_log


async def _prepare_upload(browser_service, element_uuid, files, target_id):
    lock = threading.Lock()
    state = {"cancelled": False, "operation": None}

    def prepare():
        operation = browser_service.prepare_browser_upload(
            element_uuid, files, target_id
        )
        with lock:
            state["operation"] = operation
            if state["cancelled"]:
                browser_service.discard_browser_upload(operation)
        return operation

    try:
        return await _call(prepare)
    except BaseException:
        with lock:
            state["cancelled"] = True
            if state["operation"] is not None:
                browser_service.discard_browser_upload(state["operation"])
        raise


def get_upload_browser_file_tool_handler(browser_service):
    async def upload_browser_file(element_uuid, files, target_id=None):
        if not can_request_once("upload_browser_file"):
            raise RuntimeError(
                "One-time interactive human approval is required; no files were accessed or selected"
            )
        operation = await _prepare_upload(
            browser_service, element_uuid, files, target_id
        )
        try:
            if not await request_once("upload_browser_file", operation.details):
                raise RuntimeError(
                    "One-time interactive human approval is required; no files were selected"
                )
            return _result(await _call(browser_service.upload_browser_file, operation))
        finally:
            browser_service.discard_browser_upload(operation)

    return upload_browser_file


def get_handle_browser_dialog_tool_handler(browser_service):
    async def handle_browser_dialog(
        action="inspect", dialog_id=None, prompt_text=None, target_id=None
    ):
        if action == "inspect":
            if dialog_id is not None or prompt_text is not None:
                raise RuntimeError("inspect takes only an optional target_id")
            return _result(
                await _call(browser_service.inspect_browser_dialog, target_id)
            )
        operation = await _call(
            browser_service.prepare_browser_dialog,
            action,
            dialog_id,
            prompt_text,
            target_id,
        )
        try:
            if not await request_once("handle_browser_dialog", operation.details):
                raise RuntimeError(
                    "One-time interactive human approval is required; the dialog was not answered"
                )
            return _result(
                await _call(browser_service.handle_browser_dialog, operation)
            )
        finally:
            operation.cancelled.set()

    return handle_browser_dialog


def get_manage_browser_downloads_tool_handler(browser_service):
    async def manage_browser_downloads(
        action="list", download_id=None, timeout_ms=10000, target_id=None
    ):
        if action == "cancel":
            if not can_request_once("manage_browser_downloads"):
                raise RuntimeError(
                    "One-time interactive human approval is required; no download was canceled"
                )
            concrete_id = (
                browser_service.active_target_id if target_id is None else target_id
            )
            if not isinstance(concrete_id, str) or not concrete_id:
                raise RuntimeError("An existing owned browser target is required")

            def check_status():
                if (
                    target_id is None
                    and browser_service.active_target_id != concrete_id
                ):
                    raise TransferError(
                        "Active browser target changed before cancellation"
                    )
                status = browser_service.manage_browser_downloads(
                    "status", download_id, timeout_ms, concrete_id
                )
                if (
                    not isinstance(status, dict)
                    or status.get("success") is not True
                    or status.get("target_id") != concrete_id
                    or status.get("download_id") != download_id
                    or status.get("state") != "in_progress"
                ):
                    raise TransferError(
                        "Cancellation requires the same in-progress download in the approved target"
                    )
                if (
                    target_id is None
                    and browser_service.active_target_id != concrete_id
                ):
                    raise TransferError(
                        "Active browser target changed before cancellation"
                    )

            await _call(check_status)
            details = {
                "action": "cancel",
                "target_id": concrete_id,
                "download_id": download_id,
                "state": "in_progress",
            }
            if not await request_once("manage_browser_downloads", details):
                raise RuntimeError(
                    "One-time interactive human approval is required; no download was canceled"
                )

            cancelled = threading.Event()

            def cancel():
                check_status()
                if cancelled.is_set():
                    raise TransferError(
                        "Download cancellation was canceled before dispatch"
                    )
                return browser_service.manage_browser_downloads(
                    "cancel", download_id, timeout_ms, concrete_id
                )

            try:
                result = await _call(cancel)
            finally:
                cancelled.set()
            if not isinstance(result, dict) or result.get("success") is not True:
                raise RuntimeError("Download cancellation was refused")
            return _result(
                {
                    key: result[key]
                    for key in (
                        "success",
                        "target_id",
                        "download_id",
                        "state",
                        "received_bytes",
                        "total_bytes",
                    )
                    if key in result
                }
            )
        return _result(
            await _call(
                browser_service.manage_browser_downloads,
                action,
                download_id,
                timeout_ms,
                target_id,
            )
        )

    return manage_browser_downloads


def register(service_instance=None, agent=None):
    """Register with the normal central registry or a specific LocalAgent."""
    from AgentCrew.modules.tools.registration import register_tool

    for definition, handler in (
        (
            get_view_browser_network_log_tool_definition,
            get_view_browser_network_log_tool_handler,
        ),
        (get_upload_browser_file_tool_definition, get_upload_browser_file_tool_handler),
        (
            get_handle_browser_dialog_tool_definition,
            get_handle_browser_dialog_tool_handler,
        ),
        (
            get_manage_browser_downloads_tool_definition,
            get_manage_browser_downloads_tool_handler,
        ),
    ):
        register_tool(definition, handler, service_instance, agent)
