"""Bounded, payload-free network observations for one listener connection."""

from collections import OrderedDict, deque
from dataclasses import dataclass
from hashlib import sha256
from math import isfinite
from threading import Lock
from typing import Any

NETWORK_BUFFER_SIZE = 500
MAX_INFLIGHT_REQUESTS = 500
_METHODS = frozenset(
    {"GET", "HEAD", "POST", "PUT", "DELETE", "CONNECT", "OPTIONS", "TRACE", "PATCH"}
)
_RESOURCE_TYPES = {
    name.casefold(): name
    for name in (
        "Document",
        "Stylesheet",
        "Image",
        "Media",
        "Font",
        "Script",
        "TextTrack",
        "XHR",
        "Fetch",
        "Prefetch",
        "EventSource",
        "WebSocket",
        "Manifest",
        "SignedExchange",
        "Ping",
        "CSPViolationReport",
        "Preflight",
        "FedCM",
        "Other",
    )
}
_EVENTS = frozenset(
    {
        "Network.requestWillBeSent",
        "Network.responseReceived",
        "Network.loadingFinished",
        "Network.loadingFailed",
    }
)


def _number(value: Any) -> float | None:
    if type(value) not in (int, float):
        return None
    try:
        number = float(value)
    except OverflowError:
        return None
    return number if isfinite(number) and 0 <= number <= 1e12 else None


def _status(value: Any) -> int | None:
    number = _number(value)
    return (
        int(number)
        if number is not None and number.is_integer() and 100 <= number <= 599
        else None
    )


def _resource_type(value: Any) -> str:
    return (
        _RESOURCE_TYPES.get(value.casefold(), "Other")
        if isinstance(value, str)
        else "Other"
    )


@dataclass
class _Request:
    method: str
    resource_type: str
    started: float | None
    status: int | None = None


class NetworkListener:
    """Retain completed request hops, never raw events or request identifiers.

    Request identifiers are fingerprinted only for bounded in-flight correlation.
    Redirect hops produce separate rows. Reconnect/target replacement clears both
    the history and in-flight state; incomplete evicted requests are discarded.
    """

    def __init__(self) -> None:
        self._lock = Lock()
        self._buffer: deque[tuple[int, dict[str, Any]]] = deque(
            maxlen=NETWORK_BUFFER_SIZE
        )
        self._inflight: OrderedDict[bytes, _Request] = OrderedDict()
        self._counter = 0
        self._cursor = 0

    def reset(self) -> None:
        with self._lock:
            self._buffer.clear()
            self._inflight.clear()
            self._counter = 0
            self._cursor = 0

    def dispatch(self, method: str, params: dict[str, Any]) -> None:
        if method not in _EVENTS:
            return
        request_id = params.get("requestId")
        if not isinstance(request_id, str) or not 0 < len(request_id) <= 512:
            return
        key = sha256(request_id.encode("utf-8", errors="replace")).digest()
        with self._lock:
            if method == "Network.requestWillBeSent":
                previous = self._inflight.pop(key, None)
                redirect = params.get("redirectResponse")
                if previous is not None and isinstance(redirect, dict):
                    previous.status = _status(redirect.get("status"))
                    self._finish(previous, params.get("timestamp"), "redirected")
                request = params.get("request")
                if not isinstance(request, dict):
                    return
                verb = request.get("method")
                verb = (
                    verb.upper()
                    if isinstance(verb, str) and len(verb) <= 16
                    else "OTHER"
                )
                self._inflight[key] = _Request(
                    method=verb if verb in _METHODS else "OTHER",
                    resource_type=_resource_type(params.get("type")),
                    started=_number(params.get("timestamp")),
                )
                if len(self._inflight) > MAX_INFLIGHT_REQUESTS:
                    self._inflight.popitem(last=False)
                return
            request = self._inflight.get(key)
            if request is None:
                return
            if method == "Network.responseReceived":
                response = params.get("response")
                if isinstance(response, dict):
                    request.status = _status(response.get("status"))
                request.resource_type = _resource_type(params.get("type"))
                return
            self._inflight.pop(key)
            if method == "Network.loadingFailed":
                request.resource_type = _resource_type(params.get("type"))
                state = "canceled" if params.get("canceled") is True else "failed"
            else:
                state = "finished"
            self._finish(request, params.get("timestamp"), state)

    def _finish(self, request: _Request, timestamp: Any, state: str) -> None:
        ended = _number(timestamp)
        duration = None
        if ended is not None and request.started is not None:
            duration = round(
                min(86_400_000, max(0, (ended - request.started) * 1000)), 3
            )
        self._counter += 1
        self._buffer.append(
            (
                self._counter,
                {
                    "method": request.method,
                    "status": request.status,
                    "resource_type": request.resource_type,
                    "duration_ms": duration,
                    "state": state,
                },
            )
        )

    def get_logs(
        self,
        limit: int = 50,
        resource_types: list[str] | None = None,
        status_min: int | None = None,
        since_last_read: bool = True,
    ) -> list[dict[str, Any]]:
        """Read copies of metadata rows, consuming the snapshot before filtering.

        Like console logs, the cursor is shared by all callers. Filtered-out and
        limit-truncated rows are consumed too; full reads do not move the cursor.
        """
        if type(limit) is not int or not 1 <= limit <= NETWORK_BUFFER_SIZE:
            raise ValueError("Network log limit must be between 1 and 500")
        if type(since_last_read) is not bool:
            raise ValueError("since_last_read must be a boolean")
        if status_min is not None and (
            type(status_min) is not int or not 100 <= status_min <= 599
        ):
            raise ValueError("status_min must be an HTTP status between 100 and 599")
        selected = None
        if resource_types is not None:
            if not isinstance(resource_types, list) or any(
                not isinstance(value, str) or value.casefold() not in _RESOURCE_TYPES
                for value in resource_types
            ):
                raise ValueError("resource_types must contain CDP resource types")
            selected = {value.casefold() for value in resource_types}
        with self._lock:
            rows = [
                dict(row)
                for counter, row in self._buffer
                if not since_last_read or counter > self._cursor
            ]
            if since_last_read:
                self._cursor = self._counter
        if selected:
            rows = [row for row in rows if row["resource_type"].casefold() in selected]
        if status_min is not None:
            rows = [
                row
                for row in rows
                if row["status"] is not None and row["status"] >= status_min
            ]
        return rows[-limit:]
