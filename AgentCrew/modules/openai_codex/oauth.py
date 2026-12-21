import base64
import errno
import json
import math
import os
import stat
import tempfile
import threading
import time
from collections.abc import Callable
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, ClassVar

import httpx2
from loguru import logger

CLIENT_ID = "app_EMoamEEZ73f0CkXaXp7hrann"
AUTH_BASE_URL = "https://auth.openai.com"
DEVICE_CODE_ENDPOINT = f"{AUTH_BASE_URL}/api/accounts/deviceauth/usercode"
DEVICE_TOKEN_ENDPOINT = f"{AUTH_BASE_URL}/api/accounts/deviceauth/token"
DEVICE_VERIFICATION_URL = f"{AUTH_BASE_URL}/codex/device"
DEVICE_REDIRECT_URI = f"{AUTH_BASE_URL}/deviceauth/callback"
TOKEN_ENDPOINT = f"{AUTH_BASE_URL}/oauth/token"
LOCK_TIMEOUT_SECONDS = 35.0
LOCK_POLL_SECONDS = 0.05
DEFAULT_TOKEN_PATH = os.path.expanduser("~/.codex/auth.json")
LEGACY_TOP_LEVEL_KEYS = {
    "openai-codex",
    "access",
    "refresh",
    "expires",
    "type",
    "id_token",
    "account_id",
}


def _finite_number(value: Any) -> bool:
    try:
        return (
            not isinstance(value, bool)
            and isinstance(value, (int, float))
            and math.isfinite(value)
        )
    except OverflowError:
        return False


def _positive_number(value: Any) -> bool:
    return _finite_number(value) and value > 0


def _current_time_ms() -> int:
    return int(time.time() * 1000)


def _current_time_rfc3339() -> str:
    return datetime.now(UTC).isoformat().replace("+00:00", "Z")


def _normalize_refresh_time(value: Any) -> str | None:
    if _positive_number(value):
        try:
            return (
                datetime.fromtimestamp(value / 1000, tz=UTC)
                .isoformat()
                .replace("+00:00", "Z")
            )
        except (OverflowError, OSError, ValueError):
            return None

    if isinstance(value, str):
        stripped = value.strip()
        if not stripped:
            return None
        try:
            datetime.fromisoformat(stripped)
            return stripped.replace("+00:00", "Z")
        except ValueError:
            return None

    return None


def _reject_json_constant(value: str) -> None:
    raise ValueError(f"Invalid JSON constant: {value}")


def _decode_base64url_json(value: str) -> dict[str, Any] | None:
    try:
        padded = value + "=" * (-len(value) % 4)
        decoded = base64.b64decode(
            padded.encode("ascii"), altchars=b"-_", validate=True
        ).decode("utf-8")
        payload = json.loads(decoded, parse_constant=_reject_json_constant)
        if isinstance(payload, dict):
            return payload
    except (ValueError, UnicodeDecodeError, json.JSONDecodeError):
        return None
    return None


def _derive_expires_from_access_token(access_token: str) -> int | None:
    if not isinstance(access_token, str):
        return None

    token_parts = access_token.split(".")
    if len(token_parts) != 3:
        return None

    payload = _decode_base64url_json(token_parts[1])
    if not payload:
        return None

    if "exp" not in payload:
        return None
    exp = payload["exp"]
    if not _finite_number(exp) or not _finite_number(exp * 1000):
        raise ValueError("Invalid Codex OAuth JWT expiry")
    return int(exp * 1000)


def _extract_account_id(data: dict[str, Any]) -> str | None:
    account_id = data.get("account_id")
    if isinstance(account_id, str) and account_id:
        return account_id

    account = data.get("account")
    if isinstance(account, dict):
        nested_account_id = account.get("id") or account.get("account_id")
        if isinstance(nested_account_id, str) and nested_account_id:
            return nested_account_id

    id_token = data.get("id_token")
    if isinstance(id_token, str):
        parts = id_token.split(".")
        claims = _decode_base64url_json(parts[1]) if len(parts) == 3 else None
        if claims:
            auth_claims = claims.get("https://api.openai.com/auth")
            if isinstance(auth_claims, dict):
                nested_id = auth_claims.get("chatgpt_account_id")
                if isinstance(nested_id, str) and nested_id:
                    return nested_id

    return None


class OpenAICodexOAuth:
    _locks_guard = threading.Lock()
    _locks: ClassVar[dict[str, Any]] = {}

    def __init__(self, token_path: str | None = None):
        self.token_path = Path(
            os.path.abspath(os.path.expanduser(token_path or DEFAULT_TOKEN_PATH))
        )
        self._raw: dict[str, Any] = {}
        self._tokens: dict[str, Any] | None = None
        self._load_tokens()

    def _normalize_tokens(
        self,
        raw_tokens: dict[str, Any],
        *,
        auth_mode: Any | None = None,
        last_refresh: Any | None = None,
    ) -> dict[str, Any] | None:
        access_token = raw_tokens.get("access_token", raw_tokens.get("access", ""))
        refresh_token = raw_tokens.get("refresh_token", raw_tokens.get("refresh", ""))
        if not isinstance(access_token, str) or not isinstance(refresh_token, str):
            return None
        if not access_token and not refresh_token:
            return None
        for field in ("expires", "expires_at", "expires_in"):
            if field in raw_tokens and not _finite_number(raw_tokens[field]):
                return None
        expires = raw_tokens.get("expires", raw_tokens.get("expires_at"))
        if expires is None:
            try:
                expires = _derive_expires_from_access_token(access_token)
            except ValueError:
                return None
        if expires is None and "expires_in" in raw_tokens:
            anchor = _normalize_refresh_time(last_refresh)
            try:
                timestamp = datetime.fromisoformat(anchor) if anchor else None
                expires = (
                    timestamp.timestamp() * 1000 + raw_tokens["expires_in"] * 1000
                    if timestamp and timestamp.tzinfo is not None
                    else 0
                )
            except (OverflowError, OSError, ValueError):
                expires = 0
        if expires is not None and not _finite_number(expires):
            return None

        normalized = {
            "type": raw_tokens.get("type") or "oauth",
            "access": access_token,
            "refresh": refresh_token,
        }

        if _finite_number(expires):
            normalized["expires"] = int(expires)
        if "expires_in" in raw_tokens:
            normalized["expires_in"] = raw_tokens["expires_in"]

        id_token = raw_tokens.get("id_token")
        if isinstance(id_token, str) and id_token:
            normalized["id_token"] = id_token

        account_id = raw_tokens.get("account_id")
        if isinstance(account_id, str) and account_id:
            normalized["account_id"] = account_id

        if isinstance(auth_mode, str) and auth_mode:
            normalized["auth_mode"] = auth_mode

        normalized_last_refresh = _normalize_refresh_time(last_refresh)
        if normalized_last_refresh:
            normalized["last_refresh"] = normalized_last_refresh

        return normalized

    def _validate_paths(self) -> None:
        """Reject statically unsafe paths as defense in depth.

        Credential directories and ancestors must be app-managed and not replaceable
        by untrusted users. These lexical checks and final-component O_NOFOLLOW do
        not sandbox same-UID/root replacement of ancestors between checks and I/O.
        """
        paths = tuple((parent, stat.S_ISDIR) for parent in self.token_path.parents) + (
            (self.token_path.parent, stat.S_ISDIR),
            (self.token_path, stat.S_ISREG),
            (self.token_path.with_name(self.token_path.name + ".lock"), stat.S_ISREG),
        )
        for path, is_expected_type in paths:
            try:
                mode = path.lstat().st_mode
            except FileNotFoundError:
                continue
            except OSError as exc:
                raise ValueError("Cannot access Codex OAuth credential path") from exc
            if not is_expected_type(mode):
                raise ValueError(
                    "Unsafe Codex OAuth credential path: symlink or non-regular entry"
                )

    def _prepare_parent(self) -> None:
        self._validate_paths()
        try:
            self.token_path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        except OSError as exc:
            raise ValueError("Cannot create Codex OAuth credential directory") from exc
        self._validate_paths()
        if os.name == "posix":
            self.token_path.parent.chmod(0o700)

    @contextmanager
    def _refresh_lock(self):
        self._validate_paths()
        path = os.path.abspath(self.token_path)
        with self._locks_guard:
            lock = self._locks.setdefault(path, threading.Lock())
        deadline = time.monotonic() + LOCK_TIMEOUT_SECONDS
        if not lock.acquire(timeout=max(0, deadline - time.monotonic())):
            raise ValueError("Codex OAuth credential lock timed out")
        try:
            self._prepare_parent()
            lock_path = self.token_path.with_name(self.token_path.name + ".lock")
            try:
                fd = os.open(
                    lock_path,
                    os.O_CREAT
                    | os.O_RDWR
                    | getattr(os, "O_NONBLOCK", 0)
                    | getattr(os, "O_NOFOLLOW", 0),
                    0o600,
                )
            except OSError as exc:
                raise ValueError("Cannot open Codex OAuth credential lock") from exc
            try:
                if not stat.S_ISREG(os.fstat(fd).st_mode):
                    raise ValueError("Unsafe Codex OAuth credential lock")
                if os.name == "posix":
                    os.fchmod(fd, 0o600)
                if os.name == "posix":
                    import fcntl

                elif os.name == "nt":
                    import msvcrt

                while True:
                    if time.monotonic() >= deadline:
                        raise ValueError("Codex OAuth credential lock timed out")
                    try:
                        if os.name == "posix":
                            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                        elif os.name == "nt":
                            msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
                        break
                    except OSError as exc:
                        if exc.errno not in (errno.EACCES, errno.EAGAIN, errno.EDEADLK):
                            raise
                        remaining = deadline - time.monotonic()
                        if remaining <= 0:
                            raise ValueError(
                                "Codex OAuth credential lock timed out"
                            ) from None
                        time.sleep(min(LOCK_POLL_SECONDS, remaining))
                try:
                    self._validate_paths()
                    yield
                finally:
                    if os.name == "posix":
                        fcntl.flock(fd, fcntl.LOCK_UN)
                    elif os.name == "nt":
                        msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
            finally:
                os.close(fd)
        finally:
            lock.release()

    def _load_tokens(self):
        self._tokens = None
        self._raw = {}
        self._validate_paths()
        try:
            fd = os.open(
                self.token_path,
                os.O_RDONLY
                | getattr(os, "O_NONBLOCK", 0)
                | getattr(os, "O_NOFOLLOW", 0),
            )
            with os.fdopen(fd, encoding="utf-8") as handle:
                if not stat.S_ISREG(os.fstat(handle.fileno()).st_mode):
                    raise ValueError("Unsafe Codex OAuth token file")
                if os.name == "posix":
                    os.fchmod(handle.fileno(), 0o600)
                data = json.load(handle)
        except FileNotFoundError:
            return
        except (OSError, ValueError, UnicodeError):
            logger.warning("Could not load Codex OAuth tokens")
            return
        if not isinstance(data, dict):
            return
        self._raw = data
        for candidate in (data.get("tokens"), data.get("openai-codex"), data):
            if isinstance(candidate, dict):
                self._tokens = self._normalize_tokens(
                    candidate,
                    auth_mode=data.get("auth_mode"),
                    last_refresh=data.get("last_refresh"),
                )
                if self._tokens:
                    return

    def _save_tokens(self, candidate: dict[str, Any] | None = None):
        candidate = self._tokens if candidate is None else candidate
        if not candidate:
            return
        self._prepare_parent()
        existing = self._raw
        top_level = {
            key: value
            for key, value in existing.items()
            if key not in LEGACY_TOP_LEVEL_KEYS
            and key
            not in {
                "tokens",
                "access_token",
                "refresh_token",
                "expires_at",
                "expires_in",
            }
        }
        top_level.setdefault("auth_mode", candidate.get("auth_mode", "chatgpt"))
        top_level["last_refresh"] = candidate.get(
            "last_refresh", _current_time_rfc3339()
        )
        payload = {}
        for source in (existing.get("openai-codex"), existing.get("tokens")):
            if isinstance(source, dict):
                payload.update(source)
        for field in ("access", "refresh", "expires", "expires_at", "expires_in"):
            payload.pop(field, None)
        for source, dest in (
            ("access", "access_token"),
            ("refresh", "refresh_token"),
            ("expires", "expires"),
            ("id_token", "id_token"),
            ("account_id", "account_id"),
        ):
            if source in candidate:
                payload[dest] = candidate[source]
        top_level["tokens"] = payload
        fd, name = tempfile.mkstemp(dir=self.token_path.parent, prefix=".codex-oauth-")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                if os.name == "posix":
                    os.fchmod(handle.fileno(), 0o600)
                else:
                    os.chmod(name, 0o600)
                json.dump(top_level, handle, indent=2, allow_nan=False)
                handle.flush()
                os.fsync(handle.fileno())
            self._validate_paths()
            os.replace(name, self.token_path)
            if os.name == "posix":
                dir_fd = os.open(self.token_path.parent, os.O_RDONLY)
                try:
                    os.fsync(dir_fd)
                finally:
                    os.close(dir_fd)
        finally:
            if os.path.exists(name):
                os.unlink(name)
        self._raw = top_level
        self._tokens = candidate

    @property
    def has_valid_tokens(self) -> bool:
        if not self._tokens:
            return False
        expires = self._tokens.get("expires", 0)
        if "expires" in self._tokens:
            return (
                _finite_number(expires)
                and bool(self.access_token)
                and time.time() * 1000 < expires - 60_000
            )
        return bool(self._tokens.get("access"))

    @property
    def access_token(self) -> str | None:
        if self._tokens:
            return self._tokens.get("access")
        return None

    @property
    def account_id(self) -> str | None:
        """Return the ChatGPT account ID from stored tokens, if available."""
        if self._tokens:
            return self._tokens.get("account_id")
        return None

    def get_valid_access_token(self) -> str | None:
        try:
            with self._refresh_lock():
                self._load_tokens()
                if self.has_valid_tokens:
                    return self.access_token
                if (
                    self._tokens
                    and self._tokens.get("refresh")
                    and self._refresh_token_locked()
                ):
                    return self.access_token
        except (OSError, ValueError):
            logger.error("Codex OAuth credential access failed")
        self._tokens = None
        return None

    def _update_tokens_from_response(self, data: dict[str, Any]) -> dict[str, Any]:
        if not isinstance(data, dict):
            raise TypeError("Invalid Codex OAuth token response")
        expires_in = data.get("expires_in", 3600)
        previous = self._tokens or {}
        if (
            not isinstance(data.get("access_token"), str)
            or not data["access_token"]
            or not _positive_number(expires_in)
            or not math.isfinite((time.time() + expires_in) * 1000)
            or (
                "refresh_token" in data
                and (
                    not isinstance(data["refresh_token"], str)
                    or not data["refresh_token"]
                )
            )
            or any(
                field in data and (not isinstance(data[field], str) or not data[field])
                for field in ("id_token", "account_id")
            )
            or not (data.get("refresh_token") or previous.get("refresh"))
        ):
            raise ValueError("Invalid Codex OAuth token response")
        previous_tokens = self._tokens or {}
        candidate = {
            "type": "oauth",
            "access": data["access_token"],
            "refresh": data.get("refresh_token") or previous_tokens.get("refresh", ""),
            "expires": int((time.time() + expires_in) * 1000),
            "auth_mode": previous_tokens.get("auth_mode", "chatgpt"),
            "last_refresh": _current_time_rfc3339(),
        }

        id_token = data.get("id_token")
        if isinstance(id_token, str) and id_token:
            candidate["id_token"] = id_token
        elif previous_tokens.get("id_token"):
            candidate["id_token"] = previous_tokens["id_token"]

        account_id = _extract_account_id(data) or previous_tokens.get("account_id")
        if isinstance(account_id, str) and account_id:
            candidate["account_id"] = account_id

        return candidate

    def _refresh_token(self) -> bool:
        return bool(self.get_valid_access_token())

    def _refresh_token_locked(self) -> bool:
        if not self._tokens or not self._tokens.get("refresh"):
            return False
        try:
            with httpx2.Client(timeout=30) as client:
                resp = client.post(
                    TOKEN_ENDPOINT,
                    data={
                        "grant_type": "refresh_token",
                        "client_id": CLIENT_ID,
                        "refresh_token": self._tokens["refresh"],
                    },
                    headers={"Content-Type": "application/x-www-form-urlencoded"},
                )
                if resp.status_code != 200:
                    logger.error("Codex OAuth token refresh failed")
                    return False
                candidate = self._update_tokens_from_response(resp.json())
                if candidate["expires"] <= _current_time_ms() + 60_000:
                    raise ValueError("Invalid Codex OAuth expiry")
                self._save_tokens(candidate)
                logger.info("OAuth token refreshed successfully")
                return True
        except Exception:
            self._tokens = None
            logger.error("Codex OAuth token refresh or persistence failed")
            return False

    @classmethod
    def is_available(cls) -> bool:
        """Check whether the user has valid Codex OAuth tokens on disk."""
        try:
            oauth = cls()
            return oauth.has_valid_tokens or bool(
                oauth._tokens and oauth._tokens.get("refresh")
            )
        except Exception:
            return False

    @classmethod
    def get_auth(cls) -> dict[str, str] | None:
        """Return {access_token, account_id} dict if valid OAuth tokens exist."""
        try:
            oauth = cls()
            token = oauth.get_valid_access_token()
            if token:
                return {
                    "access_token": token,
                    "account_id": oauth.account_id or "",
                }
        except Exception:
            return None
        return None

    def login(self, display: Callable[[str], None] = print) -> bool:
        """Authorize through Codex device login without a local callback server."""
        try:
            with httpx2.Client(timeout=30) as client:
                response = client.post(
                    DEVICE_CODE_ENDPOINT,
                    json={"client_id": CLIENT_ID},
                    headers={"Content-Type": "application/json"},
                )
                if response.status_code != 200:
                    logger.error(
                        "Device code request failed with status {}",
                        response.status_code,
                    )
                    return False
                device = response.json()
                if not isinstance(device, dict):
                    raise TypeError("Invalid device code response")
                device_auth_id = device.get("device_auth_id")
                user_code = device.get("user_code") or device.get("usercode")
                raw_interval = device.get("interval")
                if (
                    not isinstance(device_auth_id, str)
                    or not device_auth_id
                    or not isinstance(user_code, str)
                    or not user_code
                    or isinstance(raw_interval, bool)
                    or not isinstance(raw_interval, (str, int))
                ):
                    raise ValueError("Invalid device code response")
                interval = int(raw_interval)
                if interval <= 0:
                    raise ValueError("Invalid device code response")

                display(f"Open {DEVICE_VERIFICATION_URL} and sign in to ChatGPT.")
                display(
                    f"Enter this one-time code (expires in 15 minutes): {user_code}"
                )
                display(
                    "Only enter this code if you initiated this login in AgentCrew."
                )

                deadline = time.monotonic() + 15 * 60
                while True:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        logger.error("Device authorization timed out after 15 minutes")
                        return False
                    response = client.post(
                        DEVICE_TOKEN_ENDPOINT,
                        json={
                            "device_auth_id": device_auth_id,
                            "user_code": user_code,
                        },
                        headers={"Content-Type": "application/json"},
                        timeout=min(30, remaining),
                    )
                    if response.status_code == 200:
                        code_data = response.json()
                        if not isinstance(code_data, dict) or not all(
                            isinstance(code_data.get(field), str) and code_data[field]
                            for field in (
                                "authorization_code",
                                "code_challenge",
                                "code_verifier",
                            )
                        ):
                            raise ValueError("Invalid device authorization response")
                        break
                    if response.status_code not in (403, 404):
                        logger.error(
                            "Device authorization failed with status {}",
                            response.status_code,
                        )
                        return False
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        logger.error("Device authorization timed out after 15 minutes")
                        return False
                    time.sleep(min(interval, remaining))

                response = client.post(
                    TOKEN_ENDPOINT,
                    data={
                        "grant_type": "authorization_code",
                        "client_id": CLIENT_ID,
                        "code": code_data["authorization_code"],
                        "redirect_uri": DEVICE_REDIRECT_URI,
                        "code_verifier": code_data["code_verifier"],
                    },
                    headers={"Content-Type": "application/x-www-form-urlencoded"},
                )
                if response.status_code != 200:
                    logger.error(
                        "Token exchange failed with status {}", response.status_code
                    )
                    return False
                tokens = response.json()
                if not isinstance(tokens, dict) or not all(
                    isinstance(tokens.get(field), str) and tokens[field]
                    for field in ("access_token", "refresh_token", "id_token")
                ):
                    raise ValueError("Invalid token exchange response")
                with self._refresh_lock():
                    self._load_tokens()
                    candidate = self._update_tokens_from_response(tokens)
                    try:
                        self._save_tokens(candidate)
                    except Exception:
                        self._tokens = None
                        raise
                logger.info("OpenAI Codex OAuth authentication successful")
                return True
        except KeyboardInterrupt:
            logger.info("Device authorization cancelled")
            return False
        except (httpx2.HTTPError, OSError, ValueError, TypeError) as exc:
            logger.error("Device authorization failed: {}", type(exc).__name__)
            return False
