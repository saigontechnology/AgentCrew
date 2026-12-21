import asyncio
import base64
import json
import multiprocessing
import os
import stat
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
from loguru import logger

from AgentCrew.modules.openai_codex import oauth as oauth_module
from AgentCrew.modules.openai_codex.oauth import OpenAICodexOAuth
from AgentCrew.modules.openai_codex.service import OpenAICodexService


def _write(path, **updates):
    data = {
        "auth_mode": "chatgpt",
        "last_refresh": "2024-04-07T16:00:00Z",
        "custom": {"keep": True},
        "tokens": {
            "access_token": "old-access",
            "refresh_token": "old-refresh",
            "expires": 1,
            "account_id": "account-1",
            "id_token": "old-id",
            "unknown": "keep",
        },
    }
    data["tokens"].update(updates)
    path.write_text(json.dumps(data))
    return data


def _client(monkeypatch, data=None, status=200):
    client = MagicMock()
    client.__enter__.return_value = client
    client.post.return_value = SimpleNamespace(status_code=status, json=lambda: data)
    monkeypatch.setattr(oauth_module.httpx2, "Client", lambda **kwargs: client)
    return client


def _rotation_worker(path, barrier, count, results):
    oauth = OpenAICodexOAuth(path)

    class Client:
        def __init__(self, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def post(self, *args, **kwargs):
            assert kwargs["data"]["refresh_token"] == "old-refresh"
            with count.get_lock():
                count.value += 1
            time.sleep(0.1)
            return SimpleNamespace(
                status_code=200,
                json=lambda: {
                    "access_token": "new-access",
                    "refresh_token": "new-refresh",
                    "expires_in": 3600,
                },
            )

    oauth_module.httpx2.Client = Client
    barrier.wait(timeout=15)
    results.put(oauth.get_valid_access_token())


@pytest.mark.skipif(os.name != "posix", reason="POSIX process locking")
def test_two_stale_processes_rotate_once(tmp_path):
    path = tmp_path / "auth.json"
    _write(path)
    ctx = multiprocessing.get_context("spawn")
    barrier = ctx.Barrier(2)
    count = ctx.Value("i", 0)
    results = ctx.Queue()
    processes = [
        ctx.Process(target=_rotation_worker, args=(str(path), barrier, count, results))
        for _ in range(2)
    ]
    try:
        for process in processes:
            process.start()
        for process in processes:
            process.join(timeout=25)
            assert process.exitcode == 0
        assert [results.get(timeout=2) for _ in processes] == ["new-access"] * 2
        assert count.value == 1
        saved = json.loads(path.read_text())
        assert saved["tokens"]["expires"] > time.time() * 1000 + 3_000_000
        fresh = OpenAICodexOAuth(str(path))
        assert fresh.has_valid_tokens
        assert fresh.get_valid_access_token() == "new-access"
        assert fresh._tokens["refresh"] == "new-refresh"
    finally:
        for process in processes:
            if process.is_alive():
                process.terminate()
                process.join()
        results.close()


def test_threads_share_canonical_lock_and_stable_inode(tmp_path, monkeypatch):
    path = tmp_path / "auth.json"
    _write(path)
    first = OpenAICodexOAuth(str(path))
    second = OpenAICodexOAuth(str(tmp_path / "." / "auth.json"))
    client = _client(monkeypatch, {"access_token": "new", "expires_in": 3600})
    with ThreadPoolExecutor(2) as pool:
        assert list(
            pool.map(lambda oauth: oauth.get_valid_access_token(), [first, second])
        ) == ["new", "new"]
    inode = path.with_name("auth.json.lock").stat().st_ino
    assert first.get_valid_access_token() == "new"
    assert path.with_name("auth.json.lock").stat().st_ino == inode
    assert client.post.call_count == 1


@pytest.mark.parametrize("replacement", [None, "{secret malformed JSON", "[]"])
def test_cached_valid_state_is_not_used_after_disk_loss(
    tmp_path, monkeypatch, replacement
):
    path = tmp_path / "auth.json"
    _write(path, expires=int((time.time() + 3600) * 1000))
    oauth = OpenAICodexOAuth(str(path))
    assert oauth.has_valid_tokens
    if replacement is None:
        path.unlink()
    else:
        path.write_text(replacement)
    client = _client(monkeypatch)
    assert oauth.get_valid_access_token() is None
    assert oauth.access_token is None
    client.post.assert_not_called()


def test_latest_disk_identity_and_rotation_are_loaded(tmp_path, monkeypatch):
    path = tmp_path / "auth.json"
    _write(path)
    oauth = OpenAICodexOAuth(str(path))
    _write(
        path,
        access_token="other-access",
        refresh_token="other-refresh",
        account_id="other-account",
        expires=int((time.time() + 3600) * 1000),
    )
    client = _client(monkeypatch)
    assert oauth.get_valid_access_token() == "other-access"
    assert oauth.account_id == "other-account"
    client.post.assert_not_called()


@pytest.mark.parametrize(
    "data",
    [
        None,
        [],
        {},
        {"access_token": True},
        {"access_token": "new", "refresh_token": 42},
        {"access_token": "new", "refresh_token": ""},
        *[
            {"access_token": "new", "expires_in": value}
            for value in (True, "3600", 0, -1, float("nan"), float("inf"), 1e308)
        ],
    ],
)
def test_malformed_refresh_fails_closed(tmp_path, monkeypatch, data):
    path = tmp_path / "auth.json"
    original = _write(path)
    _client(monkeypatch, data)
    oauth = OpenAICodexOAuth(str(path))
    assert oauth.get_valid_access_token() is None
    assert oauth.access_token is None
    assert json.loads(path.read_text()) == original


@pytest.mark.parametrize(
    "failure", ["http", "json", "network", "replace", "file_fsync", "parent_fsync"]
)
def test_failure_is_sanitized_and_does_not_publish_unsaved_state(
    tmp_path, monkeypatch, failure
):
    path = tmp_path / "auth.json"
    _write(path)
    oauth = OpenAICodexOAuth(str(path))
    client = _client(
        monkeypatch,
        {
            "access_token": "secret-new",
            "refresh_token": "secret-refresh",
            "expires_in": 3600,
        },
    )
    if failure == "http":
        client.post.return_value = SimpleNamespace(
            status_code=401, text="secret-response"
        )
    elif failure == "json":
        client.post.return_value.json = MagicMock(
            side_effect=ValueError("secret-response")
        )
    elif failure == "network":
        client.post.side_effect = oauth_module.httpx2.ConnectError("secret-response")
    elif failure == "replace":
        monkeypatch.setattr(
            oauth_module.os,
            "replace",
            MagicMock(side_effect=OSError("secret-response")),
        )
    elif failure in ("file_fsync", "parent_fsync"):
        original_fsync = os.fsync

        def fail_fsync(fd):
            directory = stat.S_ISDIR(os.fstat(fd).st_mode)
            if directory == (failure == "parent_fsync"):
                raise OSError("secret-response")
            return original_fsync(fd)

        monkeypatch.setattr(oauth_module.os, "fsync", fail_fsync)
    lines = []
    sink = logger.add(lines.append, format="{message}")
    try:
        assert oauth.get_valid_access_token() is None
        assert oauth.access_token is None
    finally:
        logger.remove(sink)
    assert "secret-" not in "\n".join(lines)
    assert "successfully" not in "\n".join(lines)
    assert not list(tmp_path.glob(".codex-oauth-*"))


@pytest.mark.parametrize("layout", ["tokens", "openai-codex", "flat"])
def test_save_normalizes_aliases_and_preserves_metadata(tmp_path, monkeypatch, layout):
    path = tmp_path / "auth.json"
    legacy = {
        "access": "old-access",
        "refresh": "old-refresh",
        "expires": 1,
        "expires_at": 2,
        "expires_in": 3,
        "id_token": "old-id",
        "account_id": "account-1",
        "unknown": "keep",
    }
    data = {layout: legacy} if layout != "flat" else dict(legacy)
    data.update(
        auth_mode="custom-mode",
        last_refresh="2024-04-07T16:00:00Z",
        custom={"keep": True},
    )
    path.write_text(json.dumps(data))
    _client(
        monkeypatch,
        {"access_token": "new", "refresh_token": "rotated", "expires_in": 3600},
    )
    oauth = OpenAICodexOAuth(str(path))
    assert oauth.get_valid_access_token() == "new"
    saved = json.loads(path.read_text())
    assert saved["auth_mode"] == "custom-mode"
    assert saved["custom"] == {"keep": True}
    tokens = saved["tokens"]
    assert tokens["id_token"] == "old-id"
    assert tokens["account_id"] == "account-1"
    assert saved.get("unknown", tokens.get("unknown")) == "keep"
    assert not {"access", "refresh", "expires_at", "expires_in"}.intersection(tokens)
    assert not {
        "access",
        "refresh",
        "expires",
        "expires_at",
        "expires_in",
        "openai-codex",
    }.intersection(saved)
    assert OpenAICodexOAuth(str(path)).has_valid_tokens


@pytest.mark.skipif(os.name != "posix", reason="POSIX permissions and paths")
@pytest.mark.parametrize(
    "entry",
    [
        "token_symlink",
        "lock_symlink",
        "parent_symlink",
        "ancestor_symlink",
        "token_fifo",
        "lock_fifo",
        "token_directory",
        "lock_directory",
    ],
)
def test_rejects_unsafe_paths(tmp_path, entry):
    parent = tmp_path / "private"
    parent.mkdir()
    path = parent / "auth.json"
    target = tmp_path / "untouched"
    target.write_text("secret")
    if entry == "parent_symlink":
        parent.rmdir()
        parent.symlink_to(tmp_path, target_is_directory=True)
    elif entry == "ancestor_symlink":
        link = tmp_path / "link"
        link.symlink_to(parent, target_is_directory=True)
        path = link / "nested" / "auth.json"
    else:
        unsafe = path.with_name("auth.json.lock") if entry.startswith("lock") else path
        if entry.endswith("symlink"):
            unsafe.symlink_to(target)
        elif entry.endswith("fifo"):
            os.mkfifo(unsafe)
        else:
            unsafe.mkdir()
    with pytest.raises(ValueError, match="Unsafe"):
        OpenAICodexOAuth(str(path))
    assert target.read_text() == "secret"


def test_atomic_readers_and_permissions(tmp_path):
    path = tmp_path / "private" / "auth.json"
    oauth = OpenAICodexOAuth(str(path))
    oauth._tokens = {
        "access": "a",
        "refresh": "r",
        "expires": int((time.time() + 3600) * 1000),
    }
    with oauth._refresh_lock():
        oauth._save_tokens()
    errors = []
    stop = threading.Event()

    def read():
        while not stop.is_set():
            try:
                assert json.loads(path.read_text())["tokens"]["access_token"] in (
                    "a",
                    "b",
                )
            except Exception as exc:
                errors.append(type(exc).__name__)

    reader = threading.Thread(target=read)
    reader.start()
    try:
        for index in range(50):
            with oauth._refresh_lock():
                oauth._tokens["access"] = "a" if index % 2 else "b"
                oauth._save_tokens()
    finally:
        stop.set()
        reader.join(timeout=5)
    assert not errors
    if os.name == "posix":
        assert stat.S_IMODE(path.parent.stat().st_mode) == 0o700
        assert stat.S_IMODE(path.stat().st_mode) == 0o600
        assert stat.S_IMODE(path.with_name("auth.json.lock").stat().st_mode) == 0o600


def test_expired_refreshable_available_without_network(tmp_path, monkeypatch):
    path = tmp_path / "auth.json"
    _write(path)
    monkeypatch.setattr(oauth_module, "DEFAULT_TOKEN_PATH", str(path))
    client = _client(monkeypatch)
    assert OpenAICodexOAuth.is_available()
    client.post.assert_not_called()


@pytest.mark.parametrize("value", [True, "3600", float("nan"), float("inf"), [], {}])
def test_invalid_disk_expiry_is_rejected(tmp_path, value):
    path = tmp_path / "auth.json"
    _write(path, expires=value)
    assert OpenAICodexOAuth(str(path))._tokens is None


def test_service_updates_token_and_account_and_fails_closed():
    service = OpenAICodexService.__new__(OpenAICodexService)
    service.client = SimpleNamespace(api_key="old")
    service._extra_headers = {"ChatGPT-Account-ID": "old-account", "Other": "keep"}
    service._oauth = SimpleNamespace(
        get_valid_access_token=lambda: "renewed", account_id="new-account"
    )
    service._ensure_valid_token()
    assert service.client.api_key == "renewed"
    assert service._extra_headers == {
        "ChatGPT-Account-ID": "new-account",
        "Other": "keep",
    }
    service._oauth.account_id = None
    service._ensure_valid_token()
    assert service._extra_headers == {"Other": "keep"}
    service._oauth.get_valid_access_token = lambda: None
    with pytest.raises(ValueError, match="could not be refreshed"):
        service._ensure_valid_token()


def test_service_initialization_fails_without_valid_credentials(tmp_path):
    with pytest.raises(ValueError, match="No valid"):
        OpenAICodexService(str(tmp_path / "auth.json"))


@pytest.mark.parametrize("expiry", [0, -1])
def test_nonpositive_expiry_can_refresh(tmp_path, monkeypatch, expiry):
    path = tmp_path / "auth.json"
    _write(path, expires=expiry)
    _client(monkeypatch, {"access_token": "new", "expires_in": 3600})
    oauth = OpenAICodexOAuth(str(path))
    assert not oauth.has_valid_tokens
    assert oauth.get_valid_access_token() == "new"


def test_unrepresentable_numbers_and_timestamp_do_not_raise(tmp_path):
    path = tmp_path / "auth.json"
    _write(path, expires=10**1000)
    assert OpenAICodexOAuth(str(path))._tokens is None
    data = _write(path, expires=1)
    data["last_refresh"] = 1e300
    path.write_text(json.dumps(data))
    assert OpenAICodexOAuth(str(path))._tokens["expires"] == 1


@pytest.mark.parametrize("field", ["id_token", "account_id"])
def test_malformed_optional_response_metadata_fails_closed(
    tmp_path, monkeypatch, field
):
    path = tmp_path / "auth.json"
    _write(path)
    _client(monkeypatch, {"access_token": "new", field: ["invalid"]})
    assert OpenAICodexOAuth(str(path)).get_valid_access_token() is None


@pytest.mark.asyncio
async def test_service_stream_does_not_call_provider_after_refresh_failure():
    service = OpenAICodexService.__new__(OpenAICodexService)
    create = MagicMock()
    service.client = SimpleNamespace(
        api_key="stale", responses=SimpleNamespace(create=create)
    )
    service._oauth = SimpleNamespace(
        get_valid_access_token=lambda: None, account_id="account-1"
    )
    with pytest.raises(ValueError, match="could not be refreshed"):
        await service.stream_assistant_response([])
    create.assert_not_called()


def test_get_auth_reloads_shared_file(tmp_path, monkeypatch):
    path = tmp_path / "auth.json"
    _write(path, expires=int((time.time() + 3600) * 1000))
    monkeypatch.setattr(oauth_module, "DEFAULT_TOKEN_PATH", str(path))
    assert OpenAICodexOAuth.get_auth() == {
        "access_token": "old-access",
        "account_id": "account-1",
    }
    path.unlink()
    assert OpenAICodexOAuth.get_auth() is None


def _hold_process_lock(path, ready, release):
    import fcntl

    with open(path, "a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        ready.set()
        release.wait(timeout=10)


def test_held_thread_lock_times_out_and_recovers(tmp_path, monkeypatch):
    path = tmp_path / "auth.json"
    _write(path, expires=int((time.time() + 3600) * 1000))
    oauth = OpenAICodexOAuth(str(path))
    monkeypatch.setattr(oauth_module, "LOCK_TIMEOUT_SECONDS", 0.08)
    with oauth._refresh_lock(), ThreadPoolExecutor(max_workers=1) as pool:
        start = time.monotonic()
        assert pool.submit(oauth.get_valid_access_token).result(timeout=1) is None
        assert 0.05 <= time.monotonic() - start < 0.7
    assert oauth.get_valid_access_token() == "old-access"


@pytest.mark.skipif(os.name != "posix", reason="POSIX process locking")
def test_separate_process_lock_times_out_closes_fd_and_recovers(tmp_path, monkeypatch):
    path = tmp_path / "auth.json"
    _write(path, expires=int((time.time() + 3600) * 1000))
    oauth = OpenAICodexOAuth(str(path))
    monkeypatch.setattr(oauth_module, "LOCK_TIMEOUT_SECONDS", 0.08)
    ctx = multiprocessing.get_context("spawn")
    ready, release = ctx.Event(), ctx.Event()
    process = ctx.Process(
        target=_hold_process_lock, args=(str(path) + ".lock", ready, release)
    )
    process.start()
    try:
        assert ready.wait(timeout=5)
        real_close = os.close
        closed = []

        def close(fd):
            closed.append(fd)
            return real_close(fd)

        monkeypatch.setattr(oauth_module.os, "close", close)
        start = time.monotonic()
        assert oauth.get_valid_access_token() is None
        assert 0.05 <= time.monotonic() - start < 0.7
        assert len(closed) == 1
        with pytest.raises(OSError):
            os.fstat(closed[0])
        lock = oauth._locks[str(path)]
        assert lock.acquire(blocking=False)
        lock.release()
    finally:
        release.set()
        process.join(timeout=5)
        if process.is_alive():
            process.terminate()
            process.join(timeout=5)
    assert process.exitcode == 0
    assert oauth.get_valid_access_token() == "old-access"


@pytest.mark.skipif(os.name != "posix", reason="POSIX process locking")
def test_thread_and_os_acquisition_share_one_deadline(tmp_path, monkeypatch):
    import errno
    import fcntl

    path = tmp_path / "auth.json"
    oauth = OpenAICodexOAuth(str(path))
    clock = [0.0]

    class DelayedLock:
        def acquire(self, timeout):
            assert timeout == 0.1
            clock[0] += 0.07
            return True

        def release(self):
            pass

    oauth._locks[str(path)] = DelayedLock()
    monkeypatch.setattr(oauth_module, "LOCK_TIMEOUT_SECONDS", 0.1)
    monkeypatch.setattr(oauth_module.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(
        oauth_module.time, "sleep", lambda wait: clock.__setitem__(0, clock[0] + wait)
    )
    monkeypatch.setattr(
        fcntl, "flock", MagicMock(side_effect=BlockingIOError(errno.EAGAIN, "held"))
    )
    with pytest.raises(ValueError, match="timed out"), oauth._refresh_lock():
        pytest.fail("Lock must not be acquired")
    assert clock[0] == pytest.approx(0.1)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "method", ["stream_assistant_response", "process_message", "get_usage"]
)
async def test_async_requests_keep_heartbeat_responsive_with_held_lock(
    tmp_path, monkeypatch, method
):
    path = tmp_path / "auth.json"
    _write(path)
    oauth = OpenAICodexOAuth(str(path))
    monkeypatch.setattr(oauth_module, "LOCK_TIMEOUT_SECONDS", 0.25)
    service = OpenAICodexService.__new__(OpenAICodexService)
    service._oauth = oauth
    create = AsyncMock()
    service.client = SimpleNamespace(
        api_key="stale", responses=SimpleNamespace(create=create)
    )
    service._extra_headers = None
    args = () if method == "get_usage" else ([],)
    with oauth._refresh_lock():
        task = asyncio.create_task(getattr(service, method)(*args))
        try:
            start = time.monotonic()
            await asyncio.sleep(0.03)
            assert time.monotonic() - start < 0.15
            assert not task.done()
            with pytest.raises(ValueError, match="could not be refreshed"):
                await asyncio.wait_for(task, timeout=1)
        finally:
            if not task.done():
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)
    create.assert_not_called()


def _jwt_payload(value):
    payload = base64.urlsafe_b64encode(value).decode().rstrip("=")
    return f"header.{payload}.signature"


def _jwt_exp(value):
    return _jwt_payload(json.dumps({"exp": value}).encode())


def _relative(path, anchor=None, refresh=True, **updates):
    tokens = {"access_token": "opaque", "expires_in": 3600, **updates}
    if refresh:
        tokens["refresh_token"] = "old-refresh"
    data = {"tokens": tokens}
    if anchor is not None:
        data["last_refresh"] = anchor
    path.write_text(json.dumps(data))
    return data


@pytest.mark.parametrize(
    "anchor", [1_000_000, "1970-01-01T00:16:40Z", "1970-01-01T01:16:40+01:00"]
)
def test_relative_expiry_is_stable_across_reloads_and_refreshes(
    tmp_path, monkeypatch, anchor
):
    path = tmp_path / "auth.json"
    _relative(path, anchor)
    monkeypatch.setattr(oauth_module.time, "time", lambda: 1000)
    oauth = OpenAICodexOAuth(str(path))
    assert oauth._tokens["expires"] == 4_600_000
    assert oauth._tokens["expires_in"] == 3600
    assert oauth.has_valid_tokens
    monkeypatch.setattr(oauth_module.time, "time", lambda: 5000)
    oauth._load_tokens()
    assert oauth._tokens["expires"] == 4_600_000
    assert not oauth.has_valid_tokens
    client = _client(monkeypatch, {"access_token": "new", "expires_in": 3600})
    assert oauth.get_valid_access_token() == "new"
    client.post.assert_called_once()
    saved = json.loads(path.read_text())["tokens"]
    assert saved["expires"] == 8_600_000
    assert "expires_in" not in saved


@pytest.mark.parametrize("anchor", [None, "bad", True, "1970-01-01T00:16:40", 1e300])
@pytest.mark.parametrize("refresh", [True, False])
def test_ambiguous_relative_material_requires_refresh(
    tmp_path, monkeypatch, anchor, refresh
):
    path = tmp_path / "auth.json"
    original = _relative(path, anchor, refresh)
    client = _client(monkeypatch, {"access_token": "new", "expires_in": 3600})
    oauth = OpenAICodexOAuth(str(path))
    assert not oauth.has_valid_tokens
    assert oauth._raw == original
    assert oauth._tokens["expires_in"] == 3600
    assert oauth.get_valid_access_token() == ("new" if refresh else None)
    assert client.post.call_count == int(refresh)


@pytest.mark.parametrize("expiry", [0, -1])
@pytest.mark.parametrize("refresh", [True, False])
@pytest.mark.parametrize("padded", [True, False])
def test_nonpositive_jwt_expiry_is_known_expired(
    tmp_path, monkeypatch, expiry, refresh, padded
):
    path = tmp_path / "auth.json"
    access = _jwt_exp(expiry)
    if padded:
        header, payload, signature = access.split(".")
        payload += "=" * (-len(payload) % 4)
        access = f"{header}.{payload}.{signature}"
    _relative(path, refresh=refresh, access_token=access)
    client = _client(monkeypatch, {"access_token": "new", "expires_in": 3600})
    oauth = OpenAICodexOAuth(str(path))
    assert oauth._tokens["expires"] == expiry * 1000
    assert not oauth.has_valid_tokens
    assert oauth.get_valid_access_token() == ("new" if refresh else None)
    assert client.post.call_count == int(refresh)


@pytest.mark.parametrize("expiry", [None, True, False, "3600", [], {}, 1e308])
def test_malformed_present_jwt_expiry_rejects_material(tmp_path, monkeypatch, expiry):
    path = tmp_path / "auth.json"
    _relative(path, anchor=1_000_000, access_token=_jwt_exp(expiry))
    client = _client(monkeypatch)
    oauth = OpenAICodexOAuth(str(path))
    assert oauth._tokens is None
    assert oauth.get_valid_access_token() is None
    client.post.assert_not_called()


@pytest.mark.parametrize("field", ["expires", "expires_at", "expires_in"])
@pytest.mark.parametrize("value", [None, True, "3600", float("nan"), float("inf")])
def test_all_recognized_expiry_fields_validated_even_when_unused(
    tmp_path, field, value
):
    path = tmp_path / "auth.json"
    fields = {"expires": 9_999_999_999_999, field: value}
    _relative(path, **fields)
    assert OpenAICodexOAuth(str(path))._tokens is None


def test_expiry_precedence_is_absolute_then_jwt_then_relative(tmp_path):
    path = tmp_path / "auth.json"
    _relative(
        path,
        anchor=1_000_000,
        access_token=_jwt_exp(7000),
        expires=9_000_000,
        expires_at=8_000_000,
    )
    assert OpenAICodexOAuth(str(path))._tokens["expires"] == 9_000_000
    _relative(path, anchor=1_000_000, access_token=_jwt_exp(7000), expires_at=8_000_000)
    assert OpenAICodexOAuth(str(path))._tokens["expires"] == 8_000_000
    _relative(path, anchor=1_000_000, access_token=_jwt_exp(7000))
    assert OpenAICodexOAuth(str(path))._tokens["expires"] == 7_000_000


@pytest.mark.parametrize("operation", ["refresh", "login"])
@pytest.mark.parametrize("stage", ["file", "directory"])
@pytest.mark.parametrize("fail", [False, True])
def test_candidates_not_observable_before_durable_save(
    tmp_path, monkeypatch, operation, stage, fail
):
    if stage == "directory" and os.name != "posix":
        pytest.skip("POSIX directory fsync")
    path = tmp_path / "auth.json"
    original = _write(path)
    oauth = OpenAICodexOAuth(str(path))
    response = {
        "access_token": "candidate",
        "refresh_token": "rotated",
        "id_token": "new-id",
        "account_id": "new-account",
        "expires_in": 3600,
    }
    client = _client(monkeypatch, response)
    if operation == "login":
        client.post.side_effect = [
            SimpleNamespace(
                status_code=200,
                json=lambda: {
                    "device_auth_id": "test-device",
                    "user_code": "test-code",
                    "interval": 1,
                },
            ),
            SimpleNamespace(
                status_code=200,
                json=lambda: {
                    "authorization_code": "test-code",
                    "code_challenge": "test-challenge",
                    "code_verifier": "test-verifier",
                },
            ),
            SimpleNamespace(status_code=200, json=lambda: response),
        ]
    real_fsync = os.fsync
    paused, release = threading.Event(), threading.Event()

    def fsync(fd):
        if stat.S_ISDIR(os.fstat(fd).st_mode) == (stage == "directory"):
            paused.set()
            assert release.wait(timeout=3)
            if fail:
                raise OSError("test persistence failure")
        return real_fsync(fd)

    monkeypatch.setattr(oauth_module.os, "fsync", fsync)
    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(
            oauth.get_valid_access_token
            if operation == "refresh"
            else lambda: oauth.login(display=lambda _: None)
        )
        try:
            assert paused.wait(timeout=3)
            assert oauth.access_token == "old-access"
            assert oauth.account_id == "account-1"
            assert not oauth.has_valid_tokens
            assert oauth._raw == original
        finally:
            release.set()
        result = future.result(timeout=3)
    if fail:
        if operation == "refresh":
            assert result is None
        else:
            assert result is False
        assert oauth.access_token is None
        assert oauth.account_id is None
        assert oauth._raw == original
    else:
        assert result == ("candidate" if operation == "refresh" else True)
        assert oauth.access_token == "candidate"
        assert oauth.account_id == "new-account"
        assert oauth.has_valid_tokens
        assert oauth._raw == json.loads(path.read_text())


@pytest.mark.asyncio
async def test_usage_validates_once_and_uses_validated_token(monkeypatch):
    from AgentCrew.modules.openai_codex import service as service_module

    service = OpenAICodexService.__new__(OpenAICodexService)
    validate = MagicMock(return_value="renewed")
    service._oauth = SimpleNamespace(
        get_valid_access_token=validate, account_id="account-1"
    )
    service.client = SimpleNamespace(api_key="old")
    service._extra_headers = None
    service.base_url = "https://offline.invalid/backend-api/codex"
    service._provider_name = "openai_codex"
    service.model = "offline-model"
    client = MagicMock()
    client.__aenter__ = AsyncMock(return_value=client)
    client.__aexit__ = AsyncMock(return_value=False)
    client.get = AsyncMock(
        return_value=SimpleNamespace(raise_for_status=lambda: None, json=dict)
    )
    monkeypatch.setattr(service_module.httpx2, "AsyncClient", lambda **_: client)
    assert (await service.get_usage())["supported"]
    validate.assert_called_once_with()
    assert client.get.call_args.kwargs["headers"]["Authorization"] == "Bearer renewed"


@pytest.mark.parametrize("access", ["opaque", "header.e30.signature"])
def test_absent_expiry_retains_opaque_compatibility(tmp_path, access):
    path = tmp_path / "auth.json"
    path.write_text(json.dumps({"tokens": {"access_token": access}}))
    assert OpenAICodexOAuth(str(path)).get_valid_access_token() == access


@pytest.mark.parametrize(
    "payload",
    [
        "eyJleHAiOjB9!",
        "!eyJleHAiOjB9",
        "eyJleH!AiOjB9",
        "eyJleHAiOjB9?",
        "eyJleHAiOjB9\u00e9",
        "eyJleHAiOjB9\n",
        "eyJleHAiOjB9===",
        "eyJleHAiOjB9=garbage",
        "e",
        "_w",
    ],
)
def test_malformed_jwt_encoding_remains_opaque(tmp_path, monkeypatch, payload):
    path = tmp_path / "auth.json"
    access = f"header.{payload}.signature"
    path.write_text(json.dumps({"tokens": {"access_token": access}}))
    client = _client(monkeypatch)
    oauth = OpenAICodexOAuth(str(path))
    assert oauth_module._decode_base64url_json(payload) is None
    assert "expires" not in oauth._tokens
    assert oauth.get_valid_access_token() == access
    client.post.assert_not_called()


@pytest.mark.parametrize("constant", ["NaN", "Infinity", "-Infinity"])
@pytest.mark.parametrize("field", ["exp", "other"])
def test_nonstandard_jwt_json_remains_opaque(tmp_path, monkeypatch, constant, field):
    path = tmp_path / "auth.json"
    payload = (
        f'{{"exp":{constant}}}' if field == "exp" else f'{{"exp":0,"other":{constant}}}'
    )
    access = _jwt_payload(payload.encode())
    path.write_text(json.dumps({"tokens": {"access_token": access}}))
    client = _client(monkeypatch)
    oauth = OpenAICodexOAuth(str(path))
    assert "expires" not in oauth._tokens
    assert oauth.get_valid_access_token() == access
    client.post.assert_not_called()


@pytest.mark.parametrize("payload", [b'{"exp":0,}', b'{"exp":0', b'{"exp":0}\xff'])
def test_malformed_jwt_json_remains_opaque(tmp_path, monkeypatch, payload):
    path = tmp_path / "auth.json"
    access = _jwt_payload(payload)
    path.write_text(json.dumps({"tokens": {"access_token": access}}))
    client = _client(monkeypatch)
    oauth = OpenAICodexOAuth(str(path))
    assert "expires" not in oauth._tokens
    assert oauth.get_valid_access_token() == access
    client.post.assert_not_called()


@pytest.mark.parametrize("number", ["1e309", "-1e309"])
def test_valid_json_nonfinite_jwt_expiry_rejects_material(
    tmp_path, monkeypatch, number
):
    path = tmp_path / "auth.json"
    access = _jwt_payload(f'{{"exp":{number}}}'.encode())
    path.write_text(json.dumps({"tokens": {"access_token": access}}))
    client = _client(monkeypatch)
    oauth = OpenAICodexOAuth(str(path))
    assert oauth._tokens is None
    assert oauth.get_valid_access_token() is None
    client.post.assert_not_called()


@pytest.mark.parametrize("data", [None, [], "tokens", 42, True])
def test_nonobject_token_response_raises_type_error(tmp_path, data):
    oauth = OpenAICodexOAuth(str(tmp_path / "auth.json"))
    with pytest.raises(TypeError, match="Invalid Codex OAuth token response"):
        oauth._update_tokens_from_response(data)


def test_anchored_access_only_expires_without_reload_extension(tmp_path, monkeypatch):
    path = tmp_path / "auth.json"
    _relative(path, 1_000_000, refresh=False)
    monkeypatch.setattr(oauth_module.time, "time", lambda: 1000)
    oauth = OpenAICodexOAuth(str(path))
    assert oauth.get_valid_access_token() == "opaque"
    monkeypatch.setattr(oauth_module.time, "time", lambda: 5000)
    assert oauth.get_valid_access_token() is None
