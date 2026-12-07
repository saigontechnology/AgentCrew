import json
import multiprocessing
import os
import stat
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from unittest.mock import MagicMock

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
