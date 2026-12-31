#!/usr/bin/env bash
set -euo pipefail

isolation="$(mktemp -d)"
trap 'rm -r -- "$isolation"' EXIT
mkdir -p "$isolation"/{home,tmp,config,data,cache,runtime}
env -i \
  PATH="$PATH" \
  HOME="$isolation/home" \
  TMPDIR="$isolation/tmp" \
  XDG_CONFIG_HOME="$isolation/config" \
  XDG_DATA_HOME="$isolation/data" \
  XDG_CACHE_HOME="$isolation/cache" \
  XDG_RUNTIME_DIR="$isolation/runtime" \
  UV_PROJECT_ENVIRONMENT="${UV_PROJECT_ENVIRONMENT:-$PWD/.venv}" \
  UV_NO_CACHE=1 \
  UV_OFFLINE=1 \
  UV_PYTHON_DOWNLOADS=never \
  PYTHONDONTWRITEBYTECODE=1 \
  PYTHONNOUSERSITE=1 \
  PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 \
  uv run --offline --no-sync --no-env-file python -B - <<'PY'
import os
import sys

network_attempts = []
network_events = {
    "socket.bind",
    "socket.connect",
    "socket.getaddrinfo",
    "socket.gethostbyaddr",
    "socket.gethostbyname",
    "socket.getnameinfo",
    "socket.sendmsg",
    "socket.sendto",
}

def deny_network(event, args):
    if event in network_events:
        network_attempts.append(event)
        raise RuntimeError(f"Offline regression blocked {event}")

sys.addaudithook(deny_network)

import pytest

result = pytest.main([
    "-q",
    "-p", "no:cacheprovider",
    "-p", "pytest_asyncio.plugin",
    "-o", "asyncio_default_fixture_loop_scope=function",
    "--basetemp", os.path.join(os.environ["TMPDIR"], "pytest"),
    "verification/browser/test_observation_models.py",
    "verification/runtime/test_parallel_executor.py",
    "verification/runtime/test_job_events.py",
    "verification/runtime/test_tool_rejection.py",
    "verification/runtime/test_mcp_resource_content.py",
    "verification/runtime/test_a2a_exit.py",
    "verification/runtime/test_skill_snapshot.py",
    "verification/runtime/test_stream_response.py",
    "verification/runtime/test_setup_services.py",
    "verification/web_search/test_searchapi_service.py",
])
if network_attempts:
    print(
        "Network access attempted: " + ", ".join(sorted(set(network_attempts))),
        file=sys.stderr,
    )
    result = 1
raise SystemExit(result)
PY
