# Phase 1 and 2 dependency update review

## Status

Implemented the 15 independently resolvable approved version updates and both
setuptools floors. **Selected verification passes under the user-approved A2A v1
scope with a2a-sdk 1.3.1; final independent Architect review completed with no
blockers.** The user explicitly
resolved the contract: "Proceed with A2A 1.3.1; validate the current v1 contract
and explicitly document the unchanged v0.3 limitation. Do not change protocol
routes." Pillow 13 remains deferred because retained Docling 2.122.0 requires
Pillow <13; Pillow 12.3.0 remains pinned.

Final reruns: **329 passed** in the locked environment, **13 passed** in the
existing Docker-equivalent environment, and **28 passed each** in targeted old
and new SDK comparisons. Both route assertions remain active: v1 GetTask
succeeds with stable task/context IDs; legacy v0.3 tasks/get remains unsupported
and returns the existing -32601 Method not found response. No skip, xfail,
deletion, or production route change was used to obtain these results. Historical
failed checks and their old/new comparison remain recorded below.

Delivery is on the local `chore/dependency-updates-phase12` branch only; the
Architect authorized the local commit. No push, merge, or main-worktree edit is
part of this delivery. The concurrency finding is resolved by the explicit
first-event signal and bounded wait. The unrelated stale RemoteAgent comment
is deferred; no further Python, dependency, test, or protocol-route changes were
made during finalization.

## Baseline and scope

- Worktree: `/home/quytruong/source/github.com/daltonnyx/AgentCrew-dependency-updates-phase12`
- Branch: `chore/dependency-updates-phase12`
- Baseline HEAD: `ee355daa050c0b710f97d1aa4f5b09011ff30727`
- Initial `git status --porcelain=v1` and diff were empty.
- Read `CONTRIBUTING.md`, manifests, Dockerfile, selected verification scripts,
  affected SDK/application interfaces, and focused-validation skill/script.
- Both manifests still require Python >=3.12.
- TOML comparisons against baseline HEAD confirmed all other direct pins, platform
  markers, extras conflicts, and index/source routing remain unchanged.
- No deprecated `tests/` or whole verification-tree run was performed.

## Version changes

| Requirement | Baseline | Result | Location |
| --- | --- | --- | --- |
| python-dotenv | 1.2.3 | 1.2.4 | Both |
| tavily-python | 0.8.0 | 0.8.5 | Both |
| pillow | 12.3.0 | **12.3.0 retained; 13.0.0 blocked** | Both |
| openai | 3.3.1 | 3.60.0 | Both |
| mcp | 2.1.1 | 2.3.0 | Both |
| markdown | 3.10.3 | 3.11.4 | Both |
| a2a-sdk[http-server] | 1.2.3 | 1.3.1 | Both |
| elevenlabs | 2.65.0 | 2.80.0 | Main only |
| pyyaml | 6.0.3 | 6.0.4 | Both |
| textual-image | 0.13.2 | 0.14.4 | Both |
| firecrawl-anydoc | 0.2.4 | 0.2.5 | Both |
| cursor-sdk | 0.1.9 | 1.5.2 | Both |
| redis extra | 8.1.0 | 8.2.0 | Both |
| pygments dev | 2.20.0 | 2.21.0 | Both |
| pytest dev | 9.0.2 | 9.2.0 | Both |
| pytest-asyncio dev | 1.3.0 | 1.5.0 | Both |
| setuptools build minimum | >=61.0 | >=77.0.3 | Both |

All 16 requested releases were verified available through
`https://pypi.org/pypi/<package>/<version>/json`, including their Python requirements
and distribution files. Availability alone was not treated as compatibility.

The initial `uv lock` with Pillow 13 failed:

```text
No solution found ... python_full_version == '3.13.*' and sys_platform == 'win32'
docling-slim[standard]==2.122.0 depends on pillow>=10.0.0,<13.0.0
... docling==2.122.0 ... pillow>=10.0.0,<13.0.0
... pillow==13.0.0 ... requirements are unsatisfiable
```

Pillow was restored to its baseline in both manifests, then the independent
updates resolved. No alternate version was invented, no other pin downgraded,
and no optional extra, environment coverage, or resolver check was removed.

## Exact changed file list

1. `pyproject.toml`: 15 approved pins and setuptools minimum.
2. `docker/pyproject.docker.toml`: 14 approved pins and setuptools minimum;
   ElevenLabs remains absent.
3. `uv.lock`: targeted refresh, without `--upgrade`.
4. `AgentCrew/modules/agents/cursor_agent.py`: localized typed permission-error
   compatibility fix.
5. `verification/dependencies/test_phase12_compatibility.py`: 13 offline test
   cases, including distinct active v1-success and unsupported-legacy assertions,
   plus an explicit first-event signal with a bounded three-second wait.
6. `verification/dependencies/PHASE12_RESULTS.md`: this evidence report.

## Compatibility findings

### Cursor: proven upgrade regression, fixed locally

In cursor-sdk 0.1.9, `PermissionDeniedError` subclasses `AuthenticationError`.
In 1.5.2, they are sibling `CursorSDKError` subclasses. The initial selected
suite produced **315 passed, 1 failed**, at
`test_permission_denied_does_not_schedule_runtime_recovery`.
The same test passed with the old SDK before the source fix.

`_is_authentication_error` now explicitly recognizes both exception classes.
The existing permission-denied guard still prevents scheduling a session resume.
The change preserves terminal failure propagation and does not retry requests,
change session identity, redesign the bridge, or alter watchdog behavior.
All 26 existing Cursor tests pass after the fix, including real SDK event
parsing, resume option serialization, and tool re-registration with mocked
bridge operations. No Cursor process or live run was started.

### A2A: approved current v1 contract, unchanged unsupported legacy baseline

The actual production route wiring calls `create_jsonrpc_routes(handler,
rpc_url="/")` without `enable_v0_3_compat=True`. The installed SDK defaults that
flag to False. A real ASGI POST of the legacy `tasks/get` payload returns:

```json
{"error":{"code":-32601,"message":"Method not found"}}
```

A v1 `GetTask` request with `A2A-Version: 1.0` succeeds. The original assertion
incorrectly required both methods to succeed and failed for legacy tasks/get
with both a2a-sdk 1.2.3 and 1.3.1. The historical baseline comparison ran 26
Cursor cases plus the two route cases: **27 passed, 1 failed**. That failure is
preserved in `/tmp/agentcrew-phase12-baseline-comparison.log`; it is not a new SDK
regression. This was a targeted SDK comparison, not a complete recreation of
every baseline dependency.

After the user's explicit v1 scope resolution, the new verification now has two
separate assertions: `test_a2a_production_v1_get_task_preserves_task_and_context_ids`
checks v1 success and both stable IDs, and
`test_a2a_production_legacy_v03_tasks_get_remains_unsupported` checks the exact
existing -32601 response. Both are active; neither claims legacy support.
The identical revised selection passes **28/28 with both old and new SDKs**,
confirming the same route behavior. Production route source remains unchanged;
`enable_v0_3_compat` was not enabled. The live-resubscribe test now awaits an
explicit first-event `asyncio.Event` with a three-second `asyncio.wait_for`
bound rather than polling indefinitely.

The new SDK passes offline checks for input-required continuation, live
resubscribe, stable task/context/artifact IDs, terminal snapshots/replay,
copy-isolated persisted snapshots, batched artifact append handling, terminal
state synchronization, handler cleanup, and idempotent production-server close.
These checks use a synthetic executor and real SDK lifecycle/stores; they do not
claim end-to-end coverage of every AgentCrew executor or JS UI path.

Read-only sibling inspection found `../agentcrew-web/agentcrew-chat/package.json`
currently pins `@a2a-js/sdk` 1.0.0, and its client source describes/uses the v1
client. Architect additionally verified v1 `ClientFactory`/`GetTask` usage and
the user explicitly approved the current v1 contract for this dependency slice.
No sibling files or JS environments were modified; no JS end-to-end run was
performed. Legacy v0.3 remains unsupported and is not introduced as a feature.

### Other selected integration checks

- Real OpenAI ChatCompletionChunk and Responses API function-call delta models
  pass through AgentCrew's parsers without a live client.
- Existing non-stream/stream/inline tool-input tests and provider request-shaping
  tests pass; no paid provider was called.
- MCP real in-memory server/client initialize, list-tools, call-tool, and shutdown
  pass, alongside existing guarded discovery/status and loopback OAuth cases.
- Markdown uses the GUI's extension set, including Pygments code highlighting.
- Dotenv parsing, YAML roundtrip, JSON/TOML ConfigManagement roundtrip pass.
- anydoc CSV conversion passes through the actual document-conversion helper.
- Pillow WebP optimization and terminal data-URI decoding/rendering pass.
  This tests retained Pillow 12.3, not blocked Pillow 13.
- Direct ElevenLabs symbols/VoiceSettings, Tavily search API, and Redis factory
  probes pass without requests. Full `AgentCrew.modules.voice.elevenlabs_service`
  import was attempted and failed with `ModuleNotFoundError: No module named
  'torch'` through the existing audio-handler import. The isolated base+redis
  environment does not install optional CPU/NVIDIA extras; no voice runtime or
  audio device check is claimed.
- pytest-asyncio 1.5 warns that `asyncio_default_fixture_loop_scope` is unset.
  Tests were run without suppressing that warning or changing project config.

## Lockfile impact

`uv lock` retained 423 package records / 415 unique package names, with no package
names added or removed. Exactly 18 unique package versions changed: the 15
approved resolvable pins plus:

- `mcp-types`: 2.1.1 -> 2.3.0, exact dependency of MCP 2.3.0.
- `httpx2`: 2.10.0 -> 2.16.2; OpenAI 3.60.0 requires >=2.12.0.
- `httpcore2`: 2.10.0 -> 2.16.2; exact matching dependency of httpx2.

The lock diff is 136 insertions / 118 deletions. Unrelated locked versions remain
unchanged. Docker intentionally resolves independently rather than using this
lock; e.g. its fresh solve selects Starlette 1.10.0 vs locked 1.0.0.

## Commands and final results

Commands were run from the named worktree using uv 0.11.23. Runtime validation
used Python 3.12.10 on the host; the real slim image used Python 3.12.16.

### Resolution, installation, and builds

```sh
uv lock
uv sync --python 3.12 --extra redis
uv lock --check
uv pip check --python .venv/bin/python
```

Pass after retaining Pillow. The worktree's own `.venv` was newly created; main's
`.venv` was never used or changed. The main install has 109 checked packages.

Docker staging copied only `AgentCrew/`, README, LICENSE, MANIFEST.in, and the
Docker manifest renamed to pyproject.toml; no .env/config/persistence was copied.

```sh
uv venv --python 3.12 .validation/docker-venv
uv pip install --python .validation/docker-venv/bin/python '.validation/docker-src[redis]'
uv pip check --python .validation/docker-venv/bin/python
```

Pass: 93 initial packages; after adding only pytest 9.2.0 and pytest-asyncio 1.5.0
for offline smoke tests, 97 packages pass the consistency check.

The exact container install was also attempted and **passed**, exit 0:

```sh
docker run --rm --pull=missing \
  --mount type=bind,src="$PWD/.validation/docker-src",dst=/source,readonly \
  python:3.12-slim sh -ec '
    cp -R /source /tmp/src; cd /tmp/src
    pip install uv
    uv venv /tmp/venv
    uv pip install --python /tmp/venv/bin/python ".[redis]"
    uv pip check --python /tmp/venv/bin/python'
```

This verifies the Dockerfile dependency-install semantics inside the actual
base image, not a complete Dockerfile build, parser pre-download, or production
runtime image. All 93 installed packages are compatible.

```sh
printf 'setuptools==77.0.3\n' > .validation/build-constraints.txt
uv build --wheel --out-dir .validation/dist
uv build --wheel --build-constraint .validation/build-constraints.txt --out-dir .validation/floor-dist
uv build --project .validation/docker-src --wheel \
  --build-constraint .validation/build-constraints.txt --out-dir .validation/docker-floor-dist
```

All three wheel builds pass. Direct ZIP metadata checks of both floor-built
wheels confirm `License-Expression: Apache-2.0`, `License-File: LICENSE`, and the
bundled `dist-info/licenses/LICENSE`.

### Historical focused tests (before explicit v1 scope resolution)

The repeated sanitized prefix was:

```sh
env -i PATH="$PATH" HOME="$PWD/.validation/home" \
  UV_CACHE_DIR=/tmp/agentcrew-phase12-uv-cache \
  PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$PWD" \
  PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 \
  uv run --no-sync python -B -m pytest \
  -p pytest_asyncio.plugin -p no:cacheprovider -q \
  verification/dependencies/test_phase12_compatibility.py \
  verification/cursor/test_run_failures.py \
  verification/llm/test_custom_tool_input_parsing.py \
  verification/llm/test_catalog_request_parameters.py \
  verification/mcp/test_stats_status.py \
  verification/mcp/test_oauth_callback.py
```

Historical locked result: **328 passed, 1 failed**, exit 1, in 18.56s. Only failure:
`test_a2a_production_routes_accept_task_snapshot_payload[tasks/get]`, the confirmed
baseline legacy-contract blocker. No test was skipped, xfailed, or disabled.

Using the same sanitized prefix plus
`UV_PROJECT_ENVIRONMENT=.validation/docker-venv` and only the dependency smoke
file: **12 passed, 1 failed**, exit 1, in 2.71s; same baseline failure.

Baseline SDK comparison used a separate venv with cursor-sdk 0.1.9,
a2a-sdk[http-server] 1.2.3, pytest 9.0.2, pytest-asyncio 1.3.0. Its Python script
appended the main isolated environment's site-packages to sys.path only for
remaining dependencies, then ran the existing Cursor file and two route cases:
**27 passed, 1 failed**, same legacy error. No baseline application files were
modified.

### Syntax, imports, lint, and diff

Ran the focused-validation script with `--ruff` on these seven explicit files:

- `AgentCrew/modules/agents/cursor_agent.py`
- `verification/dependencies/test_phase12_compatibility.py`
- `verification/cursor/test_run_failures.py`
- `verification/llm/test_custom_tool_input_parsing.py`
- `verification/llm/test_catalog_request_parameters.py`
- `verification/mcp/test_stats_status.py`
- `verification/mcp/test_oauth_callback.py`

```sh
uv run --no-sync python -B .agents/skills/agentcrew-focused-validation/scripts/validate.py \
  <the seven explicit paths above> --ruff \
  --import-module AgentCrew.modules.agents.cursor_agent \
  --import-module AgentCrew.modules.a2a.server \
  --import-module AgentCrew.modules.mcpclient.service \
  --import-module AgentCrew.modules.openai.service \
  --import-module AgentCrew.modules.openai.response_service \
  --import-module AgentCrew.modules.console.display_handlers \
  --import-module AgentCrew.modules.utils.anydoc_handler
```

The same sanitized environment prefix was used. Final result: **7 syntax passes,
7 import passes, Ruff 0.17.6 zero findings**, exit 0. The skill actually ran
`uvx ruff check --no-cache --statistics` and a read-only JSON diagnostic pass.
There are no remaining rule/file/fix-risk groups. An intermediate lint run found
one I001 (safe) and one SIM117 (manual-review), both in the newly authored file;
only that task-owned code was corrected manually. No unrelated lint was fixed.

`git diff --check` passes. Changed manifests, source, verification, and lock diff
were read back directly. Disposables were moved out of the worktree after checks;
the isolated worktree `.venv` was retained for review and is disposable after the
authorized local commit. Main's `.venv` must not be touched.

## Final rerun after explicit user contract resolution

All commands below ran from the named worktree. Existing environments were
reused with `uv run --no-sync`; no reinstall, rebuild, or lock refresh was needed.
The original logs were retained, not overwritten. The earlier `.validation/`
directory had been moved to `/tmp/agentcrew-phase12-artifacts/worktree-validation/`.
The following shell helper expresses the exact common sanitized prefix used:

```sh
validation_env() {
  env -i PATH="$PATH" \
    HOME=/tmp/agentcrew-phase12-artifacts/worktree-validation/home \
    UV_CACHE_DIR=/tmp/agentcrew-phase12-uv-cache \
    PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$PWD" \
    PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 "$@"
}
validation_env uv run --no-sync python -B -m pytest \
  -p pytest_asyncio.plugin -p no:cacheprovider -q \
  verification/dependencies/test_phase12_compatibility.py \
  verification/cursor/test_run_failures.py \
  verification/llm/test_custom_tool_input_parsing.py \
  verification/llm/test_catalog_request_parameters.py \
  verification/mcp/test_stats_status.py \
  verification/mcp/test_oauth_callback.py
validation_env env \
  UV_PROJECT_ENVIRONMENT=/tmp/agentcrew-phase12-artifacts/worktree-validation/docker-venv \
  uv run --no-sync python -B -m pytest \
  -p pytest_asyncio.plugin -p no:cacheprovider -q \
  verification/dependencies/test_phase12_compatibility.py
```

| Final selected check | Result | Historical result |
| --- | --- | --- |
| Locked six-file selection | 329 passed, exit 0, 19.45s | 328 passed, 1 failed |
| Docker-equivalent dependency smoke file | 13 passed, exit 0, 2.58s | 12 passed, 1 failed |
| Baseline SDKs: Cursor 0.1.9, A2A 1.2.3 | 28 passed, exit 0, 2.80s | 27 passed, 1 failed |
| Updated SDKs: Cursor 1.5.2, A2A 1.3.1 | 28 passed, exit 0, 2.64s | Same legacy method-not-found failure before correcting assertion |

The counts changed because the incorrect success expectation was replaced with
an explicit unsupported-legacy baseline assertion, not because the legacy route
was fixed, removed, skipped, or hidden. The total six-file test count remains
329 and the smoke-file count remains 13. The pytest-asyncio unset fixture-loop
scope warning remains visible in the updated environments.

Exact targeted comparison commands (baseline dependency fallthrough is limited
to the existing isolated worktree site-packages):

```sh
validation_env env \
  UV_PROJECT_ENVIRONMENT=/tmp/agentcrew-phase12-artifacts/worktree-validation/baseline-venv \
  uv run --no-sync python -B -c 'import sys; from pathlib import Path; sys.path.append(str(Path.cwd() / ".venv/lib/python3.12/site-packages")); import importlib.metadata as m; print("Baseline SDKs:", {p: m.version(p) for p in ("cursor-sdk", "a2a-sdk", "pytest", "pytest-asyncio")}); import pytest; raise SystemExit(pytest.main(["-p", "pytest_asyncio.plugin", "-p", "no:cacheprovider", "-q", "verification/cursor/test_run_failures.py", "verification/dependencies/test_phase12_compatibility.py::test_a2a_production_v1_get_task_preserves_task_and_context_ids", "verification/dependencies/test_phase12_compatibility.py::test_a2a_production_legacy_v03_tasks_get_remains_unsupported"]))'
validation_env uv run --no-sync python -B -c 'import importlib.metadata as m; print("Updated SDKs:", {p: m.version(p) for p in ("cursor-sdk", "a2a-sdk", "pytest", "pytest-asyncio")}); import pytest; raise SystemExit(pytest.main(["-p", "pytest_asyncio.plugin", "-p", "no:cacheprovider", "-q", "verification/cursor/test_run_failures.py", "verification/dependencies/test_phase12_compatibility.py::test_a2a_production_v1_get_task_preserves_task_and_context_ids", "verification/dependencies/test_phase12_compatibility.py::test_a2a_production_legacy_v03_tasks_get_remains_unsupported"]))'
```

Baseline versions printed: cursor-sdk 0.1.9, a2a-sdk 1.2.3, pytest 9.0.2,
pytest-asyncio 1.3.0. Updated versions printed: cursor-sdk 1.5.2, a2a-sdk 1.3.1,
pytest 9.2.0, pytest-asyncio 1.5.0.

```sh
validation_env uv run --no-sync python -B \
  .agents/skills/agentcrew-focused-validation/scripts/validate.py \
  AgentCrew/modules/agents/cursor_agent.py \
  verification/dependencies/test_phase12_compatibility.py \
  verification/cursor/test_run_failures.py \
  verification/llm/test_custom_tool_input_parsing.py \
  verification/llm/test_catalog_request_parameters.py \
  verification/mcp/test_stats_status.py \
  verification/mcp/test_oauth_callback.py --ruff \
  --import-module AgentCrew.modules.agents.cursor_agent \
  --import-module AgentCrew.modules.a2a.server \
  --import-module AgentCrew.modules.mcpclient.service \
  --import-module AgentCrew.modules.openai.service \
  --import-module AgentCrew.modules.openai.response_service \
  --import-module AgentCrew.modules.console.display_handlers \
  --import-module AgentCrew.modules.utils.anydoc_handler
validation_env uv lock --check
uv pip check --python .venv/bin/python
uv pip check --python /tmp/agentcrew-phase12-artifacts/worktree-validation/docker-venv/bin/python
git diff --check
```

Results: seven syntax passes, seven import passes; Ruff 0.17.6 read-only
`--statistics` and JSON checks: zero findings, hence no rule/file/fix-risk groups.
Lock check: 423 resolved packages; installed consistency: 109 locked-environment
packages and 97 Docker-equivalent packages, all compatible. Diff whitespace
check passes. No unrelated lint/config cleanup was made.

Final logs:
- `/tmp/agentcrew-phase12-approved-pytest.log`
- `/tmp/agentcrew-phase12-approved-docker.log`
- `/tmp/agentcrew-phase12-approved-baseline.log`
- `/tmp/agentcrew-phase12-approved-updated-comparison.log`
- `/tmp/agentcrew-phase12-approved-validation.log`

Only the task-owned new verification file and this report were edited in this
continuation. Before/after SHA-256 checks match for both manifests, `uv.lock`,
and `cursor_agent.py`; existing pins and the proven Cursor fix were preserved.
That validation continuation performed no Phase 3 work, production A2A changes,
commit, push, merge, or worktree closure. Final Architect review is now complete;
selected checks passed, and delivery is an authorized local branch commit only,
without push, merge, or worktree closure.

## Evidence and limitations

Detailed logs remain under `/tmp/agentcrew-phase12-*.log`; disposable artifacts
are retained under `/tmp/agentcrew-phase12-artifacts/`. They contain only task
source/build/test outputs and synthetic validation state, not copied secrets.
Final staging audit found only `AgentCrew/`, README, LICENSE, MANIFEST.in,
pyproject.toml, and generated build/egg-info at the Docker staging root. The
sanitized HOME contains no files. No root `.env*`, real config, chat history,
credentials, or persistence directories were copied into the staging source or
new verification files; validation used synthetic IDs and offline state.

Not run: deprecated tests/, broad verification suite, JS end-to-end client,
GUI Qt widgets/windows, live providers, audio recording/playback, live Redis,
CPU/CUDA/Docling installs, other-platform runtime execution, full Dockerfile
image build, parser downloads, or actual interactive terminal capability probes.
The renderer test uses captured Rich output, not physical terminal protocols.
No release safety claim extends to these untested paths.

Authoritative availability/constraint evidence: PyPI release JSON endpoints,
installed distribution METADATA (OpenAI, MCP, httpx2), actual uv resolver output,
and inspected installed SDK source. Setuptools license-floor background:
https://setuptools.pypa.io/en/latest/userguide/pyproject_config.html
