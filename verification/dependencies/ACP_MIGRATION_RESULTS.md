# ACP SDK migration evidence

## Scope and release evidence

Verified on 2026-11-30 against PyPI and official upstream release notes:

- `agent-client-protocol`: **0.12.1 -> 1.1.0**, latest stable, non-yanked release.
- Published 2026-11-26; SDK requires Python `>=3.10,<3.16`.
- Stable generated schema is `schema-v1.35.0`; protocol version remains **1**.
- Migration parent: `cb9143a982da456caf200f73936d5cea6bd49766`.
- Branch: `chore/migrate-acp-sdk`.
- Worktree: `/home/quytruong/source/github.com/daltonnyx/AgentCrew-migrate-acp-sdk`.
- Delivery is a local commit only. Leave the clean worktree open for Architect review.

Sources:

- https://pypi.org/pypi/agent-client-protocol/json
- https://github.com/agentclientprotocol/python-sdk/releases/tag/1.1.0
- https://github.com/agentclientprotocol/python-sdk/releases/tag/1.0.0
- Actual installed `acp/schema.py`, `acp/_schema_base.py`, `acp/interfaces.py`,
  connection, transport and stdio implementations from the released distributions.

Upstream 1.0 removed `acp.helpers` and its top-level builder exports. Generated
models support direct construction with default discriminator fields and
`populate_by_name=True`. Upstream removed `EnvVarAuthMethod`; existing terminal
auth uses `TerminalAuthMethod`. Upstream 1.1 also tightens malformed MCP-array
validation and improves request, send, cancellation and stdio robustness.
Unstable MCP-over-ACP APIs changed, but AgentCrew does not use or advertise them.

## Changes

Production changes are confined to four existing ACP files:

- `agent.py`: remove the obsolete `EnvVarAuthMethod` import and union member.
  Existing advertised auth methods and legacy terminal-auth negotiation are unchanged.
- `client_communication.py`: replace removed text/message/tool builders with
  `TextContentBlock`, `AgentMessageChunk`, `ToolCallStart`, and
  `ContentToolCallContent`. Preserve IDs, statuses, content nesting and raw payloads.
- `session_lifecycle.py`: construct replayed user text with `TextContentBlock`.
- `tools/permission_broker.py`: construct permission content with generated models.
  Sensitive tools now reject an absent client or unknown selected option instead
  of defaulting to approval. Existing allow-once/always, explicit yolo, deny and
  cancelled paths are retained. No trust or workspace bypass was introduced.

Other changes:

- Both manifests pin ACP 1.1.0; `uv.lock` refreshed with
  `uv lock --upgrade-package agent-client-protocol`.
- Added `test_acp_v1_migration.py` and standalone `acp_compat_client.py` under
  `verification/dependencies/` for real-SDK offline coverage.
- One existing fixture signature in `verification/memory/test_resource_provenance.py`
  now accepts the already-supported `tools_enabled` keyword. This is a verification
  contract correction, not a production semantic change.

No out-of-ACP production source changed. The separated module architecture,
recursive connection propagation, lifecycle ownership and stdio entrypoint remain
intact. Existing `use_unstable_protocol=True` remains for existing v1 methods;
this does not enable experimental v2 or web transports. No new capability is
advertised. HTML-to-Markdown remains **2.30.0**. A2A, provider routing, catalogs,
prices, context policies, defaults and prior provider/document migrations are untouched.

Parsed-manifest comparison against the parent confirms the ACP pin is the only
manifest change. Python `>=3.12`, all other direct pins, optional-extra conflicts,
NumPy markers and Torch/CUDA sources are identical. The main lock still has 423
packages; ACP is the only changed package version, with **zero transitive version
changes**. ACP adds an explicit dependency edge to already-locked `pydantic-core`.

## Final validation

| Check | Result |
| --- | --- |
| Combined new and affected existing checks, one process | **53 passed, 95 deselected**, no failures/skips/xfails |
| New ACP checks, Docker-default host environment | **25 passed** |
| New ACP checks, actual `python:3.12-slim`, network disabled | **25 passed** |
| Explicit no-bytecode syntax checks | **7 passed** |
| Explicit isolated changed-production-module imports | **4 passed** |
| Slim Docker entrypoint and ACP imports | **Passed** |
| Ruff 0.17.6, whole ACP subtree plus three verification files | **0 findings**; statistics empty, JSON `[]` |
| Main and separate Docker manifest lock checks | **Passed** |
| Installed package consistency, main / Docker-default / slim | **108 / 103 / 103 compatible packages** |
| `git diff --check` and scoped diff review | **Passed** |

The 53-pass combined selection comprises 25 new ACP checks, 8 ACP-related
resource-provenance cases and 20 ACP-related skill/capability-policy cases.
Deselection is an explicit narrow `-k acp` selection, not skipped failures.

Host environments use Python **3.12.10**. Actual slim-container Python is
**3.12.16**. The locked target environment uses Pydantic **2.12.5** and
pydantic-core **2.41.5**, unchanged from the parent lock. Default dependencies plus
the existing dev verification group were explicitly installed. No CPU/NVIDIA
extras were installed, combined or altered; `--all-extras` is not supported.

Coverage uses real target schemas, SDK client/server connections over loopback
byte streams, isolated stdio SDK subprocesses, and a raw NDJSON stdio exchange.
Synthetic LLM streams run through the production turn executor, permission broker,
model controller, history replay and session lifecycle. Checks cover:

- Protocol/version and existing capability/auth negotiation.
- New session, streaming text/thinking, tool start/completion/failure and usage.
- Stable session/tool identifiers and camelCase wire aliases, including raw payloads.
- Permission allow-once/always, deny, cancelled, unknown selection and client failure.
- Mode/model/thought selection and invalid-model rejection.
- List, load/replay, resume, close, prompt cancellation and owned cleanup.
- Client filesystem request serialization and synthetic terminal request/cleanup.
- Existing workspace-policy rejection and tool registration/restoration boundaries.
- Stdio/HTTP/SSE MCP configuration normalization, discovery/cleanup boundaries and
  malformed generated-model rejection, without connecting to external MCP servers.
- Both real **1.1.0** and **0.12.1** clients against the new server over stdio.
- Raw stdio stdout containing only valid JSON-RPC frames, including clean EOF.

All fixture credentials/configuration are synthetic. Tests use sanitized environments,
`PYTHON_DOTENV_DISABLED=1`, bytecode disabled, temporary session stores and fake
external backends. No user command, live LLM call or external MCP connection runs.
The actual slim runtime test uses `--network none`. Installation alone used public
package-network access. Source is mounted read-only in the slim container.

## Baseline evidence and unresolved limits

The first affected-existing selection had **3 passed / 2 failed** because
`_scripted_agent` did not accept `tools_enabled`. Both exact failure identities
reproduced on **parent production source with ACP 0.12.1** in a separate environment
(all other default/dev requirements exported from the current unchanged pins).
This is an old-ACP comparison, NOT parent source in the new-ACP environment.
With only the corrected verification fixture, the same parent production source
and old SDK pass **5/5 actual-ACP cases**; migrated source also passes them.

A pre-existing terminal policy issue was found and intentionally not changed:
`_validate_command_safety` uses `startswith()` with `/` in the POSIX prohibited
path list, so every absolute POSIX working directory is rejected. Running the
exact parent function and current function both returns `False` for
`/workspace/offline-fixture`. The regression check verifies the actual rejection,
then uses an explicitly synthetic fixture-only prohibited-path list for terminal
serialization/cleanup coverage. Thus terminal transport compatibility is tested,
**not successful real terminal execution under the unchanged production policy**.
A separate authorization is needed to correct that shared policy behavior.

One upstream AnyIO pytest-plugin warning remains: `PytestRemovedIn10Warning`
for `CallSpec2` -> `CallSpec`. It is not suppressed. No SDK/protocol failure remains
in the selected checks. The prior provider/document report's nine expanded
verification failures were not rerun or modified in this ACP-only slice.

Not tested: real editor applications, interactive Codex login, live providers,
live MCP services, real terminal execution, full application/Docker image build,
GUI/audio/GPU, macOS/Windows, other Python minor versions, all optional extras,
or experimental v2/HTTP/WebSocket transports. No claim of full-release readiness.

## Architect review follow-up: exact client SDK identity

Follow-up parent: `8eeaffb4a1e3606bec0f3351513e70e23c8ca450`. This bounded
verification-only change modifies this report and `test_acp_v1_migration.py`.
Production source, compatibility probe helper, manifests and lock are unchanged.

The stdio test now explicitly pairs each interpreter with an expected installed
SDK version: `target` = **1.1.0**, `legacy` = **0.12.1**. It requires the exact
version-bearing success line printed by the existing child probe, which obtains
the installed version from `importlib.metadata.version`. A generic compatibility
success marker no longer suffices. A missing legacy interpreter still fails;
there is no fallback, skip, xfail, fake SDK or weakened protocol assertion.

Refreshed final checks on the unchanged task-owned environments:

| Follow-up check | Result |
| --- | --- |
| Combined selection | **53 passed, 95 deselected**, one existing AnyIO warning |
| Docker-default host | **25 passed**, one existing AnyIO warning |
| Actual slim container, network disabled | **25 passed**, one existing AnyIO warning |
| Controlled wrong-version legacy counterfactual | **Expected rejection**, described below |
| No-bytecode syntax, changed Python file | **1 passed** |
| Ruff 0.17.6, changed Python file | **0 findings**, empty statistics and JSON `[]` |
| `git diff --check` | **Passed** |

The first three rows of the earlier final-validation table were rerun with exact
version enforcement. Its other rows retain the original migration evidence;
no installation, dependency downgrade, lock solve or extra import probe was needed.
The slim invocation also reports the harmless uv warning that `--no-sync` has no
effect alongside `--no-project`; it reuses the existing explicit interpreter.
All historical policy, baseline, warning and untested-limit statements above
remain applicable.

For the counterfactual, `ACP_OLD_CLIENT_PYTHON` deliberately pointed to the real
**1.1.0** host interpreter, without changing either environment. Only `[legacy]`
ran: pytest exited **1**, with **1 failed** as expected. The child itself exited
**0**, stderr was empty, and stdout was exactly:

```text
ACP 1.1.0 stdio v1 compatibility passed
```

The sole assertion failure was:

```text
ACP client SDK version mismatch: expected 0.12.1; probe output: 'ACP 1.1.0 stdio v1 compatibility passed\n'
```

JUnit inspection confirmed exactly one legacy testcase, one version-mismatch
failure, and no errors or skips. This is separately captured expected-failure
counterfactual evidence, **not a failing final positive suite**. No real terminal
command, live provider call, external MCP connection or private data was used.

### Follow-up reproduction

The combined command in the next section is unchanged and was rerun. For the
Docker-default host rerun, use the same sanitized environment and legacy client,
set `UV_PROJECT_ENVIRONMENT=/tmp/agentcrew-acp-docker-venv`, and select only
`verification/dependencies/test_acp_v1_migration.py` (without `-k`).

Exact slim runtime invocation (reuses existing environments):

```bash
docker run --rm --network none -v "$PWD:/src:ro" \
  -v /tmp/agentcrew-acp-slim-state:/state \
  -v "$(command -v uv):/usr/local/bin/uv:ro" -w /src \
  -e PYTHON_DOTENV_DISABLED=1 -e PYTHONDONTWRITEBYTECODE=1 \
  -e PYTHONPATH=/src -e HOME=/state/home \
  -e AGENTCREW_CONFIG_PATH=/state/home/config.json \
  -e ACP_OLD_CLIENT_PYTHON=/state/oldclient/bin/python python:3.12-slim \
  uv run --no-project --no-sync --python /state/venv/bin/python python -B \
  -m pytest -q -p no:cacheprovider -o asyncio_default_fixture_loop_scope=function \
  verification/dependencies/test_acp_v1_migration.py
```

Exact negative invocation, intentionally expected to exit 1:

```bash
env -i PATH="$PATH" HOME=/tmp/agentcrew-acp-offline-home \
  PYTHONPATH="$PWD" PYTHON_DOTENV_DISABLED=1 PYTHONDONTWRITEBYTECODE=1 \
  AGENTCREW_CONFIG_PATH=/tmp/agentcrew-acp-offline-home/config.json \
  ACP_OLD_CLIENT_PYTHON=/tmp/agentcrew-acp-migration-venv/bin/python \
  UV_PROJECT_ENVIRONMENT=/tmp/agentcrew-acp-migration-venv \
  uv run --no-sync python -B -m pytest -q -p no:cacheprovider \
  -o asyncio_default_fixture_loop_scope=function \
  --junitxml=/tmp/agentcrew-acp-version-negative.xml \
  'verification/dependencies/test_acp_v1_migration.py::test_isolated_stdio_client_roundtrip[legacy]'
```

Follow-up syntax uses the same sanitized host environment with:
`uv run --no-sync python -B .agents/skills/agentcrew-focused-validation/scripts/validate.py verification/dependencies/test_acp_v1_migration.py`.
Lint commands: `uvx ruff --version`, followed by
`uvx ruff check --no-cache --statistics verification/dependencies/test_acp_v1_migration.py`
and the same check with `--output-format json` instead of `--statistics`.
No automatic fixes were used.

Preserved follow-up logs under `/tmp/`: `agentcrew-acp-version-combined.log`,
`agentcrew-acp-version-docker.log`, `agentcrew-acp-version-slim.log`,
`agentcrew-acp-version-negative.log`, `agentcrew-acp-version-negative.xml`,
`agentcrew-acp-version-syntax.log`, `agentcrew-acp-version-ruff-version.log`,
`agentcrew-acp-version-ruff-statistics.log`, and `agentcrew-acp-version-ruff.json`.
Original migration logs and environments remain intact.

## Reproduction and task-owned artifacts

Example rerun from the worktree (existing task-owned environments):

```bash
env -i PATH="$PATH" HOME=/tmp/agentcrew-acp-offline-home \
  PYTHONPATH="$PWD" PYTHON_DOTENV_DISABLED=1 PYTHONDONTWRITEBYTECODE=1 \
  AGENTCREW_CONFIG_PATH=/tmp/agentcrew-acp-offline-home/config.json \
  ACP_OLD_CLIENT_PYTHON=/tmp/agentcrew-acp-old-client/bin/python \
  UV_PROJECT_ENVIRONMENT=/tmp/agentcrew-acp-migration-venv \
  uv run --no-sync python -B -m pytest -q -p no:cacheprovider \
  -o asyncio_default_fixture_loop_scope=function \
  verification/dependencies/test_acp_v1_migration.py \
  verification/memory/test_resource_provenance.py \
  verification/skills/test_craft_guidance.py -k acp

uvx ruff check --no-cache --statistics AgentCrew/modules/acp \
  verification/dependencies/test_acp_v1_migration.py \
  verification/dependencies/acp_compat_client.py \
  verification/memory/test_resource_provenance.py
uv lock --check
uv pip check --python /tmp/agentcrew-acp-migration-venv/bin/python
```

The cross-version test deliberately requires `ACP_OLD_CLIENT_PYTHON`; it does not
silently skip or replace the old SDK. Provision a separate Python 3.12 environment
with `agent-client-protocol==0.12.1` if rerunning elsewhere.

Additional task-owned locations (not committed):

- `/tmp/agentcrew-acp-docker-project`: independent Docker-manifest lock/solve.
- `/tmp/agentcrew-acp-docker-venv`: Docker-default host environment.
- `/tmp/agentcrew-acp-slim-state`: container environments/cache/requirements.
- `/tmp/agentcrew-acp-parent-source`, `/tmp/agentcrew-acp-baseline-venv`: baseline.
- Logs: `/tmp/agentcrew-acp-final-combined.log`, `agentcrew-acp-docker-pytest-final.log`,
  `agentcrew-acp-slim-tests.log`, `agentcrew-acp-validation.log`,
  `agentcrew-acp-ruff-final.json`, `agentcrew-acp-existing-parent.log`,
  `agentcrew-acp-parent-corrected-fixture.log` (all under `/tmp/`).
