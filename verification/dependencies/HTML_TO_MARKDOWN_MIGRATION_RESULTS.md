# HTML-to-Markdown 3.24 migration evidence

## Scope and ownership

Implemented and validated on **2026-12-01 UTC**, after the user requested
“continue with the HTML to markdown”. This is a bounded dependency/browser
conversion migration, not full application or release-readiness validation.

- Branch: `chore/migrate-html-to-markdown`.
- Worktree: `/home/quytruong/source/github.com/daltonnyx/AgentCrew-migrate-html-to-markdown`.
- Parent: `f8b4962cc79afb6d5fda44027cde4ef3179515e6` (`chore/migrate-acp-sdk`).
- Main remains `cb9143a982da456caf200f73936d5cea6bd49766`; the reviewed ACP commits
  are retained in this branch's ancestry rather than silently excluded.
- Main's pre-existing untracked `docs/a2a-lifecycle-implementation.md`,
  `docs/a2a-v1-migration.md`, `release_commit.txt`, and `release_diff.txt` remain
  untouched. Other worktrees and prior disposable environments were not modified.
- Local commit only; no push, merge, or worktree closure before Architect review.

## Version, upstream sources, and approved platform decision

Fresh PyPI metadata checked at **2026-12-01T04:56:06Z** reports **3.24.0** as
latest. It is stable and all six published artifacts are non-yanked: five wheels
plus sdist, uploaded November 30, 2026. Requires-Python is `>=3.11`; AgentCrew's
`>=3.12` requirement is unchanged. The native extension uses CPython's abi3 ABI.

Sources inspected:

- [PyPI current metadata](https://pypi.org/pypi/html-to-markdown/json) and
  [3.24.0 artifact metadata](https://pypi.org/pypi/html-to-markdown/3.24.0/json).
- [2.30.0 artifact metadata](https://pypi.org/pypi/html-to-markdown/2.30.0/json).
- [Official 3.24.0 changelog](https://github.com/xberg-io/html-to-markdown/blob/v3.24.0/CHANGELOG.md).
- [Official 3.0 breaking changes](https://github.com/xberg-io/html-to-markdown/releases/tag/v3.0.0).
- [Official Python API](https://github.com/xberg-io/html-to-markdown/blob/v3.24.0/packages/python/README.md)
  and [migration notes](https://github.com/xberg-io/html-to-markdown/blob/v3.24.0/docs-site/src/content/docs/migration.mdx).
- Installed 3.24.0 `api.py`, `options.py`, and public exports; real conversion
  signatures, results, errors, and options were probed before editing.

**A real platform decision was raised and approved explicitly by the user:**
“Proceed with 3.24.0 and document macOS 15+ as the supported prebuilt-install
minimum; leave older macOS source builds explicitly unverified.”

2.30.0 shipped an Apple Silicon `macosx_11_0_arm64` wheel. 3.24.0 ships
`macosx_15_0_arm64` and `macosx_15_0_x86_64` wheels. This is a material increase
for Apple Silicon prebuilt installation, not a silently compatible upgrade.
Upstream's 3.21.1 changelog explicitly sets macOS 15 as the binary minimum.
README and the getting-started prerequisites now document this requirement.
No older-macOS source-build claim is made. Actual macOS/Windows execution was
not available and is not claimed.

Linux wheels retain manylinux2014/glibc 2.17 compatibility and now cover both
x86_64 and aarch64. Windows has a win_amd64 wheel. Actual runtime testing here
is Linux x86_64, Python 3.12.10 on host and 3.12.16 in `python:3.12-slim`.
No Linux ARM, Windows ARM, musl, newer-Python, or source-build runtime validation.

## Minimal implementation

All direct imports/usages were searched in `AgentCrew/` and `verification/`.
The only production html_to_markdown consumer is
`AgentCrew/modules/browser_automation/service.py::get_page_content`.
FileHandler/Docling uses a separate conversion pipeline and is not migrated.

3.x returns a **ConversionResult**, not a string. Its third positional argument
is now **visitor**, not preprocessing. The production change therefore:

1. Moves the existing typed `PreprocessingOptions` into
   `ConversionOptions.preprocessing`.
2. Extracts `.content` at the existing boundary, before truthiness, image cleanup,
   duplicate-line removal, and appended UI sections.

Existing settings are unchanged: `strip_newlines=True`, `extract_metadata=False`,
minimal preprocessing, navigation/form removal disabled, preprocessing enabled.
There is no result stringification, compatibility mode, visitor, new service,
network fallback, script execution, or resource fetch added by conversion.

Public service success/error dictionaries and tool text/image block shapes,
`[UNIQUE]` wrapping, screenshot boundary, URL handling, clickable/input/scrollable
sections, stable XPath-to-UUID mappings and pruning remain unchanged.

Changed files:

- `AgentCrew/modules/browser_automation/service.py`: the single conversion call.
- `pyproject.toml`, `docker/pyproject.docker.toml`: `html-to-markdown==2.30.0` -> `3.24.0`.
- `uv.lock`: only the target package artifacts/version and root requirement.
- `README.md`, `GUIDE_GETTING_STARTED.md`: approved macOS prebuilt requirement.
- `verification/dependencies/test_html_to_markdown_v3_migration.py`: offline real-library checks.
- This evidence report.

## Dependency preservation

`uv lock --upgrade-package html-to-markdown` resolved 423 package records.
A parsed parent/final comparison proves **all 421 other non-root package records
are identical**, including dependency lists, artifact hashes, sources, and markers.
**No transitive version change.** Each manifest is byte-identical to parent after
only the one HTML pin substitution. Python constraints, CPU/NVIDIA conflicts,
Torch/CUDA/NumPy sources and optional extras are unchanged.

ACP 1.1.0, Docling/Pillow, Google/Anthropic, A2A, Together/Rich, provider catalogs,
prices, defaults, routing and context policies are unchanged. The protected
production source directories have no diff. Historical dependency reports are
unchanged. No `--all-extras` install was used or is represented as supported.

## Real baseline comparison and deliberate output differences

Ten synthetic fixtures ran through actual **parent source + 2.30.0** and
**migrated source + 3.24.0**, in separate task-owned Python 3.12 environments.
Both probes block network and subprocess execution. No fake converter modules.

Unchanged final service outputs: headings/emphasis/Unicode, nested list,
link/image cleanup, malformed HTML, escaped-tag fallback example, and empty
conversion error shape (six fixtures).

Observed 3.x differences (four fixtures), retained deliberately:

- GFM tables have padded cells and adjusted separator widths; headers and all
  cell values remain present.
- Minimal preprocessing joins the form label/button text as `Name Send` rather
  than separate lines. Navigation and both labels remain present.
- The code fixture gains one trailing space inside its fence. Existing
  `strip_newlines=True` already flattened its internal newline on 2.30.0;
  no new code content is removed by this migration.
- The native `hidden` attribute is now dropped. CSS/aria-hidden/script/style/SVG
  filtering is additionally checked through the existing HTML fallback.

The direct native converter now escapes literal tag text, as documented by
3.24.0; a separate check covers that fix. The pre-existing fallback HTMLParser
can decode entities before conversion, so this is **not** claimed as a browser
fallback fix (the compared escaped-tag fixture remains `x` on both versions).

Counterfactual **parent source + real 3.24.0** fails all ten fixtures specifically
because its old third argument violates the new visitor contract. This confirms
the production API adaptation is needed, rather than merely changing a pin.

Existing cleanup limitations are documented, not silently repaired: the image
regex also rewrites ordinary Markdown links with `!` and truncates long targets;
`strip_newlines=True` and duplicate-line cleanup may collapse code/layout.
Tests record those baseline behaviors; they do not claim ideal Markdown fidelity.
Changing these shared semantics is separate work, not required for the API upgrade.
The pre-existing ACP absolute-POSIX terminal-policy defect remains out of scope.

## Validation outcomes

No tests from deprecated `tests/` were executed. No skips or xfails were added.
JUnit confirms zero failures/errors/skips in each final selection:

| Selection/environment | Result |
| --- | ---: |
| New HTML boundary suite, main-default Python 3.12 | **28 passed** |
| Prior 702 dependency/provider checks + new HTML suite, recreated CPU/Chroma environment | **730 passed**, 2 warnings |
| ACP combined compatibility selection (`-k acp`), main-default environment | **53 passed**, 95 deselected |
| Fresh Docker-default + Redis host install, prior 94 default checks + HTML | **122 passed** |
| Actual `python:3.12-slim` installed Docker wheel + Redis, network disabled at runtime; default 122 + ACP 25 | **147 passed** |
| Syntax / isolated browser service and tool imports | **2 / 2 passed** |
| Ruff 0.17.6, statistics and JSON | **0 findings** (`[]`) |
| `uv lock --check`, `git diff --check` | Passed |
| Installed-package checks: main / full CPU / Docker / baseline | **107 / 207 / 97 / 107 compatible packages** |
| Slim installed-package check | **97 compatible packages** |
| Main/Docker wheels at setuptools 77.0.3 | Both passed; all **343 Python files** each match final source |

The combined selection is exactly:

```text
verification/dependencies/test_html_to_markdown_v3_migration.py
verification/dependencies/test_phase12_compatibility.py
verification/cursor/test_run_failures.py
verification/llm/test_custom_tool_input_parsing.py
verification/llm/test_catalog_request_parameters.py
verification/mcp/test_stats_status.py
verification/mcp/test_oauth_callback.py
verification/dependencies/test_google_genai_v3_migration.py
verification/dependencies/test_anthropic_v2_migration.py
verification/dependencies/test_docling_pillow_migration.py
verification/llm/test_provider_catalog.py
```

The two warnings are Docling's existing deprecated `annotations` field use in
its Google picture-description cases. They are not suppressed. Slim `uv` also
notes that `--no-sync` has no effect alongside `--no-project`; no project lock or
sync exists in that installed-wheel environment. Neither is a test failure.
Initial new-fixture failures (missing synthetic connection setup/CDP shape) and
one test import-order lint finding were corrected in the harness, not production.
Final suites are green. The earlier provider migration's expanded nine baseline
failures are documented in its unchanged report; that unrelated expanded suite
was not rerun or represented as green here.

The new suite guards socket connections, subprocesses, ChromeManager creation,
and ChromeInterface creation. It uses production extraction/cleanup/tool code,
real native conversion/models, and synthetic CDP responses. Both computed-style
success and local HTML fallback paths are exercised without executing page JS.
The failure probe invokes a real native InputTooLargeError using a fixture-only
one-byte limit; production limits are unchanged. ACP uses actual 1.1.0/0.12.1
clients with exact installed-version assertions; terminal effects remain synthetic.
OAuth tests use a local loopback server only. No real user commands, providers,
Chrome, external MCP, user documents, credentials, or browser profiles were used.

## Reproduction commands and disposable evidence

Run from this worktree. Task-owned environments:

- `/tmp/agentcrew-html-main-venv`: main locked defaults + pytest tooling.
- `/tmp/agentcrew-html-baseline-venv`: same locked defaults with 2.30.0.
- `/tmp/agentcrew-html-full-venv`: recreated prior CPU/Chroma environment from
  its package freeze, with ACP 1.1.0 and HTML 3.24.0. The existing CPU-only Torch
  index was used for this disposable recreation, not added/changed in manifests.
- `/tmp/agentcrew-html-docker-venv`: fresh independent Docker manifest
  `.[redis]` install + pytest tooling; **no uv.lock** consulted for installation.
- `/tmp/agentcrew-html-slim-state`: separate container venv and real old SDK client.
- `/tmp/agentcrew-html-parent-source`, `*-stage`, `*-slim-checks`: only tracked
  source/packaging files or explicit verification files, never private root state.

Dependency/build commands used (logs preserved):

```sh
E=/tmp/agentcrew-html-evidence
uv lock --upgrade-package html-to-markdown
UV_PROJECT_ENVIRONMENT=/tmp/agentcrew-html-main-venv uv sync --frozen --python 3.12 --no-install-project
uv pip install --python /tmp/agentcrew-html-main-venv/bin/python pytest==9.2.0 pytest-asyncio==1.5.0
uv pip install --python /tmp/agentcrew-html-docker-venv/bin/python '/tmp/agentcrew-html-docker-stage[redis]' pytest==9.2.0 pytest-asyncio==1.5.0
# Both staged manifests use exactly the final tracked source and packaging inputs.
# build-constraints.txt contains setuptools==77.0.3.
uv build --wheel --project /tmp/agentcrew-html-main-stage --out-dir "$E/main-wheel" --build-constraint "$E/build-constraints.txt"
uv build --wheel --project /tmp/agentcrew-html-docker-stage --out-dir "$E/docker-wheel" --build-constraint "$E/build-constraints.txt"
```

The fresh Docker manifest resolves unpinned transitives independently, just as
`docker/Dockerfile`'s `uv pip install .[redis]` does. Its resolved environment freeze
is preserved as `docker-freeze.txt` without modifying the project. Main lock preservation is audited
separately; there is no claim that the fresh Docker solve equals the main lock.

Host test invocations use this sanitized environment pattern:

```sh
check_env() {
  env -i PATH="$PATH" HOME=/tmp/agentcrew-html-home PYTHONPATH="$PWD" \
    UV_PROJECT_ENVIRONMENT="$VENV" PYTHON_DOTENV_DISABLED=1 PYTHONDONTWRITEBYTECODE=1 \
    AGENTCREW_CONFIG_PATH=/tmp/agentcrew-html-home/config.json \
    AGENTCREW_PERSISTENCE_DIR=/tmp/agentcrew-html-home/persistence \
    AGENTCREW_LOG_PATH=/tmp/agentcrew-html-home/logs \
    HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HOME=/tmp/agentcrew-html-home/model-cache \
    PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 GEMINI_API_KEY=synthetic-offline-key \
    ANTHROPIC_API_KEY=synthetic-offline-key OPENAI_API_KEY=synthetic-offline-key \
    ACP_OLD_CLIENT_PYTHON=/tmp/agentcrew-acp-old-client/bin/python "$@"
}
VENV=/tmp/agentcrew-html-full-venv
check_env uv run --no-sync python -B -m pytest -q -p pytest_asyncio.plugin \
  -p no:cacheprovider -o asyncio_default_fixture_loop_scope=function \
  verification/dependencies/test_html_to_markdown_v3_migration.py \
  verification/dependencies/test_phase12_compatibility.py \
  verification/cursor/test_run_failures.py \
  verification/llm/test_custom_tool_input_parsing.py \
  verification/llm/test_catalog_request_parameters.py \
  verification/mcp/test_stats_status.py verification/mcp/test_oauth_callback.py \
  verification/dependencies/test_google_genai_v3_migration.py \
  verification/dependencies/test_anthropic_v2_migration.py \
  verification/dependencies/test_docling_pillow_migration.py \
  verification/llm/test_provider_catalog.py --junitxml="$E/combined.xml"
VENV=/tmp/agentcrew-html-docker-venv
check_env uv run --no-sync python -B -m pytest -q -p pytest_asyncio.plugin \
  -p no:cacheprovider -o asyncio_default_fixture_loop_scope=function \
  verification/dependencies/test_html_to_markdown_v3_migration.py \
  verification/dependencies/test_phase12_compatibility.py \
  verification/dependencies/test_anthropic_v2_migration.py \
  verification/llm/test_catalog_request_parameters.py --junitxml="$E/docker.xml"
VENV=/tmp/agentcrew-html-main-venv
check_env uv run --no-sync python -B -m pytest -q -p pytest_asyncio.plugin \
  -p no:cacheprovider -o asyncio_default_fixture_loop_scope=function \
  verification/dependencies/test_acp_v1_migration.py \
  verification/memory/test_resource_provenance.py verification/skills/test_craft_guidance.py \
  -k acp --junitxml="$E/acp.xml"
check_env uv run --no-sync python -B .agents/skills/agentcrew-focused-validation/scripts/validate.py \
  AgentCrew/modules/browser_automation/service.py \
  verification/dependencies/test_html_to_markdown_v3_migration.py --ruff \
  --import-module AgentCrew.modules.browser_automation.service \
  --import-module AgentCrew.modules.browser_automation.tool
uvx ruff --version
uvx ruff check --no-cache --statistics AgentCrew/modules/browser_automation/service.py verification/dependencies/test_html_to_markdown_v3_migration.py
uvx ruff check --no-cache --output-format json AgentCrew/modules/browser_automation/service.py verification/dependencies/test_html_to_markdown_v3_migration.py
uv lock --check
git diff --check
```

The slim install uses the final Docker wheel's `[redis]` extra plus the same test
tooling, not optional GUI/audio/Docling/Chroma. Runtime command is the Docker
122 selection above plus `test_acp_v1_migration.py`, from `/checks`, using
`uv run --no-project --no-sync --python /state/venv/bin/python python -B -m pytest`
and the same flags. It ran with `docker run --rm --network none`, synthetic HOME
and credentials, read-only checks, and a task-owned writable state volume. The
old SDK interpreter is `/state/oldclient/bin/python`. An import-only command then
verified `AgentCrew.main_docker` and browser service, printing Python 3.12.16,
HTML 3.24.0 and ACP 1.1.0. No CLI startup was invoked.

Evidence under `$E`: `combined.log/.xml`, `docker.log/.xml`, `acp.log/.xml`,
`slim-install.log`, `slim.log` (slim JUnit at `../agentcrew-html-slim-state/slim.xml`),
`validation.log`, `ruff-version.log`, `ruff-statistics.log`, `ruff.json`,
`build-main.log`, `build-docker.log`, `lock.log`, `sync.log`, install logs,
`compare.py`, `baseline-output.json`, `target-output.json`, and
`parent-new-sdk-output.json` with separate synthetic diagnostic logs.
Full payloads/build artifacts/venvs are not committed.

Main wheel SHA256: `23db02ffa7eec60590fa1eb5b3a80c6a084d35faf7daa50d96ed7d2aff7fbb55`.
Docker wheel SHA256: `65f22ce4a3d9ab62dd58b98d0d19ed885ad725d51ba172b90b48c2da68d46f75`.
Both WHEEL files identify setuptools 77.0.3 and all 343 Python source bytes match.

## Untested limits

No real Chrome/browser rendering, live web fetch, live LLM/MCP/provider calls,
real editor applications, screenshot capture, full Dockerfile/image build,
Chromium/parser predownload, macOS/Windows/ARM runtime, older-macOS source builds,
GUI/audio runtime, NVIDIA/GPU, or production-scale HTML benchmark was tested.
No performance claim is inferred from upstream benchmarks. Native HTML parsing
is local, but this is not a comprehensive security audit or resource-exhaustion
certification. Existing cleanup and terminal-policy limits above remain explicit.
