# Dependency/provider runtime refresh — implementation evidence

Date: 2026-12-01. Status: **Architect review completed; no blocking findings for the bounded migration slice.** Delivery: local branch only.

- Worktree: `/home/quytruong/source/github.com/daltonnyx/AgentCrew-provider-refresh`
- Branch: `chore/together-openai-runtime-refresh`
- Baseline and verified main HEAD before local finalization: `bbad6c335f048b836b47055473d8b63824e3d303`
- A local commit is authorized for this reviewed slice; no merge, push, or worktree closure is part of this delivery.
- Main's existing four untracked files and the other registered worktrees were untouched.
- No root `.venv`, dotenv files, real configuration, history, persistence, or credentials were used or edited.

Architect performed independent source and evidence review only, not new test
executions, dependency installations, imports, or implementation modifications.
The validation results below are Engineer implementation evidence, not Architect
test reruns. Approval is bounded to this migration slice, not full-release
readiness or security clearance.

## Releases and endpoint decision

Both `pyproject.toml` and `docker/pyproject.docker.toml` now contain:

| Package | Before | After |
| --- | --- | --- |
| tree-sitter-language-pack | 1.15.8 | **1.28.0** |
| loguru | 0.7.3 | **0.8.0** |
| click | 8.4.2 | **8.5.1** |
| together | 2.31.0 | **removed** |

Official PyPI JSON, retrieved on the date above, reported those three target
versions as the latest stable releases, with all release artifacts non-yanked.
Release files were uploaded on 2026-11-26 (Tree-sitter), 2026-11-11 (Loguru), and
2026-11-06 (Click; its changelog dates the release 2026-11-09). Python requirements are >=3.11, >=3.5, and >=3.10 respectively;
AgentCrew's >=3.12 requirement is unchanged.

Sources:

- [Tree-sitter PyPI metadata](https://pypi.org/pypi/tree-sitter-language-pack/json),
  [tagged release](https://github.com/xberg-io/tree-sitter-language-pack/releases/tag/v1.28.0),
  [changelog](https://github.com/xberg-io/tree-sitter-language-pack/blob/v1.28.0/CHANGELOG.md).
- [Loguru PyPI metadata](https://pypi.org/pypi/loguru/json),
  [0.8.0 changelog](https://github.com/Delgan/loguru/blob/0.8.0/CHANGELOG.rst).
- [Click PyPI metadata](https://pypi.org/pypi/click/json),
  [8.5.1 changelog](https://github.com/pallets/click/blob/8.5.1/CHANGES.md).
- Together's official [OpenAI compatibility](https://docs.together.ai/docs/inference/openai-compatibility)
  and [Responses API](https://docs.together.ai/docs/inference/responses-api.md) documentation.

**Together uses the OpenAI SDK's Chat Completions path, hosted by Together.**
Responses is officially supported for only four catalog models: GLM-5.2,
GLM-5.3, GLM-5.3 Flash, and DeepSeek V4.1 Flash. The documentation explicitly
warns that other serverless models can accept Responses requests but are
unsupported and may produce malformed output. Chat Completions is therefore
selected consistently for the full unchanged catalog. There is no endpoint,
model, provider, account, or beta fallback. No traffic is intentionally moved to
OpenAI-hosted inference.

The adapter retains `TOGETHER_API_KEY`, the explicit constructor key override,
`TOGETHER_BASE_URL` (including proxy prefixes), Together provider identity,
`deepseek-ai/DeepSeek-V4.1-Flash-1017` service default, sample parameters,
3,000-token auxiliary and 20,000-token interactive limits, structured output,
tool/history serialization, model-specific thinking controls, and cost lookup.
The default endpoint is `https://api.together.ai/v1/chat/completions`.

## Implementation scope

- `AgentCrew/modules/together/service.py`: replace the native SDK/service
  duplication with a thin `CustomLLMService` subclass. Reuse shared request
  orchestration, model/cost lookup, tool normalization, and OpenAI text/usage
  parsing; adapt Together's optional reasoning/cache fields and legacy function
  deltas locally. Stream parsing uses caller-owned tools/state rather than
  instance-owned thinking state. Strip internal message metadata and preserve
  tool-result image deferral and plain text/typed content compatibility.
- `AgentCrew/modules/custom_llm/service.py`: only wrap auxiliary stream
  consumption in `try/finally: await stream.close()`, so cancellation and stream
  errors close the real SDK resource. No generic endpoint routing changes.
- Both manifests and `uv.lock`: update three roots and remove native Together.
- `verification/dependencies/test_provider_runtime_refresh.py`: **41** new
  offline cases using actual OpenAI 3.60.0 and its `httpx2.MockTransport`, fake
  keys/SSE, and socket guards. Covers all 15 catalog models, explicit/env auth,
  custom base URLs, serialized history, thinking, tools and usage/cost, errors,
  cancellation/early close/client close, factory/clone/detection, and absence of
  native imports/dependency.
- `verification/dependencies/test_parser_cli_logging_refresh.py`: **51** new
  bounded cases covering real parsers, aliases/caching, local manifest/bundle
  download, cold-cache failures, symbol/code analysis, file-editing syntax
  warnings, script validation, actual main/Docker CLI help/options/errors,
  configured Loguru sinks/context/exception formatting and shutdown.
- `verification/skills/test_validators.py`: replace the stale hardcoded parser
  version in an existing assertion with the installed distribution version.
  Existing valid/invalid rejection assertions remain active.
- `README.md`, `GUIDE_GETTING_STARTED.md`, `CONFIGURATION.md`: note Tree-sitter's
  macOS wheel requirement and document Together transport and Responses limits.

No catalog, price, context, default-selection, service-manager, setup/app/CLI,
GUI-config, provider-routing, parser-runtime, or syntax-checker source was edited.

## Compatibility findings

- **Tree-sitter:** new wheels require macOS 15+ and glibc 2.34+. The old 1.15.8
  Linux wheels already required glibc 2.34. macOS 15+ is already the approved
  prebuilt installation floor because of HTML-to-Markdown 3.x. There are no
  musllinux wheels; do not infer Alpine support. Windows x86_64/ARM64 and Linux
  x86_64/ARM64 wheels are published but only Linux x86_64 was executed here.
- Cold-cache native errors change from `RuntimeError` in 1.15.8 to
  `DownloadError` (a package `Error`, not a `RuntimeError`) in 1.28.0. Actual
  local-file probes confirmed both. Runtime consumers catch/wrap `Exception`;
  real typed-failure and validator rejection coverage passed. No production
  exception contract rewrite was needed.
- `has_language('python')` returns true on a cold cache in **both** versions;
  `downloaded_languages()` is the actual installed-cache check. The existing
  `TreeSitterRuntime.is_downloaded()` helper delegates to `has_language()` and
  retains that pre-existing semantic limitation. Download return counts describe
  requested languages, not necessarily newly downloaded languages. Neither
  behavior was silently changed in this slice.
- Representative real grammars: Python, JavaScript, TypeScript, TSX, Bash,
  PowerShell, C#, Java, Rust, Go, JSON, YAML. All 371 manifest names include the
  runtime's declared extension-language values. Grammar bundles were provisioned
  separately into task-owned storage; tests use local `file://` URLs and caches.
- **Loguru 0.8:** default formatting adds a timezone offset; color detection now
  honors NO_COLOR/FORCE_COLOR/TERM. AgentCrew's explicit production/development
  formats and configured sinks passed. Default early import logs can visibly
  include the new timezone. Rotation scheduling, spawned processes and Windows
  terminals were not exhaustively tested.
- **Click 8.5:** changes include PowerShell completion, native Windows ANSI
  handling without Colorama, argument help sections, and improved error/help
  diagnostics. Real application help, typed options, choice/unknown-option/
  missing-argument errors and version entrypoints passed without app startup.
  OS-specific terminals and generated shell completion were not executed.

## Lock/protected-record audit

The lock was refreshed with:

```sh
uv lock --upgrade-package click --upgrade-package loguru --upgrade-package tree-sitter-language-pack
```

Parsed lock comparison against base:

- Changed: `agentcrew-ai` root, `click`, `loguru`, `tree-sitter-language-pack`.
- Added: **none**. Other **403 common package records are identical parsed
  records**, including URLs, hashes and resolution markers.
- Removed: `together`, `cyclopts`, `detect-agent`, `docutils`, `rich-rst`,
  `types-pyyaml`, `types-requests`, `types-tqdm`. No transitive dependency retains
  native Together.
- Both manifests are structurally identical to base after excluding just the
  four requested roots. Thus Rich 15.0.0, OpenAI 3.60.0, completed provider/doc
  migrations, chromadb/VoyageAI extras, Torch/vision/audio pins and CPU/cu128
  sources, and Darwin Python<3.13 NumPy 1.26.4 markers are protected.
- **21 protected source files** (all catalogs, registry, manager, model selection,
  setup, app, both CLIs and GUI config) matched base content exactly.

## Executed validation

Task-owned evidence root: `/tmp/agentcrew-provider-refresh-evidence`.
Main/default and Docker-default environments: `/tmp/agentcrew-provider-refresh-venv`
and `/tmp/agentcrew-provider-refresh-docker-venv`; both use Python **3.12.10**.
No deprecated `tests/` or broad verification-tree run was used.

| Check | Concrete result | Evidence |
| --- | --- | --- |
| Combined main/default source selection | **548 passed, 0 skipped/failed** | `combined.log`, `combined.xml` |
| Docker-default dependency environment, focused source selection | **346 passed, 0 skipped/failed** | `docker-default.log`, `docker-default.xml` |
| Installed Docker wheel in `python:3.12-slim`, `--network none`, Python **3.12.16**, imports verified from `/site/AgentCrew` | **548 passed, 0 skipped/failed** | `slim.log`, `slim.xml` |
| `uv lock --check --python 3.12` | passed; 415 resolved records | `lock-check.txt` |
| `uv pip check` for main/default and Docker-default environments | passed (98 and 90 installed distributions) | `pip-check-main.txt`, `pip-check-docker.txt` |
| Main and Docker wheels built with setuptools **77.0.3** | passed; Python >=3.12 metadata, new pins, no native Together; packaged provider sources match final source | `build-main.txt`, `build-docker.txt`, `dist-main/`, `dist-docker/`, `integrity.json` |
| Focused syntax/import checks and read-only Ruff **0.17.6** statistics/JSON | passed, **zero Ruff findings** | `focused-validation.txt`, `ruff-final.json` |
| `git diff --check` | passed | final review |

All pytest selections emitted one third-party `anyio.pytest_plugin`
`PytestRemovedIn10Warning` about `CallSpec2`. This warning was not suppressed.
Initial new-fixture mistakes were corrected (catalog setup, relative-import
recognition, actual CLI option/block format, native API cache semantics); the
final combined runs above have no masked failures or skips.

Combined selection command (after setting isolated HOME/config, dotenv disabled,
task-owned grammar cache and a local nonexistent manifest URL):

```sh
uv run --offline --no-project --python /tmp/agentcrew-provider-refresh-venv/bin/python \
  python -B -m pytest -q -p no:cacheprovider \
  -o asyncio_default_fixture_loop_scope=function \
  verification/dependencies/test_provider_runtime_refresh.py \
  verification/dependencies/test_parser_cli_logging_refresh.py \
  verification/skills/test_validators.py \
  verification/llm/test_provider_catalog.py \
  verification/llm/test_catalog_selection.py \
  verification/llm/test_custom_tool_input_parsing.py \
  verification/dependencies/test_phase12_compatibility.py
```

The seven files contribute 41 + 51 + 30 + 165 + 24 + 224 + 13 = 548 cases.
The Docker-default focused selection excludes the catalog/selection/phase12 files.
The slim run uses the same seven files, `--import-mode=importlib`, no network,
dropped capabilities, an unprivileged user and installed wheel site-packages;
it does not import the mounted source checkout.

Focused validation uses the reviewed project skill script with explicit Python
files, `--ruff`, and six imports: Together, CustomLLM, TreeSitterRuntime,
TreeSitterChecker, main and main_docker. The legacy validator assertion was also
checked separately after its final formatting-only adjustment.

Release JSON, tagged changelogs, Together documentation, parser manifest/bundle,
raw logs/XML, wheel metadata/hashes, and protected-source hashes are in the
evidence root. These temporary paths are review evidence, not committed runtime
configuration or dependencies.

## Remaining limits

No live provider inference, actual model capability confirmation, real user
configuration, model downloads, full Dockerfile build, GUI/GPU, PDF/OCR, macOS,
Windows, ARM64 or musl runtime coverage is claimed. Synthetic HTTP verifies wire
shaping and SDK behavior, not remote acceptance or catalog availability.

The historical Docker all-extras VoyageAI/NumPy marker conflict remains
unresolved. CPU and NVIDIA extras are mutually exclusive; `--all-extras` was not
run. The earlier nine expanded-suite baseline failures were not rerun or
reclassified as fixed by this slice. Only the concrete new selections above are
green. Architect review is complete for the bounded slice, and local branch
delivery is approved. The worktree remains open for Architect's final delivery
and clean closure.
