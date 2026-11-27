# Provider/document migration — final integration evidence

## Status and scope

Final post-WebP integration completed against final owned source on 2026-11-27.
**Final Architect review completed: no blockers for the bounded migration core.**
Independent review closed the remaining WebP preallocation guard issue. Delivery is
by local branch commit only; no push, merge or worktree closure is authorized here.
Required combined selection is green; expanded verification is **not** fully green.
This is not an all-tests-pass, full-release readiness or security-clearance claim.

- Worktree: `/home/quytruong/source/github.com/daltonnyx/AgentCrew-migrate-docling-google-anthropic`
- Branch: `chore/migrate-docling-google-anthropic`; Baseline HEAD: `310659e03e3f3a9421af34823e3756023146d7b1` (`310659e0`).
- Main and parent Phase12 branch were not modified or merged by integration.
- `PHASE12_RESULTS.md` remains byte-identical to `310659e0`; historical evidence retained.
- This last integration changed only this report; no source fixes or lint fixes applied.
- Evidence: `D=/tmp/agentcrew-docling-migration`, `E=$D/artifacts/last`.

## Final actual results

All ten required files ran together in one Python process, not per-file substitutes.

| Required file under `verification/` | Passed |
| --- | ---: |
| dependencies/test_phase12_compatibility.py | 13 |
| cursor/test_run_failures.py | 26 |
| llm/test_custom_tool_input_parsing.py | 224 |
| llm/test_catalog_request_parameters.py | 35 |
| mcp/test_stats_status.py | 11 |
| mcp/test_oauth_callback.py | 20 |
| dependencies/test_google_genai_v3_migration.py | 125 |
| dependencies/test_anthropic_v2_migration.py | 46 |
| dependencies/test_docling_pillow_migration.py | 37 |
| llm/test_provider_catalog.py | 165 |
| **Required total, JUnit verified** | **702** |

Phase12's six-file selection totals 329, including all updated 35 request tests.
Google +43 WebP cases explain the +43 from the previous 659-pass integration.
Required run: **702 passed, 0 failed, 0 skipped/xfail, 2 warnings**.
Expanded same-process run adds `llm/test_catalog_selection.py` (24),
`memory/test_auxiliary_model_selection.py` (75), and
`memory/test_auxiliary_services_stats.py` (51): **852 collected, 843 passed,
9 failed, 0 skipped/xfail, 2 warnings**. Previous integration: 800 passed/9 failed.
Both warnings are upstream Docling deprecated `annotations` use; not suppressed.

The same nine failed-test identities reproduce on sanitized **310659e0 source
in the same new-dependency CPU environment**, not a recreated old full environment:
**51 collected, 42 passed, 9 failed**. JUnit failed-name sets match exactly.
Unresolved baseline failures, all in `memory/test_auxiliary_services_stats.py`:
- `test_stats_snapshot_codex_primary_and_memory`: stale gpt-5.4-mini expectation
  versus unchanged current gpt-6-luna catalog default.
- Four `test_setup_calls_shared_auxiliary_resolver` cases and three
  `test_setup_closes_unclaimed_client_on_role_constructor_failure` cases:
  Empty SQLite fixture lacks `enable_action_trace`.
- `test_gui_routes_stats_without_creating_another_implementation`: optional
  PySide6 absent. No fixture/default/GUI fix or dependency added to hide failures.

## Isolation, dependency and protected-baseline checks

Reused `$D/venv`: Python 3.12.10, **208 compatible packages**; no giant reinstall.
Actual versions: Docling 2.153.0, Pillow 13.0.0, google-genai 3.6.1,
Anthropic 2.14.0, Chroma 1.5.9, httpx2 2.16.2, pytest 9.2.0,
pytest-asyncio 1.5.0, NumPy 1.26.4; Torch/vision/audio
2.11.0+cpu/0.26.0+cpu/2.11.0+cpu. CUDA is None; no NVIDIA distributions.
Earlier Chroma installation remains environment-only, not a manifest change.

Both manifests equal `310659e0` after **only** four approved substitutions:
Docling 2.122.0 -> 2.153.0, Pillow 12.3.0 -> 13.0.0,
google-genai 2.20.0 -> 3.6.1, Anthropic 1.0.0 -> 2.14.0.
Python >=3.12, extras/conflicts, indexes, markers and setuptools floor unchanged.
`uv lock --check`: **423 packages**. Complete parent lock records unchanged for
Torch 2.11.0 CPU/cu128 variants, torchvision 0.26.0, torchaudio 2.11.0,
NumPy 1.26.4/2.4.4, ACP 0.12.1, html-to-markdown 2.30.0.
All **13 model catalog files** have identical SHA256 values/content to `310659e0`.
Required transitive Docling changes remain: slim 2.153.0, core 2.108.0,
IBM models 4.0.5, parse 7.28.0, doclang 0.10.1, mail-parser 4.12.0,
requests 2.34.2, langcodes 3.5.1 added, jsonlines removed; no blanket upgrade.

`run-env` uses `env -i`, synthetic HOME, bytecode disabled, offline HF/Transformers
and `uv run --no-sync`. Pytest adds fake keys, dotenv disabled, explicit source
PYTHONPATH, disabled plugin autoload, explicit pytest-asyncio and function loop scope.
Migration tests guard sockets; Docling also guards subprocesses/model downloads.
OAuth tests deliberately exercise loopback HTTP only. Model cache file count: **0**.
No real root .env/config/history/persistence copied into stages or containers.

## Three review defects fixed by source owners and verified

1. **Request model/state binding:** shared LocalAgent refreshes the existing
   stream-state container after request hooks and before opening the provider stream.
   Google snapshots the effective request model for conversion/configuration instead
   of consulting mutable service model state after asynchronous interleaving.
   Actual LocalAgent interleaved hook-selected requests, failure/restoration paths,
   signed replay and other-provider post-hook state are included in the 125 tests.
   Rationale: continuation metadata must describe the request that produced it;
   wrapper container identity and provider-neutral shared execution are preserved.
2. **Debug metadata redaction:** debug copies replace the entire captured Google
   `parts` payload, covering signatures, bytes and arbitrary captured part fields;
   OpenAI encrypted state remains redacted. Actual persisted history is deep-copied,
   not destructively sanitized: signed parts survive JSON persistence and replay.
   Canonical visible content/tool calls are outside the helper's redaction promise.
   The 125-test selection plus metadata/OpenAI compatibility probe verify this.
3. **Image decode budget:** reject compressed input above 32 MiB before opening;
   reject dimensions above 8192 per side or 16,777,216 total pixels before loading
   or encoding; permit the exact 4K-square boundary. Restrict PNG/JPEG/WebP decoders,
   validate MIME, retain Pillow bomb protection, and avoid echoing untrusted MIME.
   WebP canvas dimensions are checked **before Image.open**, whose WebP decoder
   allocates a canvas. Pinned Pillow 13 `WebPImagePlugin._get_size(data[:30])` is
   available and its header-only, nonallocating behavior was revalidated. Missing,
   noncallable or unparseable helper results fail closed. This private API and its
   nonallocating behavior must be revalidated on future Pillow upgrades.
   Actual decoder guards cover 18 oversized VP8/VP8L/VP8X cases; valid generated
   WebP, exact limits, malformed headers and post-open checks remain covered.
   This caps local decoder work **after the SDK has received response bytes**;
   it is not a network hard-memory bound. Pillow bomb protections stay enabled.

## Provider/document decisions and coverage

**Google:** native Developer API v1 for chat, image, embeddings and Docling pictures.
Actual 3.6.1 SDK MockTransport wire tests cover URLs/headers, base precedence,
errors, JSON schema, thinking, usage, ordered signed parallel/sequential tools,
failed tool responses, actual message builders and history persistence.
Gemini 3.6 minimum is MINIMAL, not budget 0; newer listed 3.8/4 minimum is LOW.
Sampling is omitted for 3.6+/4 after registry overrides; older Gemini, Gemma and
unknown/custom sampling retained. No catalog/model substitution introduced.
Image responses are validated and **locally encoded to WebP**, not vendor-native WebP.

**Anthropic:** actual 2.14.0 SDK wire/SSE tests cover `anthropic-version: 2026-10-21`,
Bearer authorization rather than X-Api-Key, signatures, tool deltas, usage,
errors/early closure, proxy precedence and auxiliary paths. All temperature/top_p/
top_k removed, including old/custom non-thinking models; non-default configured
temperature warns with no substitute. Assistant documents and user text citations
(including nested search/tool results) are rejected rather than silently deleted;
allowed assistant citations/user documents/nested web-fetch remain. No live gateway
or compatibility with servers requiring the old header is established.

**Docling/Pillow:** real 2.153 converters/stages process generated DOCX/table,
XLSX, PPTX and converter HTML. Production raw HTML unchanged. Conversion requires
SUCCESS without errors; partial/failure/skipped/pending/error-bearing results use
existing AnyDoc fallback or None; corrupt document bytes cannot escape as raw text.
Pillow 13 covers RGB/RGBA/L/P/CMYK, WebP/base64/data URI, alpha, EXIF rotation,
2048 resizing, invalid input and unchanged originals.
Docling's private picture-stage hook is overridden by file-local Simple/PDF
subclasses; real DOCX pictures traverse actual stage/SDK wire sync/async paths.
Model gemini-3.5-flash-lite, prompt, temperature 0.6, 1000 tokens, concurrency 4,
provider priority and non-Google options remain unchanged. Remote opt-in enforced.

Docling Google adapter explicitly fixes `HttpOptions.base_url` to
`https://generativelanguage.googleapis.com`, `api_version="v1"`, enterprise=False,
120000 ms timeout, and **follow_redirects=False**. Tests inject SDK base/beta env
settings yet observe only `/v1/models/gemini-3.5-flash-lite:generateContent` at the
fixed native origin. A synthetic cross-origin 307 yields exactly one request,
sanitized failure and closed client; no second-origin request. Proxy/CA policy
is not disabled in production. SDK URL precedence/redirect behavior and Docling's
private stage hook are version-sensitive and require rechecking on upgrades.
Existing document-level AnyDoc fallback can separately select a configured OpenAI
native adapter for enrichment; this is **not model/API/provider fallback inside
the Google adapter**. Real-stage failure/AnyDoc boundary and separately configured
OpenAI selection are tested. anydoc_handler.py and vision_preprocessing.py retain
parent content; no new routing policy introduced.

## Focused quality checks and packaging rerun

Explicit **11 modified Python files**, including local_agent.py: 11 syntax passes,
7 isolated affected-module imports, Ruff **0.17.6 zero findings** with statistics
and JSON retained. Rule/count/file/fix-risk groups are empty; no autofixes applied.
Reviewed `AgentCrew.app` import-only probe also passes with unused socket/subprocess
guards; no app instantiation, services, GUI or startup execution claimed.
`git diff --check` passes. No modified file intersects benchmark.py historical
REVIEWED_DERIVATION_SOURCES/SHARED_SOURCES; historical pins unchanged, calibration
verification not needed or run.

Fresh main/Docker sanitized stages each copy 369 tracked AgentCrew files plus
README/LICENSE/MANIFEST and selected manifest. Both wheels rebuilt at exactly
**setuptools 77.0.3**, independently confirmed by wheel Generator metadata.
All **343 packaged Python files in each wheel** hash-match final source; source
hashes rechecked after builds. No stale-source wheel used as final evidence.
- Main wheel SHA256: `b5d50239c51a99379bf859636482c83f4ea9142edc5d9d5f60592854cdb76c07`
- Docker wheel SHA256: `b7ad2c4973194cff592cde2488cd8e4d7b5bd755cdec8f330debecd7588835ce`
Reused Docker-equivalent default+Redis env installs final Docker wheel `--no-deps`:
**97 compatible packages** (93 defaults + four pytest tooling), **94 passed**.
Actual Google SDK wire probe passes: native v1/MINIMAL/no sampling, PNG-to-WebP
and generated valid WebP preflight; three mocked requests, closed clients, no network.
Fresh cached `python:3.12-slim`, **network disabled**, offline wheel default+Redis
install: **93 compatible packages**, then four pytest tooling -> **97 compatible**,
**94 passed** plus the same actual Google probe. Installed site-packages hashes
match all 343 final Python files in both environments; no optional Docling/Chroma/
GUI packages claimed. Fresh slim Python is 3.12.16; empty model cache confirmed.
Historical Docker all-extras lock conflict (VoyageAI 0.5.0/NumPy, Python >=3.14
NVIDIA platform split) remains unresolved; current and parent previously reproduced
it identically. Not rerun or represented as a new final-code resolution.

## Reproduction and evidence

From worktree, `D=/tmp/agentcrew-docling-migration`, `E=$D/artifacts/last`:
```sh
# Temporary reviewed runners enumerate exact files and sanitized CLI flags.
bash "$D/last-tests.sh"          # required core plus expanded selection
bash "$D/last-checks.sh"         # eleven-file syntax/import/Ruff, lock/pip/metadata
bash "$D/last-packaging-checks.sh" # exact baseline/build/default-env/slim commands
$D/run-env env PYTHON_DOTENV_DISABLED=1 PYTHONPATH="$PWD" python -B "$D/post-webp-integrity.py"
# Each manifest staged independently; same command with main/docker substitutions:
$D/run-env uv build --python 3.12 --wheel --no-sources --build-constraints "$D/floor.txt" --out-dir "$E/main-wheel" "$D/last-main-source"
```
Final JUnit/logs: `core`, `expanded`, `baseline`, `docker`, `slim`; exact counts and
failure identities: `counts.json`. Also `focused.log`, `ruff-statistics.txt`,
`ruff.json`, `app-import.log`, `metadata-probe.log`, `protected.log`, `lock.log`,
`pip-check.log`, `diff-check.log`, `catalog-hashes.json`, `source-hashes.json`,
`wheel-hashes.log`, `post-webp-integrity.log`, `pillow-get-size-source.txt`,
`{main,docker}-build.log`, `docker-{install,pip-check,tests,google,source-probe}.log`,
`slim.log`, `slim-default-packages.json`. Reusable temporary scripts: last-stage.py,
last-packaged-probe.py, last-slim.sh, metadata-probe.py, google-docker-smoke.py.

## Unresolved compatibility and coverage limits

Unsigned current Google tool history requires a new thread or restored signed
history. Older unsigned turns warn and may be rejected; signatures cannot be rebuilt
from visible text. Retired default models/embedding-001 fails explicitly: configure
supported embeddings and separately re-embed into a compatible new/rebuilt collection.
No automatic vector/config migration. Anthropic unsupported sampling, Bearer gateway
compatibility and new history restrictions remain explicit migration constraints.
Gemma/model-specific live availability is unverified; offline serialization is not
vendor acceptance. PDF/OCR model assets absent: no PDF/OCR inference/download claim.
No full Dockerfile/browser build, live providers/gateways/TLS/proxies, real Redis,
GUI, GPU/NVIDIA or multi-OS runtime matrix. No deprecated tests/ or full-suite run.
Sources: installed SDK/Docling source and release metadata; official Google migration
README https://github.com/googleapis/python-genai/blob/main/README.md and Anthropic
https://platform.claude.com/docs/en/api/migration-2026-10-21 .
