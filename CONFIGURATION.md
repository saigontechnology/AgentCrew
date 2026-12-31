# AgentCrew Configuration Guide

This guide covers AgentCrew's global settings, credentials, agents, MCP servers,
adaptive behaviors, and runtime overrides. All example credentials are
placeholders: replace them locally or remove unused entries. Never commit a real
credential.

## Configuration Files

The production CLI stores configuration in `~/.AgentCrew/` by default (or
`%USERPROFILE%\.AgentCrew\` on Windows):

```text
~/.AgentCrew/
├── config.json
├── agents.toml
├── mcp_servers.json
├── persistents/
│   └── adaptive.json
└── conversations/
```

| File | Purpose |
| --- | --- |
| `config.json` | Global settings, supported API keys, last-used state, and custom LLM providers. |
| `agents.toml` | Local and remote agent definitions. |
| `mcp_servers.json` | Model Context Protocol server definitions. |
| `persistents/adaptive.json` | Learned adaptive behaviors; normally auto-managed. |

You can edit these files directly or use the GUI settings panel. Restart or
reload AgentCrew after direct edits when the active process does not pick them
up automatically.

## Global Configuration (`config.json`)

`config.json` contains global settings, credentials, remembered selections, and
custom LLM definitions. Set `AGENTCREW_CONFIG_PATH` before startup to use a
different file.

### Complete Example

This complete, copy-pasteable template contains every user-editable top-level
section. `last_used` is auto-managed by AgentCrew and is included only to show
the full file shape.

```json
{
  "api_keys": {
    "ANTHROPIC_API_KEY": "YOUR_ANTHROPIC_API_KEY",
    "GEMINI_API_KEY": "YOUR_GEMINI_API_KEY",
    "OPENAI_API_KEY": "YOUR_OPENAI_API_KEY",
    "DEEPINFRA_API_KEY": "YOUR_DEEPINFRA_API_KEY",
    "TOGETHER_API_KEY": "YOUR_TOGETHER_API_KEY",
    "OPENCODE_API_KEY": "YOUR_OPENCODE_API_KEY",
    "COMMAND_CODE_API_KEY": "YOUR_COMMAND_CODE_API_KEY",
    "GITHUB_COPILOT_API_KEY": "YOUR_GITHUB_COPILOT_API_KEY",
    "FIREWORKS_API_KEY": "YOUR_FIREWORKS_API_KEY",
    "REFUSELESS_API_KEY": "YOUR_REFUSELESS_API_KEY",
    "TAVILY_API_KEY": "YOUR_TAVILY_API_KEY",
    "VOYAGE_API_KEY": "YOUR_VOYAGE_API_KEY",
    "ELEVENLABS_API_KEY": "YOUR_ELEVENLABS_API_KEY",
    "CURSOR_API_KEY": "YOUR_CURSOR_API_KEY"
  },
  "auto_approval_tools": [
    "read_file"
  ],
  "global_settings": {
    "theme": "dark",
    "swap_enter": false,
    "yolo_mode": false,
    "max_tool_rounds": 200,
    "auto_context_shrink": true,
    "tool_result_summary_enabled": true,
    "shrink_excluded": [],
    "agent_mode": "transfer"
  },
  "last_used": {
    "model": "",
    "provider": "",
    "timestamp": "",
    "agent": ""
  },
  "custom_llm_providers": [
    {
      "name": "example_provider",
      "type": "openai_compatible",
      "api_base_url": "https://llm.example.com/v1",
      "api_key": "YOUR_CUSTOM_PROVIDER_API_KEY",
      "default_model_id": "example-model",
      "available_models": [
        {
          "id": "example-model",
          "name": "Example model",
          "provider": "example_provider",
          "capabilities": ["tool_use", "stream"],
          "default": true,
          "description": "Example OpenAI-compatible model",
          "input_token_price_1m": 0.0,
          "output_token_price_1m": 0.0,
          "cached_token_price_1m": 0.0,
          "default_reasoning": null,
          "max_context_token": 72000,
          "service_name": null,
          "force_sample_params": null
        }
      ],
      "extra_headers": {}
    }
  ]
}
```

At least one hosted LLM needs a provider credential or an applicable
OAuth/subscription login. Remove unused entries, or use empty strings, rather
than keeping placeholder text in a live configuration.

### Tool-Round Budget

`global_settings.max_tool_rounds` sets the maximum number of model tool rounds
per external user turn. It must be a positive JSON integer (not a boolean,
string, or float) and defaults to **200**, including for existing config files
that omit this setting. Reading the setting does not rewrite your config file.

Set `AGENTCREW_MAX_TOOL_ROUNDS` to override the config value:

```bash
export AGENTCREW_MAX_TOOL_ROUNDS=100
```

Resolution order is an explicit internal `ToolLoopGuard(max_tool_rounds=...)`
override, then a valid environment value, then a valid config value, then 200.
The environment value is trimmed and parsed as an integer. Invalid or
non-positive environment values log a warning and fall back to config; invalid
config values log a warning and fall back to 200. Invalid explicit overrides
raise `ValueError`.

Each new turn snapshots its resolved budget. Environment changes and config
changes detected by the existing modification-time cache affect new turns,
not an in-progress turn. The budget counts model tool batches, not individual
calls: rounds 1 through N are permitted. An attempted tool batch in round N+1
discards the **entire assistant round** (text, thinking, metadata, and calls),
executes nothing, and requests one tools-disabled best-effort final answer
that discloses incomplete or uncertain work. Invalid finalization output
(empty/malformed text or unexpected tool calls) still terminates the turn.

Repeat detection compares the **complete tool-call batch** as an unordered
multiset of canonical tool names and arguments. Call IDs and order do not
matter; duplicate multiplicity does. For example, `[A, B]`, `[A, C]`, and
`[A, D]` are different batches and execute normally. Reordering `[A, B]` to
`[B, A]` does not reset the streak. Adding/removing a call or changing its
arguments resets the streak; duplicate calls in one batch do not themselves
count as repeated rounds.

The first two identical consecutive batches execute and persist normally.
The third discards the entire assistant round and retries with tools enabled.
A fourth consecutive identical batch discards the entire round and requests one
tools-disabled final answer using repeat-specific context. Repeat cause takes
precedence if a fourth repeat and round-budget overflow coincide; only one
finalization request is made.

Recovery and finalization instructions are marked temporary user context in a
copied history for the **next completed provider response only**. Failed
provider attempts and retryable API errors keep that context for the retry.
Acknowledgement clears it before the response is checked, so later normal
requests do not replay it. Neither these prompts nor discarded assistant rounds
enter canonical/session history, conversation
persistence, memory input, or future replay. An `ask` in a discarded batch is
cancelled, not paused or resumed. A changed batch after recovery resumes normal
execution and persistence. After tools-disabled finalization, only the valid
final assistant response is persisted. Existing saved conversations are not
rewritten; legacy internal-message markers remain recognized.

Already-emitted text/thinking chunks can remain visible. A2A streaming
answer/thinking artifacts may already have been emitted (and recorded by the
SDK task store); this does not retract them. No new tool artifact or assistant
session-history entry is created for a discarded round.

### API Keys and Credential Scope

The following fourteen names are the complete `config.json.api_keys` allow-list.
At startup, AgentCrew copies each non-empty value into the process environment.
They can also be set directly as environment variables.

| Key | Purpose/provider |
| --- | --- |
| `ANTHROPIC_API_KEY` | Anthropic Claude provider credential. |
| `GEMINI_API_KEY` | Google Gemini provider credential. |
| `OPENAI_API_KEY` | OpenAI API provider credential. It is not required for OpenAI Codex subscription login. |
| `DEEPINFRA_API_KEY` | DeepInfra LLM, image-generation, or voice credential. |
| `TOGETHER_API_KEY` | Together AI provider credential. |
| `OPENCODE_API_KEY` | OpenCode provider credential, when required by the selected account or deployment. |
| `COMMAND_CODE_API_KEY` | Command Code provider credential. |
| `GITHUB_COPILOT_API_KEY` | GitHub Copilot provider credential. Use `agentcrew copilot-auth` for the supported Copilot login flow. |
| `FIREWORKS_API_KEY` | Fireworks AI provider credential. |
| `REFUSELESS_API_KEY` | Refuseless OpenAI-compatible chat provider credential. |
| `TAVILY_API_KEY` | Tavily web-search feature credential; not an LLM provider credential. Takes first priority when `WEB_SEARCH_PROVIDER` is unset (`tavily` > `firecrawl` > `keenable` > `tinyfish`). |
| `WEB_SEARCH_PROVIDER` | Optional explicit search provider override (`tavily`, `firecrawl`, `keenable`, or `tinyfish`). When unset, AgentCrew picks by configured key priority (`TAVILY_API_KEY` -> `FIRECRAWL_API_KEY` -> `KEENABLE_API_KEY` -> `TINYFISH_API_KEY`), defaulting to keyless [Firecrawl](https://firecrawl.dev) when no search API key is set. `crawl_website` is only available with Tavily. |
| `FIRECRAWL_API_KEY` | Optional [Firecrawl](https://firecrawl.dev) key for higher rate limits on `search_web` and `fetch_webpage` (second in key priority after `TAVILY_API_KEY`). With a key, the same key also reaches data providers through [Firecrawl Alexandria](https://alexandria.firecrawl.dev/benchmarks/company-enrichment). |
| `KEENABLE_API_KEY` | Optional [Keenable](https://keenable.ai) key for `search_web` and `fetch_webpage` (third in key priority after `TAVILY_API_KEY` and `FIRECRAWL_API_KEY`; works keyless when `WEB_SEARCH_PROVIDER=keenable`). |
| `TINYFISH_API_KEY` | [TinyFish](https://www.tinyfish.ai) key for `search_web` (TinySearch) and `fetch_webpage` (TinyFetch), from [agent.tinyfish.ai/api-keys](https://agent.tinyfish.ai/api-keys). Required when `WEB_SEARCH_PROVIDER=tinyfish`; fourth in key priority after `TAVILY_API_KEY`, `FIRECRAWL_API_KEY` and `KEENABLE_API_KEY`. `search_web` returns at most 10 results per query with TinyFish. |
| `VOYAGE_API_KEY` | Voyage embedding credential for the normal memory path. |
| `ELEVENLABS_API_KEY` | ElevenLabs voice-synthesis credential. |
| `CURSOR_API_KEY` | Cursor Agent SDK credential. It can also be set directly in the environment. |

Refuseless selections use `https://api.refuseless.com/v1` and `refuseless/<model-id>`. The built-in catalog follows the [pricing page](https://refuseless.com/pricing). AgentCrew caps effective context by input price (400,000 / 256,000 / 128,000 tokens) instead of the provider 1,048,576-token window. A raw `--model-id` can still be supplied. `kimi-3.1-pro-fast` is published on the site but is not built in because the public model retrieve endpoint did not return it.

For OpenAI Codex subscription authentication, use `agentcrew chatgpt-auth`.
That flow stores OAuth state and does not introduce another `*_API_KEY` setting.

#### Codex shared credential contract

Codex token loading validates every present `expires`, `expires_at`, and
`expires_in` field as a finite, non-boolean number, including lower-priority
fields. Expiry selection is:

1. `expires`, then `expires_at`: absolute Unix milliseconds.
2. Otherwise, a decoded JWT `exp`: finite Unix seconds, converted to milliseconds.
   Zero and negative values are known expired; a present malformed `exp` rejects
   the credential material rather than being treated as absent.
3. Otherwise, `expires_in`: seconds added only to a stable valid top-level
   `last_refresh` (positive Unix milliseconds or a timezone-aware ISO timestamp).
   Missing, malformed, out-of-range, or timezone-naive anchors mean expired /
   requires refresh, not an expiry relative to the current load time. Access-only
   relative material without a trustworthy anchor is unusable.

Validated relative metadata is retained on load, but a successful refresh/login
writes canonical `expires` milliseconds and removes relative/legacy expiry aliases.
Reloading never extends a credential's lifetime. Opaque access tokens with no
expiry metadata retain the existing compatibility behavior. Known expiry retains
its 60-second refresh margin.

Thread and OS refresh-lock acquisition share one 35-second monotonic deadline;
OS acquisition uses nonblocking retries. Lock failures fail closed without logging
credential material. Async message, stream, and usage methods offload token
validation to a worker thread; usage validates once. Refresh/login candidates are
published on the OAuth object only after atomic replacement and successful fsync
(file plus parent directory on POSIX). A failed parent fsync can leave the replaced
file visible on disk, but does not publish the candidate on the failing object.

**Filesystem trust boundary:** credential directories and their ancestors must be
app-managed and not replaceable by untrusted users. Static lstat checks and
final-component `O_NOFOLLOW` are defense in depth, not a sandbox against
same-UID/root ancestor replacement between checks and I/O. This is not a claim of
comprehensive race-proof path isolation.

### xAI Subscription OAuth

AgentCrew supports xAI Subscription through its built-in OAuth device login and
the direct xAI Responses API. With an eligible xAI account, sign in and select a
curated model:

```bash
agentcrew xai-auth
agentcrew chat --provider xai --model-id grok-4.7
# Other curated subscription models:
agentcrew chat --provider xai --model-id grok-build-0.1
agentcrew chat --provider xai --model-id grok-4.3
```

Normal setup uses AgentCrew's built-in OAuth client ID. If your organization has
a separate xAI-authorized OAuth client, set `XAI_OAUTH_CLIENT_ID` before login to
override the built-in value:

```bash
export XAI_OAUTH_CLIENT_ID="your-authorized-client-id"
agentcrew xai-auth
```

AgentCrew does not read OpenCode/Grok CLI credentials or browser cookies.

The device authorization screen displays a URL and code for the user to enter.
Tokens are kept only in `~/.AgentCrew/xai_oauth.json` (owner-only POSIX file and
directory modes, atomically replaced); refresh-token rotation is handled
automatically. On Windows, inherited directory/file ACLs may still grant access;
use a user-private profile and verify its ACLs. To discard a corrupt token file or
sign out locally, run `agentcrew xai-auth --logout`, then `agentcrew xai-auth` to
sign in again. Logout deletes only AgentCrew's local tokens: it does **not**
revoke the xAI session remotely.

The provider sends SSE Responses requests directly to
`https://api.x.ai/v1/responses`, with local function tools and `store: false`.
The curated models all use an effective 256k context (not a vendor maximum):

| Model | Reasoning request | Encrypted reasoning continuation |
| --- | --- | --- |
| `grok-4.7` (default) | Model default `high`; AgentCrew accepts its shared reasoning levels | Requested and replayed for the exact provider/model |
| `grok-4.3` | Model default `low`; AgentCrew accepts its shared reasoning levels | Requested and replayed for the exact provider/model |
| `grok-build-0.1` | No `thinking` capability; model default only, explicit reasoning unsupported | Not requested or replayed |

For models with `thinking`, AgentCrew validates only its shared vocabulary
(`none`, `minimal`, `low`, `medium`, `high`, `xhigh`); it sends the chosen effort,
including `none`, unchanged in the Responses request. The xAI API decides whether
that effort is supported by the selected model and returns an error if not;
AgentCrew does not retry or replay the failed request. Grok Build 0.1 is offered
for documented direct Responses use and local function calling, not unverified
configurable reasoning or image/structured-output support.
See the official [Grok Build 0.1](https://docs.x.ai/developers/models/grok-build-0.1),
[Grok 4.3](https://docs.x.ai/developers/models/grok-4.3), and
[reasoning](https://docs.x.ai/developers/model-capabilities/text/reasoning)
documentation for the public API contract; these pages do **not** establish
AgentCrew subscription OAuth entitlement for your account. Structured output,
vision, hosted tools, multi-agent, image/video/audio, and realtime/WebSocket
modes are not supported in this slice. There is no API-key fallback and no
OpenCode Console/Go gateway routing.

**Account and commercial terms:** The xAI Subscription integration is supported
by AgentCrew, but actual availability and model access depend on xAI's current
plan and account entitlements. Allowances, overages, and commercial treatment
are controlled by xAI; do not assume every X plan qualifies or that requests are
free or unlimited. AgentCrew records subscription token prices as zero because
it does not calculate xAI subscription charges. A displayed token cost of 0.0
does not mean requests are free. Check quota and billing in your xAI account.


Every distinct `*_API_KEY` name referenced by runtime source is covered here:

| Name | Scope and use |
| --- | --- |
| The thirteen keys above | Accepted under `config.json.api_keys` and loaded into the environment at startup. |
| `A2A_SERVER_API_KEY` | Environment-only inbound A2A server authentication key. Alternatively pass `a2a-server --api-key`. It is not a provider credential and is not read from `config.json.api_keys`. |
| `CHROMA_OPENAI_API_KEY` | Advanced, low-level OpenAI-compatible embedding-adapter default. It is not used by the normal memory setup path. |
| `CHROMA_GOOGLE_GENAI_API_KEY` | Advanced, low-level Google GenAI embedding-adapter default. It is not used by the normal memory setup path. |
| `CHROMA_VOYAGE_API_KEY` | Advanced, low-level Voyage embedding-adapter default. It is not used by the normal memory setup path; use `VOYAGE_API_KEY` for normal memory. |
| `custom_llm_providers[].api_key` | Per-custom-provider field in `config.json`, not a named environment variable. |

Normal memory selects Voyage when `VOYAGE_API_KEY` is available. Otherwise it
uses Chroma's default embedding function; users normally do not need any
`CHROMA_*` key.

### Custom LLM Providers

Use `custom_llm_providers` for an OpenAI-compatible endpoint such as a local
server or supported gateway. The complete template above shows the persisted
shape. `name`, `api_base_url`, and model `id` values must match the provider you
intend to use, and `default_model_id` must identify an entry in
`available_models`.

Model capability values include `tool_use`, `thinking`, `vision`, `stream`, and
`structured_output`. `force_sample_params`, when supplied, is an object that can
contain supported sampling overrides such as `temperature`, `top_p`, `min_p`,
`top_k`, `frequency_penalty`, `presence_penalty`, or `repetition_penalty`.

### Global Settings

The complete template shows all active settings and their defaults:

- `theme`: `"dark"` by default.
- `swap_enter`: `false` by default; switches Enter-key behavior in the chat UI.
- `yolo_mode`: `false` by default; when true, automatically approves all tool
  use.
- `auto_context_shrink`: `true` by default; shrinks older tool results when the
  context nears its limit.
- `tool_result_summary_enabled`: `true` by default; enables background factual
  summaries used by context shrinking.
- `shrink_excluded`: empty by default; names tools whose results must not be
  shrunk.
- `trusted_project_plugins`: legacy key, no longer an authorization source.
  Interactive chat uses exact-project startup consent; unattended launches require
  explicit `--trusted-project`. An explicit `--no-trusted-project`
  disables trust for one launch. See [Project trust](docs/project-trust.md) for
  migration and revocation.
- `agent_mode`: `"transfer"` by default. Allowed values are `"transfer"`,
  `"delegate"`, and `"none"`.

`auto_context_shrink` starts shrinking when input usage reaches 85% of the
configured model context limit. It uses provider-reported prompt-token snapshots
on assistant messages to protect a recent token-based tail (20% of the trigger
budget); when compatible snapshots cannot establish a boundary, it protects
the newest 10 messages instead. This watermark selects which older tool results
are eligible, not an exact post-shrink context size. Summary creation is
asynchronous; if a matching summary is unavailable, AgentCrew uses a compact
tool-result placeholder instead.

### Plugins

AgentCrew discovers project plugins in `.agentcrew/plugins/` and global plugins
in `~/.AgentCrew/plugins/`. Project skills and plugins require project trust:
interactive console/GUI chat offers a default-safe startup prompt and saves
positive grants outside the checkout. The legacy config key cannot grant consent.
See [Project trust](docs/project-trust.md) for startup, explicit overrides,
headless behavior, and revocation, and [PLUGIN_DEVELOPMENT.md](PLUGIN_DEVELOPMENT.md)
for lifecycle details.

### Auto-Approval Tools and Last-Used State

`auto_approval_tools` lists tools that do not require approval when `yolo_mode`
is false. Limit this list to trusted, low-risk tools.

`last_used` records the selected model, provider, agent, and timestamp. It is
maintained by AgentCrew; do not use it as a shared configuration setting.

## Agent Configuration (`agents.toml`)

Define specialized local agents, remote A2A agents, and Cursor agents in
`agents.toml`. Set `SW_AGENTS_CONFIG` before startup to use another path.

### Complete Local and Remote Example

```toml
[[agents]]
name = "ExampleAssistant"
description = "Example local AgentCrew agent"
system_prompt = "You are a helpful assistant. Today is {current_date}."
system_prompt_ref = ["prompts/role.md", "/absolute/path/to/rules.md"]
tools = ["web_search", "read_file"]
enabled = true
temperature = 0.7
voice_enabled = "disabled"
voice_id = "YOUR_ELEVENLABS_VOICE_ID"
model_id = "openai/YOUR_MODEL_ID"
reason_effort = "medium"

[[remote_agents]]
name = "ExampleRemoteAgent"
description = "Example remote AgentCrew agent"
base_url = "https://agents.example.com"
enabled = true
headers = { Authorization = "Bearer YOUR_A2A_TOKEN" }

[[cursor_agents]]
name = "CursorCoder"
description = "Edits the current repo with Cursor's agent."
enabled = true
model_id = "composer-2.5"
cwd = "."
tools = ["memory"]
```

### Cursor Agents

Cursor Agent is a supported AgentCrew agent type. Cursor agents use a separate
`[[cursor_agents]]` list; do not put them in `[[agents]]`. The standard AgentCrew
installation includes the Cursor SDK, and the Cursor IDE and CLI are not
required. Files stay on this machine while inference is hosted by Cursor.

Set `CURSOR_API_KEY` directly in the environment or under `config.json.api_keys`.
Never store the key in `agents.toml`. Cursor agents do not have a `system_prompt`
field. Set `tools = ["memory"]` to enable AgentCrew memory search/forget tools
and automatic storage of completed chat turns. When behavior persistence is
available, it also enables behavior learning. Persisted behaviors are included
in Cursor task context even without memory enabled.

If a Cursor turn ends with an authentication error, AgentCrew marks the stream
failed and does not replay the task. On the next message you manually submit,
AgentCrew closes the affected SDK handle and uses `Agent.resume()` with the same
saved agent ID, model, settings, and custom tools before sending only that new
message. This renews the agent's local runtime while retaining its saved Cursor
transcript. Healthy sessions continue to reuse their existing handle; there is
no idle timer or keepalive.

Inspect partial workspace changes before deciding what to submit next. If close
or resume fails, no new prompt is sent and no fresh conversation is silently
created. The saved agent ID is retained for another reconnect attempt. Starting
a new conversation explicitly discards that context and creates a fresh Cursor
agent instead. A whole-process restart or API-key change is not required merely
to request this session recovery.

This recovery targets the observed case where a new conversation restores access
with the same `CURSOR_API_KEY` after a long idle. It does not establish which
upstream state expired or guarantee every authentication failure is recoverable.
If a fresh conversation also fails, check the key and account access in the
[Cursor dashboard](https://cursor.com/dashboard/api). IDE/CLI login alone does
not replace the API key used by this integration.

For `model_id = "auto-smart"`, set `optimize_for` to `"cost"`, `"balanced"`,
or `"intelligence"` to select **Cost**, **Balance**, or **Intelligence**.
**Balance** is the default for existing configurations without this field.
Only `auto-smart` sends this setting to the Cursor SDK; `auto` and other models
keep their existing behavior.

Cursor agent fields are:

| Field | Required | Description |
| --- | --- | --- |
| `name` | Yes | Unique Cursor-agent name; spaces and Unicode are supported. |
| `description` | No | Short purpose used for selection and transfers. Defaults to `""`. |
| `enabled` | No | Whether the agent is available. Defaults to `true`. |
| `model_id` | No | Cursor model ID. Defaults to `"composer-2.5"`. |
| `cwd` | No | Working directory the agent can edit. Defaults to `"."`. |
| `tools` | No | AgentCrew integrations enabled for the Cursor agent. Use `["memory"]` for memory support. |
| `optimize_for` | No | `"cost"`, `"balanced"`, or `"intelligence"` for `auto-smart`. Defaults to `"balanced"`. |

### Agent Fields

Agent names are human-readable strings, not tool/function identifiers. Use the
same exact name in configuration, `enabledForAgents`, transfer/delegate arguments,
and selection commands. Matching remains case-sensitive and does not normalize
Unicode or collapse internal spaces. For example:

```toml
[[agents]]
name = "Trợ lý Việt"
description = "Vietnamese assistant"
```

Switch with `/agent Trợ lý Việt` or mention `@Trợ lý Việt <task>` without quotes.
Names such as `Research Team` and `研究 助手` work the same way. When registered
names overlap, mentions use the longest matching name. Quote names containing
spaces when passing shell options, for example `agentcrew job --agent "Trợ lý Việt"`.
Export uses comma-separated names, for example
`/export_agent Trợ lý Việt,研究 助手 ./agents.toml`.

A2A cards advertise percent-encoded URLs while retaining the original display
name. A2A task/pending-state namespaces now escape spaces and other non-alphanumeric
characters rather than replacing them with underscores; existing alphanumeric,
Unicode-letter, hyphen, underscore, and dot namespaces are unchanged (except the
path segments `.` and `..`). Previously sanitized state for names containing spaces
or combining marks is not automatically migrated, because the old namespace can
also belong to a different agent (for example `Research_Team`). Conversation
history and ordinary chat persistence are unchanged.

Local agent fields are:

| Field | Required | Description |
| --- | --- | --- |
| `name` | Yes | Unique local-agent name; spaces and Unicode (including Vietnamese and CJK) are supported. |
| `description` | No | Short purpose used for selection and transfers. Defaults to `""`. |
| `system_prompt` | No | Inline agent instructions; used when no referenced file loads. Defaults to `""`. |
| `system_prompt_ref` | No | Ordered list of UTF-8 prompt file paths (absolute or relative to the process working directory). Defaults to `[]`. |
| `tools` | No | List of tool names available to the agent. Defaults to `[]`. |
| `enabled` | No | Whether the agent is available. Defaults to `true`. |
| `temperature` | No | Sampling temperature. |
| `voice_enabled` | No | String flag: `"enabled"` or `"disabled"`; not a Boolean. |
| `voice_id` | No | ElevenLabs voice ID. |
| `model_id` | No | Registered or provider-qualified model ID. |
| `reason_effort` | No | Reasoning level supported by the selected model. |

For local `[[agents]]`, each successfully read `system_prompt_ref` file becomes
`<configured/path>\ncontent of file\n</configured/path>`, using the configured
path string literally for both tags (including any `/`). If the file already
ends in a newline, no additional newline is inserted before the closing tag;
existing file line endings are preserved.

Loaded sections are joined in declared order with a blank line (`\n\n`). If at
least one file loads, the combined file sections **replace** `system_prompt`
entirely; missing, unreadable, or invalid UTF-8 refs are skipped with warnings.
Only when no file loads does the inline `system_prompt` apply. Missing or empty
refs keep existing inline behavior. Relative paths resolve against the
**process working directory**, not the directory containing `agents.toml`,
including configs loaded from HTTP or `@hub/`. Files are reread on startup and
configuration reload. Both inline and file-backed prompts pass through
`LocalAgent._parse_system_prompt`, which replaces `{current_date}`, `{cwd}`,
`{current_agent_name}`, and `{current_agent_description}` when used.

**Security warning:** HTTP and `@hub/` agent configs can reference local files,
including sensitive files, through `system_prompt_ref`. Their contents can then
be included in requests to the configured LLM provider. Only load agent configs
from trusted sources; review referenced paths before use.

Remote agent fields are `name`, `description`, `base_url`, `enabled`, and
`headers`. `base_url` is the remote A2A server endpoint. Remote entries do not
inherit local-agent fields such as `tools`, `model_id`, or `voice_enabled`.

### Tool Selection

Common built-in tools include `web_search`, `fetch_webpage`, `read_file`,
`command_execution`, `browser`, `memory`, and `transfer`. Enable only the tools
an agent needs. Tool availability can vary with the installed dependencies and
configured services.

## MCP Server Configuration (`mcp_servers.json`)

MCP servers extend agents with external tools. Set `MCP_CONFIG_PATH` before
startup to use another path.

### Complete MCP Examples

A local stdio server starts `command` with `args`. A remote streaming server uses
`url` with `streaming_server` set to `true`; an `/sse` URL selects legacy SSE,
while other URLs use Streamable HTTP. Both entries below include the full
`MCPServerEntry` field set.

```json
{
  "example_stdio": {
    "name": "example_stdio",
    "command": "npx",
    "args": ["-y", "@example/mcp-server"],
    "env": {
      "EXAMPLE_SERVER_TOKEN": "YOUR_EXAMPLE_SERVER_TOKEN"
    },
    "enabledForAgents": ["ExampleAssistant"],
    "streaming_server": false,
    "url": "",
    "headers": {},
    "includeTools": ["example_tool"]
  },
  "example_remote": {
    "name": "example_remote",
    "command": "",
    "args": [],
    "env": {},
    "enabledForAgents": [],
    "streaming_server": true,
    "url": "https://mcp.example.com/mcp",
    "headers": {
      "Authorization": "Bearer YOUR_MCP_TOKEN"
    },
    "includeTools": ["search", "fetch"]
  }
}
```

| Field | Description |
| --- | --- |
| `name` | Server identifier. |
| `command` and `args` | Local stdio executable and arguments. Leave empty for remote streaming servers. |
| `env` | Environment variables passed to a local server process. |
| `enabledForAgents` | Agent names allowed to use the server. An empty list disables it for all agents. |
| `streaming_server` | `false` for local stdio; `true` for remote HTTP/SSE. |
| `url` | Remote server URL. Leave empty for local stdio servers. |
| `headers` | Optional request headers, normally for remote authentication. |
| `includeTools` | Optional allow-list of MCP tool names. |

Remote servers can use static headers or an OAuth flow. When OAuth is required,
AgentCrew opens the authorization URL and persists the resulting token state
under the persistence directory.

For Cursor agents, add the Cursor agent's name to `enabledForAgents`. Assigned
AgentCrew MCP tools are discovered when the Cursor SDK agent is created, exposed
as `server__tool` custom tools, and called through AgentCrew's stateless MCP
service (including its OAuth handling). `includeTools` also applies. Cursor's
native project and user MCP settings remain available independently. Cursor SDK
custom tools do not use AgentCrew's interactive per-call approval: adding a
Cursor agent to `enabledForAgents` explicitly grants it access to those tools.
Use `includeTools` to limit access, especially for destructive servers.

For local agents, MCP discovery runs after activation. Built-in tools are
available immediately while discovered MCP tools are synchronized in the background.

## Adaptive Behaviors (`persistents/adaptive.json`)

Agents learn behavior patterns and store them in one shared file. Set
`AGENTCREW_ADAPTIVE_PATH` to place it elsewhere.

```json
{
  "ExampleAssistant": {
    "python_tools": "when working with a Python project, use uv to run Python commands"
  },
  "default": {
    "concise_status": "when providing progress updates, keep them concise and actionable"
  }
}
```

Each behavior follows `when [condition], [action]`. Agent-specific behaviors
apply only to that agent; `default` behaviors apply to all agents. Prefer the
GUI or conversation-driven learning for normal edits.

## Environment Variables

Set environment variables before starting AgentCrew. The twelve standard API
keys in the table above can be set directly this way. A non-empty supported key
in `config.json.api_keys` is exported into the startup process.

AgentCrew reads JSON string values literally. Do not use `${VAR}` interpolation
inside `config.json`; use environment variables directly for shared setups.

```bash
export AGENTCREW_CONFIG_PATH="/path/to/config.json"
export SW_AGENTS_CONFIG="/path/to/agents.toml"
export MCP_CONFIG_PATH="/path/to/mcp_servers.json"
export OPENAI_API_KEY="YOUR_OPENAI_API_KEY"
export AGENTCREW_PROVIDER="openai"
export AGENTCREW_MODEL_ID="YOUR_MODEL_ID"
```

### Paths, Runtime, and Logging

| Variable | Purpose |
| --- | --- |
| `AGENTCREW_CONFIG_PATH` | Path to `config.json`. |
| `SW_AGENTS_CONFIG` | Path to `agents.toml`. |
| `MCP_CONFIG_PATH` | Path to `mcp_servers.json`. |
| `MEMORYDB_PATH` | Shared memory directory root (also set by `--memory-path`): Chroma data lives here, SQLite uses `agent_memory.sqlite3`, and migration work uses `migration-work/`. Supports `~`; use an absolute or home-relative path for launch-directory independence. Defaults to `~/.AgentCrew/memorydb` in production and `./memory_db` in development. |
| `AGENTCREW_PERSISTENCE_DIR` | Base directory for conversations, tokens, and persisted state. |
| `AGENTCREW_ADAPTIVE_PATH` | Explicit path to `adaptive.json`. |
| `AGENTCREW_ACP_SESSION_DIR` | Directory for persisted ACP session JSON. Defaults to `.agentcrew/acp_sessions` when no constructor base directory is supplied. |
| `AGENTCREW_PROVIDER` | Provider override; accepts a built-in provider or configured custom-provider name. |
| `AGENTCREW_MODEL_ID` | Runtime model-ID override. |
| `AGENTCREW_MAX_TOOL_ROUNDS` | Positive-integer tool-round budget per external turn; overrides `global_settings.max_tool_rounds`, which defaults to `200`. |
| `AGENTCREW_FAST_CODEX` | Set to `1` to request the priority service tier for OpenAI Codex. |
| `AGENTCREW_LOG_PATH` | Log directory in production mode. |
| `AGENTCREW_LOG_LEVEL` | Log level, such as `ERROR`, `WARNING`, or `DEBUG`. |
| `AGENTCREW_ENV` | Runtime environment; production enables file logging. |

### Context Shrinking and Summaries

| Variable | Purpose | Default |
| --- | --- | --- |
| `AGENTCREW_DEFAULT_MAX_CONTEXT` | Token limit used before the 85% shrink trigger is calculated. | Selected model's context limit |
| `AGENTCREW_CONTEXT_SHRINK_THRESHOLD` | Number of most-recent messages preserved in full. | `10` |
| `AGENTCREW_TOOL_SUMMARY_TIMEOUT_SECONDS` | Timeout for one background tool-summary request. | `5` seconds |
| `AGENTCREW_TOOL_SUMMARY_MAX_PROMPT_CHARS` | Maximum summary-provider prompt payload. | `30000` characters |

### Provider, A2A, Network, and Advanced Overrides

| Variable | Purpose |
| --- | --- |
| `ANTHROPIC_BASE_URL` | Anthropic-compatible API base URL override. |
| `OPENAI_BASE_URL` | OpenAI-compatible API base URL override. |
| `GEMINI_BASE_URL` | Gemini API base URL override. |
| `TOGETHER_BASE_URL` | Together OpenAI-compatible API base URL override (default `https://api.together.ai/v1`). |
| `XAI_OAUTH_CLIENT_ID` | Optional override for the built-in xAI OAuth client ID. |
| `CURSOR_API_KEY` | Cursor Agent SDK credential. |
| `A2A_SERVER_API_KEY` | Inbound A2A server authentication key; equivalent to the `a2a-server --api-key` option. |
| `A2A_SERVER_EXPOSED_URL` | Public URL advertised by an A2A server when it differs from its bound URL. |
| `AGENTCREW_HUB_HOST` | Base host used to resolve `@hub/...` agent configuration URIs. Defaults to `https://agentplace.cloud`. |
| `AGENTCREW_VISION_CONCURRENCY` | Maximum concurrent document-image descriptions. |
| `AGENTCREW_VISION_CACHE_PATH` | Directory for the vision-description cache. |
| `AGENTCREW_VISION_CACHE_DISABLED` | Set to `true` to disable the vision-description cache. |
| `AGENTCREW_BROWSER_CDP_URL` | External Chromium HTTP(S) CDP discovery origin, e.g. `http://browser:9223`. Overridden by the common `--browser-cdp-url` option. Connections are lazy. |
| `AGENTCREW_BROWSER_PROFILE_PATH` | Local browser automation profile directory; ignored when attaching to external CDP. |

`AGENTCREW_DISABLE_GUI` and `AGENTCREW_DOCKER` are internal process-set flags,
not normal user configuration.

## Browser CDP Connection

`--browser-cdp-url` is shared by `chat` (console and GUI), `job`, `acp`, and
`a2a-server` in both the ordinary and Docker CLIs:

```bash
agentcrew chat --console --browser-cdp-url http://127.0.0.1:9222
agentcrew job --browser-cdp-url http://127.0.0.1:9222 "Inspect the website"
export AGENTCREW_BROWSER_CDP_URL=http://127.0.0.1:9222
agentcrew acp
```

Supply an **HTTP(S) origin**, not a `ws://.../devtools/browser/...` URL or a
`/json/version` URL. The browser must expose Chromium's `PUT /json/new` and
`GET /json/close/{targetId}` HTTP endpoints and page WebSockets. Firefox,
WebDriver-only servers, and WebSocket-only gateways are not compatible.
TLS verification remains enabled for HTTPS. Discovery requests use
`Host: localhost` for Chromium's DNS-rebinding protection; a TLS/reverse proxy
must accept that Host header and expose the standard paths at its root.
Advertised page WebSockets use the supplied origin's host, port, and transport,
so loopback addresses returned by a remote browser do not redirect AgentCrew
to its own localhost. CDP versions and optional domains vary by Chromium build.

The option overrides `AGENTCREW_BROWSER_CDP_URL` for that command only. Without
either, ordinary desktop installations keep their existing local Chrome launch
behavior. The lean Docker image instead requires a remote endpoint **only when
a browser tool is used**; other features do not require a browser.

Attachment is lazy and happens on the first browser operation, with no browser
launch, download, or silent local fallback on failure when a remote endpoint is
configured. AgentCrew may own multiple pages in the browser's existing default
context and shares that context's cookies and sessions. It connects only to
pages it created and to page targets those pages open when the opener or parent
chain proves ownership. It does not attach to, list, log, or close unrelated
pre-existing tabs. OS windows are not separately controllable; popup pages are
ordinary page targets. The `profile` browser-tool argument and
`AGENTCREW_BROWSER_PROFILE_PATH` apply only to local launches, not to
`open_browser_target`. Cleanup disconnects the CDP clients for tracked owned
pages and closes only those tracked pages, never the external browser or
unrelated tabs. If the endpoint becomes unreachable during cleanup, tracked
pages may remain open.

CDP grants extensive browser privileges. Use a dedicated browser profile and
keep the endpoint on a trusted/private network or behind controlled access.
Never publish an unauthenticated debugging port to the Internet. Prefer an
environment variable over putting credential-bearing URLs in shell history;
AgentCrew's connection errors omit endpoint details.
See the [Docker browser setup](docker/DOCKER.md#external-browser-cdp) for headless
Chromium commands and container networking examples.

## Configuration Resolution

Runtime provider, model, and reasoning options take precedence when supplied by
the CLI or application entry point. Otherwise AgentCrew resolves configuration,
environment values, remembered `last_used` selections, and defaults for the
active provider/model. Use explicit CLI options when a one-off run must not use
the remembered selection.

## GUI Configuration

The GUI settings panel manages global settings, API keys, agents, MCP servers,
custom LLM providers, and adaptive behaviors. It writes the same files described
in this guide.

## Configuration Best Practices

### Security

- Never commit API keys, bearer tokens, or provider passwords.
- Prefer environment variables for shared, CI, container, and team setups.
- Restrict local global-config permissions where supported, for example:
  `chmod 600 ~/.AgentCrew/config.json`.
- Rotate credentials and use the smallest practical provider/token scope.

### Organization and Performance

- Create focused agents with descriptive names and limited tool access.
- Use `auto_approval_tools` only for operations you trust.
- Keep `auto_context_shrink` enabled for long conversations unless full tool
  outputs are required.
- Enable only MCP servers needed by each agent, and use `enabledForAgents` or
  `includeTools` to limit access.

## Troubleshooting

| Symptom | Checks |
| --- | --- |
| Provider is unavailable | Verify a supported provider credential or login, `AGENTCREW_PROVIDER`, and `AGENTCREW_MODEL_ID`. |
| Agent is unavailable | Check `enabled = true`, the TOML syntax, and the `SW_AGENTS_CONFIG` path. |
| Cursor agent is unavailable | Check `CURSOR_API_KEY`, the `[[cursor_agents]]` TOML entry, `cwd`, and Cursor account access. |
| MCP server fails | Confirm executable/URL, JSON syntax, `env`/`headers`, and `enabledForAgents`. Test the local command separately. |
| API key error | Check that the credential is active, correctly named, and has no accidental whitespace. Do not print it in logs. |
| Configuration does not load | Check the active path override, file permissions, and JSON/TOML syntax. |
| Voice is unavailable | Start with `--with-voice`, configure `ELEVENLABS_API_KEY` or `DEEPINFRA_API_KEY`, and use `voice_enabled = "enabled"`. |

## Advanced Topics

### Multi-Environment Setup

Use path overrides to isolate work, personal, or test configurations:

```bash
AGENTCREW_CONFIG_PATH="/path/to/work-config.json" \
SW_AGENTS_CONFIG="/path/to/work-agents.toml" \
MCP_CONFIG_PATH="/path/to/work-mcp.json" \
agentcrew chat
```

### Team Configuration Sharing

Share `agents.toml`, MCP templates without secrets, and a `config.json` template
whose values are empty or placeholders. Each team member sets real credentials
in their own environment:

```bash
export ANTHROPIC_API_KEY="YOUR_ANTHROPIC_API_KEY"
export OPENAI_API_KEY="YOUR_OPENAI_API_KEY"
```

### A2A Server Authentication

`agentcrew a2a-server` binds to `127.0.0.1` by default. It runs agent tools
without the interactive chat approval prompt used by console and GUI. Browser
file uploads, dialog responses, and download cancellations still require
one-time approval from a live interactive console or GUI and fail closed in A2A
server mode.

Set `--api-key` or `A2A_SERVER_API_KEY` for any non-localhost bind. Without it,
anyone who can reach the port can ask an agent to run its tools. The Docker CLI
keeps `0.0.0.0` so published container ports work; that is a non-localhost bind.

```bash
A2A_SERVER_API_KEY="YOUR_A2A_SERVER_API_KEY" agentcrew a2a-server --host 127.0.0.1 --port 41241
```

You can instead pass `--api-key` to `a2a-server`. A reverse proxy can provide
additional deployment-specific controls.

### Document Processing

Documents added to chat are converted to Markdown before being sent to the
agent. If document images are described, AgentCrew uses the configured provider
credentials; without a suitable credential, document conversion continues
without image descriptions.

## Configuration Schema Reference

The runtime sources are the authoritative schema references:

- `AgentCrew/modules/config/global_config.py`
- `AgentCrew/modules/config/agents_config.py`
- `AgentCrew/modules/config/mcp_config.py`
- `AgentCrew/setup.py`

**Need Help?**

- GitHub Issues: <https://github.com/saigontechnology/AgentCrew/issues>
- Documentation: <https://github.com/saigontechnology/AgentCrew>
- Examples: `examples/agents/` in the repository

## SQLite startup and legacy Chroma migration

SQLite startup does not import ChromaDB or migrate legacy data in-process. The
console and GUI are interactive (the confirmation is on the launching terminal).
Server, job, A2A and ACP startup never prompt or run the migration command.

For the production default memory directory, interactive startup displays:

```sh
uvx --from 'agentcrew-ai[chromadb]@latest' agentcrew-migrate-memory --source ~/.AgentCrew/memorydb/ --destination ~/.AgentCrew/memorydb/agent_memory.sqlite3 --work-dir ~/.AgentCrew/memorydb/migration-work/
```

`MEMORYDB_PATH` / `--memory-path` overrides configure all three paths. Execution
uses expanded absolute argv values without a shell; the displayed command is
shell-quoted for copying. `uvx` must be available. This intentionally downloads
and executes `@latest`, which can differ from the running AgentCrew version.
Stop all AgentCrew/Chroma writers before confirming. Declining, EOF, or an
interrupt at confirmation aborts startup without creating SQLite or changing
migration work. A failed command aborts without archiving Chroma; its work remains
available for the standalone command's existing resume behavior.

After success, startup independently checks the destination's schema, read-only
SQLite/foreign-key integrity, and `migration-work/report.json` status (`applied`
or `verified`). The standalone migrator retains its full FTS verification. Only
then are detected Chroma SQLite files and UUID/HNSW artifacts moved into a new
mode-0700 `~/.AgentCrew/memorydb-chroma-backup-YYYYMMDDTHHMMSSZ` directory (with a
collision suffix when needed). SQLite, its sidecars/locks, migration work and
unrelated files stay in the memory root. A mode-0600 manifest records paths,
argv/display command, report hash/status, artifact pre/post hashes and completion
state. Move failures attempt rollback and abort with recovery information; do
not treat a partial backup as success. A verified migration with an interrupted
backup is verified again and requires confirmation to finish, without rerunning
migration. Keep backup manifests for recovery.

**Noninteractive startup is a permanent skip, not deferred migration.** If Chroma
exists but SQLite does not, startup leaves Chroma untouched, writes a mode-0600
`migration-skipped.json`, and uses a fresh canonical SQLite store. Later
interactive runs do not auto-prompt or merge the old data. An existing active
SQLite store also prevents automatic import. The marker/warning includes the
exact manual recovery command; valid markers are never overwritten and invalid
or conflicting markers fail startup.

To recover old Chroma after a skip, stop all writers, safely back up the active
SQLite store **including any WAL/sidecar state**, and move it aside before running
the recovery command into an empty destination. This recovers old Chroma; it does
not automatically merge records from the new SQLite backup. Preserve both data
sets until manually reconciled. Markers are never cleared automatically: only
after verifying recovery/backups should an operator deliberately remove a skip
marker to re-enable confirmed backup completion. Do not point the recovery
command at an active SQLite store. The standalone CLI and its explicit
`--discard-old-memory` option remain separate from startup's artifact backup.

## Together AI transport

Together remains a separate provider: use `TOGETHER_API_KEY`, not an OpenAI key.
Requests use the OpenAI SDK against Together-hosted **Chat Completions**
(`https://api.together.ai/v1/chat/completions` by default). `TOGETHER_BASE_URL`
overrides the API root, including its `/v1` or proxy path. The native `together`
Python package is no longer required. Model IDs, catalog prices, context limits,
and provider selection are unchanged.

Together currently documents Responses support for only GLM-5.2, GLM-5.3,
GLM-5.3 Flash, and DeepSeek V4.1 Flash. Other models may return malformed Responses
output, so AgentCrew consistently uses Chat Completions for the full Together
catalog. It does not retry with another endpoint, account, or model. Thinking
controls and output remain model-specific; supported Together reasoning fields
are handled through the compatibility adapter. See the official
[OpenAI compatibility](https://docs.together.ai/docs/inference/openai-compatibility)
and [Responses limitations](https://docs.together.ai/docs/inference/responses-api).
