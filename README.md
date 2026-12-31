<p align="center">
  <a href="https://github.com/saigontechnology/AgentCrew">
    <img src="https://saigontechnology.com/wp-content/uploads/2024/09/logo-black-1.svg" alt="AgentCrew Logo" width="300">
  </a>
</p>

<h1 align="center">AgentCrew</h1>

<p align="center">
  <strong>Your team of AI specialists for coding, research, and automation.</strong><br>
  Build a crew of focused agents that code, research, architect, review, and automate.
  Use them from a desktop app, terminal, HTTP API, or CI pipeline.
</p>

<p align="center">
  <a href="https://github.com/saigontechnology/AgentCrew/stargazers"><img src="https://img.shields.io/github/stars/saigontechnology/AgentCrew" alt="GitHub stars"></a>
  <a href="https://pepy.tech/projects/agentcrew-ai"><img src="https://static.pepy.tech/personalized-badge/agentcrew-ai?period=total&units=INTERNATIONAL_SYSTEM&left_color=LIGHTGREY&right_color=BRIGHTGREEN&left_text=Downloads" alt="PyPI Downloads"></a>
  <a href="https://github.com/saigontechnology/AgentCrew/actions/workflows/pylint.yml"><img src="https://github.com/saigontechnology/AgentCrew/actions/workflows/pylint.yml/badge.svg" alt="Pylint"></a>
  <a href="https://github.com/saigontechnology/AgentCrew/blob/main/LICENSE"><img src="https://img.shields.io/badge/License-Apache2.0-yellow.svg" alt="License: Apache 2.0"></a>
  <a href="https://www.python.org/downloads/release/python-3120/"><img src="https://img.shields.io/badge/python-3.12+-blue.svg" alt="Python Version"></a>
</p>

---

## Why AgentCrew?

AgentCrew lets you **build a team of specialists, each with the right tools and
personality for the job.**

- **An Architect** that weighs trade-offs before a line of code is written.
- **A Coder** that implements cleanly — no scope creep, no over-engineering.
- **A Reviewer** that catches what others miss.
- **A Researcher** that cross-references multiple sources before drawing
  conclusions.
- **A Browser Operator** that navigates web apps, fills forms, and clicks
  through workflows.

Agents hand off work to each other when a task needs a different specialty. You
stay in control, orchestrating the team from one interface.

> **When AgentCrew fits:** You have a complex task that benefits from multiple
> perspectives — building a feature from design to deployment, researching and
> writing a report, or automating a multi-step workflow.
>
> **When a single assistant is enough:** You need one focused conversation with
> no tool access or multi-agent orchestration.

---

## Quick Start

### 1. Install (10 seconds)

Standard prebuilt installation on macOS requires **macOS 15 or later** because of
HTML-to-Markdown 3.x and Tree-sitter language pack wheels. Source builds on older
macOS versions are unverified.

**macOS / Linux**

```bash
curl -LsSf https://agentcrew.dev/install.sh | bash
```

**Windows**

```powershell
powershell -ExecutionPolicy ByPass -c "irm https://agentcrew.dev/install.ps1 | iex"
```

**pip (any platform)**

```bash
pip install agentcrew-ai
```

### 2. Add an API key — or skip this step entirely

Most tools need a paid API key. AgentCrew supports several options that don't
require one:

**Subscription-based (no API key needed):**

```bash
# OpenCode Go — curated open-source models (GLM, Kimi, MiMo, Qwen)
agentcrew chat --provider opencode_go

# ChatGPT Plus / Pro (uses Codex models)
agentcrew chatgpt-auth
agentcrew chat --provider openai_codex

# xAI Subscription (supported for eligible accounts)
agentcrew xai-auth
agentcrew chat --provider xai --model-id grok-4.7
# Other curated subscription models
agentcrew chat --provider xai --model-id grok-build-0.1
agentcrew chat --provider xai --model-id grok-4.3
# Local sign-out/reset (does not revoke the remote xAI session)
agentcrew xai-auth --logout

# GitHub Copilot subscribers
agentcrew copilot-auth
agentcrew chat --provider github_copilot
```

> xAI Subscription uses AgentCrew's built-in OAuth device login and the direct
> xAI Responses API. Availability and model access depend on your current xAI
> plan and account entitlement. Allowances, overages, and billing are controlled
> by xAI; a displayed token cost of 0.0 does **not** mean requests are free.
> Grok Build 0.1 uses the model's default reasoning because it does not expose
> selectable reasoning effort through this integration. `xai-auth --logout`
> deletes local tokens only; it cannot revoke them remotely.

**Pay-as-you-go API keys:**

```bash
export DEEPINFRA_API_KEY="your-key"       # DeepInfra — open models (LLaMA, Qwen, etc.)
export OPENAI_API_KEY="sk-proj-..."       # OpenAI GPT-4o
export GEMINI_API_KEY="AIza..."           # Google Gemini — free tier available
```

Or store keys in `~/.AgentCrew/config.json`:

```json
{
  "api_keys": {
    "OPENAI_API_KEY": "sk-proj-..."
  }
}
```

Custom providers:

Custom providers such as Ollama, llama.cpp, and LM Studio are configured in
the same `~/.AgentCrew/config.json` file.
See [Custom LLM Providers](CONFIGURATION.md#custom-llm-providers) for the full
schema, llama.cpp configuration, model capabilities, and sampling options.

**All supported providers:**

| Provider         | Cost profile               | Best for                               |
| ---------------- | -------------------------- | -------------------------------------- |
| **OpenCode Go**  | Subscription-based         | Curated open-source models, no API key |
| **Command Code** | Subscription-based         | Frontier models via subscription       |
| **DeepInfra**    | Pay-as-you-go, low cost    | Open models (LLaMA, Qwen, etc.)        |
| **Together AI**  | Pay-as-you-go              | Open models, fine-tuning               |
| **Fireworks**    | Pay-as-you-go              | Fast open model inference              |
| **Refuseless**   | See provider for pricing   | OpenAI-compatible abliterated models   |
| OpenAI           | Per-token pricing          | GPT-4o, broad ecosystem                |
| Anthropic        | Per-token pricing          | Claude family                          |
| Google Gemini    | Free tier available        | Budget-friendly, strong reasoning      |
| GitHub Copilot   | Included with subscription | Coding-focused, no extra cost          |
| ChatGPT Codex    | Included with Plus/Pro sub | No extra cost for subscribers          |
| xAI Subscription | Included with eligible plan | Grok models through OAuth device login |
| Custom           | Free (local)               | Fully offline (Ollama, llama.cpp...)   |

> **Which provider should I pick?**
>
> | If you...                           | Pick this                            |
> | ----------------------------------- | ------------------------------------ |
> | Want curated open-source models     | **OpenCode Go** — subscription-based |
> | Want low-cost, open-source friendly | **DeepInfra**                         |
> | Have a Command Code subscription    | **Command Code**                     |
> | Have ChatGPT Plus / Pro             | `openai_codex` — no extra cost       |
> | Have GitHub Copilot                 | `github_copilot` — no extra cost     |
> | Have an eligible xAI subscription   | `xai` — OAuth device login           |
> | Want a free tier to start           | **Google Gemini**                    |
> | Need fully offline / air-gapped     | **Custom** (Ollama, llama.cpp, etc.) |

### 3. Launch

```bash
# Desktop GUI (default)
agentcrew chat

# Terminal mode — great for SSH, tmux, low-resource environments
agentcrew chat --console
```

On the first launch, AgentCrew walks you through creating your first agent.

### 4. Create your first agent

```bash
agentcrew create-agent
```

Or define one manually in `~/.AgentCrew/agents.toml`:

```toml
[[agents]]
name = "CodeAssistant"
description = "Helps write and review code"
tools = ["code_analysis", "file_editing", "web_search", "memory"]
system_prompt = """You are an expert software engineer.
Focus on code quality, security, and maintainability.
Today is {current_date}."""
```

### Use Cursor Agent

Cursor Agent is a supported AgentCrew agent type for repository editing and
coding tasks. The standard AgentCrew installation includes the Cursor SDK; the
Cursor IDE and CLI are not required. Set your Cursor API key, then add a
`[[cursor_agents]]` entry:

```bash
export CURSOR_API_KEY="your-cursor-api-key"
```

```toml
[[cursor_agents]]
name = "CursorCoder"
description = "Edits the current repository with Cursor Agent."
model_id = "composer-2.5"
cwd = "."
tools = ["memory"]
```

Files stay on your machine while inference is hosted by Cursor. Start AgentCrew
and select the agent with `/agent CursorCoder`. See
[Cursor Agent configuration](CONFIGURATION.md#cursor-agents) for all fields and
model-selection options.

### 5. Start working

```
> /agent Architect
> Design a clean API for a task manager.
>
> @Coding  Implement the task manager in Python using FastAPI.
>
> @Reviewer  Review the code for security issues.
```

The `@AgentName` syntax hands off a subtask to another agent. The receiving
agent picks up with full context and its own specialized tools and instructions.

---

## What's in the box?

### Four ways to use AgentCrew

| Mode              | Command                                       | Best for                                                 |
| ----------------- | --------------------------------------------- | -------------------------------------------------------- |
| **Desktop GUI**   | `agentcrew chat`                              | Daily work, drag-and-drop files, visual diffs            |
| **Terminal**      | `agentcrew chat --console`                    | Remote servers, keyboard-first workflows                 |
| **One-shot jobs** | `agentcrew job --agent "Name" "task" ./files` | CI/CD, batch processing, automation                      |
| **HTTP API**      | `agentcrew a2a-server`                        | Integrate with other apps, multi-instance agent networks |

**Job mode example:**

```bash
agentcrew job --agent "CodeAssistant" \
  "Review for security issues" \
  ./src/**/*.py
```

For live-only assistant and tool steps, add `--events-file /private/tmp/job/events.jsonl`
with a fresh filename in a trusted private directory. The opt-in file contains
**unredacted text** and may contain sensitive data; restrict access. Stdout stays
the final answer. The consumer must drain and delete the file promptly after
confirmed process termination.
See the [job event wire contract and lifecycle](docs/job-events.md).

**A2A server example:**

```bash
agentcrew a2a-server --port 41241
```

The default bind is `127.0.0.1`. A2A server mode runs agent tools automatically
and does not show the interactive chat approval prompt used by console and GUI.
Browser file uploads, dialog responses, and download cancellations still require
one-time approval from a live interactive console or GUI and fail closed in A2A
server mode.

Pass `--host 0.0.0.0` or another non-loopback address only when another machine
must connect, and set `--api-key` or `A2A_SERVER_API_KEY` first.

### Tools — enable only what each agent needs

| Tool                | What it does                                         | When to enable it                             |
| ------------------- | ---------------------------------------------------- | --------------------------------------------- |
| `code_analysis`     | Read files, grep, analyze repo structure             | Any agent working with code                   |
| `file_editing`      | Write/modify files (search-replace blocks, backups)  | Coding and documentation agents               |
| `web_search`        | Search the web via Tavily                            | Research and fact-checking agents             |
| `fetch_webpage`     | Extract content from a URL                           | Research agents                               |
| `browser`           | Full browser automation (navigate, click, form fill); supports external Chromium via [`--browser-cdp-url`](CONFIGURATION.md#browser-cdp-connection) | QA, web scraping, form-filling agents         |
| `command_execution` | Run shell commands (rate limits, audit logs)         | DevOps, code execution agents                 |
| `memory`            | Store and retrieve conversation context              | Almost every agent                            |
| `clipboard`         | Read/write system clipboard                          | Agents that interact with other apps          |
| `adaptive_learning` | Learn behavioral patterns from interactions          | Agents that should adapt over time            |
| `voice`             | Speak and listen (ElevenLabs or DeepInfra)           | Voice-interactive agents                      |
| **MCP tools**       | External tools via Model Context Protocol            | Any agent needing external integrations       |
| `transfer`          | Hand off tasks to other agents                       | Automatically available in multi-agent setups |

### Communication protocols

AgentCrew speaks three protocols:

- **Console / GUI** — Human-to-agent: the chat interface you use daily.
- **A2A (Agent-to-Agent)** — HTTP+JSON-RPC protocol. Connect multiple AgentCrew
  instances so one can delegate to agents on another machine.
- **ACP (Agent Communication Protocol)** — WebSocket protocol for custom
  clients, IDE integrations, and headless agent control.

---

## Real-world workflows

### 🧑‍💻 Feature development — from idea to PR

```
You: @Architect  Design the data model for a multi-tenant SaaS app
     @Coding     Implement it with SQLAlchemy
     @Reviewer   Review the code for security issues
```

Three agents, one conversation. The Architect thinks about trade-offs, the Coder
implements cleanly, the Reviewer catches blind spots.

### 📊 Financial report generation

```toml
# Five specialized agents, each focused on one step
[[agents]]  name = "FinancialDataExtractor"   # parse raw statements
[[agents]]  name = "RatioAnalyst"             # compute key ratios
[[agents]]  name = "TrendAnalyst"             # spot patterns over time
[[agents]]  name = "RiskAssessor"             # flag red flags
[[agents]]  name = "ReportingSynthesizer"     # compile into final report
```

Each agent handles one step of the pipeline. The Synthesizer collects all
findings and writes the final report. See
[`examples/agents/agents-financial-report.toml`](examples/agents/agents-financial-report.toml).

### 🌐 Multi-instance agent network

These servers are reached from another machine. The default bind is
`127.0.0.1`, which would not accept that remote client. Pass a non-loopback
`--host` and `--api-key`.

```bash
# Server A — hosts research agents
server-a$ agentcrew a2a-server --host 0.0.0.0 --port 41241 --api-key "YOUR_A2A_SERVER_API_KEY"

# Server B — hosts coding agents
server-b$ agentcrew a2a-server --host 0.0.0.0 --port 41241 --api-key "YOUR_A2A_SERVER_API_KEY"

# Your machine — connects to both
# ~/.AgentCrew/agents.toml:
[[remote_agents]]
name = "RemoteResearcher"
base_url = "http://server-a:41241"
headers = { Authorization = "Bearer YOUR_A2A_SERVER_API_KEY" }

[[remote_agents]]
name = "RemoteCoder"
base_url = "http://server-b:41241"
headers = { Authorization = "Bearer YOUR_A2A_SERVER_API_KEY" }
```

---

## Common commands (once you're inside)

| Command                             | What it does               |
| ----------------------------------- | -------------------------- |
| `/agent <name>`                     | Switch to another agent    |
| `@<name> <task>`                    | Hand off a subtask         |
| `/clear`                            | Start a fresh conversation |
| `/file <path>`                      | Attach a file              |
| `/think <low\|medium\|high\|xhigh>` | Enable extended reasoning  |
| `/model <provider/model>`           | Switch AI model            |
| `/voice`                            | Toggle voice recording     |
| `/help`                             | Show all commands          |
| `exit` or `quit`                    | Exit                       |
| `Ctrl+C`                            | Stop the current response  |

---

## Next steps

- **[GUIDE_GETTING_STARTED.md](GUIDE_GETTING_STARTED.md)** — Your first 30
  minutes with AgentCrew: install, create agents, run a multi-agent workflow.
- **[GUIDE_WORKFLOWS.md](GUIDE_WORKFLOWS.md)** — When and why: pattern guides
  for common scenarios with decision trees and best practices.
- **[CONFIGURATION.md](CONFIGURATION.md)** — Deep dive into providers, agents,
  MCP servers, themes, and plugins.
- **[Project Trust](docs/project-trust.md)** — First-run consent, saved exact-path
  grants, explicit launch overrides, and local revocation.
- **[SQLite ActionTrace](docs/action-trace.md)** — Bounded runtime action evidence,
  on-demand memory hydration, legacy-backend behavior, and validation results.
- **[Explicit memory selection](docs/memory-explicit-selection.md)** — Historical source
  hydration, per-ID availability, and current-session replacement notices.
- **[Project Skills](docs/skills.md)** — Trust, three-skill FIFO activation, and
  reusable Python/Bash/PowerShell/JavaScript project scripts, with preferred Linux
  atomic publication and a portable recoverable create/update backend.
- **[PLUGIN_DEVELOPMENT.md](PLUGIN_DEVELOPMENT.md)** — Build plugins with
  EventBus subscriptions and hooks.
- **[CONTRIBUTING.md](CONTRIBUTING.md)** — How to build, test, and contribute.
- **[Docker guide](docker/DOCKER.md)** — Running AgentCrew in containers.

---

## License

Apache 2.0 License. See [LICENSE](LICENSE) for details.
