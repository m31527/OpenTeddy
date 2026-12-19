<div align="center">

<sub>English | <a href="README.zh-TW.md">繁體中文</a></sub>

<img src="static/android-chrome-512x512.png" alt="OpenTeddy mascot" width="140" />

# OpenTeddy

**Your AI. Your computer. Your skills.**

An open-source, local-first AI agent for real work and reusable automation.<br/>
Run it with Ollama, optionally escalate hard steps to a cloud model, and turn recurring workflows into Python skills.

[Website](https://openteddy.net/) · [Download](https://github.com/m31527/OpenTeddy/releases/latest) · [Quick Start](#quick-start) · [Docs](docs/README.md) · [Full reference](README.full.md) · [繁體中文](README.zh-TW.md)

[![GitHub stars](https://img.shields.io/github/stars/m31527/OpenTeddy?style=social)](https://github.com/m31527/OpenTeddy/stargazers)
[![Latest release](https://img.shields.io/github/v/release/m31527/OpenTeddy)](https://github.com/m31527/OpenTeddy/releases/latest)
![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![Ollama](https://img.shields.io/badge/Ollama-local-black?logo=ollama&logoColor=white)

</div>

---

OpenTeddy is not a chat window. You give it a goal — *"analyse this CSV and
give me an HTML report with a chart"* — and it plans the steps, calls tools
(shell, files, Python, web, databases, your browser), checks that the file it
produced is really what you asked for, and hands you the result.

<p align="center">
  <img src="docs/media/demo-local-data-analysis.gif" alt="OpenTeddy dashboard: a CSV is attached, the agent plans and runs the analysis locally, and returns an HTML report with a chart" width="820" />
  <br/>
  <sub>A real run, local models only (qwen3.6:35b + gemma4:e4b on a DGX Spark): attach a CSV, ask for a report, get an answer and an HTML report with a chart in about 30 seconds.</sub>
</p>

## Why OpenTeddy?

- **Local-first.** Planning and execution run on your own hardware through
  Ollama. A session marked *local only* never calls a cloud API.
- **Optional cloud fallback.** In hybrid mode, a step that genuinely fails
  locally (timeout, repeated errors, low confidence) can be handed to the
  cloud provider you configured — Anthropic, OpenAI, Gemini, Deepseek or
  OpenRouter. Nothing is escalated unless you add a key.
- **Self-growing skills.** When you repeat similar work, OpenTeddy notices the
  pattern, generates a plain Python skill for it (hybrid mode), tests it, and
  promotes it from `TESTING` to `ACTIVE`. Active skills run without the
  planner.
- **One runtime, many doors.** Web dashboard, `openteddy` CLI, REST Task API
  with SSE progress, schedules, Telegram, and an MCP server for Claude Code —
  all reach the same agent kernel.

## What can it do?

| You want to… | What OpenTeddy does |
|---|---|
| **Turn data into a report** | Reads CSV / Excel / PDF / Word / PowerPoint, runs pandas through `python_exec`, writes an HTML report with Chart.js charts. |
| **Get a small coding job done** | Writes files in a per-session workspace, runs the tests, quotes the test output. High-risk shell commands wait for your approval. |
| **Automate the browser** | Works in your own Chrome through the OpenTeddy extension, or a headless Chrome on a server, to read pages and collect information. |
| **Run things on a schedule** | "Every morning at 8, summarise …" — cron schedules bound to a session, with notify-only-when-it-matters conditions and a daily digest. |
| **Reach it from anywhere** | Telegram bot, phone browser over Tailscale, `POST /tasks` from any program, or `openteddy mcp` from Claude Code. |
| **Build on it** | Agents with a tool scope (`allowed_tools`), bound databases and API credentials that never enter the prompt. |

Every item above links to a full write-up in the [complete reference](README.full.md).

## Quick Start

**Requirements:** macOS, Linux or Windows via WSL2 · Python 3.10+ · git ·
[Ollama](https://ollama.com) (recommended) · 16 GB memory or more for work tasks.
No cloud key is needed. The installer picks the models by memory and pulls them:

| Memory | Planner / executor | Download |
|---|---|---|
| 64 GB+ | `gemma4:e4b` / `qwen4:35b-a3b` | ~44 GB |
| 48–63 GB | `gemma4:e4b` / `qwen3.6:35b` | ~30 GB |
| 16–47 GB | `gemma4:e4b` / `qwen3.5:9b` | ~14 GB |
| under 16 GB | `gemma4:e2b` / `qwen3.5:2b` | ~8 GB — chat and short text only |

Short on disk, it drops a tier. Override with `GEMMA_MODEL` / `QWEN_MODEL`, or
`--small-models`. [Test results per tier](benchmarks/results/2026-12-18-model-tiers/README.md).

### 1. Install

Download the installer, read it, then run it:

```bash
curl -fsSL https://openteddy.net/install -o /tmp/openteddy-install.sh
less /tmp/openteddy-install.sh            # optional: --dry-run shows what it would do
bash /tmp/openteddy-install.sh
```

Or as one line: `curl -fsSL https://openteddy.net/install | bash`.
The installer clones the repo to `~/OpenTeddy`, creates a `.venv`, installs
`requirements.txt`, and pulls the default Ollama models if Ollama is present.
It does not use `sudo`. Prefer to do it by hand? See
[manual install](README.full.md#quick-start-manual).

### 2. Start the runtime

```bash
cd ~/OpenTeddy
./run.sh --open          # dashboard at http://localhost:8000 (stays in the foreground)
```

### 3. Give it a real task

In a **second terminal**:

```bash
cd ~/OpenTeddy
./openteddy run --local-only "Analyze ~/OpenTeddy/examples/sales_sample.csv: monthly revenue trend, top 3 products, one chart. Save as HTML."
```

The terminal shows the plan, each tool call, and the result. If a step
needs approval (writing a file, installing a package), it asks `approve? [y/N]`.
The report is saved in the task's session folder under `agent-workspace/` and
appears in the dashboard. `examples/sales_sample.csv` ships with the repo. You
can paste the same sentence into the dashboard instead.

**Which model?** We ran this exact task 5 times per pair, local only:
`qwen4:35b-a3b` 5/5 (median 67 s), `qwen3.6:35b` 5/5 (134 s), `qwen3.5:9b`
5/5 (289 s), each with `gemma4:e4b` as planner; the 2B pair 0/4.
[Details](benchmarks/results/2026-12-18-model-tiers/README.md). To switch
models later, pull them with `ollama pull` and pick them in
**Settings → Model Settings** (Planner Model / Executor Model).

Stop the server with `./stop.sh`. More commands: [docs/cli.md](docs/cli.md).

### Desktop app (macOS, Apple Silicon)

A signed and notarized `.dmg` is attached to every
[release](https://github.com/m31527/OpenTeddy/releases/latest). Its
onboarding wizard installs Ollama and pulls models for your hardware.

## Local, hybrid and cloud modes

| Mode | What you need | What leaves your machine |
|---|---|---|
| **Local only** | Ollama. Set `OPENTEDDY_LLM_MODE=local` or Settings → *Local only*, or mark one session local-only. | No model calls go to a cloud LLM. |
| **Hybrid** *(default)* | One cloud key, pasted in Settings → Cloud LLM Provider. | Only steps that escalate after a local failure, and skill-generation prompts. Local-only sessions still send nothing to a cloud LLM. |
| **Full cloud** | One cloud key. | Every step goes to your cloud provider; Ollama is not needed. |

Be precise about what "local" covers. It is about **model calls**. Tools you
ask for still use the network: web search, fetching pages, Telegram, Google
Calendar/Gmail, Home Assistant, or an API an agent calls. Skill **generation**
needs a cloud key; an individual skill may call outside services too.

## How it works

```mermaid
flowchart LR
    U["Web UI · CLI · Telegram · Schedules · Task API · MCP"] --> K["OpenTeddy runtime<br/>plan → execute → verify"]
    K --> L["Local models via Ollama<br/>(planner + executor)"]
    K --> T["Tools<br/>shell · files · python · web · db · browser"]
    K --> S["ACTIVE Python skills"]
    K -. "hybrid only: hard failures" .-> C["Your configured cloud LLM"]
    C -. "hybrid only: skill synthesis" .-> S
    T --> A["Reports, files, answers"]
    S --> A
```

Dotted lines never run in a local-only session. The planner decomposes a goal
into subtasks; the executor runs each one with function calling; a deliverable
check reads the produced file and forces a retry when it doesn't match the goal.
Details: [Architecture](README.full.md#architecture),
[Loop hardening](README.full.md#loop-hardening-small-model-resilience),
[Self-growth](README.full.md#self-growth-mechanism),
[Security model](README.full.md#security-model).

## Safety defaults

- Binds to `127.0.0.1` by default; `--host 0.0.0.0` is an explicit opt-in.
- High-risk shell commands (`rm`, `sudo`, `mv`, …) pause for approval.
  Destructive SQL is blocked on every database path.
- Each session gets its own workspace folder.
- Agents can be restricted to a tool scope; credentials are substituted
  server-side, only for allow-listed hosts.

This is an agent that runs commands on your computer. Read the
[security model](README.full.md#security-model) before exposing it to a
network or running it unattended. To report a vulnerability, see
[SECURITY.md](SECURITY.md).

## Models and platforms

| Platform | Status |
|---|---|
| macOS, Apple Silicon | ✅ Desktop `.dmg` (signed + notarized) and source install. Primary development target. |
| Linux x86_64 / arm64 (incl. NVIDIA DGX Spark) | ✅ Source install, web dashboard, optional always-on service. Desktop app: x86_64 AppImage and `.deb` on the [release page](https://github.com/m31527/OpenTeddy/releases/latest) since v1.1.8 (new; no arm64 build). |
| Windows | ✅ Through WSL2 (recommended). ⚠️ Native Windows is partial — the agent generates POSIX shell commands. |
| Docker | ✅ `docker compose up -d` — note the container cannot see your host files by default. See [Docker](README.full.md#docker-deployment). |

The installer sizes the models to the machine (table in Quick Start); under
16 GB it falls back to `gemma4:e2b` + `qwen3.5:2b`, which can chat but not do
work tasks. For more options see
[recommended models](README.full.md#recommended-models-capable-hardware) and
the optional [vLLM backend](docs/vllm-deployment.md) (Linux + NVIDIA).

## Documentation

| | |
|---|---|
| [Documentation index](docs/README.md) | Every guide in one list |
| [Full reference](README.full.md) · [繁中完整版](README.zh-TW.full.md) | The complete original README: install, configuration, every feature |
| [CLI](docs/cli.md) | `openteddy run`, tasks, skills, agents, schedules, service |
| [API](docs/api.md) | Task API, SSE events, OpenAI-style `/v1` endpoints |
| [Roadmap](docs/agent-roadmap.md) | What is shipped, planned and experimental |
| [Benchmarks](benchmarks/README.md) | How we measure local vs hybrid vs skill reuse |

## Contributing

Bug reports, model setups that confused you, and skills you built are all
welcome. Start with [CONTRIBUTING.md](CONTRIBUTING.md) and the
[issue templates](https://github.com/m31527/OpenTeddy/issues/new/choose).

If OpenTeddy helps you run useful AI workflows locally, a ⭐ helps others
discover it.

## License

OpenTeddy's open-source core is released under the MIT License.
Bundled third-party content keeps its own license — see
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). The paid desktop build and
premium skill packs are licensed separately (see
[Desktop client](README.full.md#desktop-client-macos)).
