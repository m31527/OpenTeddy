# OpenTeddy documentation

Start with the [README](../README.md) for a short introduction. Everything
below is the complete reference, split by topic. 繁體中文：[README.zh-TW.md](../README.zh-TW.md) · [完整說明](../README.zh-TW.full.md).

## Guides in `docs/`

| Guide | What it covers |
|---|---|
| [CLI](cli.md) | `openteddy run`, tasks, skills, agents, schedules, service |
| [API](api.md) | Task API, SSE events, OpenAI-style `/v1` endpoints, voice apps |
| [Roadmap](agent-roadmap.md) | Agent roadmap: shipped, in progress, planned (繁中) |
| [Fleet architecture](fleet-architecture.md) | Multi-node design |
| [vLLM deployment](vllm-deployment.md) | Running the executor on vLLM |
| [Agent API guides](agents/) | Shopify and Meta Ads guides for agents |
| [Benchmarks](../benchmarks/README.md) | Benchmark protocol: local vs hybrid vs skill reuse |
| [Website homepage spec](website-homepage-v2.md) | openteddy.net homepage copy and structure |

## Getting started

| Topic | What it covers |
|---|---|
| [Your first finished task](../README.full.md#your-first-finished-task) | Install and run a first real task |
| [Install in one line](../README.full.md#install-in-one-line) | What the installer does, `run.sh` / `stop.sh` flags |
| [Quick Start (manual)](../README.full.md#quick-start-manual) | Install by hand with git + venv |
| [Linux Server Setup (DGX / Jetson / headless fleet)](../README.full.md#linux-server-setup-dgx--jetson--headless-fleet-v115) | Headless Linux, DGX Spark, recommended models |
| [Docker Deployment](../README.full.md#docker-deployment) | Docker, and why it can't see your host files |
| [Platform Support](../README.full.md#platform-support) | macOS, Linux, Windows/WSL2 |
| [Desktop Client (macOS)](../README.full.md#desktop-client-macos) | The desktop app and how it is released |

## How it works

| Topic | What it covers |
|---|---|
| [Architecture](../README.full.md#architecture) | Runtime, kernel, planner, executor, verifier |
| [Loop Hardening (small-model resilience)](../README.full.md#loop-hardening-small-model-resilience) | How small local models are kept on track |
| [How Claude Steps In](../README.full.md#how-claude-steps-in) | When a step escalates to a cloud model |
| [Self-Growth Mechanism](../README.full.md#self-growth-mechanism) | How repeated work becomes a skill |
| [Decision engine — how much intelligence is this decision worth?](../README.full.md#decision-engine--how-much-intelligence-is-this-decision-worth) | Rule → small model → fallback decisions |
| [File Structure](../README.full.md#file-structure) | Where things live in the repo |

## Using it

| Topic | What it covers |
|---|---|
| [Agents — reusable roles with bound databases](../README.full.md#agents--reusable-roles-with-bound-databases) | Agents, tool scope, credentials, databases |
| [Schedules & the morning digest](../README.full.md#schedules--the-morning-digest) | Cron schedules and notify conditions |
| [Remote Access (phone / Telegram / Tailscale)](../README.full.md#remote-access-phone--telegram--tailscale) | Telegram bot, phone over Tailscale |
| [Your own browser (Chrome extension)](../README.full.md#your-own-browser-chrome-extension) | Browser automation in your own Chrome |
| [Claude Code ↔ OpenTeddy](../README.full.md#claude-code--openteddy) | MCP server and handing coding to Claude Code |
| [Personal assistant: calendar, Gmail, reminders, morning briefing](../README.full.md#personal-assistant-calendar-gmail-reminders-morning-briefing) | Per-person Google calendar and Gmail |
| [Smart home (Home Assistant)](../README.full.md#smart-home-home-assistant) | Home Assistant control |
| [Printing](../README.full.md#printing) | Printing through CUPS |
| [Worked example: an e-commerce growth loop (Shopify + Meta Ads)](../README.full.md#worked-example-an-e-commerce-growth-loop-shopify--meta-ads) | A longer worked example |

## Operating it

| Topic | What it covers |
|---|---|
| [Security model](../README.full.md#security-model) | Approval gate, denylists, tool scope, local-only |
| [Configuration Reference](../README.full.md#configuration-reference) | Every environment variable |
| [Choosing models: live lists and a cloud planner](../README.full.md#choosing-models-live-lists-and-a-cloud-planner) | Model lists and a cloud planner |
| [vLLM local engine (optional, Linux + NVIDIA only)](../README.full.md#vllm-local-engine-optional-linux--nvidia-only) | vLLM backend |
| [Fleet — distributed "AI brain cluster" (optional)](../README.full.md#fleet--distributed-ai-brain-cluster-optional) | Several machines as one fleet |
| [API](../README.full.md#api) | HTTP endpoints overview |

## Project

- [Contributing](../CONTRIBUTING.md)
- [Security policy](../SECURITY.md)
- [Third-party notices](../THIRD_PARTY_NOTICES.md)
