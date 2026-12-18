# Benchmarks

How we measure whether OpenTeddy's local-first design actually works:
**local only vs hybrid vs reusing an ACTIVE skill**, on the same tasks and
the same hardware. This page is the protocol and the results so far.
Numbers appear here only after real runs, with their raw files.

The runners already exist; this protocol reuses them:

| Runner | Measures | Docs |
|---|---|---|
| `tests/eval/run_eval.py` | Did the task *really* finish (automatic checks), false-success rate, p50/p95 time, local model seconds, cloud escalations and cost | [tests/eval/README.md](../tests/eval/README.md) |
| `tests/bench/run.py` + `compare.py` | Duration, tokens in/out, cost, subtasks, tool calls per task; diff two runs | [tests/bench/README.md](../tests/bench/README.md) |

## Configurations

1. **Local only** — `OPENTEDDY_LLM_MODE=local`, Ollama.
2. **Hybrid** — same local models + one named cloud fallback model.
3. **Skill reuse** — hybrid, after the task's skill has been generated,
   tested and promoted to `ACTIVE`.
4. *(Optional)* **vLLM** executor instead of Ollama (Linux + NVIDIA).

## Workload

Fixed, non-sensitive, offline tasks only (no live websites): the eval's
document, data-report and small-coding tasks, plus a CSV report on
`examples/sales_sample.csv`. At least **5 runs per task per configuration**;
record cold (first run after model load) and warm runs separately.

## Metrics

| Metric | Definition |
|---|---|
| Task success rate | runs whose artifact passes the automatic check ÷ all runs (the model saying "done" doesn't count) |
| False success rate | runs reported done whose check failed ÷ all runs |
| End-to-end latency | task accepted → check passed; median and P95, with n |
| Peak memory | RAM and VRAM separately; say how it was measured (e.g. `nvidia-smi --query-gpu=memory.used`, `vm_stat`) |
| Model calls / tokens | local and cloud counted separately |
| Cloud escalation rate | runs with ≥ 1 escalation ÷ applicable runs |
| Cloud API cost | from the provider's logged usage at that day's price; hardware and power are separate |
| Skill reuse | for ACTIVE-skill runs: model calls, time and success vs the same task without the skill |

Not yet captured automatically: peak memory and per-run skill-hit flags —
record them by hand until the runners add them.

## Record with every result

Hardware (e.g. Apple M-series + RAM; DGX Spark GB10 128 GB unified; each GPU
separately — never add two cards' VRAM together), OS, OpenTeddy commit,
Ollama/vLLM version, model names **and quantisation**, context length, date,
cold/warm.

## Results template

Raw JSON/Markdown from the runners goes in `benchmarks/results/<date>-<machine>/`.
Summary row per configuration:

| Date | Machine | Commit | Config | Models (quant) | Tasks × runs | Success | False success | p50 / p95 (s) | Cloud calls | Cloud cost | Peak RAM / VRAM |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 2026-12-17 | DGX Spark (GB10, 128 GB) | `9fe6b33` | Local only | gemma4:e4b + qwen4:35b-a3b (Q4_K_M) | README Quick Start CSV report × 5 | 5/5 | 0/5 | 67 / 98 (n=5) | 0 | $0 | not measured |
| 2026-12-17 | Apple M4 Pro, 24 GB | `b8f44fe`, `9fe6b33` | Local only | gemma4:e2b (Q4_K_M) + qwen3.5:2b (mxfp8) | same task × 4 | 0/4 | 4/4 | — | 0 | $0 | not measured |
| 2026-12-18 | DGX Spark (GB10, 128 GB) | `d1bcb26` | Local only | gemma4:e4b + qwen3.6:35b | same task × 5 | 5/5 | 0/5 | 134 / 279 (n=5) | 0 | $0 | not measured |
| 2026-12-18 | DGX Spark (GB10, 128 GB) | `d1bcb26` | Local only | gemma4:e4b + qwen3.5:9b | same task × 5 | 5/5 | 0/5 | 289 / 378 (n=5) | 0 | $0 | not measured |

Details, reports and the script: [results/2026-12-17-dgx-spark](results/2026-12-17-dgx-spark/README.md).
The 2026-12-18 rows (and the eval task set per pair) are in [results/2026-12-18-model-tiers](results/2026-12-18-model-tiers/README.md).
The Mac row mixes code before and after the plan-path fix (`9fe6b33`); see
that page. "p95" with n=5 is the slowest run.

Don't write claims like "saves 90 %" or "a 4B model beats X" unless a table
here backs them.
