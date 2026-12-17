# 2026-12-17 · README Quick Start task · DGX Spark, local only

The task from the README Quick Start, run 5 times on a fresh install, local
models only, with every report checked against the true numbers in
`examples/sales_sample.csv`.

> Analyze ~/OpenTeddy/examples/sales_sample.csv: monthly revenue trend, top 3
> products, one chart. Save as HTML.

## Setup

| | |
|---|---|
| Machine | NVIDIA DGX Spark (GB10, 128 GB unified memory), Ubuntu, aarch64 |
| Install | fresh, with the official installer (`--skip-models`), separate folder and port |
| OpenTeddy | `9fe6b33` (main) |
| Ollama | 0.40.21 |
| Planner | `gemma4:e4b`, Q4_K_M (6.6 GB) |
| Executor | `qwen4:35b-a3b`, Q4_K_M (36 GB) |
| Mode | `openteddy run --local-only --yes` (no cloud model; `--yes` approves prompts like a person typing `y`) |
| Runs | 5, one after another; models were warmed up at server start |

Models are set before the first start: `GEMMA_MODEL=gemma4:e4b QWEN_MODEL=qwen4:35b-a3b ./run.sh`
(or later in Settings → Models).

## Correct answers

From the CSV (pandas, monthly sums):

| Month | 2026-01 | 02 | 03 | 04 | 05 | 06 | 07 | 08* |
|---|---|---|---|---|---|---|---|---|
| Revenue | 4,580.0 | 5,148.7 | 4,791.2 | 6,081.4 | 6,626.2 | 8,198.7 | 8,437.6 | 2,392.0 |

\* August has one record. Top 3 products: Teddy Classic 17,252.3 · Honey Jar
10,627.5 · Picnic Blanket 9,765.0.

## Results

| Run | Time | Monthly trend | Top 3 | Chart | Correct | Approvals asked |
|---|---|---|---|---|---|---|
| [1](reports/run1.html) | 67 s | table + chart | ✓ | ✓ | ✓ | install matplotlib |
| [2](reports/run2.html) | 98 s | table + chart | ✓ | ✓ | ✓ | write file, one shell command |
| [3](reports/run3.html) | 43 s | chart only | ✓ | ✓ | ✓ | — |
| [4](reports/run4.html) | 42 s | chart only | ✓ | ✓ | ✓ | — |
| [5](reports/run5.html) | 79 s | table + chart | ✓ | ✓ | ✓ | install jinja2 |

**5/5 correct · median 67 s · range 42–98 s · 0 cloud calls · 0 false success**
(every run reported `completed`, and every report was right).

`check_report.py` scored runs 3 and 4 as 0/8 months because they show the
trend only as a chart. Both charts were checked by eye: every labelled point
matches the table above (rounded). [summary.txt](summary.txt) is the raw
script output.

Reports were saved in each task's session workspace. The two package installs
asked for here are in `requirements.txt` since this run.

Not measured: peak memory, tokens.

## Same task, default models (Apple M4 Pro, 24 GB)

The installer's defaults, `gemma4:e2b` (planner) and `qwen3.5:2b` (executor),
on the same task the same day: **0 of 4 reports correct, and all 4 reported
`completed`**. Three runs were on `b8f44fe`, before the fixes in `9fe6b33`:
two lost the file's folder in the plan, and one (the file copied to its own
folder, `--dir`) wrote a report of daily rows with the same product twice in
the top 3 and an empty chart. One run was on `9fe6b33`: the file was found,
two of four steps succeeded (partial success), and the report listed the
three largest rows instead of products, with no monthly trend. The small
defaults are for chat and simple tasks; use a larger executor for data reports.

## Reproduce

```bash
OPENTEDDY_DIR=~/OpenTeddy OPENTEDDY_URL=http://127.0.0.1:8000 \
  benchmarks/results/2026-12-17-dgx-spark/run_quickstart.sh
```
