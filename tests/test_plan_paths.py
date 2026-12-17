"""
Plan steps keep the person's file paths, and a task where no step
succeeded is reported as failed.

On 2026-12-17 the README Quick Start ("Analyze
~/OpenTeddy/examples/sales_sample.csv ...") failed on a fresh install:
the planner wrote "read sales_sample.csv", the executor looked for the
file inside the session workspace, and the CLI still printed
"✓ Done (completed)" after three failed steps and one that never ran.

  A. _pin_named_paths: ~/ paths in a step are written out in full, and a
     bare file name gets the path the person gave (./ kept as written);
     full paths, URLs, plain file names and Chinese punctuation are handled;
     expand_home_paths does the same for the words the executor sees
  B. _derive_status: failed + pending → failed; any succeeded step →
     completed (partial success); all completed → completed

    .venv/bin/python tests/test_plan_paths.py
"""
from __future__ import annotations

import logging
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
logging.disable(logging.CRITICAL)

from models import AgentRole, SubTask, TaskStatus  # noqa: E402
from orchestrator import Orchestrator  # noqa: E402

HOME = os.path.expanduser("~")
FAILS: list = []


def check(name: str, cond: bool, detail: str = "") -> None:
    print(("  ok   " if cond else "  FAIL ") + name + ("" if cond else f"  — {detail}"))
    if not cond:
        FAILS.append(name)


def steps(*texts: str) -> list:
    return [SubTask(parent_task_id="t", description=t, agent=AgentRole.EXECUTOR, order=i)
            for i, t in enumerate(texts)]


def pin(goal: str, *texts: str) -> list:
    return [st.description for st in Orchestrator._pin_named_paths(steps(*texts), goal)]


print("A. file paths stay in the steps")
csv = os.path.join(HOME, "OpenTeddy", "examples", "sales_sample.csv")
goal = ("Analyze ~/OpenTeddy/examples/sales_sample.csv: monthly revenue trend, "
        "top 3 products, one chart. Save as HTML.")
out = pin(goal, "用 python_exec 讀取 sales_sample.csv 檔案，並使用 pandas 載入資料",
          "用 matplotlib 繪製月度收入趨勢圖")
check("bare name gets the full path", csv in out[0], out[0])
check("step without the file is unchanged", out[1] == "用 matplotlib 繪製月度收入趨勢圖", out[1])

out = pin(goal, f"read {csv} with pandas")
check("full path already there is not doubled", out[0] == f"read {csv} with pandas", out[0])

out = pin(goal, "用 python_exec 讀取 ~/OpenTeddy/examples/sales_sample.csv 檔案")
check("~ path in the step is written out in full",
      out[0] == f"用 python_exec 讀取 {csv} 檔案", out[0])

out = pin("分析 ~/data/2026/銷售.xlsx，畫圖", "讀取 銷售.xlsx 的第一個工作表")
check("Chinese punctuation after the path",
      os.path.join(HOME, "data", "2026", "銷售.xlsx") in out[0], out[0])

out = pin("/srv/reports/q4.csv and ./notes/todo.md", "open q4.csv", "edit todo.md")
check("absolute path", out[0] == "open /srv/reports/q4.csv", out[0])
check("./ path kept as written", out[1] == "edit ./notes/todo.md", out[1])

out = pin("summarize https://example.com/files/data.csv", "download data.csv")
check("URL is not a path", out[0] == "download data.csv", out[0])

out = pin("analyze sales.csv", "read sales.csv")
check("plain file name is unchanged", out[0] == "read sales.csv", out[0])

out = pin(goal, "read my_sales_sample.csv")
check("longer name containing the file name is unchanged",
      out[0] == "read my_sales_sample.csv", out[0])

from orchestrator import expand_home_paths  # noqa: E402
check("expand_home_paths in the person's words",
      expand_home_paths(goal).startswith(f"Analyze {csv}:"), expand_home_paths(goal))
check("expand_home_paths leaves text without ~ alone",
      expand_home_paths("see https://x.io/~a/b.csv") == "see https://x.io/~a/b.csv")

print("B. status when steps fail")
F, C, P, E = TaskStatus.FAILED, TaskStatus.COMPLETED, TaskStatus.PENDING, TaskStatus.ESCALATED


def status(*sts):
    ss = steps(*["x"] * len(sts))
    for st, s in zip(ss, sts):
        st.status = s
    return Orchestrator._derive_status(ss)


check("failed + never ran → failed", status(F, F, F, P) == F)
check("all failed → failed", status(F, F) == F)
check("one succeeded → partial success", status(F, C) == C)
check("escalated + failed → completed", status(E, F) == C)
check("all completed → completed", status(C, C) == C)

print()
print("FAILED: " + ", ".join(FAILS) if FAILS else "all passed")
sys.exit(1 if FAILS else 0)
