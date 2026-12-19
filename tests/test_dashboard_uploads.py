"""
A file attached in the dashboard is found by every tool, and a step that
recovers from an early tool error is not marked failed.

On 2026-12-18 the README analysis task, sent from the dashboard with
the CSV attached, ended "Not done" twice while the same task passed 5/5
from the CLI. The attachment lands in <session>/uploads/. list_directory
and the shell saw it there, but csv_describe and python_exec anchored
relative paths to the global workspace and reported "file not found".
Each attempt that then recovered (absolute path, correct result) was
still clamped to 0.30 confidence because one earlier call had failed.

  A. csv_describe / python_exec resolve relative paths against the
     session workspace, the same folder list_directory uses
  B. _track_failure_signal: a later clean success of a recoverable tool
     clears its earlier failure; shell failures stay
  C. reply_language names the language of the person's words; the
     dashboard's English attachment header does not count
  D. _answer_not_just_a_path: an answer that is only a file name is
     replaced by the fullest completed step's answer

    .venv/bin/python tests/test_dashboard_uploads.py
"""
from __future__ import annotations

import asyncio
import logging
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
logging.disable(logging.CRITICAL)

import config as cfg  # noqa: E402
from executor import _track_failure_signal  # noqa: E402
from tools.analytic_tool import csv_describe, python_exec  # noqa: E402

FAILS: list = []


def check(name: str, ok: bool, detail: str = "") -> None:
    print(("  ok   " if ok else "  FAIL ") + name + (f"  ({detail})" if detail and not ok else ""))
    if not ok:
        FAILS.append(name)


print("A. session workspace anchors the analysis tools")
root = tempfile.mkdtemp()
session = os.path.join(root, "sessions", "abc123")
os.makedirs(os.path.join(session, "uploads"))
with open(os.path.join(session, "uploads", "sales.csv"), "w") as f:
    f.write("date,revenue\n2026-01-01,10\n2026-02-01,32\n")
old_global = cfg.config.agent_workspace_dir
cfg.config.agent_workspace_dir = root


async def part_a() -> None:
    cfg.set_session_workspace(session)
    r = await csv_describe("uploads/sales.csv")
    check("csv_describe finds uploads/ in the session folder", r.get("success") is True, str(r.get("error")))
    r = await python_exec("print(int(df['revenue'].sum()))", path="uploads/sales.csv")
    check("python_exec path= finds it", r.get("success") is True and "42" in r["result"]["stdout"], str(r))
    r = await python_exec("import pandas as pd\nprint(len(pd.read_csv('uploads/sales.csv')))")
    check("python_exec code runs in the session folder", r.get("success") is True and r["result"]["stdout"].strip() == "2", str(r))
    cfg.set_session_workspace(None)
    r = await csv_describe("uploads/sales.csv")
    check("no session → global workspace (file not there)", r.get("success") is False)
    r = await csv_describe(os.path.join(session, "uploads", "sales.csv"))
    check("absolute path still works", r.get("success") is True)


asyncio.run(part_a())
cfg.config.agent_workspace_dir = old_global

print("B. failure clamp recovers on a later success")
s: set = set()
_track_failure_signal(s, "python_exec", True, False)
check("failure signal → clamped", s == {"python_exec"})
_track_failure_signal(s, "python_exec", False, False)
check("another failed call keeps it", s == {"python_exec"})
_track_failure_signal(s, "list_directory", False, True)
check("success of a different tool keeps it", s == {"python_exec"})
_track_failure_signal(s, "python_exec", False, True)
check("same tool succeeds → cleared", s == set())
s = set()
_track_failure_signal(s, "shell_exec", True, False)
_track_failure_signal(s, "shell_exec", False, True)
check("shell failure is not undone by a later shell success", s == {"shell_exec"})
s = set()
_track_failure_signal(s, "python_exec", True, False)
_track_failure_signal(s, "shell_exec", True, False)
_track_failure_signal(s, "python_exec", False, True)
check("one recovered, one not → still clamped", s == {"shell_exec"})

print("C. reply language from the person's words")
from orchestrator import reply_language  # noqa: E402
HDR = ("[Attachments in workspace — use these paths directly, do not re-upload:\n"
       "  - uploads/sales_sample.csv (1.7 KB, text/csv)\n]\n\n")
check("English request → English", reply_language("Analyze sales.csv: monthly trend") == "English")
check("English under the header → English", reply_language(HDR + "Analyze uploads/sales.csv") == "English")
check("short Chinese under the English header → Chinese", reply_language(HDR + "分析這個檔案").startswith("Traditional Chinese"))
check("Chinese with a file name → Chinese", reply_language("幫我分析 sales.csv 的每月營收").startswith("Traditional Chinese"))

print("D. an answer that is only a file name")
from models import AgentRole, SubTask, TaskStatus  # noqa: E402
from orchestrator import _answer_not_just_a_path  # noqa: E402


def step(result: str, status=TaskStatus.COMPLETED) -> SubTask:
    st = SubTask(parent_task_id="t", description="d", agent=AgentRole.EXECUTOR, order=0)
    st.result, st.status = result, status
    return st


full = "Report ready.\n| Month | Revenue |\n" + "| 2026-01 | $4,580 |\n" * 8
out = _answer_not_just_a_path("sales_report.html", [step(full), step("ok")])
check("bare file name → fullest step answer + file", out.startswith("Report ready.") and out.endswith("📎 sales_report.html"))
check("real summary kept", _answer_not_just_a_path("Saved to sales_report.html: revenue grew.", [step(full)]) == "Saved to sales_report.html: revenue grew.")
check("failed steps are not used", _answer_not_just_a_path("sales_report.html", [step(full, TaskStatus.FAILED)]) == "sales_report.html")
judged = full + "\n\n[deliverable-judge] sales_report.html: The file is a complete report."
out = _answer_not_just_a_path("sales_report.html", [step(judged)])
check("judge note not shown to the person", "deliverable-judge" not in out and out.startswith("Report ready.") and out.endswith("📎 sales_report.html"))

print()
print("FAILED: " + ", ".join(FAILS) if FAILS else "all passed")
sys.exit(1 if FAILS else 0)
