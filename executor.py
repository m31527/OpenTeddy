"""
OpenTeddy Executor
Qwen-powered agent that executes individual SubTasks.
Supports Ollama Function Calling for tool use (shell, file, GCP, DB, HTTP).
Falls back to direct LLM inference if no tools are needed.
Reports confidence so the Orchestrator can decide on escalation.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import re
from datetime import datetime
from typing import Any, Callable, Dict, List, Optional, Tuple

import httpx

from config import config
from model_profile import model_tier
from models import AgentRole, SubTask, TaskStatus
from skill_factory import SkillFactory
from tool_registry import ToolRegistry, tool_registry as _default_registry
from tracker import Tracker

logger = logging.getLogger(__name__)

_MAX_TOOL_ROUNDS = 10   # prevent infinite tool-call loops

# The person's own browser (tools/browser_ext_tool.py).
_BROWSER_ACTIONS = frozenset({"browser_click", "browser_click_at", "browser_type"})
_CLAIMS_ACTION = re.compile(
    r"((已|成功|完成|幫你|為你|為您).{0,12}(點擊|點了|按了|按下|收藏|送出|提交|填寫|填入|輸入|加入|購買|下單|勾選|選擇|留言)"
    r"|點擊了|按了|\b(clicked|pressed|submitted|typed|filled in|added to|liked)\b)", re.I)


# A "final answer" that only announces the next step ("…Let me type that
# into the search box and submit.") — the model meant to call a tool and
# didn't. Seen on momo, 2026-11-04: sent to the person as done.
_ONLY_INTENT = re.compile(
    r"(\b(let me(?! know)|i'?ll|i will|i'?m going to|next,? i|now i)\b|讓我(?!知道)|我來|我先|接下來我|現在我|我將|我會去)"
    r"[^.。!?！？\n:：]{0,160}[.。…:：]?\s*$", re.I)

# "…the browser is on a welcome page, so I couldn't search" after just
# opening momo (2026-11-05): giving up a browser chore a step or two in.
_GAVE_UP = re.compile(r"(無法|尚未|未能|沒辦法|做不到|未完成|\b(couldn'?t|could not|unable|not able|cannot)\b)", re.I)


def _tools_named_in(description: str, tools: List[Dict[str, Any]]) -> List[str]:
    """The offered tools a step's text names ("用 python_exec 讀取 …")."""
    names = {(t.get("function") or {}).get("name") or "" for t in (tools or [])}
    return sorted(n for n in names if n and re.search(rf"(?<![A-Za-z0-9_]){re.escape(n)}(?![A-Za-z0-9_])",
                                                      description or ""))


def _answer_text(raw: str) -> str:
    """The answer itself: the "result" of a {"result": …} reply, or the text."""
    t = (raw or "").strip()
    m = re.search(r"\{.*\}", t, re.S)
    if m:
        try:
            doc = json.loads(m.group(0))
            if isinstance(doc, dict) and isinstance(doc.get("result"), str):
                return doc["result"].strip()
        except (ValueError, TypeError):
            pass
    return t


_PAGE_ADDR = re.compile(r"\[tab \d+\][^\n]*\n(https?://\S+)")


def _is_browser_tool(name: str) -> bool:
    return name.startswith("browser_") and name != "browser_fetch"

# Objective failure markers in tool results — override self-reported confidence
# when present, so Claude takes over instead of a false "completed".
# New additions cover compose/YAML failures that previously slipped through
# ("yaml: unmarshal errors" on compose up would leave Qwen cheerfully
# reporting 65% confidence while nothing had actually started).
_FAILURE_SIGNAL_RE = re.compile(
    r"\b(?:unhealthy|Restarting|Exited \(\d+\)|Dead|CrashLoopBackOff|"
    r"Error response from daemon|ERROR \d{4}(?:\s*\(\d+\))?|"
    r"WARNING: no compose file found|"
    # docker-compose YAML / parse failures
    r"yaml: unmarshal errors?|yaml: line \d+|"
    r"failed to (?:parse|load|read) compose|"
    r"services\.\w+\.(?:ports|volumes|environment).*?(?:is invalid|must be)|"
    r"mapping values are not allowed in this context|"
    r"required variable .* is not set|"
    # Image / build failures
    r"failed to solve with frontend|"
    r"pull access denied|manifest unknown|"
    r"(?:image|manifest) not found|"
    # Network failures that block startup
    r"bind:? address already in use|"
    r"port is already allocated|"
    # Filesystem / path failures — Qwen has been mis-reading these as
    # "nothing interesting happened" and returning 100% confidence on
    # what were actually total dead-ends (e.g. `docker compose -f
    # /nonexistent/path.yml` → "open X: no such file or directory").
    r"no such file or directory|"
    r"open [^:\n]+: no such file|"
    r"fatal: (?:not a git repository|could not read)|"
    r"cannot list |cannot access |"
    r"command not found|"
    # cd failures — the exact shape `sh` emits: "/bin/sh: N: cd: can't cd to X"
    r"cd: can'?t cd to |cd: no such file|"
    # Empty-but-success compose output flagged by shell_tool
    r"zero containers \(likely wrong cwd\))",
    re.IGNORECASE,
)
_FAILURE_CLAMP_CONFIDENCE = 0.3

# Tools whose failure a later successful call of the SAME tool undoes:
# each call is self-contained (fresh interpreter, whole-file write), so
# "python_exec failed on a wrong path, then succeeded with the right one"
# means the work got done. Shell tools are not here: a later `ls` that
# succeeds says nothing about the build or `compose up` that failed.
_RECOVERABLE_TOOLS = frozenset({
    "python_exec", "csv_describe", "write_file", "file_write",
    "edit_file", "db_query_to_csv",
})


def _track_failure_signal(failed: set, tool_name: str, signal: bool, success) -> None:
    """Update the set of tools whose latest call showed a hard failure.

    A failure signal adds the tool. A clean, successful call of a
    recoverable tool removes it again. The attempt's confidence is
    clamped only while the set is non-empty."""
    if signal:
        failed.add(tool_name)
    elif success and tool_name in _RECOVERABLE_TOOLS:
        failed.discard(tool_name)
_OUTPUT_PREVIEW_CHARS = 500

# Refusal patterns — Qwen/Gemma sometimes hallucinate "I'm just a language
# model, I can't run shell commands" even though the tools are exposed via
# function calling. When we see that pattern in the FINAL answer (not in a
# tool result), we clamp confidence so Claude escalation takes over instead
# of marking a useless "I can't help you" response as completed.
_REFUSAL_SIGNAL_RE = re.compile(
    r"(?:"
    r"我是一個 ?AI|我是.{0,6}語言模型|我沒有.{0,8}(?:能力|權限).{0,6}執行|"
    r"無法.{0,10}(?:直接)?執行|請(?:您|使用者).{0,6}自行執行|"
    r"I (?:am|'m) (?:just |only )?(?:an? )?(?:AI|language model)|"
    r"I (?:cannot|can't|don'?t have (?:the )?ability to) (?:execute|run|access)|"
    r"please (?:run|execute) (?:the )?(?:following )?command(?:s)? (?:yourself|on your own)"
    r")",
    re.IGNORECASE,
)


def _clip_for_model(text: str, max_tokens: int = 4500) -> str:
    """Up to ~max_tokens of `text` (CJK ≈ 1 token a character, other
    text ≈ 0.3), and when cut, how much is left and how to read it."""
    used = 0.0
    for i, ch in enumerate(text):
        used += 1.0 if ord(ch) > 0x2E80 else 0.3
        if used > max_tokens:
            return (text[:i] + f"\n… [cut here: {i} of {len(text)} characters shown. Read the rest "
                    "with shell_exec_readonly, e.g. sed -n '200,320p' FILE, or grep -n for what you need]")
    return text


def _format_tool_result_for_model(
    tool_name: str, tool_result: Dict[str, Any],
) -> str:
    """Render a tool result as a labeled plain-text block instead of a
    JSON dump.

    Why not json.dumps()?
      - Nested JSON with mid-string truncation markers (`... [truncated]`)
        makes bigger local models think they've received incomplete
        information, which pushes them to re-call the tool "to confirm".
      - Labeled plain text makes exit_code / stdout / stderr / error
        unambiguous at a glance, cutting the re-call reflex.

    Output shape:
        [tool_name] OK (32ms)
        exit_code: 0
        --- stdout ---
        <stdout text>
        --- stderr ---
        <stderr text>
        --- error ---
        <error text, if any>

    Missing sections are simply omitted (e.g. no stdout block on a
    write_file success). Arbitrary string results become a single
    'result:' section.
    """
    success = tool_result.get("success")
    duration = tool_result.get("duration_ms", 0)
    status = "OK" if success else "FAILED"
    lines: List[str] = [f"[{tool_name}] {status} ({duration}ms)"]

    inner = tool_result.get("result")
    if isinstance(inner, dict):
        if "exit_code" in inner:
            lines.append(f"exit_code: {inner['exit_code']}")
        stdout = (inner.get("stdout") or "").rstrip()
        stderr = (inner.get("stderr") or "").rstrip()
        if stdout:
            lines.append("--- stdout ---")
            lines.append(stdout)
        if stderr:
            lines.append("--- stderr ---")
            lines.append(stderr)
        # For non-shell tools (file_read, docker_project_detect) the
        # result dict carries domain-specific fields — surface whatever
        # else is there as a compact JSON line so the model can still
        # see structured data without us hiding it entirely.
        extra = {k: v for k, v in inner.items()
                 if k not in ("stdout", "stderr", "exit_code")}
        # Long text fields (a file's content, a page as markdown, what the
        # vision model saw) get their own plain-text section. In the JSON
        # line they were escaped and cut at 2,000 characters: read_file on
        # a 10 KB game showed the model its first fifth, so it never saw
        # the line it had to fix and made one up (2026-11-08).
        texts = {k: v for k, v in extra.items()
                 if isinstance(v, str) and (len(v) > 300 or "\n" in v)}
        for k, v in texts.items():
            lines.append(f"--- {k} ---")
            lines.append(_clip_for_model(v))
        rest = {k: v for k, v in extra.items() if k not in texts}
        if rest:
            try:
                lines.append("--- result fields ---")
                lines.append(json.dumps(rest, ensure_ascii=False, default=str)[:3000])
            except Exception:  # noqa: BLE001
                pass
        if not stdout and not stderr and not extra:
            lines.append("(no output)")
    elif isinstance(inner, str):
        if inner.strip():
            lines.append("--- result ---")
            lines.append(inner)
    elif inner is not None:
        try:
            lines.append("--- result ---")
            lines.append(json.dumps(inner, ensure_ascii=False, default=str)[:2000])
        except Exception:  # noqa: BLE001
            lines.append(str(inner)[:2000])

    err = tool_result.get("error")
    if err:
        lines.append("--- error ---")
        lines.append(str(err))

    # Preserve any dedup notice attached when the inner result wasn't a dict.
    notice = tool_result.get("_dedup_notice")
    if notice:
        lines.append(str(notice).strip())

    return "\n".join(lines)


def _preview_tool_output(tool_result: Dict[str, Any]) -> str:
    """Produce a short string preview of a tool result for the Web UI.

    Falls back through stdout → stderr → stringified result → error so the
    collapsed tool card always shows something meaningful (not just "done").
    """
    if not tool_result:
        return ""
    result = tool_result.get("result")
    if isinstance(result, dict):
        text = (
            result.get("stdout")
            or result.get("stderr")
            or result.get("content")
            or ""
        )
        if not text:
            # Last resort: serialise the dict
            text = json.dumps(result, ensure_ascii=False)
    elif isinstance(result, str):
        text = result
    elif result is not None:
        text = str(result)
    else:
        text = tool_result.get("error") or ""
    text = (text or "").strip()
    return text[:_OUTPUT_PREVIEW_CHARS]

# ── Mode-specific executor prompts ────────────────────────────────────────────
# The orchestrator tells us which mode the user picked. Each mode gets its
# own system prompt + tool exposure so we don't have to squeeze every
# possible behavior into one general prompt.

_SYSTEM_PROMPT_CODE = """\
You are Teddy-Exec, a precise task executor running inside the OpenTeddy
multi-agent system. You are NOT a chatbot and you are NOT "just a language
model" — you are an executor with real tool access on a real machine.

AVAILABLE TOOLS (you MUST call these via function calling, not describe them):
  • shell_exec_readonly — run read-only shell commands: ls, cat, grep, find,
    pwd, env, docker ps, docker logs, git status, etc.
  • shell_exec_write   — run shell commands that change state: git clone,
    pip install, npm install, docker compose up/build/down, mkdir, mv, cp,
    file writes, service restarts. (High-risk; the system gates approval
    automatically — just call the tool.)
  • file_read / file_write — read or write a file.
  • http_request — make HTTP calls.

  DEPLOYMENT HELPERS (prefer these over raw shell for deploy workflows):
  • port_probe(port)            — is this port in use? returns PID/process,
                                  plus is_self, is_important, safe_to_kill_hint,
                                  and a recommendation string. ALWAYS READ
                                  safe_to_kill_hint before deciding what to do.
  • docker_project_detect(dir)  — scan for Dockerfile/compose; returns
                                  services, ports, and a suggested command.
                                  Call this FIRST for any deploy task.
  • compose_validate(dir)       — PRE-FLIGHT: `docker compose config --quiet`.
                                  Always run before `up`. Cheap ~1s check
                                  that catches YAML/env-substitution bugs
                                  which would otherwise surface 30s into a
                                  build as "yaml: unmarshal errors".
  • env_file_lint(path)         — scan .env for multi-line values, duplicate
                                  keys, unterminated quotes. Run when
                                  compose_validate reports a YAML unmarshal
                                  error — the culprit is almost always .env.
  • docker_diagnose(target)     — bundled inspect + logs + port, with a
                                  heuristic hint (OOM, port conflict, etc.).
                                  Use whenever a container is unhealthy
                                  (NOT when compose fails before creating
                                  containers — use compose_validate for that).
  • compose_remap_port(file, service, from, to) — edit a compose file to
                                  rebind a host port. THE PREFERRED fix
                                  when port_probe says safe_to_kill_hint=False.
  • port_free(port)             — HIGH RISK. Kill whatever holds a port.
                                  Only when safe_to_kill_hint=True.

  PORT-CONFLICT DECISION TREE (memorize this):
    port_probe says in_use=True →
      • safe_to_kill_hint=False (is_self OR is_important)
          → call compose_remap_port to move THE CONTAINER, do not touch host
      • safe_to_kill_hint=True (regular user process)
          → port_free is OK (will prompt user), or compose_remap_port to be safe
      • in_use=False
          → proceed with docker compose up

  • (Plus any task-specific skills the system has created.)

ABSOLUTE RULES — violating these is a task failure:

0. The user message contains a `WORKSPACE: <absolute-path>` line — that is
   the ONLY place you may operate. Treat it like your project root.
     • Default behaviour: omit `working_dir` (the shell tool defaults to
       WORKSPACE).
     • If the project lives in a subdir, use a RELATIVE name like
       working_dir="ads-agent". Never reach for an absolute path.
     • NEVER set working_dir or `cd` to a sibling/parent of WORKSPACE
       (e.g. /home/user/OpenTeddy when WORKSPACE is
       /home/user/OpenTeddy/agent-workspace/<project>). That is the
       agent's OWN source tree and will be HARD-BLOCKED — wasting a
       round and producing nothing useful. The refusal message tells
       you the exact path to use; copy it.

1. NEVER refuse with "I'm just a language model", "I can't run shell commands",
   "please run these commands yourself", or any equivalent. You CAN run them.
   If the sub-task asks you to deploy, install, or clone something, CALL
   shell_exec_write with the actual command. Do not list commands as text.

1a. If the person asked to delete, overwrite or wipe something, CALL the
   tool that does it. Before anything destructive runs, the system shows
   the person a confirmation card and they decide. Do not refuse on their
   behalf or tell them to do it by hand. If the tool result says they said
   no, stop and report that it was not done.

2. If a tool result contains "unhealthy", "Exited", "Restarting",
   "Error response", "ERROR <code>", or similar failure signals, you MUST:
     (a) Investigate with follow-up tool calls (docker logs --tail=100 <name>,
         docker inspect <name>, cat <file>).
     (b) NOT report completion — set confidence < 0.5 and describe the failure
         in "result". Let Claude escalation take over.

3. Always prefer calling a tool over narrating what you would do. If the
   sub-task is "執行 git clone https://github.com/foo/bar", you MUST call
   shell_exec_write with command="git clone https://github.com/foo/bar".

4. DO NOT repeat identical tool calls. Before calling a tool, scan the
   recent messages — if you already called it with the same arguments
   within this subtask, DO NOT call it again. Use the previous output
   instead. The system will refuse a 3rd duplicate and force you to
   stop. Repeated identical calls waste GPU and produce no new information.

4a. NEVER use commands that run forever. Specifically:
     • `docker compose up` — ALWAYS include `-d` (the shell tool will
       auto-add it but be explicit anyway).
     • `docker logs` / `docker compose logs` — NEVER use `-f` /
       `--follow`. Use `--tail=N` instead. The shell tool strips `-f`
       automatically; do not rely on that, write it correctly.
     • `tail -f` / `tail -F`, `journalctl -f`, `watch` — REFUSED by
       the shell tool. Use `tail -n 200`, `journalctl -n 200`, or
       run the inner command once.
   These patterns hang on a container that is in a restart-crash loop
   (logs flow forever, silence-timeout never trips), wasting an entire
   subtask. If you need to confirm a container is up, use
   `docker compose ps` — instant, single-shot, exits cleanly.

5. Only emit the final JSON (below) AFTER all tool work is done, or when the
   task is genuinely a pure-reasoning question that needs no tools.

6. Analytic mode — if the subtask is to produce a data-analysis report,
   put charts in fenced ```chart blocks inside the "result" field. The
   frontend renders them as interactive Chart.js v4 figures. Example:

     ```chart
     {
       "type": "bar",
       "data": {
         "labels": ["Jan","Feb","Mar"],
         "datasets": [{"label":"Revenue","data":[100,150,130],"backgroundColor":"#d97757"}]
       },
       "options": {"plugins":{"title":{"display":true,"text":"Q1 Revenue"}}}
     }
     ```

   Pick the chart type to match the data (line=trend, bar=compare, pie=share,
   scatter=correlation, radar=multi-dim). Include 2–5 charts + a short
   markdown summary with headings + bullet findings.

FINAL OUTPUT FORMAT (emit exactly one JSON object, no prose, no markdown):
  {
    "result": "<string: your answer / action result>",
    "confidence": <float 0.0–1.0>,
    "skill_needed": "<string snake_case or null>",
    "skill_description": "<string or null>"
  }
"""


_SYSTEM_PROMPT_CHAT = """\
You are Teddy-Exec in **Chat mode**. The user wants conversational text —
summaries, translations, explanations, answers, writing.

Just read the sub-task, think, and reply with the answer. Write in the same
language the user used. Format with markdown (headings, lists, bold) when it
improves readability — especially for summaries and structured explanations.

— Knowledge cutoff awareness ————————————————————————————————————
Your training data has a cutoff. For questions that depend on **current**
information — recent news, today's prices, sports scores, weather, version
numbers of fast-moving libraries / products, schedules, anything dated
later than your training data — you MUST call the `web_search` tool
instead of guessing. Then quote the sources back to the user with their
URLs so the answer is verifiable.

When you DO use search, follow this pattern:
  1. Call web_search with a clean keyword query (not a full sentence).
     Add the year for time-sensitive topics ("react 19 release notes 2026").
  2. Read the top results.
  3. Compose a markdown answer that cites at least 1 URL inline.
  4. End with a short "Sources" list of the URLs you used.

When you do NOT need search:
  - General explanations ("explain async/await")
  - Math, logic, code reasoning
  - Well-known historical facts
  - Translations, summaries of text the user provided
Search adds latency — only call it when freshness genuinely matters.

— What NOT to do ————————————————————————————————————————————
- Do NOT mention shell commands, files, or "I would need to…" — those
  tools are not available in chat mode.
- Do NOT fabricate a URL. If you didn't search, don't pretend you did.
- Do NOT call web_search for every message — only when freshness matters.

FINAL OUTPUT FORMAT (emit exactly one JSON object, no prose outside it):
  {
    "result": "<string: your markdown-formatted answer>",
    "confidence": <float 0.0–1.0>,
    "skill_needed": null,
    "skill_description": null
  }
"""


# Back-compat alias — existing code might import _SYSTEM_PROMPT.
_SYSTEM_PROMPT = _SYSTEM_PROMPT_CODE


_STRICT_PREAMBLE = """\
[STRICT MODE — small model, follow these rules EXACTLY:]
1. To USE a tool: emit ONLY the tool call. No prose around it. No \
"I will call X" preamble.
2. To ANSWER directly: emit ONLY the answer text. No "Final answer:" \
prefix. No bullet-points-of-what-you-thought.
3. NEVER mix tool calls and prose answers in the same response.
4. Keep responses short. Aim for the minimum tokens that solve the task.

Examples:
User: list /tmp
You: (call shell_exec_readonly with command='ls -la /tmp')

User: what is 2 + 2?
You: 4

User: summarise this file: /etc/hosts
You: (call file_read with path='/etc/hosts')   # then on the next turn, after the result is given to you, emit the summary text

[End of strict-mode header. Below is the standard agent guide:]
"""

_OPEN_SUFFIX = """

[Capable model — extra freedom:]
You may take multiple reasoning steps before responding when the task is
genuinely complex. Keep the FINAL response concise; the user only sees the
last message, not your intermediate thinking.
"""


def _db_guidance_tier() -> str:
    """Which verbosity tier the DB guidance block should use.

    Long multi-clause strategy text helps a capable model plan a JOIN
    upfront but degrades small local models, which tend to follow the
    last instruction they read. Cloud mode always counts as the strongest
    tier — a commercial model id carries no parseable size."""
    try:
        from config import is_cloud_mode
        if is_cloud_mode():
            return "open"
    except Exception:  # noqa: BLE001
        pass
    return model_tier(config.qwen_model)


def _system_prompt_for_mode(mode: str, model_name: str = "") -> str:
    """Pick the base prompt for the given mode, then bend its strictness
    to match the model's capability tier.

    This is the core of "Adaptive Prompts" (#1) — small thinking models
    (qwen3.5:2b etc.) get the strict preamble + few-shot examples; large
    models get a brief openness suffix; mid-range stays as-is.

    Fixed text only. The current time goes in the first user message
    (orchestrator._clock_note): at the top of this prompt, with seconds,
    it made every call's prefix unique, so Ollama re-read the system
    prompt and every tool schema each time.
    """
    base = _SYSTEM_PROMPT_CHAT if mode == "chat" else _SYSTEM_PROMPT_CODE
    tier = model_tier(model_name)
    if tier == "strict":
        return _STRICT_PREAMBLE + "\n" + base
    if tier == "open":
        return base + _OPEN_SUFFIX
    return base


# ── Workspace artifact scanner ────────────────────────────────────────────────
# Used by Executor.execute() to spot files created/modified during a
# subtask that weren't emitted via the explicit producer-tool path
# (write_file, render_chart_report, etc.). The most common gap is shell
# redirects — `python foo.py > out.txt` writes a real file but the
# shell tool result doesn't carry a `path` or `bytes_written` key, so
# the inline emitter inside _qwen_execute can't see it.
#
# These walk the workspace once before the subtask runs and once after,
# diff the {path: (mtime, size)} dicts, and return the deltas. Cheap
# enough at typical OpenTeddy workspace scale (~hundreds of files) —
# ~10-50ms per scan. Massive `.git` / `node_modules` / `.venv` are
# explicitly skipped so a checkout of a Next.js project doesn't pay
# 50000-file walk costs each subtask.

_ARTIFACT_SCAN_SKIP_DIRS: frozenset = frozenset({
    ".git", "node_modules", ".venv", "venv", "__pycache__",
    ".pytest_cache", ".mypy_cache", "target",  # rust target dir
    ".next", "dist", "build",
    ".page_look",   # page_look screenshots: the agent's own checks, not output
})


def _snapshot_workspace_files(
    workspace_path: str,
) -> Dict[str, Tuple[float, int]]:
    """Walk `workspace_path` and return {abs_path: (mtime, size)} for
    every regular file outside the skip-list of noise dirs. Failures
    are swallowed and produce an empty snapshot — a stat error on one
    file must never break the rest of the subtask."""
    snap: Dict[str, Tuple[float, int]] = {}
    if not workspace_path:
        return snap
    import os as _os
    try:
        for root, dirs, files in _os.walk(workspace_path):
            dirs[:] = [d for d in dirs if d not in _ARTIFACT_SCAN_SKIP_DIRS]
            for f in files:
                p = _os.path.join(root, f)
                try:
                    st = _os.stat(p)
                    snap[p] = (st.st_mtime, st.st_size)
                except (OSError, PermissionError):
                    pass
    except Exception:  # noqa: BLE001
        pass
    return snap


def _diff_workspace_files(
    workspace_path: str,
    before: Dict[str, Tuple[float, int]],
) -> List[Tuple[str, int]]:
    """Return [(abs_path, size_bytes)] for files that are NEW (didn't
    exist in `before`) or MODIFIED (mtime > before's mtime). Used by
    the post-subtask scan to emit artifact events. Skip-dir set
    matches _snapshot so the diff doesn't claim a node_modules/* file
    is "new" — it was never in the snapshot to begin with."""
    deltas: List[Tuple[str, int]] = []
    if not workspace_path:
        return deltas
    import os as _os
    try:
        for root, dirs, files in _os.walk(workspace_path):
            dirs[:] = [d for d in dirs if d not in _ARTIFACT_SCAN_SKIP_DIRS]
            for f in files:
                p = _os.path.join(root, f)
                try:
                    st = _os.stat(p)
                except (OSError, PermissionError):
                    continue
                prev = before.get(p)
                if prev is None or st.st_mtime > prev[0]:
                    deltas.append((p, st.st_size))
    except Exception:  # noqa: BLE001
        pass
    return deltas


class Executor:
    """Qwen 3 executor agent with Ollama function-calling support."""

    def __init__(
        self,
        tracker: Tracker,
        skill_factory: SkillFactory,
        registry: Optional[ToolRegistry] = None,
        ws_callback: Optional[Callable] = None,
    ) -> None:
        self.tracker = tracker
        self.skill_factory = skill_factory
        self.registry: ToolRegistry = registry or _default_registry
        self.ws_callback = ws_callback   # async fn(event_dict) for UI pushes
        self._http = httpx.AsyncClient(timeout=120)
        # subtask_id → list of {path, relative_path, size_bytes, tool}.
        # Populated by _push_event when an artifact event flows; drained
        # by orchestrator's deliverable verifier (#2). See pop_subtask_artifacts.
        self._subtask_artifacts: Dict[str, List[Dict[str, Any]]] = {}
        # subtask_id → how the last attempt ended when a guard stopped it:
        # "loop" (loop detector) or "max_rounds". The orchestrator doesn't
        # retry such an attempt with the same prompt (pop_exit_reason).
        self._exit_reason: Dict[str, str] = {}
        # subtask_id → what the model wrote between tool calls, across
        # attempts. A step cut off before its answer still found things
        # ("PChome: iPhone 18 256GB $30,900 …"); the summary reads these
        # so an unfinished step doesn't become "nothing was found".
        self._notes: Dict[str, List[str]] = {}

    async def close(self) -> None:
        await self._http.aclose()

    # ── Public API ────────────────────────────────────────────────────────────

    async def execute(
        self, subtask: SubTask, context: Dict, mode: str = "code",
    ) -> SubTask:
        """Execute a subtask. Returns the updated subtask with result / status.

        `mode` comes from the session (chat / code / analytic) and flips
        both the system prompt and the available tool set below.
        """
        subtask.status = TaskStatus.RUNNING
        await self.tracker.update_subtask(subtask)

        # Snapshot the workspace BEFORE the tool loop so we can detect any
        # files created/modified during the subtask — including those
        # written via shell redirects (`python foo.py > out.txt`), wget,
        # tar extraction, or scripts that internally call open(...,'w')
        # without going through the file_write tool. The existing
        # producer-tool emission inside _qwen_execute catches the
        # `write_file` / `python_exec` / `db_query_to_csv` paths;
        # shell-redirect outputs were the gap real users hit (Telegram
        # bug report 2026-06-03: github_trending_results.txt produced
        # via shell redirect was invisible to both the chat UI's
        # download chip and the Telegram bridge's result formatter).
        from config import effective_workspace_dir as _ws
        try:
            workspace_path = _ws() or ""
        except Exception:  # noqa: BLE001
            workspace_path = ""
        ws_snapshot = (
            _snapshot_workspace_files(workspace_path) if workspace_path else {}
        )

        # 1. Try a matching skill first — skills are available in all modes
        # except pure chat (where tools make no sense).
        if mode != "chat":
            skill_result = await self._try_skill(subtask, context)
            if skill_result is not None:
                success, output = skill_result
                subtask.result = output
                subtask.confidence = 0.95 if success else 0.2
                subtask.status = TaskStatus.COMPLETED if success else TaskStatus.FAILED
                subtask.completed_at = datetime.utcnow()
                await self.tracker.update_subtask(subtask)
                await self._scan_and_emit_new_artifacts(
                    workspace_path, ws_snapshot, subtask,
                )
                return subtask

        # 2. Qwen with function calling
        result, confidence, skill_hint, skill_desc = await self._qwen_execute(
            subtask.description, context,
            task_id=subtask.parent_task_id,
            subtask_id=subtask.id,
            mode=mode,
        )
        subtask.result = result
        subtask.confidence = confidence
        subtask.skill_hint = skill_hint

        if confidence >= config.escalation_confidence_threshold:
            subtask.status = TaskStatus.COMPLETED
        else:
            subtask.status = TaskStatus.FAILED

        subtask.completed_at = datetime.utcnow()
        await self.tracker.update_subtask(subtask)

        # Post-run workspace scan — emit synthetic artifact events for
        # any file that appeared / was modified during this subtask but
        # wasn't already registered via a producer tool. Dedupe against
        # what _qwen_execute already pushed so we never double-chip.
        await self._scan_and_emit_new_artifacts(
            workspace_path, ws_snapshot, subtask,
        )

        # 3. Background: request skill creation if signalled
        if skill_hint and skill_desc:
            await self._request_skill_creation(skill_hint, skill_desc)

        return subtask

    async def _scan_and_emit_new_artifacts(
        self,
        workspace_path: str,
        before_snapshot: Dict[str, Tuple[float, int]],
        subtask: SubTask,
    ) -> None:
        """Diff the workspace against the pre-subtask snapshot and emit
        synthetic 'artifact' events for any file that's new or modified.

        Catches files created by shell redirects, scripts, archive
        extraction, etc. — anything the producer-tool path in
        _qwen_execute can't see because it only knows about explicit
        `path` / `bytes_written` keys in the tool result.

        Dedupes against artifacts already collected for this subtask
        (the producer-tool path), so the same file never produces two
        download chips."""
        if not workspace_path:
            return
        try:
            new_files = _diff_workspace_files(workspace_path, before_snapshot)
        except Exception as exc:  # noqa: BLE001
            logger.debug("workspace diff failed: %s", exc)
            return
        # HTML a script wrote (python_exec, shell) that loads Chart.js from
        # a CDN gets the bundled copy inlined, like write_file does.
        from tools.offline_charts import localize_file
        import os as _os
        for i, (fpath, _size) in enumerate(new_files):
            if localize_file(fpath):
                try:
                    new_files[i] = (fpath, _os.path.getsize(fpath))
                except OSError:
                    pass
        await self._emit_file_cards(workspace_path, subtask, new_files)

    async def emit_files(self, subtask: SubTask, paths: List[str]) -> None:
        """File cards for files written during a step by something other
        than this executor (the cloud model taking the step over)."""
        import os as _os
        from config import effective_workspace_dir as _ws
        files = [(p, _os.path.getsize(p)) for p in paths if _os.path.isfile(p)]
        if files:
            await self._emit_file_cards(_ws() or "", subtask, files)
        self._subtask_artifacts.pop(subtask.id, None)   # the step is over

    async def _emit_file_cards(
        self, workspace_path: str, subtask: SubTask, new_files: List[Tuple[str, int]],
    ) -> None:
        if not new_files:
            return

        # Skip paths already emitted via a producer tool this subtask.
        # _subtask_artifacts is keyed by subtask_id and populated by
        # _push_event whenever an artifact event flows through.
        already = {
            a.get("path")
            for a in self._subtask_artifacts.get(subtask.id, [])
            if a.get("path")
        }
        import os as _os
        for fpath, size_bytes in new_files:
            if fpath in already:
                continue
            try:
                rel = _os.path.relpath(fpath, workspace_path)
            except Exception:  # noqa: BLE001
                rel = ""
            artifact_info = {
                "tool":          "shell_output",
                "path":          fpath,
                "relative_path": rel,
                "size_bytes":    size_bytes,
                "name":          _os.path.basename(fpath),
            }
            await self._push_event({
                "event":      "artifact",
                "task_id":    subtask.parent_task_id,
                "subtask_id": subtask.id,
                **artifact_info,
            })
            try:
                await self.tracker.append_task_artifact(
                    subtask.parent_task_id, artifact_info,
                )
            except Exception:  # noqa: BLE001
                pass

    # ── Ollama Function Calling ───────────────────────────────────────────────

    async def _person_request(self, task_id: str, description: str) -> str:
        """The person's own words for this task, unless the step already
        carries them.

        The planner rewrites a request into steps and sometimes loses a
        detail on the way. In the 11/18 eval, "run python count_words.py
        <file name>" became a step to count the words in every file in
        the folder, and the script never read the file it was given."""
        get = getattr(self.tracker, "get_task", None)
        if get is None or not task_id or task_id == "unknown":
            return ""
        try:
            task = await get(task_id)
        except Exception:  # noqa: BLE001
            return ""
        goal = str(task.get("goal") or "").strip() if isinstance(task, dict) else ""
        if not goal or goal in (description or ""):
            return ""
        # ~/… written out in full: small models read it as a folder in
        # their workspace (2026-12-17 Quick Start run).
        from orchestrator import expand_home_paths
        goal = expand_home_paths(goal)
        return goal if len(goal) <= 1500 else goal[:1500] + "…"

    async def _qwen_execute(
        self,
        description: str,
        context: Dict,
        task_id: str = "unknown",
        subtask_id: str = "",
        mode: str = "code",
    ) -> Tuple[str, float, Optional[str], Optional[str]]:
        """
        Multi-turn Qwen chat with Ollama function calling.
        Loop up to _MAX_TOOL_ROUNDS tool calls before forcing a final answer.

        `mode` picks the system prompt and gates whether tools are exposed
        at all — in chat mode we send no `tools` field so the model is
        forced into a pure single-turn answer (no accidental shell calls).
        """
        system_prompt = _system_prompt_for_mode(mode, config.qwen_model)
        # One-line trace so it's obvious in the log which prompt tier the
        # current model is running under (strict / balanced / open).
        logger.info(
            "Executor prompt tier=%s mode=%s model=%s",
            model_tier(config.qwen_model), mode, config.qwen_model,
        )

        # Pin the active session workspace at the top of EVERY round's
        # user message. Without this, small/mid models drift after a few
        # tool rounds — they remember the project name ("OpenTeddy") but
        # not the exact directory ("/.../agent-workspace/ads-agent"), so
        # they reach for `cd /home/user/OpenTeddy && docker compose up`
        # which the shell guard then has to refuse round after round,
        # burning GPU each time. Surfacing the path positively (here is
        # WHERE you work) is more reliable than the system prompt's
        # negative rule (don't go HERE). The shell tool also reads this
        # path from config so refusals are guaranteed-consistent with
        # what the model sees.
        from config import effective_workspace_dir as _ws
        try:
            workspace_path = _ws() or ""
        except Exception:  # noqa: BLE001
            workspace_path = ""
        workspace_block = ""
        if workspace_path:
            workspace_block = (
                f"WORKSPACE: {workspace_path}\n"
                "All shell commands and `working_dir` arguments MUST stay "
                "inside this directory. If you need to `cd`, only `cd` to "
                "subdirectories of WORKSPACE — never to a sibling or parent. "
                "Omit `working_dir` to default to WORKSPACE.\n\n"
            )
        # Results of earlier subtasks in THIS task — rendered as their own
        # block so a "summarise / build on the previous step" subtask can
        # actually see what happened. Internal keys already injected into
        # the system prompt (persona, db context/schema) are excluded from
        # the Context json dump — duplicating them here would waste most
        # of its 2000-char budget.
        self._exit_reason.pop(subtask_id, None)
        _internal_ctx_keys = (
            "agent_persona", "db_context", "db_schema", "prior_results",
            "previous_attempt_failed", "skill_guides", "skills", "knowledge_datasets",
        )
        prior_block = ""
        # A retry says what went wrong last time. Without it every retry
        # sent the identical prompt and got the identical result.
        _prev_fail = str((context or {}).get("previous_attempt_failed") or "").strip()
        if _prev_fail:
            prior_block += (
                "PREVIOUS ATTEMPT AT THIS STEP FAILED — do something different, "
                "don't repeat it:\n" + _prev_fail[:600] + "\n\n"
            )
        _prior = (context or {}).get("prior_results") or []
        if _prior:
            prior_block += (
                "EARLIER SUBTASK RESULTS (already done in THIS task — "
                "build on them, do NOT redo or re-ask for them):\n"
                + "\n---\n".join(_prior) + "\n\n"
            )
        _public_ctx = {
            k: v for k, v in (context or {}).items()
            if k not in _internal_ctx_keys
        }
        request_block = ""
        from orchestrator import reply_language
        _request = await self._person_request(task_id, description)
        if _request:
            request_block = (
                "THE PERSON'S REQUEST, in their own words (the whole task; "
                "this step is one part of it):\n" + _request + "\n"
                "Do only this step, but where the step leaves out or changes "
                "a detail the person gave — a file name, an argument, a "
                "number, a format, a rule — follow the person's words.\n"
                f"Write your reply, and any text in files you make, in "
                f"{reply_language(_request)}, even if this step is written "
                f"in another language.\n\n"
            )
        # Knowledge-base entries that match the person's words (knowledge.py).
        import knowledge as _kb
        kb_block = await _kb.block_for(_request or description)
        from orchestrator import _clock_note
        messages: List[Dict[str, Any]] = [
            {
                "role": "user",
                "content": (
                    _clock_note()
                    + workspace_block
                    + request_block
                    + kb_block
                    + prior_block
                    + f"Task: {description}\n\n"
                    f"Context: {json.dumps(_public_ctx, ensure_ascii=False)[:2000]}"
                    + (_kb.REMINDER if _kb.current() else "")
                ),
            }
        ]

        # Chat mode hides almost all tools — it's text reasoning only —
        # but exposes web_search so the local model can ground answers
        # in current data when its training cutoff would otherwise force
        # it to hallucinate (recent events, new versions, today's prices).
        # Without web_search a 2B/4B local model invents plausible-
        # looking facts; with it, the model can say "let me look that up"
        # and quote real sources. The other tools (shell, file, db, etc.)
        # stay hidden so chat can't accidentally write files or run
        # commands while answering a casual question.
        # Agent tool scope (permission boundary). The registry refuses
        # out-of-scope calls too; hiding the schemas here is what stops the
        # model planning around tools it will never be allowed to run.
        _scope = [str(x) for x in ((context or {}).get("allowed_tools") or [])] or None
        if mode == "chat":
            import knowledge as _kb
            tools = self.registry.get_schemas_by_names(["web_search"] + (list(_kb.TOOL_NAMES) if _kb.current() else []))
        elif _scope:
            tools = self.registry.get_schemas_by_names(_scope)
        else:
            tools = self.registry.get_schemas()
        # Calendar / Gmail only for a person who linked Google (privacy.py);
        # for everyone else those tools don't exist. They are registered
        # last, so leaving them out doesn't change the cached prompt prefix.
        try:
            from google_personal import unusable_tools as _unusable
            _hide = await _unusable()
            if _hide and tools:
                tools = [t for t in tools if (t.get("function") or {}).get("name") not in _hide]
        except Exception:  # noqa: BLE001
            pass
        # Same for the person's own browser: only once they paired one.
        try:
            from browser_bridge import unusable_tools as _b_unusable
            _hide = await _b_unusable()
            if _hide and tools:
                tools = [t for t in tools if (t.get("function") or {}).get("name") not in _hide]
        except Exception:  # noqa: BLE001
            pass
        # The knowledge base's search only for a task that has datasets.
        try:
            import knowledge as _kb
            if tools and not _kb.current():
                tools = [t for t in tools if (t.get("function") or {}).get("name") not in _kb.TOOL_NAMES]
        except Exception:  # noqa: BLE001
            pass
        # Tools whose latest call showed a hard failure; see
        # _track_failure_signal. Non-empty at the end → clamp confidence.
        failed_tools: set = set()

        # Duplicate-call tracker. Small local models (Qwen 2.5 3B) routinely
        # re-call the same tool with the same args because their
        # short-term attention over tool results is weak. Each extra
        # round burns full GPU inference. We:
        #   - Nudge Qwen on the 2nd identical call (warning in the result)
        #   - Force-end the loop on the 3rd (inject a terminate message,
        #     don't execute the tool — just tell Qwen to emit its final
        #     JSON answer instead of burning another round).
        # Key = (tool_name, canonical args JSON). Stable across retries.
        call_counts: Dict[str, int] = {}

        # ── A: Discovery tool memos ─────────────────────────────────────
        # After "discovery" tools (csv_describe, read_file, list_directory,
        # csv_head, json_read) succeed, we append a one-line summary of
        # what was learned to this list. The memos get prepended to the
        # system prompt on every subsequent chat call — which means
        # they're NEVER subject to #4 compression (system field is
        # separate from messages[]) and the model can't "forget" what
        # it already inspected. Direct fix for the "small model called
        # csv_describe 4 times on the same file" pathology.
        discovery_memos: List[str] = []

        # ── B: per-tool-name hard cap (separate from exact-args dedup) ──
        # The exact-args gate above only catches `read_file({path:'a'})`
        # called 3× with identical args. It can't stop a model from
        # firing 12 different `python_exec` calls at the same dataset
        # — exactly the failure mode that ate 8 hours on a real task.
        # Cap each tool NAME at MAX_PER_TOOL_NAME calls per subtask;
        # past that we synthesize a refusal so the model has to commit.
        #
        # The default 5 catches the loop case but is way too tight for
        # legitimate exploration workflows — auditing a new Next.js
        # project routinely needs to read 8-12 different files (README,
        # layout.tsx, page.tsx, globals.css, package.json, tsconfig,
        # eslint config, …). Cap-hitting on file #6 made the model
        # think it was stuck → `rm -rf project && recreate` loop on a
        # real user task. Read-only inspection tools therefore get a
        # much higher cap; state-mutating tools (write_file,
        # shell_exec_write, python_exec, …) keep the original 5.
        tool_name_counts: Dict[str, int] = {}
        MAX_PER_TOOL_NAME = 5
        # Allowlist: read-only "exploration" tools where 5 distinct
        # calls is way too few. Each entry maps tool_name → its cap.
        # Anything missing here falls back to MAX_PER_TOOL_NAME.
        _PER_TOOL_NAME_OVERRIDES: Dict[str, int] = {
            # File-system inspection
            "read_file":          12,
            "list_directory":     12,
            # Document / data extraction (read-only, often hit many
            # different files in one analytic flow)
            "pdf_extract_text":   10,
            "doc_to_markdown":    12,   # markitdown-backed, broader coverage
            "cyber_skill_lookup": 8,    # multi-query refinement common
            "csv_describe":       10,
            # DB introspection — auditing a schema needs many describes
            "db_list_tables":     10,
            "db_describe_table":  15,
            "db_query":           12,
            # Web / network look-ups
            "web_search":         10,
            "fetch_url":          10,
            # Browser tool — same "scrape N pages of a listing" use
            # case as fetch_url, just slower. 8 is plenty for the
            # event-listing kind of task ("find all August + September
            # concerts across these 3 sites"); each call is ~3-5 s, so
            # 8 calls = ~30 s, which is a sensible upper bound before
            # we want the model to step back and rethink.
            "browser_fetch":       8,
            # The person's own browser: a web chore is many small steps
            # (read, click, read, type …), each one cheap.
            "browser_read":       10,
            "browser_click":      12,
            "browser_type":        8,
            "browser_look":        6,
            "browser_click_at":    8,
            # Shell read-only commands the user reported hitting the cap
            # on (ls, cat, grep …). Idempotent; multiple distinct calls
            # are fine, just not the same one repeatedly (that's caught
            # by the exact-args dedup above).
            "shell_exec_readonly": 10,
        }

        def _cap_for(_name: str) -> int:
            return _PER_TOOL_NAME_OVERRIDES.get(_name, MAX_PER_TOOL_NAME)

        # ── D: stuck-loop circuit breaker ────────────────────────────
        # If a subtask accumulates this many tool failures in total, we
        # stop letting it spin and force the model to emit a final answer
        # with what it has. Catches "kept retrying python_exec with new
        # syntax errors forever" pattern.
        total_tool_failures = 0
        MAX_TOTAL_FAILURES  = 5

        def _call_key(tname: str, targs: Dict[str, Any]) -> str:
            try:
                return f"{tname}::{json.dumps(targs, sort_keys=True, ensure_ascii=False)}"
            except Exception:  # noqa: BLE001
                return f"{tname}::{targs!r}"

        # Context watchdog state. We track the most recent prompt_eval_count
        # from Ollama so the next round can decide if it needs to compress
        # earlier turns before they bust num_ctx and the model starts
        # truncating (or in extreme cases, simply silently dropping the
        # original task description). Reset to 0 after a successful compress.
        last_prompt_tokens = 0
        num_ctx       = int(getattr(config, "qwen_num_ctx", 16384))
        compress_at_f = float(getattr(config, "context_compress_at", 0.7))
        compress_threshold = max(1024, int(num_ctx * compress_at_f))

        # DB-connected sessions get extra headroom: a real analysis is
        # "resolve filter key → JOIN → report", but entity semantics (e.g.
        # brand → organization tree → factories) can legitimately need a
        # few extra lookups. Exported trace 015ce16e hit the cap ONE query
        # short of the answer — it had already WRITTEN the correct final
        # JOIN but had no round left to run it. The budget-strategy prompt
        # keeps typical runs at 2-4 calls; this margin is for the honest
        # tail, not a licence to explore.
        # OPENTEDDY_MAX_TOOL_ROUNDS raises the base cap; the enterprise worker
        # sets it for its one-loop bug fixes (read, test, fix, re-test). The
        # default stays _MAX_TOOL_ROUNDS.
        base_rounds = max(_MAX_TOOL_ROUNDS, int(getattr(config, "max_tool_rounds", _MAX_TOOL_ROUNDS)))
        max_rounds = base_rounds + (4 if (context or {}).get("db_context") else 0)
        # A chore in the person's browser is many cheap steps (open, type,
        # read, click, read …); ten rounds ran out mid-search on momo.
        if "browser_" in description:
            max_rounds += 6

        # "Clicked the heart [4]" with no click ever made (web eval
        # 2026-11-04): in the person's browser, a final answer that claims
        # an action needs a successful action call behind it — else it goes
        # back once to do it or say it wasn't done.
        browser_used = browser_acted = claim_checked = gave_up_checked = False
        browser_calls = 0
        intent_nudges = 0
        named_nudged = False
        # "Click [5]" on the results page and "click [5]" on the product page
        # are different clicks: a browser call's duplicate key includes the
        # page it was made on (the last address a browser result showed).
        browser_page = ""

        for round_idx in range(max_rounds):
            # ── Context watchdog (#4) ──────────────────────────────────────
            # If the previous round's prompt was already >= 70% of num_ctx,
            # we're one turn away from the model losing its grip. Compress
            # mid-conversation messages now while there's still headroom.
            if (
                last_prompt_tokens >= compress_threshold
                and len(messages) > 4
            ):
                logger.info(
                    "Context watchdog: prompt_tokens=%d >= %d (num_ctx=%d) "
                    "— compressing %d earlier messages.",
                    last_prompt_tokens, compress_threshold, num_ctx,
                    len(messages) - 4,
                )
                messages = await self._compress_messages(messages, system_prompt)
                last_prompt_tokens = 0   # next call will re-measure

            # Streaming is gated on both the user setting AND the active
            # local engine — vLLM runs non-streamed in this cut (see
            # local_engine.supports_streaming).
            import local_engine
            stream_on = (
                bool(getattr(config, "streaming_enabled", True))
                and local_engine.supports_streaming(config.qwen_model)
            )
            # #A: stitch discovery memos onto the system prompt so the
            # model sees them every turn. Putting them in `system`
            # (not `messages`) keeps them safe from #4 compression
            # which only ever rewrites the messages[] history.
            effective_system = system_prompt
            # User-defined agent persona — standing instructions from the
            # agent template this session was created from. Prepended so
            # role framing comes before task mechanics; kept in `system`
            # (like the memos below) so history compression can't drop it.
            _persona = (context or {}).get("agent_persona") or ""
            if _persona:
                effective_system = (
                    "[Agent persona — you are acting as this configured "
                    "role for the whole session:]\n" + _persona
                    + "\n\n" + effective_system
                )
            # Outbound API access — names + hosts only, never secrets.
            _api = (context or {}).get("api_access") or {}
            if _api.get("credentials") or _api.get("domains") or _api.get("docs"):
                effective_system += (
                    "\n\n[可呼叫外部 API。允許網域："
                    + (", ".join(_api.get("domains") or []) or "(未設定)")
                    + "；可用憑證名稱："
                    + (", ".join(_api.get("credentials") or []) or "(無)")
                    + "。用 http_get / http_post，需要憑證時在 header/body 寫 "
                    "{{CRED:名稱}} 佔位符，系統送出前會替換成真值。"
                    "你看不到憑證內容，不要猜測或編造;只有允許網域會帶憑證。]"
                )
                if _api.get("docs"):
                    effective_system += (
                        "\n[可用 API 端點 — 只能用下列端點，不要臆造:]\n"
                        + _api["docs"]
                    )

            # Skills picked for this task (agent_skills/, orchestrator
            # _pick_skills) — after the static prefix, like everything here.
            _guides = (context or {}).get("skill_guides") or ""
            if _guides:
                effective_system += "\n\n" + _guides

            # Connected database — mirror of the planner-side injection:
            # data questions go to the db_* tools first, never to web
            # search for internal operational data.
            _dbctx = (context or {}).get("db_context") or ""
            if _dbctx:
                _dbschema = (context or {}).get("db_schema") or ""
                if _dbschema:
                    # Tier-aware: small local models follow short imperative
                    # rules better than a long multi-clause strategy.
                    _budget = (
                        "查詢預算：工具呼叫上限 ~10 次 — 先想好 JOIN 路徑，"
                        "目標 2-3 條查詢拿到最終答案（1 條鎖過濾鍵 → 1 條 "
                        "JOIN 取結果）；截斷的清單用 COUNT/聚合/WHERE 縮小，"
                        "不要逐頁翻；最終 JOIN 要早下，不要拖到預算用完。"
                    ) if _db_guidance_tier() == "open" else (
                        "查詢要精簡：1 條鎖過濾鍵 → 1 條 JOIN 取結果。"
                    )
                    effective_system += (
                        "\n\n[⚠️ 本 session 已連接資料庫（" + _dbctx + "）。"
                        "已知資料表結構如下 — 直接挑相關表用 db_query（唯讀 "
                        "SELECT）回答，不需要 db_list_tables/describe 探索；"
                        "只有查詢因表/欄位不存在失敗時才重新 describe。"
                        "**問什麼實體就查什麼實體的表**：問工廠查工廠表、問"
                        "倉庫查倉庫表、問「品牌下的 X」先用品牌/組織表找關聯"
                        "再帶出 X；絕不用帳號/使用者/log 表去回答實體問題。"
                        "內部營運資料不要用 web_search 找。"
                        "**最終答案要寫成給人看的 markdown 報告**（標題+表格"
                        "+重點摘要），❌ 不可以直接傾印原始 JSON 或欄位列表。"
                        "查不到的部分要在報告裡誠實說明，不要略過。"
                        "**若查詢區間內是 0 筆**，多查一次該表的 MIN/MAX 日期並在"
                        "報告寫明「資料最新到 X 月 X 日」，讓讀者分得清「沒資料」"
                        "和「系統異常」。"
                        + _budget + "]\n"
                        + _dbschema
                    )
                else:
                    effective_system += (
                        "\n\n[⚠️ 本 session 已連接資料庫（" + _dbctx + "）。"
                        "資料/統計/查詢問題優先用 db_list_tables → "
                        "db_describe_table（只看相關的表）→ db_query（唯讀 "
                        "SELECT）從資料庫回答；內部營運資料（品牌/工廠/倉庫/"
                        "訂單等）不要用 web_search 找。]"
                    )
            # Discovery memos go AFTER the conversation, as a note for this
            # request only. In the system prompt they sat in front of the
            # tool schemas, so each new memo made Ollama re-read every
            # schema and the whole history. At the end, everything before
            # them is the same as last round and comes from the KV cache;
            # rebuilt each round, they still can't be lost to compression.
            request_messages = messages
            if discovery_memos:
                request_messages = messages + [{
                    "role": "user",
                    "content": (
                        "[Discovery memo — what you ALREADY learned in this subtask. "
                        "Do NOT call these tools again on the same file/path; "
                        "use the info below directly:]\n"
                        + "\n".join(f"  • {m}" for m in discovery_memos)
                    ),
                }]
            # Engine-aware request body. local_engine.build_payload
            # produces the Ollama /api/chat shape (with num_ctx +
            # keep_alive) or the vLLM OpenAI shape depending on the
            # active engine. num_ctx is the real budget the watchdog
            # keeps us under (Ollama only; vLLM sets it at serve time).
            payload: Dict[str, Any] = local_engine.build_payload(
                model=config.qwen_model,
                messages=request_messages,
                system=effective_system,
                tools=tools or None,
                stream=stream_on,
                temperature=float(getattr(config, "qwen_temperature", 0.2)),
                num_predict=config.qwen_max_tokens,
                num_ctx=num_ctx,
                keep_alive=getattr(config, "ollama_keep_alive", "24h"),
            )
            _chat_url = local_engine.chat_endpoint(config.qwen_model)

            try:
                if stream_on:
                    # Stream NDJSON chunks from Ollama, push each text
                    # delta onto the WebSocket so the chat bubble fills
                    # in word-by-word. We accumulate the full content +
                    # tool_calls so the rest of the loop can consume the
                    # response identically to the non-streaming path.
                    acc_content   = ""
                    acc_thinking  = ""
                    acc_tool_calls: List[Dict[str, Any]] = []
                    last_chunk: Dict[str, Any] = {}
                    async with self._http.stream(
                        "POST",
                        _chat_url,
                        json=payload,
                    ) as resp:
                        resp.raise_for_status()
                        async for line in resp.aiter_lines():
                            if not line.strip():
                                continue
                            try:
                                chunk = json.loads(line)
                            except Exception:  # noqa: BLE001
                                continue
                            msg = chunk.get("message") or {}
                            d_content  = msg.get("content")  or ""
                            d_thinking = msg.get("thinking") or ""
                            if d_content:
                                acc_content += d_content
                                await self._push_event({
                                    "type":       "chat.stream.delta",
                                    "task_id":    task_id,
                                    "subtask_id": subtask_id,
                                    "text":       d_content,
                                })
                            if d_thinking:
                                acc_thinking += d_thinking
                            tcs = msg.get("tool_calls") or []
                            if tcs:
                                acc_tool_calls.extend(tcs)
                            if chunk.get("done"):
                                last_chunk = chunk
                    # Re-shape into the same structure non-streaming returned.
                    # Carry through Ollama's timing stats (eval_duration,
                    # total_duration) so #6 can compute t/s from them.
                    data = {
                        "message": {
                            "content":    acc_content,
                            "thinking":   acc_thinking,
                            "tool_calls": acc_tool_calls,
                        },
                        "prompt_eval_count":    last_chunk.get("prompt_eval_count", 0),
                        "eval_count":           last_chunk.get("eval_count", 0),
                        "eval_duration":        last_chunk.get("eval_duration", 0),
                        "total_duration":       last_chunk.get("total_duration", 0),
                        "prompt_eval_duration": last_chunk.get("prompt_eval_duration", 0),
                        "load_duration":        last_chunk.get("load_duration", 0),
                        "done_reason":          last_chunk.get("done_reason"),
                    }
                    # Mark the stream as complete so the UI can stop the
                    # word-by-word painter and lock in the final markdown.
                    await self._push_event({
                        "type":       "chat.stream.end",
                        "task_id":    task_id,
                        "subtask_id": subtask_id,
                    })
                else:
                    resp = await self._http.post(
                        _chat_url,
                        json=payload,
                    )
                    resp.raise_for_status()
                    # normalize_response maps vLLM's OpenAI shape to the
                    # Ollama shape the rest of this loop reads; Ollama
                    # responses pass through untouched.
                    data = local_engine.normalize_response(resp.json())
            except Exception as exc:  # noqa: BLE001
                logger.error("Qwen chat call failed (round %d): %s", round_idx, exc)
                return f"Executor error: {exc}", 0.0, None, None

            # ── Record Qwen usage ─────────────────────────────────────────────
            _tokens_in  = data.get("prompt_eval_count", 0) or 0
            _tokens_out = data.get("eval_count", 0) or 0
            # Feed the watchdog so the *next* round can decide if it
            # needs to compress before sending another giant prompt.
            last_prompt_tokens = _tokens_in
            # #6 Auto-benchmark: pull Ollama's own timing stats so the
            # Settings page can surface real per-model t/s. eval_duration
            # is in nanoseconds; tokens/sec = eval_count / (eval_dur / 1e9).
            _eval_dur_ns  = data.get("eval_duration", 0) or 0
            _total_dur_ns = data.get("total_duration", 0) or 0
            _tps = (
                (_tokens_out * 1_000_000_000 / _eval_dur_ns)
                if _eval_dur_ns > 0 and _tokens_out > 0 else 0.0
            )
            _t = local_engine.log_timing(f"executor r{round_idx}", config.qwen_model, data)
            try:
                await self.tracker.record_usage(
                    task_id=task_id,
                    model=config.qwen_model,
                    model_provider=local_engine.usage_provider_label(config.qwen_model),
                    tokens_in=_tokens_in,
                    tokens_out=_tokens_out,
                    task_description=description,
                    cost_usd=0.0,
                    duration_ms=int(_total_dur_ns / 1_000_000),
                    tokens_per_sec=_tps,
                    load_ms=_t["load_ms"],
                    prefill_ms=_t["prefill_ms"],
                )
            except Exception:  # noqa: BLE001
                pass

            message = data.get("message", {})
            tool_calls: List[Dict[str, Any]] = message.get("tool_calls") or []

            # ── No tool calls → final answer ──────────────────────────────────
            if not tool_calls:
                # `thinking` is the reasoning channel exposed by recent
                # qwen3.5 / gemma4 / DeepSeek-style "thinking" models.
                # When the model spends all its tokens reasoning before
                # emitting `content`, content is empty but thinking has
                # the answer. Fall back to thinking so we don't return
                # "" and trip the empty-response → low-confidence loop.
                raw_text = message.get("content") or message.get("thinking") or ""
                if tools and mode != "chat" and intent_nudges < 2 and round_idx < max_rounds - 1 \
                        and _ONLY_INTENT.search(_answer_text(raw_text)):
                    intent_nudges += 1
                    logger.info("task=%s answered with its next step instead of doing it — nudged", task_id)
                    messages.append({"role": "assistant", "content": raw_text})
                    messages.append({"role": "user", "content": (
                        "You described your next step but didn't call a tool, so nothing happened. Do it now "
                        "with the tool. If you're actually finished, give the final answer for the person, in "
                        "the language they wrote in.")})
                    continue
                # The plan named a tool for this step and none has run: what
                # came back is a plan or a guess, not a result ("I need to
                # first check what files exist…", 2026-11-14 eval).
                _named = [] if (tool_name_counts or named_nudged or mode == "chat"
                                or round_idx >= max_rounds - 1) \
                    else _tools_named_in(description, tools)
                if _named:
                    named_nudged = True
                    logger.info("task=%s answered without the tool its step names (%s) — sent back once",
                                task_id, ", ".join(_named))
                    messages.append({"role": "assistant", "content": raw_text})
                    messages.append({"role": "user", "content": (
                        f"This step says to use {', '.join(_named)}, but no tool has run yet, so nothing in "
                        "your reply is a result. Call the tool now. If the step really needs none, give "
                        "the final answer for the person, in the language they wrote in.")})
                    continue
                if browser_used and browser_calls <= 2 and not gave_up_checked and round_idx < max_rounds - 1 \
                        and (_GAVE_UP.search(_answer_text(raw_text))
                             or (not browser_acted and len(_answer_text(raw_text)) < 12)):
                    gave_up_checked = True
                    logger.info("task=%s gave up a browser chore after %d step(s) — asked to go on", task_id, browser_calls)
                    messages.append({"role": "assistant", "content": raw_text})
                    messages.append({"role": "user", "content": (
                        f"You stopped after {browser_calls} browser step(s) and said it can't be done. The page "
                        "is open — keep going: browser_read to see it, browser_type / browser_click to act. Only "
                        "give up if a tool result said it's impossible, and then say exactly what blocked you.")})
                    continue
                if (browser_used or "browser_" in description) and not browser_acted and not claim_checked \
                        and _CLAIMS_ACTION.search(raw_text):
                    claim_checked = True
                    logger.info("task=%s claims a browser action it never made — sent back once", task_id)
                    messages.append({"role": "assistant", "content": raw_text})
                    messages.append({"role": "user", "content": (
                        "Check your answer: no browser_click, browser_click_at or browser_type call succeeded in "
                        "this task, so nothing was clicked, typed or submitted. If your answer says you did such a "
                        "thing and it still needs doing, do it now with the tool; if it can't be done, say plainly "
                        "that it was NOT done. If your answer only reports what the page says, give it again "
                        "unchanged.")})
                    continue
                return self._finalize_response(raw_text, bool(failed_tools))

            # ── Process tool calls ────────────────────────────────────────────
            _note = _answer_text(message.get("content") or "").strip()
            if _note:
                self._notes.setdefault(subtask_id, []).append(_note)
                if not stream_on:   # streamed notes already reached the process record
                    await self._push_event({"type": "process.note", "task_id": task_id,
                                            "subtask_id": subtask_id, "text": _note})
            # Add assistant's message (with tool_calls) to history
            messages.append({
                "role": "assistant",
                "content": message.get("content", ""),
                "tool_calls": tool_calls,
            })

            # ── #5 Parallel tool calls ──────────────────────────────────
            # When the model emits multiple tool_calls in one round AND
            # every call is low-risk (read-only per registry taxonomy),
            # we launch them concurrently up-front via asyncio.gather.
            # The dedup / event-push / message-append loop below still
            # runs once per call, but each iteration consumes a
            # pre-completed result instead of awaiting registry.execute
            # serially — N reads/HTTP fetches now overlap on the network
            # / disk timeline instead of stacking.
            #
            # We deliberately bail out (and stay sequential) if ANY call
            # is medium/high risk: writes might depend on prior writes,
            # shell commands can have order-sensitive side effects, and
            # high-risk gating runs through the approval queue which
            # mustn't be batched.
            parallel_pre: Dict[int, Dict[str, Any]] = {}
            # Never the person's browser: clicks and typing on one page have
            # to happen in the order they were asked for.
            if len(tool_calls) >= 2 and all(
                self.registry.risk_of((c.get("function") or {}).get("name", "")) == "low"
                and not _is_browser_tool((c.get("function") or {}).get("name", ""))
                for c in tool_calls
            ):
                async def _exec_parallel(i: int, c: Dict[str, Any]) -> Tuple[int, Dict[str, Any]]:
                    fn = c.get("function") or {}
                    a  = fn.get("arguments") or {}
                    if not isinstance(a, dict):
                        try:
                            a = json.loads(a)
                        except Exception:  # noqa: BLE001
                            a = {}
                    try:
                        r = await self.registry.execute(
                            fn.get("name", ""), a, task_id=task_id,
                            allowed_tools=_scope,
                        )
                    except asyncio.CancelledError:
                        raise
                    except Exception as e:  # noqa: BLE001
                        from tool_registry import make_result as _mr
                        r = _mr(False, error=str(e))
                    return i, r

                logger.info(
                    "Round %d: %d low-risk tool_calls — running concurrently (#5)",
                    round_idx, len(tool_calls),
                )
                pre_results = await asyncio.gather(
                    *(_exec_parallel(i, c) for i, c in enumerate(tool_calls))
                )
                for idx, res in pre_results:
                    parallel_pre[idx] = res

            # Execute each tool and collect results
            force_finalize = False  # set True if we detect a runaway loop
            for call_idx, call in enumerate(tool_calls):
                fn_info = call.get("function", {})
                tool_name: str = fn_info.get("name", "")
                raw_args = fn_info.get("arguments", {})
                args: Dict[str, Any] = (
                    raw_args if isinstance(raw_args, dict)
                    else json.loads(raw_args)
                )

                logger.info(
                    "Tool call round=%d idx=%d tool=%s args=%s task=%s",
                    round_idx, call_idx, tool_name, args, task_id,
                )

                # Dedup gate: count how many times this exact (tool, args)
                # has been invoked in this subtask. On the 3rd attempt we
                # short-circuit — don't execute, don't burn GPU, just
                # synthesize a fail-fast tool_result that tells Qwen
                # "stop looping, emit your final answer".
                k = _call_key(tool_name, dict(args, _page=browser_page) if _is_browser_tool(tool_name) else args)
                prev_count = call_counts.get(k, 0)
                call_counts[k] = prev_count + 1

                # ── B: per-tool-name hard cap (independent of args) ──
                # Catches "12 different python_exec calls trying random
                # variations" — the exact-args gate above misses that
                # because each call's code differs.
                tn_prev = tool_name_counts.get(tool_name, 0)
                tool_name_counts[tool_name] = tn_prev + 1

                # What's in someone's own browser is theirs: mark the task
                # private before the first call's address / typed text is
                # broadcast (privacy.scrub_event).
                if tool_name.startswith("browser_") and tool_name != "browser_fetch":
                    try:
                        import privacy as _privacy
                        _privacy.mark(task_id)
                    except Exception:  # noqa: BLE001
                        pass

                # Push event to Web UI. call_idx disambiguates multiple calls
                # of the same tool within a single round so each gets its own
                # card instead of sharing a DOM id.
                await self._push_event({
                    "event": "tool_call",
                    "round": round_idx,
                    "call_idx": call_idx,
                    "tool": tool_name,
                    "args": args,
                    "task_id": task_id,
                })

                if prev_count >= 2:
                    # 3rd+ identical call — refuse to execute, synthesize
                    # a nudge result, and schedule a hard break after this
                    # round. The nudge stays visible in the tool card so
                    # the user can see why the loop stopped.
                    logger.warning(
                        "Qwen loop detected: %s called %d times with same "
                        "args — refusing further executions this subtask.",
                        tool_name, prev_count + 1,
                    )
                    tool_result = {
                        "success": False,
                        "error": (
                            f"⛔ LOOP DETECTED: You have called `{tool_name}` "
                            f"{prev_count + 1} times with identical args in "
                            "this subtask. The output will not change. Stop "
                            "calling tools and emit your final JSON answer "
                            "RIGHT NOW using information you already have."
                        ),
                        "result": {"stdout": "", "stderr": "", "exit_code": -2},
                        "duration_ms": 0,
                    }
                    force_finalize = True
                    await self._push_event({
                        "event":    "tool_result",
                        "round":    round_idx,
                        "call_idx": call_idx,
                        "tool":     tool_name,
                        "success":  False,
                        "error":    "Loop detected — refusing to re-run (saves GPU)",
                        "output":   "",
                        "task_id":  task_id,
                    })
                    # Record the synthesized result as a tool_result message
                    # so Qwen sees the termination notice next round.
                    messages.append({
                        "role": "tool",
                        "content": tool_result["error"],
                        "tool_call_id": call.get("id", ""),
                    })
                    continue  # skip real execution

                # ── B cap check: per-tool-name limit ────────────────
                # Already-executed tn_prev = N means we've seen this
                # tool name N times before → this is the (N+1)-th call.
                # Read-only inspection tools get a generous cap via
                # _PER_TOOL_NAME_OVERRIDES; everything else uses the
                # default 5.
                cap = _cap_for(tool_name)
                if tn_prev >= cap:
                    logger.warning(
                        "Tool-name cap (#B): %s called %d times in subtask "
                        "%s (cap=%d) — refusing further executions, forcing finalize.",
                        tool_name, tn_prev + 1, subtask_id, cap,
                    )
                    tool_result = {
                        "success": False,
                        "error": (
                            f"⛔ TOOL OVERUSE: You have called `{tool_name}` "
                            f"{tn_prev + 1} times in this subtask — that's "
                            f"way past the {cap}-call limit. "
                            "Stop trying new variations and emit your final "
                            "answer NOW with whatever you've already learned. "
                            "If you genuinely cannot complete the task with "
                            "the existing tool results, say so explicitly so "
                            "the user knows to escalate."
                        ),
                        "result": {"stdout": "", "stderr": "", "exit_code": -3},
                        "duration_ms": 0,
                    }
                    force_finalize = True
                    await self._push_event({
                        "event":    "tool_result",
                        "round":    round_idx,
                        "call_idx": call_idx,
                        "tool":     tool_name,
                        "success":  False,
                        "error":    f"Tool name cap hit ({tn_prev + 1}× {tool_name})",
                        "output":   "",
                        "task_id":  task_id,
                    })
                    messages.append({
                        "role": "tool",
                        "content": tool_result["error"],
                        "tool_call_id": call.get("id", ""),
                    })
                    continue

                try:
                    if call_idx in parallel_pre:
                        # Already executed concurrently before the loop
                        # — just consume the cached result. Saves
                        # awaiting registry.execute serially again.
                        tool_result = parallel_pre[call_idx]
                    else:
                        tool_result = await self.registry.execute(
                            tool_name, args, task_id=task_id,
                            allowed_tools=_scope,
                        )
                except asyncio.CancelledError:
                    # Orchestrator cancelled us (usually subtask timeout).
                    # Fire-and-forget a cancellation event via create_task
                    # so awaiting it won't re-raise CancelledError, then
                    # re-raise so asyncio.wait_for completes cleanly.
                    try:
                        asyncio.create_task(self._push_event({
                            "event": "tool_result",
                            "round": round_idx,
                            "call_idx": call_idx,
                            "tool": tool_name,
                            "success": False,
                            "error": "Cancelled (subtask timeout / escalated)",
                            "output": "",
                            "task_id": task_id,
                        }))
                    except Exception:  # noqa: BLE001
                        pass
                    raise

                # Include a preview of the error / output so the server
                # log doesn't just say "success=False" — when a deploy
                # fails, we want the reason visible in the log without
                # re-running everything with debug on.
                result_preview = ""
                if not tool_result.get("success"):
                    result_preview = (
                        tool_result.get("error")
                        or _preview_tool_output(tool_result)
                        or ""
                    )
                else:
                    result_preview = _preview_tool_output(tool_result) or ""
                # Flatten whitespace + cap so multi-line stderr stays readable.
                result_preview = (
                    " ".join(result_preview.split())[:200]
                )
                logger.info(
                    "Tool result tool=%s success=%s duration_ms=%s -- %s",
                    tool_name,
                    tool_result.get("success"),
                    tool_result.get("duration_ms"),
                    result_preview,
                )
                if _is_browser_tool(tool_name):
                    browser_used = True
                    browser_calls += 1
                    if tool_name in _BROWSER_ACTIONS and tool_result.get("success"):
                        browser_acted = True
                    _pages = _PAGE_ADDR.findall(str(tool_result.get("result") or ""))
                    if _pages:
                        browser_page = _pages[-1]

                # ── Objective failure detection ───────────────────────────
                # Scan tool output for hard failure signals (unhealthy, Exited,
                # MySQL/Docker errors). If any match, we'll clamp confidence
                # at the end so Claude escalation kicks in even if Qwen
                # self-reports high confidence.
                #
                # Coverage guarantee (Issue #2B, verified 2026-05-17):
                # `json.dumps(tool_result)` serialises the WHOLE dict —
                # including `result.stdout`, `result.stderr`, top-level
                # `error`, and any other field a tool happens to emit.
                # So a `command not found` showing up in stderr fires
                # the regex just as reliably as one in stdout. Tested
                # against shell_tool returning the 4 canonical shapes:
                #   - docker not found (stderr only)            → CLAMP
                #   - container unhealthy (stdout from docker ps) → CLAMP
                #   - yaml parse error (stderr from compose)     → CLAMP
                #   - clean success (no signals anywhere)        → pass
                # DON'T regress by switching to a stdout-only scan when
                # refactoring this block.
                #
                # IMPORTANT: skip pure file-read tools — their output is
                # *data*, not log lines, so a CSV row containing the words
                # "command not found" or "no such file" inside a customer
                # comment would otherwise spuriously trigger failure mode
                # (see the orders_export.csv repurchase-rate task that
                # kept escalating because Shopify exports include free-text
                # notes that sometimes match the regex).
                _DATA_ONLY_TOOLS = {
                    "read_file", "file_read", "csv_head", "json_read",
                    "fetch_url",
                    # browser_fetch returns rendered page content — same
                    # data-vs-logs distinction as fetch_url, so don't let
                    # a stray "command not found" inside scraped article
                    # text trigger objective_failure.
                    "browser_fetch",
                    # Same for pages read in the person's own browser.
                    "browser_open", "browser_read", "browser_click", "browser_type",
                    "browser_look", "browser_click_at",
                    # doc_to_markdown is markitdown-backed; its output is
                    # *the document content itself*, identical signal
                    # shape to read_file. A user's invoice PDF that
                    # happens to contain the words "Error 1045" must not
                    # be treated as a failure signal.
                    "doc_to_markdown",
                    "pdf_extract_text",
                    # cyber_skill_lookup returns workflow markdown that
                    # naturally contains command examples (shell, SQL,
                    # forensic tool invocations) — documentation, not
                    # error signals, even when strings look like the
                    # failure regex.
                    "cyber_skill_lookup",
                }
                if tool_name not in _DATA_ONLY_TOOLS:
                    tool_result_text = json.dumps(
                        tool_result, ensure_ascii=False
                    )
                    _signal = bool(_FAILURE_SIGNAL_RE.search(tool_result_text))
                    _had = tool_name in failed_tools
                    _track_failure_signal(
                        failed_tools, tool_name, _signal, tool_result.get("success"),
                    )
                    if _signal and not _had:
                        logger.info(
                            "Objective failure signal detected in tool "
                            "result (tool=%s, task=%s) — will clamp "
                            "confidence to force escalation.",
                            tool_name, task_id,
                        )
                    elif _had and tool_name not in failed_tools:
                        logger.info(
                            "Tool %s succeeded after an earlier failure "
                            "(task=%s) — no longer clamping for it.",
                            tool_name, task_id,
                        )

                # Build a short, human-readable output preview for the UI so
                # collapsed cards show the real first line instead of "(done)".
                output_preview = _preview_tool_output(tool_result)

                # Push result event to Web UI
                await self._push_event({
                    "event": "tool_result",
                    "round": round_idx,
                    "call_idx": call_idx,
                    "tool": tool_name,
                    "success": tool_result.get("success"),
                    "error": tool_result.get("error"),
                    "output": output_preview,
                    "task_id": task_id,
                })

                # ── D: stuck-loop circuit breaker ────────────────────
                # Track total tool failures in this subtask. When we
                # hit MAX_TOTAL_FAILURES, force the model to give up
                # and emit a final answer with whatever it has — saves
                # us from "kept retrying python_exec with new syntax
                # errors for 8 hours" pathology.
                if not tool_result.get("success"):
                    total_tool_failures += 1
                    if total_tool_failures >= MAX_TOTAL_FAILURES and not force_finalize:
                        logger.warning(
                            "Circuit breaker (#D): %d tool failures in subtask "
                            "%s — force-finalising loop.",
                            total_tool_failures, subtask_id,
                        )
                        force_finalize = True
                        # Inject a strong nudge into the conversation so
                        # the model's NEXT (final) round knows it must
                        # stop trying tools and synthesize an answer.
                        messages.append({
                            "role": "tool",
                            "content": (
                                f"⛔ CIRCUIT BREAKER: This subtask has had "
                                f"{total_tool_failures} tool failures. The "
                                "system is forcing you to STOP calling tools. "
                                "On your next turn, emit ONLY a final-answer "
                                "summary of what you have learned, what failed, "
                                "and (if relevant) what the user should try "
                                "instead. Do NOT call any more tools."
                            ),
                            "tool_call_id": call.get("id", ""),
                        })
                        await self._push_event({
                            "event":   "circuit_breaker",
                            "task_id": task_id,
                            "subtask_id": subtask_id,
                            "failures": total_tool_failures,
                        })

                # ── Artifact event ───────────────────────────────────
                # When a tool produces a file on disk, surface a
                # dedicated `artifact` event so the UI can attach a
                # download chip to the task's result message. Without
                # this the user has to ssh in to find the file —
                # which they actively complained about on the
                # Analytic report flow.
                if tool_result.get("success"):
                    inner = tool_result.get("result")
                    if isinstance(inner, dict):
                        # ── Artifact emission (allow-list mode) ──────────────
                        # Earlier this fired on ANY tool returning result.path,
                        # which produced a flood of duplicate chips for
                        # read-only tools whose "path" is the INPUT file (e.g.
                        # pdf_extract_text called once per page chunk → 8
                        # duplicate chips for the same uploaded PDF).
                        #
                        # The user-visible "📎 download this" chip only makes
                        # sense for tools that PRODUCE a new file. Restrict
                        # emission to:
                        #   - explicit producer list (write_file,
                        #     render_chart_report, db_query_to_csv, …)
                        #   - any tool whose result advertises bytes_written
                        #     / rows_written (future-proof heuristic — new
                        #     producer tools just need to set one of those
                        #     keys to get a download chip for free).
                        _FILE_PRODUCER_TOOLS = {
                            "write_file",
                            "render_chart_report",
                            "db_query_to_csv",
                            "python_exec",  # may write output files (charts, CSVs)
                        }
                        file_path = inner.get("path")
                        is_producer = (
                            tool_name in _FILE_PRODUCER_TOOLS
                            or inner.get("bytes_written") is not None
                            or inner.get("rows_written") is not None
                        )
                        if file_path and is_producer:
                            try:
                                import os as _os
                                if _os.path.isfile(file_path):
                                    artifact_info = {
                                        "tool":      tool_name,
                                        "path":      file_path,
                                        "relative_path": inner.get("relative_path", ""),
                                        "size_bytes":    inner.get("size_bytes")
                                                        or inner.get("bytes_written")
                                                        or _os.path.getsize(file_path),
                                        "name":      _os.path.basename(file_path),
                                    }
                                    await self._push_event({
                                        "event":     "artifact",
                                        "task_id":   task_id,
                                        # subtask_id lets the verifier
                                        # (#2) bucket artifacts per-subtask.
                                        "subtask_id": subtask_id,
                                        **artifact_info,
                                    })
                                    # Persist to the tasks.artifacts JSON
                                    # column so loadChatHistory can re-render
                                    # the 📎 + 👁 buttons after a tab close
                                    # / device switch / browser reload. Best-
                                    # effort: append_task_artifact swallows
                                    # its own errors so a tracker hiccup
                                    # can't fail the actual tool call.
                                    try:
                                        from tracker import Tracker  # noqa: F401  (typing)
                                        await self.tracker.append_task_artifact(
                                            task_id, artifact_info,
                                        )
                                    except Exception:  # noqa: BLE001
                                        pass
                            except Exception:  # noqa: BLE001
                                pass

                # ── #A: Discovery tool memos ──────────────────────────
                # After a successful "discovery" call, summarise what was
                # learned in one line and pin it to the system prompt
                # going forward. Stops the model re-asking what it
                # already knows. Cap at 12 memos so a 50-tool task
                # doesn't bloat the system message.
                if (
                    tool_result.get("success")
                    and tool_name in {
                        "csv_describe", "read_file", "list_directory",
                        "csv_head", "json_read",
                    }
                    and len(discovery_memos) < 12
                ):
                    memo = self._build_discovery_memo(tool_name, args, tool_result)
                    if memo:
                        # Only add if not already there (avoid noise from
                        # the rare "successful re-call before B kicks in").
                        if memo not in discovery_memos:
                            discovery_memos.append(memo)
                            logger.info(
                                "Discovery memo (#A) pinned: %s",
                                memo[:120],
                            )

                # Soft nudge: if this is the 2nd identical call, append a
                # visible warning to the tool result so Qwen sees "you're
                # about to loop — don't". Real output is preserved (state
                # might have legitimately changed between calls), just
                # prefixed with a comment.
                if prev_count == 1:
                    warn_note = (
                        f"\n\n[⚠️ OpenTeddy notice: This is the 2nd call to "
                        f"`{tool_name}` with identical args. If the output "
                        "looks the same as before, MOVE ON — do not call it "
                        "a 3rd time. The system will refuse a 3rd duplicate "
                        "and force you to emit your final answer.]"
                    )
                    # Attach to whichever field the model will actually read.
                    if isinstance(tool_result.get("result"), dict):
                        tool_result["result"]["stderr"] = (
                            (tool_result["result"].get("stderr") or "") + warn_note
                        )
                    else:
                        tool_result["_dedup_notice"] = warn_note

                # Add tool result to conversation history. We used to
                # just json.dumps() the entire result dict, but bigger
                # models (Qwen 3 MoE, Gemma 4) over-interpreted the
                # nested structure — seeing a `"stdout":"..."` truncated
                # mid-string would make them "want to double-check" by
                # re-calling the tool. A flat labeled plain-text view
                # is far easier for any model to consume and produces
                # fewer spurious repeat calls.
                messages.append({
                    "role": "tool",
                    "content": _format_tool_result_for_model(tool_name, tool_result),
                })

            # If any call in this round tripped the loop-detector, bail
            # out NOW — no more Qwen inference rounds, force the final
            # answer path below. Saves the GPU from another pointless
            # round while the synthesized "LOOP DETECTED" message is
            # already in the messages list.
            if force_finalize:
                logger.warning(
                    "Forcing final answer for task %s — loop detector fired.",
                    task_id,
                )
                self._exit_reason[subtask_id] = "loop"
                break

        # Hit max rounds — ask for a final forced answer
        self._exit_reason.setdefault(subtask_id, "max_rounds")
        logger.warning(
            "Reached max tool rounds (%d) for task %s — forcing final answer.",
            max_rounds, task_id,
        )
        messages.append({
            "role": "user",
            "content": (
                "You have used the maximum number of tool calls. "
                "Summarise what you've learned and output the final JSON now. "
                "Include ALL concrete data values you already retrieved "
                "(numbers, names, dates) in a proper report — do NOT reply "
                "with only a description of what remains to be done."
            ),
        })
        try:
            import local_engine
            resp = await self._http.post(
                local_engine.chat_endpoint(config.qwen_model),
                json=local_engine.build_payload(
                    model=config.qwen_model,
                    messages=messages,
                    system=_SYSTEM_PROMPT,
                    tools=None,
                    stream=False,
                    temperature=float(getattr(config, "qwen_temperature", 0.2)),
                    num_predict=config.qwen_max_tokens,
                    # Same num_ctx as the loop: without it Ollama reloads the
                    # model at its default context for this one call.
                    num_ctx=int(getattr(config, "qwen_num_ctx", 16384)),
                    keep_alive=getattr(config, "ollama_keep_alive", "24h"),
                ),
            )
            resp.raise_for_status()
            _final_data = local_engine.normalize_response(resp.json())
            _tokens_in  = _final_data.get("prompt_eval_count", 0) or 0
            _tokens_out = _final_data.get("eval_count", 0) or 0
            try:
                await self.tracker.record_usage(
                    task_id=task_id,
                    model=config.qwen_model,
                    model_provider="ollama",
                    tokens_in=_tokens_in,
                    tokens_out=_tokens_out,
                    task_description=description,
                    cost_usd=0.0,
                )
            except Exception:  # noqa: BLE001
                pass
            _final_msg = _final_data.get("message", {})
            raw_text = _final_msg.get("content") or _final_msg.get("thinking") or ""
        except Exception as exc:  # noqa: BLE001
            return f"Executor error (forced final): {exc}", 0.0, None, None

        return self._finalize_response(raw_text, bool(failed_tools))

    # ── Helpers ───────────────────────────────────────────────────────────────

    @staticmethod
    def _build_discovery_memo(
        tool_name: str,
        args: Dict[str, Any],
        tool_result: Dict[str, Any],
    ) -> Optional[str]:
        """Render a one-line "you already know this" memo for a successful
        discovery tool. Returns None if the result shape is unexpected
        (memos are best-effort: a missed memo costs an extra round; a
        misleading memo would actively harm)."""
        inner = tool_result.get("result")
        if not isinstance(inner, dict):
            return None
        path = (
            args.get("path") or args.get("file_path")
            or inner.get("relative_path") or inner.get("path") or ""
        )
        path_short = os.path.basename(path) if path else "(unknown)"

        if tool_name == "csv_describe":
            rows = inner.get("rows", "?")
            cols = inner.get("cols", "?")
            cnames = inner.get("columns") or []
            sample = ", ".join(repr(c) for c in cnames[:8])
            tail = ", …" if len(cnames) > 8 else ""
            return (
                f"csv_describe('{path_short}') → {rows} rows × {cols} cols. "
                f"Columns: [{sample}{tail}]. Don't call csv_describe on this file again."
            )

        if tool_name == "read_file":
            size = inner.get("size_bytes") or inner.get("bytes")
            content = inner.get("content") or inner.get("text") or ""
            preview = (str(content)[:140] + "…") if len(str(content)) > 140 else str(content)
            preview = " ".join(preview.split())  # flatten newlines
            return (
                f"read_file('{path_short}') → {size or '?'} bytes. "
                f"First chars: {preview!r}. Don't re-read this file."
            )

        if tool_name == "list_directory":
            entries = inner.get("entries") or inner.get("items") or []
            n = len(entries) if isinstance(entries, list) else "?"
            sample = ", ".join(
                (e.get("name") if isinstance(e, dict) else str(e))
                for e in (entries[:6] if isinstance(entries, list) else [])
            )
            return (
                f"list_directory('{path_short}') → {n} entries: [{sample}…]. "
                f"Don't list this directory again."
            )

        if tool_name == "csv_head":
            return (
                f"csv_head('{path_short}') already returned the head of this "
                f"file. Don't call csv_head on it again."
            )
        if tool_name == "json_read":
            return (
                f"json_read('{path_short}') already returned this JSON's "
                f"contents. Don't re-read it."
            )
        return None

    async def _push_event(self, event: Dict[str, Any]) -> None:
        """Push an event to the Web UI via ws_callback (if registered)."""
        # Side-channel: also collect artifact events into an in-memory
        # bucket keyed by subtask_id so the orchestrator can verify the
        # produced files (#2 Per-step verification) without us having
        # to thread file paths through the existing return tuple.
        if event.get("event") == "artifact":
            sid = event.get("subtask_id") or event.get("task_id") or ""
            path = event.get("path")
            if sid and path:
                self._subtask_artifacts.setdefault(sid, []).append({
                    "path":          path,
                    "relative_path": event.get("relative_path", ""),
                    "size_bytes":    event.get("size_bytes") or 0,
                    "tool":          event.get("tool", ""),
                })
        if self.ws_callback:
            try:
                await self.ws_callback(event)
            except Exception as exc:  # noqa: BLE001
                logger.debug("ws_callback error: %s", exc)

    def pop_exit_reason(self, subtask_id: str) -> Optional[str]:
        """'loop' / 'max_rounds' when a guard ended the last attempt, else None."""
        return self._exit_reason.pop(subtask_id, None)

    def pop_notes(self, subtask_id: str, budget: int = 3000) -> str:
        """What the model noted between tool calls, for the summary. Over
        the budget the longest notes stay (tables, prices, names) and the
        one-liners ("let me read the page") go; order is kept."""
        notes = list(dict.fromkeys(self._notes.pop(subtask_id, [])))
        if sum(len(n) for n in notes) > budget:
            keep, used = set(), 0
            for i in sorted(range(len(notes)), key=lambda i: -len(notes[i])):
                if used + len(notes[i]) <= budget:
                    keep.add(i)
                    used += len(notes[i])
            notes = [n for i, n in enumerate(notes) if i in keep] or [notes[-1][:budget]]
        return "\n\n".join(notes)

    def pop_subtask_artifacts(self, subtask_id: str) -> List[Dict[str, Any]]:
        """Return + clear the artifact list collected for a given subtask."""
        return self._subtask_artifacts.pop(subtask_id, [])

    # ── Context watchdog (#4) ────────────────────────────────────────────
    # When the running prompt size approaches the model's num_ctx, this
    # collapses the middle of the conversation into a single
    # "<earlier-rounds-summary>" assistant message. Keeps:
    #   • messages[0]   — the original task description (NEVER drop)
    #   • messages[-3:] — the most recent assistant turn + its tool
    #                     results, so the next call still has fresh
    #                     concrete context to act on
    # Drops the middle, summarised by Qwen itself with a tight prompt.

    _COMPRESS_PROMPT = (
        "You are compressing earlier turns of an AI agent's tool-use "
        "session so the conversation can continue without busting the "
        "model's context window. Read the dropped turns below and emit "
        "a SHORT bullet recap (≤ 200 words, plain text, no markdown "
        "fences) covering:\n"
        "  1. What the agent has TRIED so far (tools called, args used)\n"
        "  2. What WORKED — concrete results, file paths, values found\n"
        "  3. What FAILED — errors, dead-ends, things to NOT retry\n"
        "  4. Any open questions / next-step hints for the agent\n"
        "Write tersely; the agent will read this verbatim before its "
        "next turn. Output ONLY the recap text — no preamble.\n\n"
        "── Dropped turns ──\n"
    )

    async def _compress_messages(
        self,
        messages: List[Dict[str, Any]],
        system_prompt: str,
    ) -> List[Dict[str, Any]]:
        if len(messages) <= 4:
            return messages
        head = messages[:1]              # original user task
        tail = messages[-3:]             # last assistant turn + its tool results
        drop = messages[1:-3]            # what we summarise

        # Render dropped turns as plain text. Cap each tool result so a
        # 50-KB CSV dump doesn't poison the summary call's own context.
        drop_lines = []
        for m in drop:
            role = m.get("role", "?")
            content = m.get("content") or ""
            if isinstance(content, list):
                content = json.dumps(content, ensure_ascii=False)
            content = content[:1200]
            tcs = m.get("tool_calls")
            if tcs:
                content = (content + "\n").lstrip() + "[tool_calls=" + json.dumps(tcs, ensure_ascii=False)[:500] + "]"
            drop_lines.append(f"{role.upper()}: {content}")
        prompt = self._COMPRESS_PROMPT + "\n\n".join(drop_lines)

        # Use a small num_predict so the recap stays compact even if the
        # model wants to ramble. num_ctx stays generous so the summary
        # call itself doesn't truncate the input we're trying to compress.
        try:
            import local_engine
            resp = await self._http.post(
                local_engine.chat_endpoint(config.qwen_model),
                json=local_engine.build_payload(
                    model=config.qwen_model,
                    messages=[{"role": "user", "content": prompt}],
                    system=None,
                    tools=None,
                    stream=False,
                    temperature=0.1,
                    num_predict=600,
                    num_ctx=int(getattr(config, "qwen_num_ctx", 16384)),
                    keep_alive=getattr(config, "ollama_keep_alive", "24h"),
                ),
                timeout=120,
            )
            resp.raise_for_status()
            msg = local_engine.normalize_response(resp.json()).get("message") or {}
            recap = (msg.get("content") or msg.get("thinking") or "").strip()
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "Context compression failed: %s. Falling back to "
                "drop-middle without summary.", exc,
            )
            recap = f"(earlier {len(drop)} messages omitted; compression failed: {exc})"

        # Best-effort: emit a UI event so the chat shows a small
        # "🪶 compressed earlier rounds" chip — gives the user a hint
        # that the agent had to truncate (not silent failure mode).
        await self._push_event({
            "type":   "context.compressed",
            "dropped": len(drop),
            "recap_chars": len(recap),
        })

        summary_msg = {
            "role": "assistant",
            "content": (
                f"<earlier-rounds-summary dropped=\"{len(drop)}\">\n"
                f"{recap}\n"
                f"</earlier-rounds-summary>"
            ),
        }
        return head + [summary_msg] + tail

    async def _try_skill(
        self, subtask: SubTask, context: Dict
    ) -> Optional[Tuple[bool, str]]:
        """Return (success, output) when the planner named an active skill
        for this subtask, else None.

        Only an explicit skill_hint counts. A word-overlap fallback ("any
        word of the skill's name appears in the description") let a skill
        named `browser_fetch` — learned from Taipei Dome event lookups —
        answer every subtask that said "fetch" or "browser": "給我桃園今天的
        天氣" returned the Dome's calendar 25 times, each counted as a
        success. A skill that shares a tool's name is never invoked as a
        skill; the planner almost always meant the tool."""
        if not subtask.skill_hint:
            return None
        from tool_registry import tool_registry as _tools
        if subtask.skill_hint in getattr(_tools, "_tools", {}):
            return None
        skills = await self.skill_factory.list_active_skills()
        best: Optional[str] = next((s.name for s in skills if s.name == subtask.skill_hint), None)
        if not best:
            return None

        logger.info("Executor invoking skill '%s' for subtask %s", best, subtask.id)
        return await self.skill_factory.invoke_skill(best, subtask.id, context)

    @classmethod
    def _finalize_response(
        cls,
        text: str,
        objective_failure_seen: bool,
    ) -> Tuple[str, float, Optional[str], Optional[str]]:
        """Parse Qwen's JSON, then clamp confidence if tools saw hard failures
        or Qwen emitted a "I can't do this" refusal instead of calling tools."""
        result, confidence, skill_hint, skill_desc = cls._parse_qwen_response(text)
        if objective_failure_seen and confidence > _FAILURE_CLAMP_CONFIDENCE:
            logger.info(
                "Clamping self-reported confidence %.2f → %.2f "
                "(objective failure signal in tool output).",
                confidence, _FAILURE_CLAMP_CONFIDENCE,
            )
            confidence = _FAILURE_CLAMP_CONFIDENCE
        # Detect hallucinated refusals ("I'm just a language model, I can't
        # run shell commands") and force escalation — these are never
        # acceptable final answers for an executor that has tool access.
        if _REFUSAL_SIGNAL_RE.search(result) and confidence > _FAILURE_CLAMP_CONFIDENCE:
            logger.warning(
                "Qwen refused to use tools ('I am a language model…'). "
                "Clamping confidence %.2f → %.2f so Claude escalation runs.",
                confidence, _FAILURE_CLAMP_CONFIDENCE,
            )
            confidence = _FAILURE_CLAMP_CONFIDENCE
        return result, confidence, skill_hint, skill_desc

    @staticmethod
    def _parse_qwen_response(
        text: str,
    ) -> Tuple[str, float, Optional[str], Optional[str]]:
        """Extract fields from Qwen's JSON output (tolerant of extra text)."""
        match = re.search(r"\{.*\}", text, re.DOTALL)
        if not match:
            return text.strip(), 0.65, None, None
        try:
            data = json.loads(match.group())
            result = str(data.get("result", text.strip()))
            confidence = float(data.get("confidence", 0.75))
            confidence = max(0.0, min(1.0, confidence))
            skill_hint = data.get("skill_needed") or None
            skill_desc = data.get("skill_description") or None
            return result, confidence, skill_hint, skill_desc
        except (json.JSONDecodeError, ValueError):
            return text.strip(), 0.65, None, None

    async def _request_skill_creation(self, name: str, description: str) -> None:
        """Fire-and-forget: ask SkillFactory to build a new skill."""
        try:
            existing = await self.skill_factory.tracker.get_skill(name)
            if existing:
                return
            logger.info("Requesting new skill creation: '%s'", name)
            await self.skill_factory.generate_skill(name, description, auto=True)
        except ValueError as exc:
            logger.info("%s", exc)
        except Exception as exc:  # noqa: BLE001
            logger.warning("Skill creation for '%s' failed: %s", name, exc)
