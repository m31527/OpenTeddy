"""
OpenTeddy Tool Registry
Manages tool registration, JSON schema (Ollama function-calling format),
risk classification, and execution routing.
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
import time
from typing import Any, Callable, Dict, List, Literal, Optional, Tuple

from approval_store import ApprovalStore, approval_store as _default_store

logger = logging.getLogger(__name__)

RiskLevel = Literal["low", "high"]


# ── Telegram-driven safety policy ─────────────────────────────────────────────
# When a task is initiated from Telegram (we know because the bridge sets
# the `triggered_by` ContextVar before calling orchestrator.run), the
# user can't reach the web-UI approval prompt. Two design constraints:
#
#   1. Frictionless for legitimate work — don't make every shell_exec
#      hang waiting for an approval nobody will see.
#   2. Hard-block destructive actions — a malformed goal that leads the
#      model to "rm -rf /" must NOT proceed silently.
#
# The mechanism: auto-approve high-risk tools EXCEPT when the tool
# name or its arguments match one of the patterns below. A match
# returns a structured deny with a clear message, surfaced via the
# orchestrator's normal failure path → reaches the user in Telegram
# as "🚫 Blocked: ...".
#
# Add patterns conservatively. False positives lock out legitimate
# work; false negatives let destructive ops slip through. When in
# doubt, leave the pattern off the list — the user can always run
# the action from the web UI where approval is interactive.

# Task origins that run HEADLESS — no human watching the web-UI approval
# prompt — so high-risk tools must auto-approve (after the destructive
# denylist) instead of hanging forever on the approval store:
#   - "telegram"      → the whitelisted chat_id is the consent signal.
#   - "fleet_watcher" → autonomous monitor on an interval; if it blocked
#                       on approval it could never run, and the prompts
#                       pile up in the web UI of every operator.
# The destructive-action denylist is ALWAYS enforced first for these —
# auto-approve never bypasses it. Web-UI / scheduled / unknown origins
# keep the interactive approval gate.
_AUTO_APPROVE_ORIGINS: frozenset = frozenset({"telegram", "fleet_watcher"})


def _bound_session_id() -> str:
    """The session the running task belongs to (bound by orchestrator.run)."""
    try:
        from tools._context import get_session_id
        return get_session_id() or ""
    except Exception:  # noqa: BLE001
        return ""

# Tool-name matchers (exact-equal OR substring match against the
# tool's registered name). Apply to the *name*, not args.
_DENY_TOOL_NAMES: frozenset = frozenset({
    # Explicit file/DB delete operations
    "file_delete", "file_unlink", "file_rmtree",
    "db_delete", "db_drop_table", "db_truncate",
    # Anything Tauri / desktop-shell side that resets state
    "session_delete", "workspace_clear",
})

# Substring matchers — catches names like `mongo_delete_one`,
# `s3_object_remove`, future plugins, etc. Lowercase comparison.
_DENY_TOOL_NAME_SUBSTRINGS: Tuple[str, ...] = (
    "delete", "remove", "rmtree", "drop_table", "drop_database",
    "truncate", "wipe", "purge",
)

# Argument-content matchers — for tools whose name is generic
# (shell_exec_write, db_query, file_write) but the *contents* of the
# call would do something destructive. Each entry is a compiled regex
# applied to the JSON-serialised args, case-insensitive.
#
# Notes on the patterns:
#   - `\brm\b` matches "rm -rf foo" but not "merm" or "rmdir" (that's
#     handled separately so the message can name the right command).
#   - SQL patterns require trailing whitespace before the noun so
#     "DROPDOWN" or "TRUNCATED" inside a string literal aren't
#     spuriously flagged.
#   - `dd if=` covers the disk-wipe shape; we don't try to enumerate
#     every block-device path.
_DENY_ARG_PATTERNS: Tuple[Tuple[str, "re.Pattern[str]"], ...] = (
    ("rm",              re.compile(r"\brm\b", re.IGNORECASE)),
    ("rmdir",           re.compile(r"\brmdir\b", re.IGNORECASE)),
    ("unlink",          re.compile(r"\bunlink\b", re.IGNORECASE)),
    ("git rm",          re.compile(r"\bgit\s+rm\b", re.IGNORECASE)),
    ("shred",           re.compile(r"\bshred\b", re.IGNORECASE)),
    ("os.remove",       re.compile(r"\bos\.remove\s*\(", re.IGNORECASE)),
    ("rmtree",          re.compile(r"\brmtree\b", re.IGNORECASE)),
    ("find -delete",    re.compile(r"\bfind\b[^|;&\n]*\s-delete\b", re.IGNORECASE)),
    ("git clean",       re.compile(r"\bgit\s+clean\b", re.IGNORECASE)),
    ("DROP TABLE",      re.compile(r"\bdrop\s+table\b", re.IGNORECASE)),
    ("DROP DATABASE",   re.compile(r"\bdrop\s+database\b", re.IGNORECASE)),
    ("DROP SCHEMA",     re.compile(r"\bdrop\s+schema\b", re.IGNORECASE)),
    ("TRUNCATE TABLE",  re.compile(r"\btruncate\s+table\b", re.IGNORECASE)),
    ("DELETE FROM",     re.compile(r"\bdelete\s+from\b", re.IGNORECASE)),
    ("mkfs",            re.compile(r"\bmkfs(\.\w+)?\b", re.IGNORECASE)),
    ("dd to device",    re.compile(r"\bdd\s+.*of=/dev/", re.IGNORECASE)),
    ("redirect to dev", re.compile(r">\s*/dev/sd[a-z]", re.IGNORECASE)),
    ("fdisk",           re.compile(r"\bfdisk\b", re.IGNORECASE)),
    ("format drive",    re.compile(r"\bformat\s+[A-Z]:", re.IGNORECASE)),
    ("chmod -R 000",    re.compile(r"\bchmod\s+(-R\s+)?0+\b", re.IGNORECASE)),
)


def _name_is_destructive(tool_name: str) -> Optional[str]:
    """Return a human-readable description of the deny match, or None
    if the tool name is allowed. Description is what gets surfaced to
    the user, so make it specific."""
    lname = tool_name.lower()
    if tool_name in _DENY_TOOL_NAMES:
        return f"tool name '{tool_name}' is on the destructive-action denylist"
    for needle in _DENY_TOOL_NAME_SUBSTRINGS:
        if needle in lname:
            return (
                f"tool name '{tool_name}' contains the destructive "
                f"keyword '{needle}'"
            )
    return None


def _args_are_destructive(args: Dict[str, Any]) -> Optional[str]:
    """Scan tool arguments for shell / SQL commands that would destroy
    data. Returns a description of the first match or None. The
    argument dict is serialised to JSON so nested values, list
    elements, etc. all get scanned in one pass — easier than walking
    the structure recursively and just as effective."""
    try:
        blob = json.dumps(args, ensure_ascii=False)
    except Exception:  # noqa: BLE001
        # If we can't even serialise it, conservatively allow (the tool
        # will likely fail on its own). We log so this case is
        # diagnosable if it ever happens in practice.
        logger.debug("denylist: args not JSON-serialisable for %r", args)
        return None
    for label, pattern in _DENY_ARG_PATTERNS:
        if pattern.search(blob):
            return f"argument matched destructive pattern: {label}"
    return None


# Tools whose arguments carry file text rather than a command. In worker
# mode (config.worker_mode) only their path is scanned: source code says
# "rm" and "unlink" all the time, and blocking every such edit made
# unattended code fixes impossible. Commands (shell, SQL) are still scanned
# in full.
_FILE_TEXT_TOOLS = frozenset({"write_file", "edit_file"})
_FILE_PATH_ARGS = ("path",)


def check_destructive_denylist(
    tool_name: str, args: Dict[str, Any],
) -> Optional[str]:
    """Public entry point for the denylist. Returns the deny reason
    string if the call should be blocked, or None if it's allowed.
    Used by Telegram-initiated tasks to enforce safety without an
    interactive approval prompt."""
    named = _name_is_destructive(tool_name)
    if named:
        return named
    if tool_name in _FILE_TEXT_TOOLS:
        try:
            from config import config as _cfg
            worker = bool(getattr(_cfg, "worker_mode", False))
        except Exception:  # noqa: BLE001
            worker = False
        if worker:
            args = {k: v for k, v in (args or {}).items() if k in _FILE_PATH_ARGS}
    return _args_are_destructive(args)


# ── A "no" to a delete holds for the rest of the task ─────────────────────────
# When the person rejects a destructive call, the model used to read
# "User rejected this action" as "try another way" and delete the same files
# with another tool (rm -rf refused → delete_file one by one). After a
# rejected destructive call, every later destructive call in that task is
# refused here without asking again.

REJECTED_MESSAGE = (
    "The person said no to this action. Do not do it another way "
    "(another tool, command or script). Leave it undone, carry on only "
    "with what doesn't need it, and tell them it was not done."
)

_REFUSED_DELETE_TASKS: "Dict[str, str]" = {}
_REFUSED_DELETE_CAP = 500


def _remember_refused_delete(task_id: str, reason: str) -> None:
    if not task_id or task_id == "unknown":
        return
    _REFUSED_DELETE_TASKS.pop(task_id, None)
    _REFUSED_DELETE_TASKS[task_id] = reason
    while len(_REFUSED_DELETE_TASKS) > _REFUSED_DELETE_CAP:
        _REFUSED_DELETE_TASKS.pop(next(iter(_REFUSED_DELETE_TASKS)))


def refused_delete_for(task_id: str) -> Optional[str]:
    """What the person refused earlier in this task, or None."""
    return _REFUSED_DELETE_TASKS.get(task_id)


# ── Tool result contract ───────────────────────────────────────────────────────

def make_result(
    success: bool,
    result: Any = None,
    error: Optional[str] = None,
    duration_ms: int = 0,
) -> Dict[str, Any]:
    """Unified tool result format."""
    return {
        "success": success,
        "result": result,
        "error": error,
        "duration_ms": duration_ms,
    }


# ── Registry ───────────────────────────────────────────────────────────────────

class ToolRegistry:
    """
    Central registry for all OpenTeddy tools.

    Each tool is registered with:
      - A callable (async function)
      - An Ollama-compatible JSON schema
      - A risk level: "low" (auto-execute) | "high" (requires human approval)

    Execution flow:
      LOW  → execute immediately, return result
      HIGH → create PendingApproval, suspend until resolved, then execute or reject
    """

    def __init__(self, store: Optional[ApprovalStore] = None) -> None:
        self._store: ApprovalStore = store or _default_store
        self._tools: Dict[str, Dict[str, Any]] = {}
        # { name: { "fn": callable, "schema": dict, "risk": RiskLevel } }

    # ── Registration ──────────────────────────────────────────────────────────

    def register(
        self,
        tool_fn: Callable,
        schema: Dict[str, Any],
        risk_level: RiskLevel = "low",
    ) -> None:
        """
        Register a tool.

        Args:
            tool_fn:    Async callable implementing the tool.
            schema:     Ollama function schema:
                        { "type": "function",
                          "function": { "name": ..., "description": ...,
                                        "parameters": { ... } } }
            risk_level: "low" | "high"
        """
        name: str = schema["function"]["name"]
        self._tools[name] = {
            "fn": tool_fn,
            "schema": schema,
            "risk": risk_level,
        }
        logger.debug("Registered tool '%s' (risk=%s)", name, risk_level)

    # ── Schema export ─────────────────────────────────────────────────────────

    def risk_of(self, tool_name: str) -> RiskLevel:
        """Return the registered risk level (or 'high' if the tool is
        unknown — fail-closed so we never accidentally parallelize
        something we don't know about)."""
        tool = self._tools.get(tool_name)
        if not tool:
            return "high"
        return tool["risk"]

    def get_schemas(self) -> List[Dict[str, Any]]:
        """Return all tool schemas in Ollama tools format."""
        return [t["schema"] for t in self._tools.values()]

    def get_schemas_by_names(self, names: List[str]) -> List[Dict[str, Any]]:
        """Return only the schemas for tools whose names match. Used by
        chat mode to expose a *specific* allow-list (just web_search,
        not the full toolbox) instead of all-or-nothing. Unknown names
        are silently dropped — the caller is usually a hardcoded list,
        and missing tools mean a feature wasn't built yet (e.g. the
        search API key wasn't registered), not a programming error."""
        out: List[Dict[str, Any]] = []
        for n in names:
            tool = self._tools.get(n)
            if tool:
                out.append(tool["schema"])
        return out

    def list_tools(self) -> List[Dict[str, Any]]:
        """Return tool info including risk level (for /tools endpoint)."""
        return [
            {
                "name": name,
                "description": t["schema"]["function"].get("description", ""),
                "risk_level": t["risk"],
                "parameters": t["schema"]["function"].get("parameters", {}),
            }
            for name, t in self._tools.items()
        ]

    # ── Execution ─────────────────────────────────────────────────────────────

    async def execute(
        self,
        tool_name: str,
        args: Dict[str, Any],
        task_id: str = "unknown",
        session_id: str = "",
        allowed_tools: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        """
        Execute a tool by name.

        allowed_tools is the agent's tool scope (its permission boundary).
        None/empty = unrestricted. Non-empty = anything outside the list is
        refused HERE, regardless of what the model was shown — the executor
        also hides out-of-scope schemas, but a model can still name a tool
        it wasn't offered, and this is the layer that has to hold.

        LOW risk  → call directly.
        HIGH risk → create PendingApproval, wait for human resolution.
                    On reject → return rejection error; a rejected delete also blocks
                    later deletes in the same task.

        session_id is bound to a ContextVar for the duration of the
        tool call so tools like ``db_query`` can look up the session's
        attached DB connection without the LLM having to pass session_id
        in its args (and without polluting the tool's JSON schema).
        """
        tool = self._tools.get(tool_name)
        if not tool:
            return make_result(False, error=f"Unknown tool: {tool_name}")

        risk: RiskLevel = tool["risk"]
        fn: Callable = tool["fn"]

        scoped = bool(allowed_tools)
        if scoped and tool_name not in allowed_tools:
            logger.warning(
                "task=%s tool=%s refused: outside the agent's tool scope %r",
                task_id, tool_name, allowed_tools,
            )
            return make_result(
                False,
                error=(
                    f"🚫 '{tool_name}' is outside this agent's allowed tools "
                    f"({', '.join(allowed_tools)}). Use one of those instead."
                ),
                duration_ms=0,
            )

        # ── The person already said no to deleting in this task ─────────────
        if refused_delete_for(task_id):
            reason = check_destructive_denylist(tool_name, args)
            if reason:
                logger.warning(
                    "task=%s tool=%s refused without asking: the person "
                    "rejected a destructive action earlier in this task (%s)",
                    task_id, tool_name, reason,
                )
                return make_result(
                    False,
                    error=(
                        "🚫 Not run: the person already said no to deleting "
                        "or destroying data in this task. " + REJECTED_MESSAGE
                    ),
                    duration_ms=0,
                )

        # ── Telegram-driven safety policy ────────────────────────────────────
        # If the task was initiated from Telegram, the user can't see /
        # respond to the web-UI approval prompt. We split the policy:
        #   - Run the destructive-action denylist BEFORE the approval
        #     gate so even a "low-risk" tool with `rm -rf` in its args
        #     gets blocked. The denylist is a hard guard, never bypassed.
        #   - For tools that pass the denylist but ARE high-risk, skip
        #     the approval gate entirely (auto-approve). The user's
        #     whitelisted Telegram chat_id is itself the consent
        #     signal — the alternative is silent hangs the user can't
        #     resolve from inside Telegram.
        #
        # Web-UI / scheduled / other origins are unaffected — they fall
        # through to the existing approval flow below.
        try:
            from tools._context import get_triggered_by
            origin = get_triggered_by()
        except Exception:  # noqa: BLE001
            origin = ""

        # Unattended policy. Telegram / fleet_watcher were always trusted
        # origins. Two more ways to run with nobody at the approval prompt,
        # both REQUIRING a declared tool scope — auto-approving an agent
        # that can still reach shell/python would hand a prompt injection
        # the keys:
        #   * "api_trusted" — POST /tasks with require_approval=false
        #   * "schedule"    — a cron job whose agent is scoped
        unattended = (
            origin in _AUTO_APPROVE_ORIGINS
            or (origin in ("api_trusted", "schedule") and scoped)
        )
        if unattended:
            deny_reason = check_destructive_denylist(tool_name, args)
            if deny_reason:
                logger.warning(
                    "%s-driven task=%s blocked at tool=%s: %s "
                    "(args=%r)",
                    origin, task_id, tool_name, deny_reason, args,
                )
                # Structured "blocked" result — the orchestrator surfaces
                # this through its normal failure handling, and the
                # Telegram bridge's reply formatter shows it to the user
                # verbatim. Includes a pointer to the web UI as the
                # escape hatch for cases where the user genuinely meant
                # the destructive action.
                return make_result(
                    False,
                    error=(
                        f"🚫 Blocked by {origin} safety policy: {deny_reason}. "
                        f"Destructive actions are not allowed for headless "
                        f"({origin}) tasks. If you really meant this, open the "
                        f"session in the web UI and run it there with "
                        f"interactive approval."
                    ),
                    duration_ms=0,
                )
            # Past the denylist — auto-approve any high-risk gate below
            # by skipping it. Low-risk tools fall through to execute
            # normally just like web-UI tasks.
            if risk == "high":
                logger.info(
                    "%s-driven task=%s auto-approving high-risk tool=%s "
                    "(denylist passed)",
                    origin, task_id, tool_name,
                )
                # Skip the approval-store branch entirely; jump to execute.
                pass  # explicit no-op for readability

        # ── High-risk: gate on human approval ────────────────────────────────
        # Skipped above for Telegram-driven tasks that cleared the
        # denylist; runs as before for web-UI / scheduled / unknown
        # origins. Also skipped when the person already picked "Always
        # allow" for this tool in this session — held server-side, so it
        # works while their page is closed or asleep.
        elif risk == "high" and self._store.is_always_allowed(
            session_id or _bound_session_id(), tool_name,
        ):
            logger.info(
                "task=%s tool=%s runs without asking: 'always allow' was picked "
                "for it in this session", task_id, tool_name,
            )
        elif risk == "high":
            approval_id = await self._store.create_approval(
                task_id, tool_name, args,
                session_id=session_id or _bound_session_id(),
            )
            logger.info(
                "High-risk tool '%s' queued for approval (id=%s, task=%s)",
                tool_name, approval_id, task_id,
            )
            # Tell whoever is listening (web UI, CLI, SSE) that a human is
            # needed. Until this event existed the only way to learn of a
            # pending approval was to poll GET /approvals.
            _notify = getattr(self, "on_approval", None)
            if _notify:
                try:
                    await _notify({
                        "event": "approval_request",
                        "task_id": task_id,
                        "session_id": session_id or _bound_session_id(),
                        "approval_id": approval_id,
                        "tool": tool_name,
                        "args": args,
                        "risk": risk,
                    })
                except Exception as exc:  # noqa: BLE001
                    logger.debug("on_approval listener raised: %s", exc)
            # Read the auto-approve setting fresh on each call so toggling
            # it via Settings UI takes effect immediately (no agent
            # restart required). 0 = original behaviour (wait 5 min then
            # reject), > 0 = wait that many seconds then approve.
            try:
                from config import config as _cfg
                auto_after = float(getattr(_cfg, "approval_auto_approve_after", 0) or 0)
                wait_to = float(getattr(_cfg, "approval_wait_timeout", 86400) or 86400)
            except Exception:  # noqa: BLE001
                auto_after = 0.0
                wait_to = 86400.0
            # Time spent here is HUMAN time, not agent time — the subtask
            # clock stands still while the card waits (tools/_context
            # begin_human_wait / end_human_wait).
            from tools._context import begin_human_wait, end_human_wait
            begin_human_wait()
            try:
                approved = await self._store.wait_for_resolution(
                    approval_id,
                    timeout=wait_to,
                    auto_approve_after=auto_after,
                )
            except asyncio.CancelledError:
                # Stop pressed or the attempt was dropped: nobody waits on
                # this card any more, so retire it instead of leaving a
                # button that does nothing.
                self._store.abandon(approval_id)
                raise
            finally:
                end_human_wait()
            if not approved:
                reason = check_destructive_denylist(tool_name, args)
                if reason:
                    _remember_refused_delete(task_id, reason)
                return make_result(
                    False,
                    error="User rejected this action. " + REJECTED_MESSAGE,
                    duration_ms=0,
                )

        # ── Execute ───────────────────────────────────────────────────────────
        # Bind session_id to the context var BEFORE invoking the tool
        # so any code path that needs it (db_tool's engine lookup,
        # future per-session sandboxing) can read it without an extra
        # function param. ONLY bind if session_id is non-empty —
        # orchestrator.run() already set the ContextVar at the top of
        # the task, and that binding propagates here through asyncio's
        # context inheritance. Overwriting with "" (the default for
        # callers that don't supply session_id) would erase the
        # orchestrator-level binding for this one tool call.
        from tools._context import set_session_id, reset_session_id
        ctx_token = set_session_id(session_id) if session_id else None
        start = time.monotonic()
        try:
            result = await fn(**args)
            duration_ms = int((time.monotonic() - start) * 1000)
            if isinstance(result, dict) and "success" in result:
                result["duration_ms"] = duration_ms
                return result
            return make_result(True, result=result, duration_ms=duration_ms)
        except Exception as exc:  # noqa: BLE001
            duration_ms = int((time.monotonic() - start) * 1000)
            logger.error("Tool '%s' raised exception: %s", tool_name, exc)
            return make_result(False, error=str(exc), duration_ms=duration_ms)
        finally:
            if ctx_token is not None:
                reset_session_id(ctx_token)

    # ── Auto-registration ─────────────────────────────────────────────────────

    def auto_register_all(self) -> None:
        """
        Import and register every tool module under tools/.
        Called once at startup.
        """
        from tools.shell_tool import SHELL_TOOLS
        from tools.file_tool import FILE_TOOLS
        from tools.http_tool import HTTP_TOOLS
        from tools.package_tool import PACKAGE_TOOLS
        from tools.db_tool import DB_TOOLS
        from tools.gcp_tool import GCP_TOOLS
        from tools.deploy_tool import DEPLOY_TOOLS
        from tools.notify_tool import NOTIFY_TOOLS
        from tools.report_tool import REPORT_TOOLS
        from tools.analytic_tool import ANALYTIC_TOOLS
        from tools.search_tool import SEARCH_TOOLS
        # Browser tool sits next to http_tool semantically (both "fetch
        # a URL") but operates via headless Chromium so JS-rendered
        # pages actually surface their content. See browser_tool.py for
        # when to prefer it over fetch_url.
        from tools.browser_tool import BROWSER_TOOLS
        # Phase 3a (next-major-v2): markitdown universal doc → markdown
        # tool. Read-only, low risk. Wider format coverage than the
        # legacy pdf_extract_text; planner prompt nudges new plans
        # toward it. pdf_extract_text stays registered for back-compat.
        from tools.markitdown_tool import MARKITDOWN_TOOLS
        # Phase 4b (next-major-v2): 754 cybersecurity workflows from
        # mukul975/Anthropic-Cybersecurity-Skills (Apache 2.0), mapped
        # to MITRE ATT&CK / NIST CSF / D3FEND / ATLAS / AI RMF. Read-
        # only lookup — agent calls it when a goal touches security
        # workflows. See cyber_skills/README.md for the lifecycle.
        from tools.cyber_skills_tool import CYBER_SKILLS_TOOLS
        # v1.1.4: dedicated GitHub Trending scraper. Small models can't
        # reliably write scraping code for this even with a step-by-step
        # recipe in the planner prompt — they substitute wrong selectors
        # or mis-treat the HTML. Moving the parsing into a tested-working
        # Python tool means the planner just CALLS it instead of writing
        # the code. See tools/github_trending_tool.py for the story.
        from tools.github_trending_tool import GITHUB_TRENDING_TOOLS
        # v1.1.4: Chrome-attached tools — connect to the user's already-
        # running Chrome via CDP (--remote-debugging-port=9222) instead
        # of spinning up our own headless browser. Critical for X /
        # Twitter / LinkedIn / paid SaaS / any login-gated site where
        # anonymous browser_fetch fails or gets anti-bot blocked. The
        # user does a one-time Chrome setup; OpenTeddy then borrows
        # the authenticated session. See chrome_attached_tool.py for
        # the setup instructions and the full rationale.
        from tools.chrome_attached_tool import CHROME_ATTACHED_TOOLS
        # v1.1.6: dedicated Threads (Meta) search. Follows the same
        # pattern as x_search — tested CSS selectors + v1.1.6 anti-bot
        # hardening (stealth, rate limit, sleep window). Avoids the
        # "small model writes wrong scraper code and hallucinates the
        # output" failure mode that hit the user on the first Threads
        # task. Canonical URL is threads.net; threads.com is unrelated.
        from tools.threads_search_tool import THREADS_TOOLS
        # Cross-session digest: the latest result of every scheduled job
        # in one call, so overall status can be asked once instead of
        # opening each reporting session in turn.
        from tools.digest_tool import DIGEST_TOOLS
        # Printing (CUPS): print_file / printer_status. "我要列印" with an
        # upload is handled before planning (print_intent.py); these cover
        # printing as one step of a bigger job.
        from tools.print_tool import PRINT_TOOLS
        # Smart home through Home Assistant (home_assistant.py). Short
        # commands go straight to HA Assist before planning (home_intent.py).
        from tools.home_tool import HOME_TOOLS
        # Weather from Open-Meteo (no key); short questions are answered
        # before planning (weather.py).
        from tools.weather_tool import WEATHER_TOOLS
        # Coding handed to Claude Code (headless `claude -p`) in the background.
        from tools.claude_code_tool import CLAUDE_CODE_TOOLS
        # Google calendar + Gmail (read-only) and one-shot reminders.
        from tools.personal_tool import PERSONAL_TOOLS
        # The person's own Chrome through the OpenTeddy extension
        # (browser_bridge.py). Last, like PERSONAL_TOOLS: hidden from anyone
        # who hasn't paired a browser without moving the cached prompt prefix.
        from tools.browser_ext_tool import BROWSER_EXT_TOOLS
        # Seeing pages OpenTeddy made (headless), and reading skills
        # (agent_skills/) mid-task.
        from tools.page_look_tool import PAGE_LOOK_TOOLS
        from tools.read_guide_tool import READ_GUIDE_TOOLS
        # The owner's knowledge base (knowledge.py) — only for a task that has
        # datasets, so it goes with the hidden-for-some tools at the end.
        from tools.knowledge_tool import KNOWLEDGE_TOOLS

        for fn, schema, risk in (
            SHELL_TOOLS + FILE_TOOLS + HTTP_TOOLS
            + PACKAGE_TOOLS + DB_TOOLS + GCP_TOOLS + DEPLOY_TOOLS
            + NOTIFY_TOOLS + REPORT_TOOLS + ANALYTIC_TOOLS
            + SEARCH_TOOLS + BROWSER_TOOLS + MARKITDOWN_TOOLS
            + CYBER_SKILLS_TOOLS + GITHUB_TRENDING_TOOLS
            + CHROME_ATTACHED_TOOLS + THREADS_TOOLS + DIGEST_TOOLS
            + PRINT_TOOLS + HOME_TOOLS + WEATHER_TOOLS + CLAUDE_CODE_TOOLS
            + PAGE_LOOK_TOOLS + READ_GUIDE_TOOLS
            # Hidden for people without Google / a paired browser — last, so
            # leaving them out keeps the cached prompt prefix.
            + PERSONAL_TOOLS + BROWSER_EXT_TOOLS + KNOWLEDGE_TOOLS
        ):
            self.register(fn, schema, risk)

        # Enterprise worker mode only: tools a personal install never sees
        # (and whose absence keeps its cached prompt prefix unchanged).
        try:
            from config import config as _cfg
            if getattr(_cfg, "worker_mode", False):
                from tools.repro_tool import WORKER_TOOLS
                for fn, schema, risk in WORKER_TOOLS:
                    self.register(fn, schema, risk)
        except Exception as exc:  # noqa: BLE001
            logger.warning("worker tools not registered: %s", exc)

        logger.info("Auto-registered %d tools.", len(self._tools))


# Module-level singleton
tool_registry = ToolRegistry()
