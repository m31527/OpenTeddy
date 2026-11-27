"""
Worker mode (OPENTEDDY_WORKER_MODE) — OpenTeddy as a worker for
enterprise-ai-os (its ADR-0001). Off by default; these tests turn it on
in-process.

  A. denylist: file text is not scanned as a command in worker mode;
     commands and destructive tool names still are; off → unchanged.
  B. goal shortcuts: a "用 Claude Code …" goal never reaches the Claude
     Code shortcut in worker mode, and still does with it off.
  C. scheduling: recurrence wording never becomes a schedule in worker mode.
  D. agent_id + workspace_dir: the task runs in workspace_dir (was dropped).
  E. startup: no home features (Telegram, watchers, …) in worker mode.

Standalone runner (no pytest in this repo):
    .venv/bin/python tests/test_worker_mode.py
"""
from __future__ import annotations

import asyncio
import logging
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
logging.disable(logging.WARNING)

from config import config  # noqa: E402

_TMP = tempfile.mkdtemp(prefix="openteddy-worker-")
config.db_path = os.path.join(_TMP, "tracker.db")
config.decision_mode = "off"
config.decision_preload = False

from tool_registry import check_destructive_denylist  # noqa: E402


def test_denylist() -> None:
    code_edit = {"path": "app/files.py", "old_text": "x", "new_text": "os.unlink(tmp)  # rm the temp"}
    config.worker_mode = False
    assert check_destructive_denylist("edit_file", code_edit), "off: unchanged (content scanned)"
    config.worker_mode = True
    try:
        assert check_destructive_denylist("edit_file", code_edit) is None
        assert check_destructive_denylist(
            "write_file", {"path": "a.sql", "content": "DELETE FROM t WHERE id = 1"}
        ) is None
        # commands are still scanned in full
        assert check_destructive_denylist("shell_exec_write", {"command": "rm -rf build"})
        assert check_destructive_denylist("db_execute", {"sql": "DROP TABLE users"})
        # destructive tool names still blocked, and a path is still a path
        assert check_destructive_denylist("delete_file", {"path": "a.py"})
        assert check_destructive_denylist("edit_file", {"path": "x; rm -rf /", "new_text": "y"})
    finally:
        config.worker_mode = False
    print("  ✓ denylist: worker mode skips file text only; commands, names, paths still checked")


async def test_http_and_orchestrator() -> None:
    import main as M
    import telegram_bridge
    import watchers
    from httpx import ASGITransport, AsyncClient
    from models import TaskResult, TaskRequest, TaskStatus
    from orchestrator import Orchestrator

    started: list = []

    async def rec_tg(*a, **k):  # noqa: ANN002, ANN003
        started.append("telegram")

    async def rec_watch(*a, **k):  # noqa: ANN002, ANN003
        started.append("watchers")

    telegram_bridge.start = rec_tg
    watchers.start = rec_watch

    # ── E. startup ──
    config.worker_mode = True
    async with M.app.router.lifespan_context(M.app):
        assert started == [], started
        print("  ✓ startup: no Telegram, no watchers in worker mode")

        # ── B. goal shortcuts on the real orchestrator ──
        reached: list = []

        async def rec_claude_code(self, req, *a, **k):  # noqa: ANN001, ANN002, ANN003
            reached.append("claude_code")
            return TaskResult(task_id=req.id, status=TaskStatus.COMPLETED, summary="cc")

        async def stop_at_planner(self, req):  # noqa: ANN001
            reached.append("planner")
            raise RuntimeError("stop here")

        real_cc, real_pick = Orchestrator._claude_code, Orchestrator._pick_skills
        Orchestrator._claude_code = rec_claude_code
        Orchestrator._pick_skills = stop_at_planner
        try:
            goal = "用 Claude Code 在 /tmp 修好測試"
            try:
                await M.orchestrator.run(TaskRequest(goal=goal, session_id="wm-1"))
            except RuntimeError:
                pass  # the planner stand-in stops the run
            assert reached == ["planner"], reached
            config.worker_mode = False
            reached.clear()
            try:
                await M.orchestrator.run(TaskRequest(goal=goal, session_id="wm-2"))
            except RuntimeError:
                pass  # the planner stand-in stops the run
            assert reached == ["claude_code"], reached
            config.worker_mode = True
        finally:
            Orchestrator._claude_code, Orchestrator._pick_skills = real_cc, real_pick
        print("  ✓ shortcuts: worker mode goes to the planner; off → the Claude Code shortcut fires")

        # ── C + D over HTTP, with a stand-in orchestrator ──
        calls: list = []

        async def fake_run(req):  # noqa: ANN001
            calls.append(req)
            await M.tracker.create_task(req)
            await M.tracker.update_task_status(req.id, TaskStatus.COMPLETED, "ok")
            await M.ws_manager.broadcast({"type": "task.done", "task_id": req.id,
                                          "status": "completed", "summary": "ok"})
            return TaskResult(task_id=req.id, status=TaskStatus.COMPLETED, summary="ok")

        real_run = M.orchestrator.run
        M.orchestrator.run = fake_run
        try:
            async with AsyncClient(transport=ASGITransport(app=M.app), base_url="http://t") as c:
                r = await c.post("/tasks", json={"intent": "每天早上 9 點檢查伺服器並回報", "wait": True})
                assert r.status_code == 202, r.text
                assert len(calls) == 1 and calls[0].goal.startswith("每天早上"), calls
                print("  ✓ scheduling: recurrence wording runs as a task, never becomes a schedule")

                r = await c.post("/agents", json={"name": "wm-agent", "mode": "code",
                                                  "allowed_tools": ["read_file"]})
                agent = r.json()["agent"]
                proj = os.path.realpath(tempfile.mkdtemp(prefix="wm-proj-"))
                r = await c.post("/tasks", json={
                    "intent": "fix it", "agent_id": agent["id"], "workspace_dir": proj,
                    "privacy": "local_only", "require_approval": False, "wait": True,
                })
                assert r.status_code == 202, r.text
                sess = await M.tracker.get_session(r.json()["session_id"])
                assert os.path.realpath(sess.get("workspace_dir") or "") == proj, sess
                assert sess.get("agent_id") == agent["id"], sess
                assert sess.get("local_only") in (1, True), sess
                await c.delete(f"/agents/{agent['id']}")
                print("  ✓ agent_id + workspace_dir: the session runs in workspace_dir, local only")
        finally:
            M.orchestrator.run = real_run
    config.worker_mode = False


async def main() -> None:
    print("A. denylist")
    test_denylist()
    print("B–E. orchestrator, http, startup")
    await test_http_and_orchestrator()
    print("\nALL WORKER MODE TESTS PASS")


if __name__ == "__main__":
    asyncio.run(main())
