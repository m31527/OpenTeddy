"""
check_reproduction — worker mode only (config.worker_mode).

When OpenTeddy fixes a bug as an enterprise-ai-os worker, the fix only
counts if a new test reproduces the bug: it must fail on the original code
and pass with the fix. The worker checks that itself afterwards; this tool
lets the model run the same check before it finishes, so it can repair a
test that does not reproduce anything.

How: in the session workspace (a git repository whose first commit is the
original code), put the original source back while keeping the changed
tests, run those tests, then restore the fix. Reports the test runner's
exit code: 1 = reproduces (tests ran and failed); 0 = the tests pass on the
bug too; 2 = they cannot even be collected (e.g. they import something only
the fix adds). Never commits, never touches anything outside the workspace.
"""
from __future__ import annotations

import asyncio
import os
import re
import shlex
from typing import Any, Dict, List, Tuple

from tool_registry import RiskLevel, make_result

_TEST_PATH = re.compile(r"(^|/)tests?/|(^|/)test_[^/]*\.py$|_test\.py$")
_GIT = ["git", "-c", "core.hooksPath=/dev/null", "-c", "core.fsmonitor=false"]
_DEFAULT_COMMAND = "python -m pytest -q -p no:cacheprovider"


async def _run(argv: List[str], cwd: str, stdin: bytes | None = None,
               timeout: float = 600) -> Tuple[int, str]:
    proc = await asyncio.create_subprocess_exec(
        *argv, cwd=cwd, stdin=asyncio.subprocess.PIPE if stdin is not None else None,
        stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.STDOUT,
    )
    try:
        out, _ = await asyncio.wait_for(proc.communicate(stdin), timeout=timeout)
    except asyncio.TimeoutError:
        proc.kill()
        return 124, f"timed out after {timeout:.0f}s"
    return proc.returncode or 0, out.decode("utf-8", "replace")


async def check_reproduction() -> Dict[str, Any]:
    try:
        from config import effective_workspace_dir
        ws = effective_workspace_dir()
    except Exception:  # noqa: BLE001
        ws = os.getcwd()
    if not os.path.isdir(os.path.join(ws, ".git")):
        return make_result(False, error="the workspace is not a git repository")
    await _run(_GIT + ["add", "-A"], ws)
    code, names = await _run(_GIT + ["diff", "--cached", "--no-renames", "--name-only"], ws)
    changed = [n for n in names.splitlines() if n.strip()]
    tests = [p for p in changed if _TEST_PATH.search(p) and p.endswith(".py")]
    source = [p for p in changed if not _TEST_PATH.search(p)]
    if not tests:
        return make_result(True, result={"reproduces": False,
                                         "verdict": "no test was added or changed yet"})
    if not source:
        return make_result(True, result={"reproduces": False,
                                         "verdict": "the source has not been changed yet"})
    _, patch = await _run(_GIT + ["diff", "--cached", "--no-renames", "--binary", "--"] + source, ws)
    code, out = await _run(_GIT + ["apply", "-R"], ws, stdin=patch.encode())
    if code != 0:
        return make_result(False, error=f"could not put the original source back: {out[-300:]}")
    try:
        command = shlex.split(os.environ.get("OPENTEDDY_WORKER_TEST_COMMAND", _DEFAULT_COMMAND))
        run_code, run_out = await _run(command + tests, ws)
    finally:
        restored, rout = await _run(_GIT + ["apply"], ws, stdin=patch.encode())
        await _run(_GIT + ["add", "-A"], ws)
    if restored != 0:
        return make_result(False, error=f"the fix could not be restored: {rout[-300:]}")
    verdict = {
        1: "reproduces the bug: the changed tests fail on the original code — good",
        0: "does NOT reproduce: the changed tests also pass on the original code; "
           "make the test call the code the way the incident did, so it fails without the fix",
        2: "does NOT reproduce: the changed tests cannot even be collected on the original "
           "code (e.g. they import something only the fix adds); test public behaviour instead",
    }.get(run_code, f"does NOT reproduce: the test run exited with {run_code}")
    return make_result(True, result={
        "reproduces": run_code == 1,
        "exit_code": run_code,
        "verdict": verdict,
        "tests": tests,
        "output_tail": run_out[-3000:],
    })


_SCHEMA = {"type": "function", "function": {
    "name": "check_reproduction",
    "description": (
        "Check that your new or changed test reproduces the bug: puts the ORIGINAL source "
        "back, runs only the changed tests, then restores your fix. The fix only counts if "
        "this says it reproduces (tests fail on the original code). Call it after the full "
        "test suite passes, before you finish; if it does not reproduce, fix the test."),
    "parameters": {"type": "object", "properties": {}}}}

# Registered only in worker mode (tool_registry.auto_register_all).
WORKER_TOOLS: List[Tuple[Any, Dict[str, Any], RiskLevel]] = [
    (check_reproduction, _SCHEMA, "low"),
]
