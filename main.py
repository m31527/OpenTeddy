"""
OpenTeddy Main Entry Point
FastAPI server exposing the multi-agent system over HTTP.
Run with: uvicorn main:app --reload
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import uuid

import httpx
from contextlib import asynccontextmanager
from datetime import datetime
from typing import Any, AsyncGenerator, List, Optional

from fastapi import FastAPI, File, Form, HTTPException, Query, Request, UploadFile, WebSocket, WebSocketDisconnect
from pydantic import BaseModel
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles

from approval_store import approval_store
from config import config
from escalation import EscalationAgent
from executor import Executor
from memory import MemoryManager
from models import (
    AgentDefinition,
    CreateAgentRequest,
    CreateSessionRequest,
    RunRequest,
    RunResponse,
    Session,
    SessionListResponse,
    SessionMode,
    SkillListResponse,
    StatusResponse,
    TaskRequest,
    TaskStatus,
    UpdateAgentRequest,
)
from orchestrator import Orchestrator
from settings_store import SETTINGS_META, settings_store
from skill_factory import SkillFactory
from tool_registry import tool_registry
from tracker import Tracker

# ── Logging ───────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("openteddy")

# In-memory ring buffer of formatted log lines, drained by the diagnostics
# endpoint. Holds the last ~5000 lines (≈1 MB) which is enough to cover
# multi-task debugging without ballooning RAM.
from collections import deque  # noqa: E402  (deliberate placement near logging setup)


class _RingBufferHandler(logging.Handler):
    """Logging handler that retains the last `max_lines` records in RAM."""

    def __init__(self, max_lines: int = 5000) -> None:
        super().__init__(level=logging.INFO)
        self.buffer: deque[str] = deque(maxlen=max_lines)
        self.setFormatter(logging.Formatter(
            "%(asctime)s [%(levelname)s] %(name)s: %(message)s"
        ))

    def emit(self, record: logging.LogRecord) -> None:
        try:
            self.buffer.append(self.format(record))
        except Exception:  # noqa: BLE001
            self.handleError(record)

    def snapshot(self) -> str:
        return "\n".join(self.buffer)


_ring_log_handler = _RingBufferHandler()
logging.getLogger().addHandler(_ring_log_handler)

# Mask bot tokens / API keys in every log line (journald and the ring
# buffer above), and drop httpx's per-request INFO lines that carried them.
import log_redact  # noqa: E402
log_redact.install()

# ── Application state ─────────────────────────────────────────────────────────
tracker:          Tracker
skill_factory:    SkillFactory
executor:         Executor
escalation_agent: EscalationAgent
orchestrator:     Orchestrator
memory_manager:   MemoryManager

# ── WebSocket connection manager ──────────────────────────────────────────────

class _WSManager:
    """Tracks all active WebSocket connections and broadcasts events.

    #7 Reconnect + replay: keeps a small ring buffer of recently
    broadcast events stamped with `_ts` (server epoch seconds). Clients
    that reconnect after a network blip / laptop sleep can pass
    `?since=<ts>` on the WS URL, and we replay every buffered event
    that came in after that timestamp before resuming live streaming.
    """

    # Buffer enough to cover ~30 s of a chatty task without the buffer
    # eating much memory (each event ~500 B → 600 events ≈ 300 KB).
    _BUFFER_MAX = 600

    def __init__(self) -> None:
        self._connections: set[WebSocket] = set()
        from collections import deque
        # deque of (ts: float, msg: str)
        self._buffer: deque = deque(maxlen=self._BUFFER_MAX)
        # In-process listeners — same broadcast stream the WebSocket
        # clients see, but consumed by Python callbacks instead. Used
        # by the Telegram bridge to mirror live task progress into the
        # chat (edit a single "🐻 Subtask 3/5 …" message in place as
        # the orchestrator works through subtasks). Listeners are
        # callables `async (event: dict) -> None`; exceptions in one
        # listener never affect other listeners or the WebSocket
        # broadcast itself.
        self._listeners: list = []

    async def connect(self, ws: WebSocket, since: float = 0.0) -> None:
        await ws.accept()
        self._connections.add(ws)
        # Replay missed events. Walk the ring buffer; deque's iteration
        # is in insertion order so events come back in the original
        # sequence, which preserves UI rendering correctness.
        if since > 0 and self._buffer:
            replayed = 0
            for ts, msg in self._buffer:
                if ts > since:
                    try:
                        await ws.send_text(msg)
                        replayed += 1
                    except Exception:  # noqa: BLE001
                        return
            if replayed:
                logger.info(
                    "WS reconnect replay: sent %d buffered events since ts=%.3f",
                    replayed, since,
                )

    def disconnect(self, ws: WebSocket) -> None:
        self._connections.discard(ws)

    def subscribe(self, callback) -> object:
        """Register an in-process listener for broadcast events. The
        callback is `async (event: dict) -> None` and is invoked AFTER
        the WebSocket clients receive the event (so a slow listener can
        never delay browser updates). Returns the callback itself as
        an opaque token to pass to :meth:`unsubscribe`.
        """
        self._listeners.append(callback)
        return callback

    def unsubscribe(self, token: object) -> None:
        """Remove a listener registered via :meth:`subscribe`. Safe to
        call with an unknown token (no-op). Telegram bridge calls this
        in a finally block to make sure a crashed run doesn't leak the
        listener and have it firing on subsequent unrelated tasks."""
        try:
            self._listeners.remove(token)
        except ValueError:
            pass

    async def broadcast(self, data: dict) -> None:
        """Send a JSON event to every connected client (fire-and-forget per client).
        Also stamps the event with `_ts` and stores it in the ring buffer
        for late-joining / reconnecting clients to replay (#7)."""
        import json as _json
        import time as _time
        # Stamp event server-side so client knows what to send back as
        # `since` on reconnect. Don't overwrite any existing _ts (caller
        # might have set one for testing).
        if "_ts" not in data:
            data["_ts"] = _time.time()
        # Browsers (no login) never see a private task's content — someone's
        # calendar or mail goes to their Telegram only (privacy.py). The
        # in-process listeners below still get the full event.
        import privacy as _privacy
        shown = _privacy.scrub_event(data)
        if shown is not None:
            msg = _json.dumps(shown, ensure_ascii=False)
            # Buffer first so a slow client can't drop us — we want every
            # broadcast captured for replay, even ones that fail to deliver.
            self._buffer.append((data["_ts"], msg))
            dead: set[WebSocket] = set()
            for ws in list(self._connections):
                try:
                    await ws.send_text(msg)
                except Exception:  # noqa: BLE001
                    dead.add(ws)
            self._connections -= dead

        # In-process listeners last so a slow listener (Telegram API
        # round-trip, rate-limited editMessageText) can never delay the
        # browser UI's WebSocket update. Each listener is fully sand-
        # boxed: an exception in one doesn't affect others or the rest
        # of broadcast(). Iterate over a snapshot so a listener that
        # unsubscribes itself mid-call doesn't mutate the list we're
        # walking.
        for cb in list(self._listeners):
            try:
                await cb(data)
            except Exception as exc:  # noqa: BLE001
                logger.debug("ws_manager listener raised: %s", exc)


ws_manager = _WSManager()


# ── In-flight task registry ───────────────────────────────────────────────────
# Maps task_id → asyncio.Task so POST /tasks/{id}/cancel can interrupt a
# running orchestrator.run() coroutine (Stop button in the UI).
_running_tasks: dict[str, asyncio.Task] = {}


async def _maybe_build_cyber_skills_index() -> None:
    """Auto-build cyber_skills/index.json on startup if it's missing.

    The cyber_skill_lookup tool needs a populated index to work, and
    building it requires ~755 GitHub API requests (~12 min). Asking
    every new user to remember to run `python cyber_skills/update.py`
    once is a UX bug — they install OpenTeddy, the tool silently
    no-ops, and they don't realise security workflows + trend research
    aren't available.

    So: at server startup, if the index file is missing, fire off
    update.py as a background subprocess and stream its `--progress-json`
    output to ws_manager so the UI can render a toast. The server is
    fully usable while this runs; only `cyber_skill_lookup` is gated.

    Skipped (no-op) if:
      - The index already exists (one-time build, doesn't re-run on
        every restart). To force a refresh, delete index.json + restart,
        or POST /admin/cyber_skills/refresh (not implemented in this
        commit — manual delete is the v1.1.0 escape hatch).
      - update.py is missing (corrupted install, etc.) — log + skip
        rather than crash.

    Failures are surfaced via ws_manager too, so the UI can show a
    "build failed, retry" toast instead of leaving the user wondering
    why the tool keeps returning empty results.
    """
    import sys
    from pathlib import Path

    project_root = Path(__file__).parent
    index_path = project_root / "cyber_skills" / "index.json"
    updater_path = project_root / "cyber_skills" / "update.py"

    if index_path.exists():
        # Already built. The tool will pick it up via its own lazy load.
        return
    if not updater_path.exists():
        logger.warning(
            "cyber-skills auto-build skipped — updater missing at %s",
            updater_path,
        )
        return

    logger.info(
        "cyber-skills index missing; spawning %s in background "
        "(~12 min, progress streamed via ws_manager)",
        updater_path,
    )
    await ws_manager.broadcast({
        "event": "cyber_skills.progress",
        "stage": "spawning",
        "message": "Building cyber-skills knowledge index (one-off, ~12 min)…",
    })

    try:
        proc = await asyncio.create_subprocess_exec(
            sys.executable, str(updater_path), "--progress-json", "--quiet",
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            cwd=str(project_root),
        )
    except Exception as exc:  # noqa: BLE001
        logger.warning(
            "cyber-skills auto-build failed to spawn (non-fatal): %s", exc,
        )
        await ws_manager.broadcast({
            "event": "cyber_skills.progress",
            "stage": "failed",
            "error": f"could not spawn updater: {exc}",
        })
        return

    # Stream stdout — each line is one JSON progress event from the
    # updater. Forward verbatim to ws_manager (already-stamped fields
    # become part of the broadcast envelope).
    assert proc.stdout is not None
    while True:
        line = await proc.stdout.readline()
        if not line:
            break
        try:
            payload = json.loads(line.decode("utf-8", errors="replace"))
        except Exception:  # noqa: BLE001
            continue  # non-JSON line; ignore
        await ws_manager.broadcast({
            "event": "cyber_skills.progress",
            **payload,
        })

    rc = await proc.wait()
    if rc == 0:
        logger.info("cyber-skills index built successfully (rc=0)")
    else:
        stderr_bytes = await proc.stderr.read() if proc.stderr else b""
        err = stderr_bytes.decode("utf-8", errors="replace")[-500:]
        logger.warning(
            "cyber-skills auto-build exited with rc=%d. stderr tail: %s",
            rc, err,
        )
        await ws_manager.broadcast({
            "event": "cyber_skills.progress",
            "stage": "failed",
            "error": f"updater exited rc={rc}",
        })


async def _warmup_ollama_models() -> None:
    """Fire-and-forget background warmup that asks Ollama to pre-load
    both the orchestrator (Gemma) and the executor (Qwen) into VRAM.

    Why this exists: the very first LLM call after a cold start —
    server boot, or after Ollama's KEEP_ALIVE timeout caused a model
    unload — has to read 2-4 GB of weights from disk into VRAM. On a
    typical NVMe + GPU setup this is ~5-15 s. Without warmup, the
    user's first task pays that cost; their second task feels fast
    by comparison and they're left wondering "is OpenTeddy slow or
    just my model?". With warmup, the first real task feels as fast
    as the second.

    The trick: ``num_predict=1`` makes the response one single token
    long, so we get the load cost without paying for a real
    generation. The model stays resident afterwards (Ollama's
    default 5-min KEEP_ALIVE keeps it hot for the user's first
    actual request).

    Failure modes are all benign: Ollama not running yet, network
    blip, model not pulled. Logged at debug, never raised — server
    startup must not fail because of a warmup hiccup.
    """
    import httpx as _httpx

    base = (getattr(config, "gemma_base_url", "") or "http://localhost:11434").rstrip("/")

    models_to_warm: list[tuple[str, str]] = []
    g_model = (getattr(config, "gemma_model", "") or "").strip()
    q_model = (getattr(config, "qwen_model", "") or "").strip()
    if g_model:
        models_to_warm.append(("orchestrator", g_model))
    if q_model and q_model != g_model:
        models_to_warm.append(("executor", q_model))
    # A separate voice model is warmed only when one is explicitly set;
    # by default the voice lane reuses the (already warm) planner model.
    v_model = (getattr(config, "voice_model", "") or "").strip()
    if v_model and v_model not in (g_model, q_model):
        models_to_warm.append(("voice", v_model))
    # A model on a vLLM server of its own is loaded there already; asking
    # Ollama for it would load a second copy.
    import local_engine as _le
    models_to_warm = [(r, m) for r, m in models_to_warm if not _le.routed(m)]

    if not models_to_warm:
        return

    logger.info(
        "Pre-warming %d Ollama model(s) in background: %s",
        len(models_to_warm),
        ", ".join(name for _, name in models_to_warm),
    )

    # Warm each model with the context size its real calls use: Ollama loads
    # a model again when num_ctx changes, so a warm-up at the default size
    # was thrown away and the first real request paid a 5.7 s load (demo2,
    # 11/21 — every restart, on home too).
    num_ctx = {
        "orchestrator": int(getattr(config, "gemma_num_ctx", 16384)),
        "executor": int(getattr(config, "qwen_num_ctx", 16384)),
        "voice": 4096,                                  # voice_fastpath._NUM_CTX for its own model
    }
    for role, model in models_to_warm:
        try:
            async with _httpx.AsyncClient(timeout=120.0) as client:
                resp = await client.post(
                    f"{base}/api/chat",
                    json={
                        "model":    model,
                        "messages": [{"role": "user", "content": "hi"}],
                        "stream":   False,
                        # 1 token output — we only care about the load
                        # cost, not the generation cost. Some Ollama
                        # versions ignore num_predict at exactly 1 due
                        # to a minimum-greater-than guard; we set 2 as
                        # a defensive floor that still completes in
                        # ~50 ms once the model is hot.
                        "options":  {"num_predict": 2, "num_ctx": num_ctx[role]},
                        # Pin keep_alive on the warmup call too — point
                        # of warmup is to leave the model resident; if
                        # we passed nothing and Ollama's default was
                        # 5 min, the model would unload again before
                        # the user's first real request.
                        "keep_alive": getattr(
                            config, "ollama_keep_alive", "24h",
                        ),
                    },
                )
            if resp.status_code == 200:
                logger.info(
                    "Ollama warmup OK: %s (%s)", role, model,
                )
            else:
                logger.debug(
                    "Ollama warmup returned %d for %s (%s): %s",
                    resp.status_code, role, model, resp.text[:160],
                )
        except Exception as exc:  # noqa: BLE001
            # Cold-start may hit "model not yet pulled" or "Ollama not
            # running" — both legitimate states where the user will see
            # a clearer error on their first real request. Debug-level
            # so this doesn't clutter normal logs.
            logger.debug(
                "Ollama warmup failed for %s (%s) — non-fatal: %s",
                role, model, exc,
            )


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator:  # type: ignore[type-arg]
    """Open / close shared resources around the app's lifetime."""
    global tracker, skill_factory, executor, escalation_agent, orchestrator, memory_manager

    try:
        config.validate()
    except ValueError as exc:
        logger.warning("Config warning: %s", exc)

    # ── Settings store (must init before config.reload_from_store) ─────────────
    try:
        await settings_store.init()
        await config.reload_from_store(settings_store)
        logger.info("Settings loaded from DB.")
    except Exception as exc:  # noqa: BLE001
        logger.warning("SettingsStore init warning: %s", exc)

    # Auto-register all tools
    try:
        tool_registry.auto_register_all()
    except Exception as exc:  # noqa: BLE001
        logger.warning("Tool auto-registration warning: %s", exc)

    # Ensure the agent workspace exists — Code / Analytic modes default
    # shell commands to run here. Created once at startup so the first
    # shell_exec_* call doesn't race to mkdir.
    #
    # Print the absolute path BIG AND LOUD so users can immediately see
    # where their clones / builds are landing, regardless of which dir
    # they started uvicorn from. Most deploy confusions trace back to
    # "I thought it was in a different agent-workspace".
    try:
        ws = os.path.abspath(config.agent_workspace_dir)
        os.makedirs(ws, exist_ok=True)
        logger.info("=" * 72)
        logger.info("OpenTeddy agent workspace: %s", ws)
        logger.info("  All git clones, builds, file writes default to this dir.")
        logger.info("  Override with AGENT_WORKSPACE_DIR env var or Settings → Agent Workspace.")
        logger.info("=" * 72)
    except Exception as exc:  # noqa: BLE001
        logger.warning("Could not create agent workspace %s: %s",
                       config.agent_workspace_dir, exc)

    tracker = Tracker()
    await tracker.open()
    # Every task's notes and actions, saved with it when it ends — shown
    # folded under the answer ("How it got there"), see process_log.py.
    import process_log
    _proc_tracker = tracker

    async def _record_process(ev: dict) -> None:
        await process_log.listener(_proc_tracker, ev)

    ws_manager.subscribe(_record_process)
    try:
        _swept = await tracker.fail_interrupted_tasks()
        if _swept:
            logger.info("Marked %d task(s) left 'running' by a previous run as interrupted", _swept)
    except Exception as exc:  # noqa: BLE001
        logger.warning("Interrupted-task sweep failed (non-fatal): %s", exc)

    # Long-term memory (ChromaDB — gracefully degrades if not installed)
    memory_manager = MemoryManager(db_path=config.memory_db_path)
    await memory_manager.open()

    skill_factory    = SkillFactory(tracker)
    executor         = Executor(
        tracker,
        skill_factory,
        registry=tool_registry,
        ws_callback=ws_manager.broadcast,   # ← 接線 WebSocket 廣播
    )
    # The cloud model takes over a step with the same tools and the same
    # event stream (process record, file cards) as the local executor.
    escalation_agent = EscalationAgent(
        tracker, registry=tool_registry, push_event=executor._push_event,
    )
    orchestrator     = Orchestrator(
        tracker, executor, escalation_agent, skill_factory,
        memory=memory_manager,
    )

    logger.info(
        "OpenTeddy is ready 🐻  (%d tools registered, memory=%s)",
        len(tool_registry.list_tools()),
        "enabled" if memory_manager.is_available else "disabled",
    )

    # Validate the orchestrator model. Verified across hundreds of test
    # runs: non-Gemma orchestrators (Qwen, Llama, etc.) regularly flub
    # the planning role, and users with no Claude key configured won't
    # have the escalation safety net to recover. Loud warning at startup
    # is the cheapest place to surface this — log lines from sidecar's
    # stderr show up under launchd's diagnostic capture, and the UI
    # surfaces the same warning under the Settings dropdown.
    _orch = (config.gemma_model or "").lower()
    if not _orch.startswith("gemma"):
        logger.warning(
            "─" * 70 + "\n"
            "  ⚠ Orchestrator model is %r — NOT a Gemma family model.\n"
            "    Orchestration may misbehave; gemma3:4b is the validated\n"
            "    pick for this role. Adjust at: Settings → Model Settings\n"
            "    → Orchestrator Model (Gemma).\n"
            + "─" * 70,
            config.gemma_model,
        )
        if not (config.anthropic_api_key or "").strip():
            logger.warning(
                "  No Claude API key set either — there is no safety net\n"
                "  when the local orchestrator fails. Tasks will fail hard\n"
                "  rather than escalate. Configure either:\n"
                "    (a) Settings → Orchestrator Model: pick gemma3:4b\n"
                "    (b) Settings → Claude API Key: paste an Anthropic key\n"
            )
    # Home features — none of them in worker mode (config.worker_mode).
    if not config.worker_mode:
        # Telegram inbound bridge — long-polls Telegram for messages from
        # whitelisted chats and (Phase 2+) routes them through the
        # orchestrator. No-ops cleanly if not configured. See
        # telegram_bridge.py for the lifecycle + security model.
        try:
            from telegram_bridge import start as _start_tg_bridge
            await _start_tg_bridge(tracker, orchestrator)
        except Exception as exc:  # noqa: BLE001
            logger.warning("Telegram bridge startup failed (non-fatal): %s", exc)

        # Scheduled tasks — APScheduler-driven recurring runs. Loads all
        # enabled schedules from SQLite and registers their cron triggers
        # so a 9:30 AM run survives a server restart. See scheduler.py
        # for the trigger handler, circuit-breaker, and Telegram delivery
        # path.
        try:
            from scheduler import start as _start_scheduler
            await _start_scheduler(tracker, orchestrator, ws_manager.broadcast)
        except Exception as exc:  # noqa: BLE001
            logger.warning("Scheduler startup failed (non-fatal): %s", exc)

        # One-shot reminders ("明天 9 點提醒我…"): reload pending ones, start
        # the loop that fires them. Ones that came due while down fire now.
        try:
            from reminders import start as _start_reminders
            await _start_reminders(tracker)
        except Exception as exc:  # noqa: BLE001
            logger.warning("Reminders startup failed (non-fatal): %s", exc)
        # Per-person Google accounts (calendar + Gmail, read-only).
        try:
            from google_auth import start as _start_google
            await _start_google(tracker)
        except Exception as exc:  # noqa: BLE001
            logger.warning("Google accounts startup failed (non-fatal): %s", exc)
        # Per-person browsers paired through the OpenTeddy extension.
        try:
            from browser_bridge import start as _start_browser
            await _start_browser(tracker)
        except Exception as exc:  # noqa: BLE001
            logger.warning("Browser pairing startup failed (non-fatal): %s", exc)

    # Knowledge base datasets (knowledge.py) — the tables exist even while it's off.
    try:
        from knowledge import start as _start_knowledge
        await _start_knowledge(tracker)
    except Exception as exc:  # noqa: BLE001
        logger.warning("Knowledge base startup failed (non-fatal): %s", exc)
    # Watchers, titler, warm-ups, downloads, fleet — none in worker mode.
    if not config.worker_mode:
        # Event triggers: typhoon, upcoming meeting, device offline, important mail.
        try:
            from watchers import start as _start_watchers
            await _start_watchers(tracker)
        except Exception as exc:  # noqa: BLE001
            logger.warning("Watchers startup failed (non-fatal): %s", exc)
        # Unnamed sessions get a title from the model while nothing is running.
        try:
            from session_titler import start as _start_titler
            await _start_titler(tracker, orchestrator, ws_manager.broadcast)
        except Exception as exc:  # noqa: BLE001
            logger.warning("Session titler startup failed (non-fatal): %s", exc)

        # Pre-warm Ollama models in the background. First LLM call after a
        # cold start (or after Ollama's KEEP_ALIVE timeout expired) has to
        # load the model into VRAM — typically 5-15 s for a Gemma 3:4B
        # class model. By firing a tiny throwaway call at server boot we
        # eat that latency before the user's first real question lands.
        #
        # Fully async — server is "ready" the moment yield fires; the warm-
        # up runs in the background and any failure is logged at debug
        # rather than affecting startup. The Ollama side handles concurrent
        # requests fine (a warm-up still in flight doesn't block a real
        # user request — they queue, the user's gets priority once the warm
        # call returns its single token).
        asyncio.create_task(_warmup_ollama_models(), name="ollama_warmup")

        # Decision engine: warm Laya (first run downloads ~1.5 GB) so the
        # first real decision doesn't wait on it. Never blocks startup; a
        # decision made before it's ready simply takes the fallback.
        try:
            import decide as _decide
            if getattr(config, "decision_preload", True) and _decide.mode_for("*") != "off":
                asyncio.create_task(_decide.preload(), name="laya_preload")
        except Exception as exc:  # noqa: BLE001
            logger.debug("decision engine preload skipped: %s", exc)

        # Auto-build the cyber-skills index if it's missing — a one-off ~12
        # min download via the GitHub API. Streams progress through ws_manager
        # so the chat UI can render a toast instead of leaving the user
        # wondering why cyber_skill_lookup returns nothing. No-op if the
        # index file already exists. See _maybe_build_cyber_skills_index.
        asyncio.create_task(
            _maybe_build_cyber_skills_index(),
            name="cyber_skills_autobuild",
        )

        # ── Fleet (optional distributed layer) ────────────────────────────────
        # Gated entirely on OPENTEDDY_FLEET_ROLE. With role=none (the default —
        # every desktop / personal install) the fleet package is NEVER imported:
        # no extra port, no websockets dependency required, no behaviour change.
        # Only role=orchestrator|worker pulls in fleet/ and starts a node.
        # See docs/fleet-architecture.md.
        try:
            from fleet import fleet_role
            _role = fleet_role()
            if _role == "orchestrator":
                from fleet.orchestrator import start_fleet_orchestrator
                await start_fleet_orchestrator()
            elif _role == "worker":
                from fleet.worker import start_fleet_worker
                await start_fleet_worker()
        except Exception as exc:  # noqa: BLE001
            # Fleet startup failure must never block the core server — a
            # misconfigured fleet node still serves its local UI / API.
            logger.warning("Fleet startup skipped/failed (core unaffected): %s", exc)

    # An https:// door too when OPENTEDDY_HTTPS_PORT is set (https_listener.py):
    # the browser lets a page use the microphone (🎙 voice mode) only on a
    # secure one when it's opened from another machine or a phone.
    try:
        import https_listener
        await https_listener.start(app)
    except Exception as exc:  # noqa: BLE001
        logger.warning("https listener not started: %s", exc)
    # And a port that serves only /v1 when OPENTEDDY_API_PORT is set
    # (public_api.py): what goes behind a tunnel for apps with API keys.
    try:
        import public_api
        await public_api.start(app)
    except Exception as exc:  # noqa: BLE001
        logger.warning("api listener not started: %s", exc)

    yield

    try:
        import https_listener
        await https_listener.stop()
    except Exception as exc:  # noqa: BLE001
        logger.warning("https listener shutdown saw: %s", exc)
    try:
        import public_api
        await public_api.stop()
    except Exception as exc:  # noqa: BLE001
        logger.warning("api listener shutdown saw: %s", exc)

    # Fleet shutdown — only does anything if a node was actually started.
    try:
        from fleet import fleet_role
        _role = fleet_role()
        if _role == "orchestrator":
            from fleet.orchestrator import stop_fleet_orchestrator
            await stop_fleet_orchestrator()
        elif _role == "worker":
            from fleet.worker import stop_fleet_worker
            await stop_fleet_worker()
    except Exception as exc:  # noqa: BLE001
        logger.warning("Fleet shutdown saw: %s", exc)

    try:
        from telegram_bridge import stop as _stop_tg_bridge
        await _stop_tg_bridge()
    except Exception as exc:  # noqa: BLE001
        logger.warning("Telegram bridge shutdown saw: %s", exc)

    try:
        from scheduler import stop as _stop_scheduler
        await _stop_scheduler()
    except Exception as exc:  # noqa: BLE001
        logger.warning("Scheduler shutdown saw: %s", exc)
    try:
        from reminders import stop as _stop_reminders
        await _stop_reminders()
    except Exception as exc:  # noqa: BLE001
        logger.warning("Reminders shutdown saw: %s", exc)
    try:
        from watchers import stop as _stop_watchers
        await _stop_watchers()
    except Exception as exc:  # noqa: BLE001
        logger.warning("Watchers shutdown saw: %s", exc)
    try:
        from session_titler import stop as _stop_titler
        await _stop_titler()
    except Exception as exc:  # noqa: BLE001
        logger.warning("Session titler shutdown saw: %s", exc)

    await executor.close()
    await orchestrator.close()
    await memory_manager.close()
    await tracker.close()
    logger.info("OpenTeddy shut down cleanly.")


# ── FastAPI app ───────────────────────────────────────────────────────────────
app = FastAPI(
    title="OpenTeddy",
    description="Self-growing multi-agent system: Gemma Orchestrator + Qwen Executor + Claude Escalation",
    version="0.3.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

_static_dir = os.path.join(os.path.dirname(__file__), "static")
if os.path.isdir(_static_dir):
    app.mount("/static", StaticFiles(directory=_static_dir), name="static")


# ── Routes ────────────────────────────────────────────────────────────────────

@app.websocket("/ws")
async def websocket_endpoint(ws: WebSocket) -> None:
    """WebSocket endpoint — streams tool_call / tool_result events to the UI.

    Accepts an optional ``?since=<float>`` query param (server epoch
    seconds, taken from the latest event the client has already seen).
    On reconnect we replay every buffered event newer than that
    timestamp so brief disconnects (laptop sleep, wifi switch) don't
    leave the UI stuck on a stale state. See _WSManager._buffer."""
    since_raw = ws.query_params.get("since", "0")
    try:
        since = float(since_raw)
    except (TypeError, ValueError):
        since = 0.0
    await ws_manager.connect(ws, since=since)
    try:
        # Keep the connection alive; client sends pings if needed.
        while True:
            await ws.receive_text()
    except WebSocketDisconnect:
        ws_manager.disconnect(ws)
    except Exception:  # noqa: BLE001
        ws_manager.disconnect(ws)


# ── The person's own browser (OpenTeddy extension, browser_bridge.py) ─────────

@app.post("/browser/pair")
async def browser_pair(request: Request) -> dict:
    """Pairing code (「連接瀏覽器」 in Telegram, or Settings on a desktop) → this browser's token.
    Only the extension may call it (Origin chrome-extension://…)."""
    import browser_bridge
    try:
        body = await request.json()
    except Exception:  # noqa: BLE001
        body = {}
    try:
        token = await browser_bridge.pair(str(body.get("code") or ""), str(body.get("label") or ""),
                                          request.headers.get("origin", ""))
    except browser_bridge.BrowserError as exc:
        raise HTTPException(status_code=403, detail=str(exc))
    return {"token": token}


@app.post("/browser/eval-code")
async def browser_eval_code(request: Request) -> dict:
    """A pairing code for the delivery eval's own throwaway browser. Needs
    the key in .keys/browser_eval.key (browser_bridge.py)."""
    import browser_bridge
    try:
        body = await request.json()
    except Exception:  # noqa: BLE001
        body = {}
    if not browser_bridge.eval_key_ok(body.get("key")):
        raise HTTPException(status_code=403, detail="wrong eval key")
    return {"code": browser_bridge.begin(browser_bridge.EVAL_PERSON)}


_OTHER_SITE = "這個要求來自別的網站，不是 OpenTeddy 自己的網頁。請直接打開 OpenTeddy 的網頁再按「產生配對碼」。"


def _page_address(request: Request) -> Optional[str]:
    """The address this request reached OpenTeddy at — what the person typed
    to open Settings (127.0.0.1, the LAN or a VPN address), so it's what the
    extension should use too. None when the call comes from another site
    (CORS is open, so a page elsewhere could ask; it still couldn't pair —
    only the extension can trade a code for a token)."""
    import urllib.parse
    host = request.headers.get("host", "")
    origin = request.headers.get("origin", "")
    if origin and urllib.parse.urlsplit(origin).netloc.lower() != host.lower():
        return None
    scheme = request.headers.get("x-forwarded-proto") or request.url.scheme
    return f"{scheme}://{host}" if host else None


@app.get("/browser/web")
async def browser_web_status(request: Request) -> dict:
    """Settings → Chrome extension: the web UI's Chrome (privacy.WEB_PERSON) —
    paired? online? — and the address to pair it with."""
    import browser_bridge
    import privacy
    addr = _page_address(request)
    if not addr:
        return {"available": False, "reason": _OTHER_SITE}
    st = await browser_bridge.status(privacy.WEB_PERSON)
    # shared: others can open this web UI too, so they could use the Chrome.
    return {"available": True, "server": addr, "shared": not privacy.local_only(), **st}


@app.post("/browser/web/code")
async def browser_web_code(request: Request) -> dict:
    """A pairing code for this OpenTeddy, from any page that reaches its
    Settings — the web twin of 「連接瀏覽器」 in Telegram."""
    import browser_bridge
    import privacy
    addr = _page_address(request)
    if not addr:
        raise HTTPException(status_code=403, detail=_OTHER_SITE)
    return {"code": browser_bridge.begin(privacy.WEB_PERSON), "server": addr,
            "expires_in": browser_bridge.CODE_TTL_S}


@app.post("/browser/web/unlink")
async def browser_web_unlink(request: Request) -> dict:
    import browser_bridge
    import privacy
    if not _page_address(request):
        raise HTTPException(status_code=403, detail=_OTHER_SITE)
    return {"removed": await browser_bridge.unlink(privacy.WEB_PERSON)}


@app.websocket("/browser/ws")
async def browser_ws(ws: WebSocket) -> None:
    import browser_bridge
    await browser_bridge.serve(ws)


@app.get("/browser/extension.zip")
async def browser_extension_zip() -> Response:
    """The extension folder, zipped, for 「載入未封裝項目」 on another computer."""
    import io
    import zipfile
    root = os.path.join(os.path.dirname(os.path.abspath(__file__)), "browser_ext")
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        for base, _dirs, files in os.walk(root):
            for name in files:
                full = os.path.join(base, name)
                zf.write(full, os.path.join("openteddy-extension", os.path.relpath(full, root)))
    return Response(buf.getvalue(), media_type="application/zip",
                    headers={"Content-Disposition": 'attachment; filename="openteddy-extension.zip"'})


# ── Knowledge base (knowledge.py): datasets of FAQs / notes answers come from ──
# Managed from the web UI's 知識庫 tab or these endpoints, also while the
# knowledge base is off (it's then kept but never used). A task names its
# datasets with POST /tasks {"datasets": [...]}.

class _KnowledgeDatasetBody(BaseModel):
    name: Optional[str] = None
    description: Optional[str] = None
    always: Optional[bool] = None        # added to every session (off unless set)


class _SessionKnowledgeBody(BaseModel):
    datasets: List[str]                  # ids or names; [] = none of its own


class _KnowledgeSearchBody(BaseModel):
    query: str
    datasets: Optional[List[str]] = None  # ids or names; default every dataset
    k: int = 5


def _kb_http(exc: Exception) -> HTTPException:
    import knowledge as K
    if isinstance(exc, K.KnowledgeError):
        return HTTPException(status_code=400, detail=str(exc))
    logger.exception("knowledge endpoint failed")
    return HTTPException(status_code=500, detail=f"{type(exc).__name__}: {exc}")


@app.get("/knowledge")
async def knowledge_overview() -> dict:
    """On or off, the meaning-search model, and every dataset with its files."""
    import knowledge as K
    return {"enabled": K.enabled(), "embed_model": K.embed_model(), "datasets": await K.list_datasets(),
            "file_types": list(K.EXTENSIONS), "max_file_mb": K.MAX_FILE_BYTES // (1024 * 1024),
            "max_items": K.MAX_ITEMS_PER_DATASET}


@app.post("/knowledge/datasets", status_code=201)
async def knowledge_create(body: _KnowledgeDatasetBody) -> dict:
    import knowledge as K
    try:
        return await K.create_dataset(body.name or "", body.description or "", bool(body.always))
    except Exception as exc:  # noqa: BLE001
        raise _kb_http(exc)


@app.patch("/knowledge/datasets/{ds_id}")
async def knowledge_update(ds_id: str, body: _KnowledgeDatasetBody) -> dict:
    import knowledge as K
    try:
        return await K.update_dataset(ds_id, body.name, body.description, body.always)
    except Exception as exc:  # noqa: BLE001
        raise _kb_http(exc)


@app.delete("/knowledge/datasets/{ds_id}")
async def knowledge_delete(ds_id: str) -> dict:
    import knowledge as K
    if not await K.delete_dataset(ds_id):
        raise HTTPException(status_code=404, detail="dataset not found")
    return {"deleted": ds_id}


@app.post("/knowledge/datasets/{ds_id}/files")
async def knowledge_upload(ds_id: str, file: UploadFile = File(...)) -> dict:
    """A .csv / .tsv / .txt / .md file into the dataset. The same file name
    again replaces that file's rows."""
    import knowledge as K
    try:
        data = await file.read(K.MAX_FILE_BYTES + 1)
        return await K.add_file(ds_id, file.filename or "upload.txt", data)
    except Exception as exc:  # noqa: BLE001
        raise _kb_http(exc)


@app.delete("/knowledge/datasets/{ds_id}/files/{source:path}")
async def knowledge_delete_file(ds_id: str, source: str) -> dict:
    import knowledge as K
    return {"deleted": await K.delete_source(ds_id, source)}


@app.get("/knowledge/datasets/{ds_id}/items")
async def knowledge_items(ds_id: str, offset: int = 0, limit: int = 50, q: str = "") -> dict:
    import knowledge as K
    return await K.list_items(ds_id, offset=offset, limit=limit, q=q)


@app.delete("/knowledge/items/{item_id}")
async def knowledge_delete_item(item_id: int) -> dict:
    import knowledge as K
    if not await K.delete_item(item_id):
        raise HTTPException(status_code=404, detail="entry not found")
    return {"deleted": item_id}


@app.post("/knowledge/datasets/{ds_id}/reindex")
async def knowledge_reindex(ds_id: str) -> dict:
    """Meaning-search vectors for the entries that lack them (after the model changed)."""
    import knowledge as K
    try:
        return await K.reindex(ds_id)
    except Exception as exc:  # noqa: BLE001
        raise _kb_http(exc)


async def _session_knowledge(session_id: str) -> dict:
    import knowledge as K
    picked = await K.session_datasets(session_id)
    every = await K.list_datasets()
    brief = lambda d: {"id": d["id"], "name": d["name"], "items": d["items"]}  # noqa: E731
    out = {"session_id": session_id, "enabled": K.enabled(),
           "note": "" if K.enabled() else ("The knowledge base is off, so these datasets aren't used yet: "
                                           "POST /settings {\"knowledge_enabled\": \"true\"}."),
           "datasets": [brief(d) for d in every if d["id"] in picked],
           # Marked "always": in this session too, whatever it picked.
           "always": [brief(d) for d in every if d["always"] and d["id"] not in picked]}
    # A session made from an Agent that sets datasets uses exactly those
    # until it picks its own (knowledge.scope_for), "always" ones not added.
    sess = await tracker.get_session(session_id)
    agent = await tracker.get_agent(sess["agent_id"]) if sess and sess.get("agent_id") else None
    ids = K.agent_datasets(agent)
    if ids is not None:
        out["agent"] = {"id": agent["id"], "name": agent.get("name", ""), "in_use": not picked,
                        "datasets": [brief(d) for d in every if d["id"] in ids]}
        if not picked:
            out["always"] = []
    return out


@app.get("/sessions/{session_id}/knowledge")
async def get_session_knowledge(session_id: str) -> dict:
    """The knowledge-base datasets this session answers from."""
    if not await tracker.get_session(session_id):
        raise HTTPException(status_code=404, detail="Session not found")
    return await _session_knowledge(session_id)


@app.put("/sessions/{session_id}/knowledge")
async def put_session_knowledge(session_id: str, body: _SessionKnowledgeBody) -> dict:
    """Pick the datasets this session answers from (ids or names; [] =
    none). Every task in the session uses them, unless a POST /tasks names
    its own `datasets` for that one task."""
    import knowledge as K
    if not await tracker.get_session(session_id):
        raise HTTPException(status_code=404, detail="Session not found")
    try:
        await K.set_session_datasets(session_id, body.datasets)
    except Exception as exc:  # noqa: BLE001
        raise _kb_http(exc)
    return await _session_knowledge(session_id)


@app.post("/knowledge/search")
async def knowledge_search_endpoint(body: _KnowledgeSearchBody) -> dict:
    """What a question finds — the entries a task's prompt would get
    ("matches") and the weaker ones the agent's search tool would also see."""
    import knowledge as K
    try:
        ids = (await K.resolve(body.datasets) if body.datasets
               else [d["id"] for d in await K.list_datasets()])
        strong = await K.search(body.query, ids, k=body.k)
        loose = await K.search(body.query, ids, k=body.k, loose=True)
    except Exception as exc:  # noqa: BLE001
        raise _kb_http(exc)
    seen = {h.id for h in strong}
    return {"matches": [h.as_dict() for h in strong],
            "weaker": [h.as_dict() for h in loose if h.id not in seen]}


_NO_CACHE_HEADERS = {
    # Browser MUST hit the server every load — without this, hot-fixes
    # to /static/index.html get masked behind a 24h disk cache and the
    # user thinks "the new feature didn't ship".
    "Cache-Control": "no-cache, no-store, must-revalidate",
    "Pragma":        "no-cache",
    "Expires":       "0",
}


# Cache for the cache-busted index.html, keyed by build hash. We re-read
# and re-rewrite at most once per commit (and once per process restart)
# so the per-request cost is one dict lookup.
_INDEX_HTML_CACHE: dict[str, str] = {}

# Static assets whose content changes ship-to-ship — we need to force
# the browser to re-fetch them when the build hash flips. Anything not
# listed here keeps the StaticFiles default cache behaviour.
_CACHE_BUST_TARGETS = ("/static/i18n.js", "/static/styles.css")


def _rewrite_index_html(commit: str) -> str:
    """Read static/index.html and append ?v=<commit> to known-volatile
    asset references so each new build invalidates the browser cache.
    Without this, the browser's disk cache happily reuses a stale
    i18n.js or stylesheet across deploys — observable as new keys
    rendering as their literal name (e.g. "sidebar_login" instead of
    "Sign in") because the dict from old cached JS lacks them."""
    index_path = os.path.join(_static_dir, "index.html")
    with open(index_path, "r", encoding="utf-8") as f:
        html = f.read()
    if not commit:
        return html
    for target in _CACHE_BUST_TARGETS:
        # Match both `src="/static/i18n.js"` and `href="/static/...css"`
        # — replace_all is safe because target paths are full and unique
        # within the document.
        html = html.replace(target, f"{target}?v={commit}")
    return html


@app.get("/", include_in_schema=False)
async def root():
    index_path = os.path.join(_static_dir, "index.html")
    if not os.path.exists(index_path):
        return FileResponse(__file__)
    # Best-effort commit lookup — empty string is fine, we just skip
    # the rewrite and serve the file as-is (legacy behaviour).
    commit = _git_info().get("commit") or ""
    if commit not in _INDEX_HTML_CACHE:
        _INDEX_HTML_CACHE[commit] = _rewrite_index_html(commit)
    from fastapi.responses import HTMLResponse
    return HTMLResponse(
        content=_INDEX_HTML_CACHE[commit],
        headers=_NO_CACHE_HEADERS,
    )


@app.get("/favicon.ico", include_in_schema=False)
async def favicon() -> FileResponse:
    """Convenience route — browsers hit /favicon.ico by convention even when
    the HTML declares the icon elsewhere. Serve the one under /static so it
    matches the <link rel="icon"> tags in index.html."""
    path = os.path.join(_static_dir, "favicon.ico")
    if os.path.exists(path):
        return FileResponse(path, media_type="image/x-icon")
    raise HTTPException(status_code=404, detail="favicon not found")


OPENTEDDY_VERSION = "1.1.8"
GITHUB_REPO = os.getenv("OPENTEDDY_GITHUB_REPO", "m31527/OpenTeddy")


@app.get("/health")
async def health() -> dict:
    import scheduler as _sched
    return {
        "status":  "ok",
        "version": OPENTEDDY_VERSION,
        "memory":  memory_manager.is_available,
        # "disabled" = APScheduler missing: no schedule will ever fire.
        "scheduler": "running" if _sched.running() else ("stopped" if _sched.available() else "disabled"),
    }


def _git_info() -> dict:
    """Snapshot the local repo's HEAD — commit hash, branch, dirty flag.
    Best-effort; missing git or non-repo dirs return empty values so
    /version still works."""
    import subprocess
    repo = os.path.dirname(os.path.abspath(__file__))
    def _run(*args: str) -> str:
        try:
            return subprocess.check_output(
                args, cwd=repo, stderr=subprocess.DEVNULL, timeout=2,
            ).decode().strip()
        except Exception:  # noqa: BLE001
            return ""
    commit = _run("git", "rev-parse", "--short", "HEAD")
    branch = _run("git", "rev-parse", "--abbrev-ref", "HEAD")
    dirty  = bool(_run("git", "status", "--porcelain"))
    return {"commit": commit, "branch": branch, "dirty": dirty}


@app.get("/benchmark/stats")
async def benchmark_stats() -> dict:
    """Per-model performance over the most recent calls. Powers the
    Settings page's "your machine runs qwen3.5:2b at 18 t/s" banner +
    suggestion engine (#6).

    Each row is one local Ollama model that this OpenTeddy install
    has actually run, with averages over its last (default 50) calls.
    Tier suggestion is computed in JS — backend just returns raw
    measurements so the UI can re-render when settings change.
    """
    try:
        rows = await tracker.get_model_perf_stats(limit_per_model=50)
    except Exception as exc:  # noqa: BLE001
        logger.error("benchmark/stats failed: %s", exc)
        return {"success": False, "data": [], "error": str(exc)}
    return {"success": True, "data": rows, "error": None}


@app.get("/version")
async def version_info() -> dict:
    """Current version + git state — used by the UI's update pill to
    decide if a refresh notification is worth showing."""
    return {"version": OPENTEDDY_VERSION, **_git_info()}


def _semver_tuple(v: str) -> tuple[int, ...]:
    """`'v0.4.1' → (0, 4, 1)`. Non-numeric pieces (e.g. `-rc1`) are
    stripped so we sort just on the major.minor.patch triple."""
    s = v.strip().lstrip("v").split("-")[0].split("+")[0]
    parts: list[int] = []
    for p in s.split("."):
        try:
            parts.append(int(p))
        except ValueError:
            parts.append(0)
    return tuple(parts) if parts else (0,)


@app.get("/update/check")
async def update_check() -> dict:
    """Poll GitHub Releases for a newer OpenTeddy version.

    Returns a structured payload the UI uses to render the "🆕 v0.4.0
    available" pill + release-notes modal. Failure (offline, rate-limit,
    no releases yet) returns ``update_available: false`` rather than
    erroring — we never want the absence of an update endpoint to break
    the app shell.
    """
    url = f"https://api.github.com/repos/{GITHUB_REPO}/releases/latest"
    try:
        async with httpx.AsyncClient(timeout=8.0) as client:
            r = await client.get(url, headers={"Accept": "application/vnd.github+json"})
        if r.status_code == 404:
            # Repo has no releases yet (common during early dev) — quiet skip.
            return {
                "current": OPENTEDDY_VERSION,
                "latest":  None,
                "update_available": False,
                "reason":  "no releases yet",
            }
        r.raise_for_status()
        data = r.json()
    except Exception as exc:  # noqa: BLE001
        logger.debug("update_check failed: %s", exc)
        return {
            "current": OPENTEDDY_VERSION,
            "latest":  None,
            "update_available": False,
            "reason":  f"network error: {exc}",
        }

    latest_tag = data.get("tag_name") or ""
    latest = latest_tag.lstrip("v")
    is_newer = _semver_tuple(latest) > _semver_tuple(OPENTEDDY_VERSION)

    # Pick direct-download URLs for each platform so the desktop UI
    # can fire ONE click → browser auto-downloads the .dmg, instead of
    # opening the GitHub release page and making the user hunt for
    # which asset to click. The Tauri shell opens this URL in Safari /
    # Chrome which immediately triggers the file download (GitHub
    # serves these with Content-Disposition: attachment).
    download_url_mac = ""
    download_url_linux = ""
    for asset in data.get("assets", []) or []:
        name = (asset.get("name") or "").lower()
        url  = asset.get("browser_download_url") or ""
        if not url:
            continue
        # Match Apple Silicon DMG (the only Mac asset we currently ship).
        if not download_url_mac and name.endswith(".dmg") and ("aarch64" in name or "arm64" in name):
            download_url_mac = url
        # Linux AppImage — landed v1.0.3+ via GHA when DESKTOP_REPO_TOKEN
        # is configured. Fall back to nothing if no AppImage is uploaded yet.
        if not download_url_linux and name.endswith(".appimage"):
            download_url_linux = url

    return {
        "current":             OPENTEDDY_VERSION,
        "latest":              latest,
        "update_available":    is_newer,
        "release_notes":       data.get("body") or "",
        "release_url":         data.get("html_url") or "",
        "download_url_mac":    download_url_mac,
        "download_url_linux":  download_url_linux,
        "published_at":        data.get("published_at") or "",
        "tag":                 latest_tag,
    }


# Tracks whether an apply is in flight so we don't kick off a second one
# while the first is still pulling/installing.
_update_lock = asyncio.Lock()


@app.post("/update/apply")
async def update_apply() -> dict:
    """Run `git pull` + `pip install -r requirements.txt`, streaming
    every stdout line out via the `update.progress` WS event so the UI
    can render a live install log. uvicorn's --reload picks up the new
    .py files automatically once git pull lands; the UI just needs to
    refresh once the WS announces ``done``.
    """
    if _update_lock.locked():
        return {"success": False, "error": "an update is already in progress"}

    async def _emit(step: str, line: str = "", pct: float | None = None) -> None:
        payload = {"type": "update.progress", "step": step, "line": line}
        if pct is not None:
            payload["pct"] = pct
        await ws_manager.broadcast(payload)

    async def _stream_cmd(step: str, args: list[str], cwd: str) -> int:
        """Run a subprocess and pump every output line through WS so the
        UI shows what's happening in real time."""
        proc = await asyncio.create_subprocess_exec(
            *args,
            cwd=cwd,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.STDOUT,   # merge so order is preserved
            env={**os.environ, "PYTHONUNBUFFERED": "1", "PIP_DISABLE_PIP_VERSION_CHECK": "1"},
        )
        assert proc.stdout is not None
        while True:
            raw = await proc.stdout.readline()
            if not raw:
                break
            line = raw.decode("utf-8", errors="replace").rstrip("\n")
            await _emit(step, line)
        return await proc.wait()

    async def _runner() -> None:
        repo = os.path.dirname(os.path.abspath(__file__))
        async with _update_lock:
            try:
                # 1. Refuse if there are uncommitted local changes —
                # otherwise `git pull` could fail or clobber work.
                import subprocess
                dirty = subprocess.check_output(
                    ["git", "status", "--porcelain"],
                    cwd=repo, stderr=subprocess.DEVNULL,
                ).decode().strip()
                if dirty:
                    await _emit("error",
                        "Local repo has uncommitted changes — commit or stash before updating.")
                    return

                # 2. git pull
                await _emit("pulling", "$ git pull --ff-only")
                rc = await _stream_cmd("pulling", ["git", "pull", "--ff-only"], cwd=repo)
                if rc != 0:
                    await _emit("error", f"git pull failed (exit {rc})")
                    return

                # 3. pip install -r requirements.txt — use the venv pip
                # if we're running inside one; fall back to sys.executable.
                import sys as _sys
                pip_args = [_sys.executable, "-m", "pip", "install",
                            "-r", "requirements.txt", "--upgrade"]
                await _emit("installing", "$ " + " ".join(pip_args))
                rc = await _stream_cmd("installing", pip_args, cwd=repo)
                if rc != 0:
                    await _emit("error", f"pip install failed (exit {rc})")
                    return

                # 4. uvicorn --reload picks up .py changes on its own;
                # we just touch main.py to force a reload even if the
                # pull only changed non-Python files.
                await _emit("restarting", "Triggering uvicorn reload…")
                try:
                    os.utime(__file__, None)   # touch
                except Exception:  # noqa: BLE001
                    pass

                await _emit("done", "✅ Update complete.")
            except Exception as exc:  # noqa: BLE001
                logger.exception("update_apply runner crashed")
                await _emit("error", f"unexpected: {exc}")

    asyncio.create_task(_runner())
    return {"success": True, "started": True}


_PROMPT_OPTIMISER_SYSTEM = """\
You are a prompt-optimiser for OpenTeddy, a local-first AI agent. The user \
typed a rough task description into a chat box. Your job is to rewrite it as \
a sharper, more actionable instruction the agent (orchestrator + executor) \
can plan against and complete reliably.

Rules:
1. Keep the user's INTENT exactly. Do not invent new goals.
2. Add useful structure: explicit deliverable, acceptance criteria, \
   relevant context the agent should consider, format of the answer.
3. Keep it concise — under 120 words. No preamble, no "Here is the optimised…".
4. Match the user's language (Chinese in → Chinese out, English in → English out).
5. If the original is already crisp, return it almost unchanged. Don't pad.
6. Output ONLY the rewritten prompt. No markdown headings, no quotes around it.
"""


@app.post("/optimize_prompt")
async def optimize_prompt(body: dict) -> dict:
    """Rewrite the user's draft task description into a sharper instruction.

    Uses Claude (the same key that powers escalation) so the local agent
    gets a higher-quality plan upstream. Pre-checks the API key and
    surfaces a clear error when missing — the UI uses that to nudge the
    user into Settings instead of silently failing.
    """
    raw = (body.get("prompt") or "").strip()
    mode = (body.get("mode") or "code").strip()
    if not raw:
        return {"success": False, "data": None, "error": "prompt is required"}

    # Route through the LLM provider abstraction so this endpoint
    # benefits automatically when a non-Anthropic provider is wired
    # (OpenRouter / Gemini / etc.). Today this is always Anthropic.
    from llm_provider import get_default_provider, LLMProviderError
    provider = get_default_provider()
    if not provider.is_configured():
        return {
            "success": False,
            "data":    None,
            "error":   provider.get_unconfigured_message(),
        }

    try:
        response = await provider.complete_text(
            user_message=f"[Mode: {mode}]\n\n{raw}",
            system=_PROMPT_OPTIMISER_SYSTEM,
            max_tokens=512,
        )
        optimized = response.text
        if not optimized:
            return {
                "success": False,
                "data":    None,
                "error":   f"{provider.provider_name} returned empty text",
            }
        return {
            "success": True,
            "data": {
                "optimized":  optimized,
                "tokens_in":  response.usage.input_tokens,
                "tokens_out": response.usage.output_tokens,
            },
            "error": None,
        }
    except LLMProviderError as exc:
        logger.error("optimize_prompt provider error: %s", exc)
        return {"success": False, "data": None, "error": str(exc)}
    except Exception as exc:  # noqa: BLE001
        logger.error("optimize_prompt failed: %s", exc)
        return {"success": False, "data": None, "error": str(exc)}


@app.post("/admin/reset")
async def admin_reset() -> dict:
    """Factory-reset endpoint — wipe all local OpenTeddy state.

    Surfaced via the Settings → Danger Zone → Reset OpenTeddy button.
    Used both for "I want to start clean" UX and for sign-out flows
    on desktop (the Tauri shell follows up by clearing its own
    real_signin sentinel + return_to_splash).

    What gets wiped (in order, so tracker + memory close cleanly
    before the underlying files vanish):

      1. tracker.db — every row from every user table via DELETE FROM,
         enumerated through sqlite_master so we don't hardcode the
         schema. We DON'T drop tables (would leave the schema dirty
         for the next request) — just empty them.
      2. memory_db (ChromaDB) — clear_all() drops + recreates the
         collection so the on-disk hnswlib index is fresh.
      3. skills/*.py — every auto-generated skill file. The bundled
         _premium.py and __init__.py are protected by the gitignore
         whitelist so they aren't part of the runtime wipeable set;
         we rm only files matching the {name}.py pattern that the
         factory writes.
      4. agent-workspace/* — every clone, build, file the agent
         created. rmdir + recreate so the path itself stays valid.

    What we DON'T touch:
      - The Tauri shell's localStorage `teddy.onboarding.completedAt`
      - The com.openteddy.desktop/real_signin.txt sentinel
      Both live OUTSIDE the OpenTeddy data dir and the backend can't
      reach them; the iframe's resetOpenTeddy() in static/index.html
      postMessages to the Tauri shell after this endpoint returns,
      and the shell handles its own state. Plain-browser users just
      reload the page (their backend state is reset, frontend state
      is in memory only).

    Returns a small JSON summary the UI uses to render the toast.
    """
    import shutil
    summary: dict[str, Any] = {"success": True, "wiped": {}}

    # 1. SQLite — tracker tables. Use sqlite_master to enumerate so
    #    we never have to update this when the schema gains a new
    #    table. PRAGMA writable_schema would let us nuke schemas too,
    #    but DELETE FROM is enough for a logical reset and keeps the
    #    schema intact for subsequent calls.
    try:
        async with tracker.db.execute(
            "SELECT name FROM sqlite_master "
            "WHERE type='table' AND name NOT LIKE 'sqlite_%'"
        ) as cursor:
            rows = await cursor.fetchall()
        table_names = [r[0] for r in rows]
        for name in table_names:
            await tracker.db.execute(f"DELETE FROM {name}")
        await tracker.db.commit()
        # VACUUM reclaims the disk space the deleted rows used to
        # occupy — without this the .db file size doesn't shrink and
        # the user's "clean install" still feels heavy on disk.
        await tracker.db.execute("VACUUM")
        await tracker.db.commit()
        summary["wiped"]["tracker_tables"] = table_names
    except Exception as exc:  # noqa: BLE001
        logger.error("admin_reset: tracker wipe failed: %s", exc)
        summary["success"] = False
        summary["error"] = f"tracker: {exc}"
        return summary

    # 2. ChromaDB — memory_manager exposes clear_all() that drops +
    #    recreates the collection, which is the cheapest way to fully
    #    reset hnswlib state.
    try:
        deleted = await memory_manager.clear_all()
        summary["wiped"]["memory_records"] = int(deleted)
    except Exception as exc:  # noqa: BLE001
        logger.warning("admin_reset: memory wipe failed (continuing): %s", exc)
        summary["wiped"]["memory_records"] = "error"

    # 3. Skills directory — every auto-generated *.py. Keep _premium.py
    #    + __init__.py + .gitkeep (the OSS-shipped helpers).
    skills_wiped = 0
    try:
        skills_dir = config.skills_dir
        if os.path.isdir(skills_dir):
            for name in os.listdir(skills_dir):
                if name in {"__init__.py", "_premium.py", ".gitkeep"}:
                    continue
                path = os.path.join(skills_dir, name)
                if os.path.isfile(path):
                    os.remove(path)
                    skills_wiped += 1
                elif os.path.isdir(path):
                    shutil.rmtree(path, ignore_errors=True)
                    skills_wiped += 1
        summary["wiped"]["skill_files"] = skills_wiped
    except Exception as exc:  # noqa: BLE001
        logger.warning("admin_reset: skills wipe failed (continuing): %s", exc)
        summary["wiped"]["skill_files"] = "error"

    # 4. Agent workspace — wholesale rm + mkdir. We deliberately don't
    #    iterate (workspace can have tens of thousands of files inside
    #    .git directories from agent-cloned repos; rmtree + recreate
    #    is orders of magnitude faster than per-file unlink).
    try:
        ws_dir = config.agent_workspace_dir
        if os.path.isdir(ws_dir):
            shutil.rmtree(ws_dir, ignore_errors=True)
        os.makedirs(ws_dir, exist_ok=True)
        summary["wiped"]["agent_workspace"] = ws_dir
    except Exception as exc:  # noqa: BLE001
        logger.warning("admin_reset: workspace wipe failed (continuing): %s", exc)
        summary["wiped"]["agent_workspace"] = "error"

    # Reload settings into config so the in-memory copy reflects the
    # post-wipe defaults instead of the pre-wipe overrides the user
    # had set. Without this, Settings → Save would write the OLD
    # values straight back to a fresh DB.
    try:
        await config.reload_from_store(settings_store)
    except Exception as exc:  # noqa: BLE001
        logger.warning("admin_reset: config reload failed: %s", exc)

    logger.info("admin_reset: complete — %s", summary["wiped"])
    return summary


@app.get("/admin/diagnostics")
async def admin_diagnostics() -> Response:
    """Bundle a diagnostic snapshot (logs + recent tasks + settings) into a
    single ZIP for the user to download from Settings.

    Contents:
      • app.log         — last ~5 000 lines of in-memory logger output
      • tasks.json      — last 200 tasks, each with their subtasks + timing
      • usage.json      — last 500 usage_records rows
      • settings.json   — current settings (secrets redacted)
      • meta.json       — Python / OS / model / config summary
    """
    import io
    import platform
    import sys
    import zipfile

    SECRET_KEYS = {
        "anthropic_api_key", "telegram_bot_token", "smtp_password", "webhook_secret",
        "ha_token", "google_client_secret",
    }

    def _redact(value: str) -> str:
        if not value:
            return ""
        if len(value) <= 8:
            return "•" * len(value)
        return value[:4] + "•" * (len(value) - 8) + value[-4:]

    # ── tasks.json ─────────────────────────────────────────────
    try:
        tasks_rows = await tracker.list_tasks(limit=200)
    except Exception as exc:  # noqa: BLE001
        tasks_rows = [{"_error": str(exc)}]

    tasks_payload: list[dict] = []
    for t in tasks_rows or []:
        d = dict(t) if not isinstance(t, dict) else t
        try:
            sts = await tracker.get_subtasks(d.get("id", ""))
            # SubTask Pydantic objects → dicts for JSON serialisation.
            d["subtasks"] = [s.model_dump() if hasattr(s, "model_dump") else s for s in sts]
        except Exception:  # noqa: BLE001
            d["subtasks"] = []
        tasks_payload.append(d)

    # ── usage.json ─────────────────────────────────────────────
    try:
        usage_page = await tracker.get_usage_paginated(page=1, page_size=500)
        usage_rows = usage_page.get("records", []) if isinstance(usage_page, dict) else usage_page
    except Exception as exc:  # noqa: BLE001
        usage_rows = [{"_error": str(exc)}]

    # ── settings.json (redacted) ───────────────────────────────
    try:
        settings_raw = await settings_store.get_all()
    except Exception as exc:  # noqa: BLE001
        settings_raw = {"_error": str(exc)}
    settings_redacted = {
        k: (_redact(v) if k in SECRET_KEYS else v)
        for k, v in settings_raw.items()
    }

    # ── meta.json ──────────────────────────────────────────────
    git_commit = ""
    try:
        import subprocess
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=os.path.dirname(os.path.abspath(__file__)),
            stderr=subprocess.DEVNULL,
            timeout=2,
        )
        git_commit = out.decode().strip()
    except Exception:  # noqa: BLE001
        git_commit = "(unavailable)"

    meta = {
        "generated_at":     datetime.utcnow().isoformat() + "Z",
        "openteddy_version": "0.3.0",
        "git_commit":       git_commit,
        "python_version":   sys.version,
        "platform":         platform.platform(),
        "machine":          platform.machine(),
        "config_summary": {
            "gemma_model":          config.gemma_model,
            "qwen_model":            config.qwen_model,
            "claude_model":          config.claude_model,
            "gemma_base_url":        config.gemma_base_url,
            "qwen_base_url":         config.qwen_base_url,
            "agent_workspace_dir":   config.agent_workspace_dir,
            "escalation_confidence_threshold": config.escalation_confidence_threshold,
            "escalation_failure_limit":        config.escalation_failure_limit,
            "subtask_timeout":                 config.subtask_timeout,
            "qwen_max_tokens":                 config.qwen_max_tokens,
            "gemma_max_tokens":                config.gemma_max_tokens,
            "escalation_enabled":    config.escalation_enabled,
            "streaming_enabled":     getattr(config, "streaming_enabled", True),
            "verification_enabled":  getattr(config, "verification_enabled", True),
        },
    }

    # ── Pack into ZIP ──────────────────────────────────────────
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("app.log",       _ring_log_handler.snapshot())
        zf.writestr("tasks.json",    json.dumps(tasks_payload, indent=2, default=str, ensure_ascii=False))
        zf.writestr("usage.json",    json.dumps(usage_rows, indent=2, default=str, ensure_ascii=False))
        zf.writestr("settings.json", json.dumps(settings_redacted, indent=2, default=str, ensure_ascii=False))
        zf.writestr("meta.json",     json.dumps(meta, indent=2, default=str, ensure_ascii=False))

    stamp = datetime.utcnow().strftime("%Y%m%d-%H%M%S")
    return Response(
        content=buf.getvalue(),
        media_type="application/zip",
        headers={
            "Content-Disposition": f'attachment; filename="openteddy-diagnostics-{stamp}.zip"',
        },
    )


@app.get("/fs/browse")
async def fs_browse(path: Optional[str] = None, show_hidden: bool = False) -> dict:
    """List directories for the workspace-picker modal in the UI.

    Constrained browser — not a general file listing API:
      - Only paths under an allowlist of roots are permitted:
        user's $HOME, the OpenTeddy project root, /tmp, /var/tmp,
        and whatever the global agent_workspace_dir is.
      - When path is omitted / outside the allowlist, we reset to $HOME.
      - Dotfiles hidden by default (toggleable).

    Returns:
      {
        path: str,                # absolute path being listed
        parent: str | None,       # parent dir if still within allowed roots
        entries: [{name, is_dir, size_bytes}],
        roots: [{label, path}],   # shortcut roots shown in the picker
      }
    """
    import stat as _stat
    home = os.path.abspath(os.path.expanduser("~"))
    project_root = os.path.dirname(os.path.abspath(__file__))
    allowed_roots = [
        home,
        project_root,
        "/tmp",
        "/var/tmp",
        os.path.abspath(config.agent_workspace_dir),
    ]
    # Dedupe while keeping order
    seen: set[str] = set()
    allowed_roots = [r for r in allowed_roots if not (r in seen or seen.add(r))]

    def is_under_any_root(p: str) -> bool:
        return any(p == r or p.startswith(r + os.sep) for r in allowed_roots)

    # Resolve the requested path; fall back to $HOME if missing / bad.
    target = os.path.abspath(os.path.expanduser(path)) if path else home
    if not is_under_any_root(target) or not os.path.isdir(target):
        target = home

    try:
        raw_entries = os.listdir(target)
    except PermissionError:
        raise HTTPException(status_code=403, detail=f"Permission denied: {target}")
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=400, detail=str(exc))

    entries: list[dict] = []
    for name in sorted(raw_entries, key=str.lower):
        if not show_hidden and name.startswith("."):
            continue
        full = os.path.join(target, name)
        try:
            st = os.lstat(full)
        except Exception:  # noqa: BLE001
            continue
        # Skip symlinks to avoid escape via link traversal in the picker UI.
        if _stat.S_ISLNK(st.st_mode):
            continue
        is_dir = _stat.S_ISDIR(st.st_mode)
        # Picker shows dirs only (user is choosing a workspace).
        # Files are listed purely as visual context — disabled for click.
        entries.append({
            "name":   name,
            "is_dir": is_dir,
            "size_bytes": st.st_size if not is_dir else 0,
        })

    parent = os.path.dirname(target.rstrip(os.sep))
    if target in allowed_roots or not is_under_any_root(parent):
        parent = None

    roots_labels = [
        ("🏠 Home",         home),
        ("📦 OpenTeddy",   project_root),
        ("📁 Agent WS",    os.path.abspath(config.agent_workspace_dir)),
        ("/tmp",            "/tmp"),
    ]
    roots = [
        {"label": lbl, "path": rp}
        for lbl, rp in roots_labels
        if os.path.isdir(rp)
    ]

    return {
        "path":      target,
        "parent":    parent,
        "entries":   entries,
        "roots":     roots,
        "writable":  os.access(target, os.W_OK),
    }


@app.post("/fs/mkdir")
async def fs_mkdir(body: dict) -> dict:
    """Create a new directory inside the picker's allowed roots.

    Mirrors the allowlist/sandbox of /fs/browse so the picker can offer
    "+ New folder" without exposing arbitrary mkdir to the browser.
    Body: {"parent": str, "name": str}
    Returns: {"ok": bool, "path": str (absolute path of new dir)}
    """
    parent = (body.get("parent") or "").strip()
    name   = (body.get("name") or "").strip()
    if not parent or not name:
        raise HTTPException(status_code=400, detail="parent and name are required")
    # Block path-traversal in the new folder name.
    if "/" in name or name in {".", ".."} or name.startswith("."):
        raise HTTPException(
            status_code=400,
            detail="folder name cannot contain '/' or start with '.'",
        )

    home = os.path.abspath(os.path.expanduser("~"))
    project_root = os.path.dirname(os.path.abspath(__file__))
    allowed_roots = [
        home,
        project_root,
        "/tmp",
        "/var/tmp",
        os.path.abspath(config.agent_workspace_dir),
    ]
    seen: set[str] = set()
    allowed_roots = [r for r in allowed_roots if not (r in seen or seen.add(r))]

    parent_abs = os.path.abspath(os.path.expanduser(parent))
    if not any(parent_abs == r or parent_abs.startswith(r + os.sep) for r in allowed_roots):
        raise HTTPException(status_code=403, detail=f"parent outside allowed roots: {parent_abs}")
    if not os.path.isdir(parent_abs):
        raise HTTPException(status_code=404, detail=f"parent not found: {parent_abs}")

    target = os.path.join(parent_abs, name)
    if os.path.exists(target):
        raise HTTPException(status_code=409, detail=f"already exists: {target}")
    try:
        os.makedirs(target, exist_ok=False)
    except PermissionError:
        raise HTTPException(status_code=403, detail=f"permission denied: {target}")
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=500, detail=str(exc))

    return {"ok": True, "path": target}


@app.get("/files")
async def download_file(
    path: str,
    session_id: Optional[str] = None,
    download: bool = False,
) -> FileResponse:
    """Serve a file produced by the agent (Analytic HTML reports,
    written files, etc.) so the UI can show a download link instead of
    the user having to SSH in.

    Security model: the file MUST live under either
      - the global agent_workspace_dir, OR
      - the session's workspace_dir (when session_id is supplied and that
        session has an override)
    Any path that resolves outside those boundaries is rejected — we
    don't want /files turning into an arbitrary-file-read.
    """
    if not path:
        raise HTTPException(status_code=400, detail="`path` required")

    target = os.path.abspath(path)

    # Collect allowed root directories.
    allowed_roots: list[str] = [os.path.abspath(config.agent_workspace_dir)]
    if session_id:
        try:
            sess = await tracker.get_session(session_id)
            if sess and sess.get("workspace_dir"):
                allowed_roots.append(os.path.abspath(sess["workspace_dir"]))
        except Exception:  # noqa: BLE001
            pass

    # Path must be INSIDE one of the allowed roots.
    is_inside = any(
        target == root or target.startswith(root + os.sep)
        for root in allowed_roots
    )
    if not is_inside:
        logger.warning(
            "Refused /files download — path %s outside allowed roots %s",
            target, allowed_roots,
        )
        raise HTTPException(
            status_code=403,
            detail="Path is outside the agent workspace. Refusing to serve.",
        )

    if not os.path.isfile(target):
        raise HTTPException(status_code=404, detail="File not found")

    # Content-Disposition: when the UI asks for download=1 (artifact
    # chips do this) we force `attachment` so the browser saves the
    # file instead of rendering it inline. Without the flag we still
    # default to `attachment` for binary types but allow inline for
    # text/html — so a user pasting the URL directly still gets the
    # expected "open in tab" behaviour.
    filename = os.path.basename(target)
    ext = os.path.splitext(filename)[1].lower()
    inline_exts = {".html", ".htm", ".txt", ".md", ".json", ".csv", ".log",
                   ".png", ".jpg", ".jpeg", ".gif", ".svg", ".pdf"}
    if download:
        disposition = "attachment"
    else:
        disposition = "inline" if ext in inline_exts else "attachment"
    # Encode the filename per RFC 5987 so non-ASCII names survive.
    try:
        filename.encode("ascii")
        cd_value = f'{disposition}; filename="{filename}"'
    except UnicodeEncodeError:
        from urllib.parse import quote
        cd_value = (
            f"{disposition}; filename=\"{quote(filename)}\"; "
            f"filename*=UTF-8''{quote(filename)}"
        )
    return FileResponse(
        target,
        filename=filename,
        headers={"Content-Disposition": cd_value},
    )


@app.get("/debug/workspace")
async def debug_workspace(session_id: Optional[str] = None) -> dict:
    """Return absolute path state so the user can verify where clones go.

    When ``session_id`` is supplied, also returns that session's
    workspace_dir override (or null if it inherits the global default)
    plus a listing of ITS effective workspace.

    Everything returned here is safe to display — absolute paths only,
    no secrets.
    """
    global_ws = os.path.abspath(config.agent_workspace_dir)

    # Figure out the effective workspace (session override vs global).
    effective_ws = global_ws
    session_override: Optional[str] = None
    if session_id:
        try:
            sess = await tracker.get_session(session_id)
            if sess and sess.get("workspace_dir"):
                session_override = sess["workspace_dir"]
                effective_ws = os.path.abspath(session_override)
        except Exception:  # noqa: BLE001
            pass

    exists = os.path.isdir(effective_ws)
    entries: list[dict] = []
    if exists:
        try:
            for name in sorted(os.listdir(effective_ws)):
                full = os.path.join(effective_ws, name)
                entries.append({
                    "name": name,
                    "is_dir": os.path.isdir(full),
                    "size": os.path.getsize(full) if os.path.isfile(full) else None,
                })
        except Exception:  # noqa: BLE001
            pass
    # Classify the override: 'auto' = system-generated per-session subdir
    # under {global}/sessions/, 'user' = anything else the user picked
    # explicitly, None = no override (using global default). The UI uses
    # this so an auto-isolated session doesn't get the amber "⭐ custom
    # workspace" badge meant for explicit overrides.
    workspace_kind: Optional[str] = None
    if session_override:
        try:
            session_root = os.path.join(global_ws, "sessions") + os.sep
            workspace_kind = (
                "auto" if effective_ws.startswith(session_root) else "user"
            )
        except Exception:  # noqa: BLE001
            workspace_kind = "user"

    return {
        "agent_workspace_dir":   global_ws,
        "session_workspace_dir": session_override,
        "workspace_kind":        workspace_kind,   # 'auto' | 'user' | None
        "effective_workspace":   effective_ws,
        "exists": exists,
        "uvicorn_cwd":  os.getcwd(),
        "project_root": os.path.dirname(os.path.abspath(__file__)),
        "entry_count":  len(entries),
        "entries":      entries[:50],  # cap to keep the response small
    }


@app.post("/webhooks/{session_id}", status_code=202)
async def webhook_trigger(
    session_id: str,
    request: Request,
) -> dict:
    """External-trigger entrypoint for the agent-as-service pattern.

    POST a JSON payload here to fire a task in the given session —
    cron / Stripe / GitHub / your own backend can all hit this. The
    body shape is flexible:

      {"goal": "check for new orders"}          → uses that goal literally
      {"order_id": 1234, "amount": 50000}       → no `goal` key, so we
                                                   auto-wrap as "process
                                                   webhook payload: ..."
                                                   and stash the payload
                                                   in context.webhook_payload

    Security: if `webhook_secret` is configured (Settings → Notification
    Credentials), requests MUST include it either as an
    `X-OpenTeddy-Webhook-Secret` header or a `?secret=` query param, else
    401. If no secret is configured, the endpoint is open — the UI warns
    about this explicitly so it's an informed choice for localhost-only
    deployments.

    Returns 202 immediately with the spawned task_id; the task runs in
    the background. Progress is visible in the session's chat via the
    usual WebSocket stream.
    """
    # Header / query-param auth
    configured = (getattr(config, "webhook_secret", "") or "").strip()
    if configured:
        provided = (
            request.headers.get("x-openteddy-webhook-secret")
            or request.query_params.get("secret")
            or ""
        )
        if provided != configured:
            raise HTTPException(
                status_code=401,
                detail=(
                    "Invalid or missing webhook secret. Supply it via "
                    "`X-OpenTeddy-Webhook-Secret` header or `?secret=` query."
                ),
            )

    # Session must exist — refuse to auto-create on webhook path, since
    # that would let a mis-sent webhook spawn random sessions.
    sess = await tracker.get_session(session_id)
    if not sess:
        raise HTTPException(
            status_code=404,
            detail=(
                "Session not found. Create it first in the UI (so the user "
                "has explicitly decided what workspace / mode / local_only "
                "settings apply), then point the webhook at its id."
            ),
        )

    # Parse body (JSON). If not JSON, treat as empty.
    body: dict = {}
    try:
        body = await request.json()
        if not isinstance(body, dict):
            body = {"payload": body}
    except Exception:  # noqa: BLE001
        body = {}

    # Pick the goal: explicit `goal` field wins; otherwise auto-wrap
    # so Gemma has something concrete to plan from.
    goal = body.get("goal") if isinstance(body, dict) else None
    if not goal:
        summary = json.dumps(
            {k: v for k, v in body.items() if k != "goal"},
            ensure_ascii=False, default=str,
        )[:600]
        goal = (
            f"[Webhook trigger] Process this incoming payload:\n{summary}\n\n"
            "Decide what action is appropriate based on the session's purpose. "
            "If a notification is warranted, use telegram_send / email_send."
        )

    task_id = str(uuid.uuid4())
    session_mode = sess.get("mode", "code")
    try:
        from models import SessionMode
        mode_enum = SessionMode(session_mode)
    except Exception:  # noqa: BLE001
        from models import SessionMode
        mode_enum = SessionMode.CODE

    req = TaskRequest(
        id=task_id,
        goal=goal,
        context={"webhook_payload": body} if body else {},
        # Recorded on the task row only — no scheduler reads it yet
        # (see config.default_priority). Falls back to the configured
        # value rather than a hard-coded 5 so all entry points (chat UI,
        # webhook, internal scaffolding) write a consistent number.
        priority=config.default_priority,
        session_id=session_id,
        mode=mode_enum,
    )

    # Fire-and-forget — respond 202 so the caller (cron / stripe / etc.)
    # doesn't sit waiting for the full task to finish. The usual task
    # lifecycle (tracker, WebSocket events, memory) all kicks in
    # automatically since we route through orchestrator.run().
    async def _run_bg() -> None:
        try:
            await orchestrator.run(req)
        except Exception as exc:  # noqa: BLE001
            logger.exception("Webhook-triggered task %s crashed: %s", task_id, exc)

    asyncio.create_task(_run_bg())
    logger.info(
        "Webhook triggered session=%s task=%s (payload keys: %s)",
        session_id, task_id, list(body.keys()),
    )
    return {
        "ok": True,
        "task_id": task_id,
        "session_id": session_id,
        "message": "Task queued; watch progress in the UI or poll /tasks/{task_id}.",
    }


@app.post("/upload")
async def upload_file(
    file: UploadFile = File(...),
    session_id: Optional[str] = Form(None),
) -> dict:
    """Upload a file into the session's workspace under ``uploads/``.

    Used by Analytic mode (CSV/XLSX/JSON ingestion) but general-purpose.
    The file lands where shell tools already run from, so the agent can
    read it by just referring to ``uploads/<name>`` without any extra
    plumbing.

    Filenames are sanitized (basename only, no path traversal) and
    collisions get a timestamp suffix so a second upload of the same
    name doesn't overwrite the first.
    """
    # Resolve which workspace we're uploading into — session override
    # wins if one is configured, otherwise the global default.
    from config import config as _cfg, set_session_workspace
    workspace = _cfg.agent_workspace_dir
    if session_id:
        try:
            sess = await tracker.get_session(session_id)
            if sess and sess.get("workspace_dir"):
                workspace = os.path.abspath(sess["workspace_dir"])
                # Also prime the context var so any parallel /run
                # requests in the same event-loop task see the right ws.
                set_session_workspace(sess["workspace_dir"])
        except Exception:  # noqa: BLE001
            pass

    uploads_dir = os.path.join(workspace, "uploads")
    try:
        os.makedirs(uploads_dir, exist_ok=True)
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(500, f"Cannot create uploads dir: {exc}")

    # Sanitize: basename only, no path traversal, no null bytes.
    safe_name = os.path.basename(file.filename or "upload.bin")
    safe_name = safe_name.replace("\x00", "").strip() or "upload.bin"

    dest = os.path.join(uploads_dir, safe_name)
    # Collision → append timestamp before the extension.
    if os.path.exists(dest):
        base, ext = os.path.splitext(safe_name)
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        safe_name = f"{base}_{ts}{ext}"
        dest = os.path.join(uploads_dir, safe_name)

    size_bytes = 0
    try:
        with open(dest, "wb") as f:
            while True:
                chunk = await file.read(1 << 20)  # 1 MiB chunks
                if not chunk:
                    break
                f.write(chunk)
                size_bytes += len(chunk)
    except Exception as exc:  # noqa: BLE001
        # Best-effort cleanup on partial write
        try: os.remove(dest)
        except Exception: pass
        raise HTTPException(500, f"Upload write failed: {exc}")

    # Return the path relative to the workspace — that's what agents
    # see as the working cwd, so the path is portable.
    rel_path = os.path.relpath(dest, workspace)
    logger.info(
        "Uploaded %s (%d bytes, session=%s) → %s",
        safe_name, size_bytes, session_id or "(global)", dest,
    )
    return {
        "ok": True,
        "name": safe_name,
        "rel_path": rel_path,          # e.g. "uploads/data.csv"
        "abs_path": dest,
        "size_bytes": size_bytes,
        "content_type": file.content_type or "application/octet-stream",
    }


def _orchestrator_is_gemma() -> bool:
    """Return True if the configured orchestrator model is in the
    Gemma family — the only family the orchestrator prompt format is
    validated against. See main.py startup-time warning + the inline
    UI guard for the broader rationale."""
    return (config.gemma_model or "").lower().startswith("gemma")


def _orchestrator_safety_check() -> Optional[str]:
    """Pre-flight gate for /run. Returns a friendly error string
    (which the caller should turn into a 400) when the user's
    configuration is in a known-broken combination, else None.

    Triggers when ALL three are true:
      - Orchestrator model isn't a Gemma family (planning misbehaves)
      - escalation_enabled is on (user expects Claude to fix it)
      - But no Anthropic API key configured (Claude can't actually run)

    That combo guarantees the first task will fail with no fallback,
    so we'd rather bounce the request loudly here than have the user
    discover the problem after watching a bunch of tool calls fail.
    The fix is one of:
      a) Change orchestrator → gemma3:4b (preferred — local, free)
      b) Paste an Anthropic key in Settings (escalation kicks in
         when local fails)
    """
    if _orchestrator_is_gemma():
        return None
    if not config.escalation_enabled:
        return None  # local-only mode; user's choice
    if (config.anthropic_api_key or "").strip():
        return None  # has Claude as safety net
    return (
        "Your orchestrator model is set to "
        f"{config.gemma_model!r}, which isn't from the Gemma family. "
        "Gemma is the validated planner; other model families regularly "
        "misbehave in this role.\n\n"
        "You also have no Claude API key configured, so there's no "
        "fallback when local planning fails.\n\n"
        "Fix one of:\n"
        "  • Settings → Model Settings → Orchestrator Model → pick "
        "    a gemma3:* model (recommended — local + free)\n"
        "  • Settings → Model Settings → Claude API Key → paste an "
        "    Anthropic key (Claude takes over when local fails)"
    )


# ── Task API v1 ───────────────────────────────────────────────────────────────
#
# One launcher, many doors. Web UI, CLI, Telegram, scheduler and any
# external program all create work the same way; only the door differs.
# POST /tasks is the canonical entry (returns as soon as the task is
# accepted); POST /run is the original synchronous form kept for the web
# UI and back-compat — both are thin wrappers over _start_task.

from models import TaskAccepted as _TaskAccepted, TaskCreate as _TaskCreate

_TERMINAL_STATUSES = {"completed", "failed", "escalated"}


def _validate_tool_scope(names: list) -> list:
    """An agent's allowed_tools must name real tools — a typo would
    silently scope the agent to nothing."""
    known = {t["name"] for t in tool_registry.list_tools()}
    clean = [str(n).strip() for n in (names or []) if str(n).strip()]
    unknown = [n for n in clean if n not in known]
    if unknown:
        raise HTTPException(
            status_code=400,
            detail=f"Unknown tool(s) in allowed_tools: {', '.join(unknown)}. "
                   f"See GET /tools for valid names.",
        )
    return list(dict.fromkeys(clean))


async def _start_task(
    *,
    goal: str,
    context: dict,
    session_id: Optional[str],
    agent_id: Optional[str] = None,
    mode: Optional[SessionMode] = None,
    priority: int = 1,
    task_id: Optional[str] = None,
    privacy: Optional[str] = None,
    require_approval: Optional[bool] = None,
    auto_lane: bool = False,
    workspace_dir: Optional[str] = None,
    datasets: Optional[list] = None,
    api_key_id: Optional[str] = None,
) -> tuple[str, Optional[str], Optional["asyncio.Task"], Optional[str]]:
    """Validate, bind, and launch a task WITHOUT waiting for it.

    `api_key_id`: the task comes through an API key (public_api.py) and
    runs as that key's own person, not the web UI's (privacy.py).

    Returns (task_id, session_id, asyncio_task, shortcut_message). When
    the natural-language scheduling shortcut fires, no task runs and
    shortcut_message carries the confirmation text instead.

    A task_id that already exists is joined, never started twice: the web
    UI holds /run open for the whole task, and when that connection drops
    (a phone asleep, a Wi-Fi blip) the browser re-sends the same POST.
    Starting it again hit the tasks.id UNIQUE constraint, the page showed
    a 500, and the person thought a task had died that was in fact still
    running — usually sitting at an approval card nobody would click.
    """
    if task_id:
        joined = await _join_existing_task(task_id)
        if joined is not None:
            return joined
    block_msg = _orchestrator_safety_check()
    if block_msg:
        raise HTTPException(status_code=400, detail=block_msg)
    task_id = task_id or str(uuid.uuid4())

    # ── Knowledge-base datasets the caller named (knowledge.py) ──────────
    kb_ids: Optional[list] = None
    if datasets is not None:
        import knowledge as _kb
        if not _kb.enabled():
            raise HTTPException(status_code=400,
                                detail="The knowledge base is off (POST /settings {\"knowledge_enabled\": true}, "
                                       "or the 知識庫 tab).")
        try:
            kb_ids = await _kb.resolve(datasets)
        except _kb.KnowledgeError as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    # ── Project directory: run inside an existing checkout ───────────────
    # `openteddy run "…" --dir .` — the session's workspace is pinned to
    # the project so shell / file tools operate on it directly.
    ws_dir: Optional[str] = None
    if workspace_dir:
        if session_id:
            raise HTTPException(status_code=400,
                                detail="workspace_dir starts a new session; don't combine it with session_id")
        ws_dir = os.path.realpath(os.path.expanduser(workspace_dir.strip()))
        if not os.path.isdir(ws_dir):
            raise HTTPException(
                status_code=400,
                detail=f"workspace_dir not found on the runtime's machine: {ws_dir}. "
                       f"The path must exist where OpenTeddy runs (not just where the CLI runs).",
            )
        try:
            from tools.shell_tool import _is_openteddy_source_path
            if _is_openteddy_source_path(ws_dir):
                raise HTTPException(status_code=400,
                                    detail="workspace_dir points inside OpenTeddy's own source tree — refused.")
        except HTTPException:
            raise
        except Exception:  # noqa: BLE001
            pass

    # ── Agent binding: a task aimed at an agent gets a session built
    # from it (persona, DB, credentials, scope all come along).
    agent_row = None
    if agent_id:
        agent_row = await tracker.get_agent(agent_id)
        if not agent_row:
            raise HTTPException(status_code=404, detail="Agent not found")
        if not session_id:
            session_id = str(uuid.uuid4())
            await tracker.create_session_from_agent(
                session_id, agent_row, title=goal[:60] or "New session",
            )
            # The cut-off goal is a stand-in; session_titler names it.
            await tracker.rename_session(session_id, goal[:60] or "New session", by="pending")
            # The session exists now, so the block below that applies these
            # to a new session is skipped: apply them here. Before this, a
            # task with both agent_id and workspace_dir silently ran in the
            # agent's own workspace.
            if ws_dir:
                await tracker.update_session_workspace(session_id, ws_dir)
            if privacy == "local_only":
                await tracker.update_session_local_only(session_id, True)

    # ── Mode: explicit > session's > CODE (back-compat) ──────────────────
    resolved_mode = mode or SessionMode.CODE
    sess = None
    if session_id:
        try:
            sess = await tracker.get_session(session_id)
        except Exception:  # noqa: BLE001
            sess = None
        if sess and sess.get("mode") and not mode:
            resolved_mode = SessionMode(sess["mode"])
    if not session_id:
        # Headless callers that bind to nothing still get a session, so
        # memory / workspace / history behave exactly as for the UI.
        session_id = str(uuid.uuid4())
    if sess is None:
        try:
            await tracker.create_session(
                session_id, (f"📁 {os.path.basename(ws_dir)} · " if ws_dir else "") + (goal[:60] or "New session"),
                mode=resolved_mode.value,
            )
            if privacy == "local_only":
                await tracker.update_session_local_only(session_id, True)
            if ws_dir:
                await tracker.update_session_workspace(session_id, ws_dir)
        except Exception:  # noqa: BLE001
            pass

    # ── Unattended runs need a declared tool scope ───────────────────────
    # Auto-approving an agent that can reach shell/python would hand a
    # prompt injection the keys, so require_approval=false is refused
    # unless the task's agent has allowed_tools.
    origin = ""
    if require_approval is False:
        if agent_row is None and sess and (sess.get("agent_id") or "").strip():
            agent_row = await tracker.get_agent(sess["agent_id"])
        try:
            scope = json.loads((agent_row or {}).get("allowed_tools") or "[]")
        except Exception:  # noqa: BLE001
            scope = []
        if not scope:
            raise HTTPException(
                status_code=400,
                detail="require_approval=false needs an agent with a declared "
                       "tool scope (allowed_tools); this task has none. "
                       "Unattended runs are only allowed inside a scope.",
            )
        origin = "api_trusted"

    ctx = dict(context or {})
    # Whose task this is comes from the door it came through, never from
    # what a caller put in its context.
    ctx.pop("api_key_id", None)
    ctx.pop("agent_datasets", None)       # only the session's Agent sets these (orchestrator)
    if api_key_id:
        ctx["api_key_id"] = api_key_id
        origin = origin or "api_key"
    if privacy:
        ctx["privacy"] = privacy
    if kb_ids is not None:
        ctx["knowledge_datasets"] = kb_ids
    # The delivery eval's own browser person (browser_bridge.py). The key is
    # checked and dropped here, so it is never stored with the task; a
    # caller reusing an eval task's id without the key doesn't inherit it.
    import browser_bridge
    browser_bridge.unmark_eval_task(task_id)
    if browser_bridge.eval_key_ok(ctx.pop("eval_browser_key", None)):
        browser_bridge.mark_eval_task(task_id)
    # Lane. An explicit `mode` pins this task; `auto_lane` starts it in the
    # chat lane, where the model answers it (one call) or hands it to the
    # session's mode (lane.py, gate.py) — the fix for "今天星期幾" running a
    # 4-stage pipeline. The flag is explicit so a default TaskRequest never
    # overrides the session's mode by accident.
    if mode is not None:
        ctx["mode_override"] = True
    elif auto_lane:
        from lane import auto_lane as _auto_lane
        _picked, _lane_ctx = _auto_lane(resolved_mode.value)
        if _lane_ctx:
            resolved_mode = SessionMode(_picked)
            ctx.update(_lane_ctx)
    req = TaskRequest(
        id=task_id, goal=goal, context=ctx, priority=priority,
        session_id=session_id, mode=resolved_mode,
    )

    # ── Natural-language scheduling shortcut ──────────────────────────────
    # "每天早上 9 點 ..." / "every Monday at 8 ..." means "schedule it,
    # don't do it now". Cheap regex pre-screen; the LLM only runs when
    # the wording matches a recurrence pattern.
    try:
        from scheduling_intent import detect_scheduling_intent
        from scheduler import add_schedule
        # Worker mode: the goal is untrusted text; it never becomes a schedule.
        intent = None if config.worker_mode else await detect_scheduling_intent(goal)
        if intent is not None:
            _cond = getattr(intent, "notify_when", "") or ""
            row = await add_schedule(
                session_id=session_id, cron=intent.cron, goal=intent.task_goal,
                notify_when=_cond,
            )
            short_id = (row.get("id") or "")[:8]
            next_at = (row.get("next_run_at") or "").replace("T", " ")[:16]
            msg = (
                f"✓ 已排好：{intent.summary}\n"
                f"任務：{intent.task_goal}\n"
                + (f"通知條件：{_cond}（其餘時候安靜記錄，早報可查）\n" if _cond else "")
                + f"下次執行：{next_at or '(scheduler 計算中)'} · id: {short_id}\n"
                f"取消請說「取消那個排程」"
            )
            return task_id, session_id, None, msg
    except HTTPException:
        raise
    except Exception as exc:  # noqa: BLE001
        from scheduler import SchedulerUnavailable
        if isinstance(exc, SchedulerUnavailable):
            return task_id, session_id, None, str(exc)
        logger.warning(
            "scheduling_intent detection failed (falling through to planner): %s",
            exc, exc_info=False,
        )

    async def _run():
        from tools._context import reset_triggered_by, set_triggered_by
        token = set_triggered_by(origin) if origin else None
        try:
            return await orchestrator.run(req)
        except asyncio.CancelledError:
            # A background task has no waiter to record the interrupt, so
            # without this the row stays "running" forever and every
            # follower (SSE, CLI --follow) waits on a task that is gone.
            cancelled_msg = "⏹️ 任務已被使用者中斷"
            try:
                await tracker.update_task_status(task_id, TaskStatus.FAILED, cancelled_msg)
                await ws_manager.broadcast({
                    "type": "task.done", "task_id": task_id,
                    "session_id": session_id, "status": "failed",
                    "summary": cancelled_msg, "cancelled": True,
                })
            except Exception:  # noqa: BLE001
                pass
            raise
        finally:
            if token is not None:
                reset_triggered_by(token)

    # Tracked so POST /tasks/{id}/cancel can interrupt it mid-flight.
    run_task_obj = asyncio.create_task(_run())
    _running_tasks[task_id] = run_task_obj
    run_task_obj.add_done_callback(lambda _t: _running_tasks.pop(task_id, None))
    return task_id, session_id, run_task_obj, None


async def _join_existing_task(task_id: str):
    """(task_id, session_id, task, None) for a task_id already known, else None.

    Still running → its live asyncio task, so the caller waits on the same
    run. Already in the tracker (finished, or left over from before a
    restart) → a finished stand-in carrying the recorded status/summary.
    """
    running = _running_tasks.get(task_id)
    row = await tracker.get_task(task_id)
    if running is not None:
        logger.info("Task %s requested again while running — joining it", task_id)
        return task_id, (row or {}).get("session_id"), running, None
    if not row:
        return None
    logger.info("Task %s requested again after it ended — returning its result", task_id)
    from types import SimpleNamespace
    try:
        status = TaskStatus(row.get("status"))
    except ValueError:
        status = TaskStatus.FAILED

    async def _recorded():
        return SimpleNamespace(status=status, summary=row.get("summary") or "")
    return task_id, row.get("session_id"), asyncio.create_task(_recorded()), None


async def _await_task(task_id: str, run_task_obj: "asyncio.Task") -> tuple[TaskStatus, str]:
    """Wait for a launched task; a user cancel is reported, not raised.

    Shielded: if this waiter goes away (the HTTP request is dropped), the
    task itself keeps running — only the Stop button cancels it."""
    try:
        result = await asyncio.shield(run_task_obj)
    except asyncio.CancelledError:
        if not run_task_obj.cancelled():
            raise  # only this waiter went away; the task runs on
        logger.info("Task %s was cancelled by user (Stop button)", task_id)
        cancelled_msg = "⏹️ 任務已被使用者中斷"
        try:
            await tracker.update_task_status(task_id, TaskStatus.FAILED, cancelled_msg)
        except Exception:  # noqa: BLE001
            pass
        return TaskStatus.FAILED, cancelled_msg
    return result.status, result.summary


@app.post("/run", response_model=RunResponse, status_code=202)
async def run_task(body: RunRequest) -> RunResponse:
    """Original synchronous entry point (web UI): launches and WAITS."""
    task_id, _sid, run_task_obj, shortcut = await _start_task(
        goal=body.goal, context=body.context, session_id=body.session_id,
        mode=body.mode, priority=body.priority, task_id=body.task_id,
    )
    if shortcut is not None:
        return RunResponse(task_id=task_id, status=TaskStatus.COMPLETED, message=shortcut)
    status, message = await _await_task(task_id, run_task_obj)
    return RunResponse(task_id=task_id, status=status, message=message)


@app.post("/tasks", response_model=_TaskAccepted, status_code=202)
async def create_task(body: _TaskCreate) -> _TaskAccepted:
    """Canonical task entry: accept now, run in the background.

    Progress: GET /tasks/{id} (poll) or GET /tasks/{id}/events (stream).
    Approvals: GET /tasks/{id}/approvals, POST /tasks/{id}/approve.
    Pass wait=true to block until the task finishes.
    """
    task_id, session_id, run_task_obj, shortcut = await _start_task(
        goal=body.intent, context=body.context, session_id=body.session_id,
        agent_id=body.agent_id, mode=body.mode, priority=body.priority,
        task_id=body.task_id,
        privacy=body.privacy.value if body.privacy else None,
        require_approval=body.require_approval,
        auto_lane=body.auto_lane,
        workspace_dir=body.workspace_dir,
        datasets=body.datasets,
    )
    if shortcut is not None:
        return _TaskAccepted(task_id=task_id, session_id=session_id,
                             status=TaskStatus.COMPLETED, message=shortcut)
    if body.wait:
        status, message = await _await_task(task_id, run_task_obj)
        return _TaskAccepted(task_id=task_id, session_id=session_id,
                             status=status, message=message)
    return _TaskAccepted(task_id=task_id, session_id=session_id,
                         status=TaskStatus.RUNNING, message="accepted")


@app.get("/tasks/{task_id}/events")
async def task_events(task_id: str, since: float = 0.0):
    """Server-sent events for ONE task: plan stream, subtask progress,
    tool calls/results, approval requests, artifacts, and finally
    task.done — after which the stream closes. Replays buffered events
    newer than `since` so a late subscriber still sees the beginning."""
    from fastapi.responses import StreamingResponse

    queue: "asyncio.Queue[dict]" = asyncio.Queue()

    async def _listener(ev: dict) -> None:
        if ev.get("task_id") == task_id:
            await queue.put(ev)

    token = ws_manager.subscribe(_listener)

    def _sse(ev: dict) -> str:
        return "data: " + json.dumps(ev, ensure_ascii=False) + "\n\n"

    async def _terminal_row() -> Optional[dict]:
        if task_id in _running_tasks:
            return None
        row = await tracker.get_task(task_id)
        if row and row.get("status") in _TERMINAL_STATUSES:
            return row
        return None

    async def gen():
        try:
            # 1) replay
            for ts, msg in list(ws_manager._buffer):
                if ts <= since:
                    continue
                try:
                    ev = json.loads(msg)
                except Exception:  # noqa: BLE001
                    continue
                if ev.get("task_id") != task_id:
                    continue
                yield "data: " + msg + "\n\n"
                if ev.get("type") == "task.done":
                    return
            # 2) already finished before we subscribed (or the done event
            #    aged out of the buffer) → synthesize the close.
            row = await _terminal_row()
            if row:
                yield _sse({"type": "task.done", "task_id": task_id,
                            "status": row["status"], "summary": row.get("summary"),
                            "replayed": True})
                return
            # 3) live
            while True:
                try:
                    ev = await asyncio.wait_for(queue.get(), timeout=15.0)
                except asyncio.TimeoutError:
                    yield ": keepalive\n\n"
                    row = await _terminal_row()
                    if row:
                        yield _sse({"type": "task.done", "task_id": task_id,
                                    "status": row["status"],
                                    "summary": row.get("summary"), "replayed": True})
                        return
                    continue
                yield _sse(ev)
                if ev.get("type") == "task.done":
                    return
        finally:
            ws_manager.unsubscribe(token)

    return StreamingResponse(
        gen(), media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.get("/tasks/{task_id}/approvals")
async def task_approvals(task_id: str) -> dict:
    """Pending high-risk tool calls waiting on a human, for this task."""
    pending = await approval_store.get_pending()
    return {"approvals": [a.to_dict() for a in pending if a.task_id == task_id]}


async def _resolve_task_approvals(task_id: str, approved: bool) -> dict:
    pending = [a for a in await approval_store.get_pending() if a.task_id == task_id]
    done = 0
    for a in pending:
        if await approval_store.resolve(a.id, approved=approved):
            done += 1
    return {"task_id": task_id, "resolved": done,
            "status": "approved" if approved else "rejected"}


@app.post("/tasks/{task_id}/approve")
async def approve_task(task_id: str) -> dict:
    """Approve every pending tool call of this task — the headless
    equivalent of clicking Approve in the web UI."""
    return await _resolve_task_approvals(task_id, approved=True)


@app.post("/tasks/{task_id}/reject")
async def reject_task(task_id: str) -> dict:
    return await _resolve_task_approvals(task_id, approved=False)


@app.get("/models")
async def list_models() -> dict:
    """Which models this runtime will use, and through which engine."""
    import local_engine
    cloud = {}
    for provider in ("claude", "openai", "gemini", "deepseek", "openrouter"):
        key_attr = "anthropic_api_key" if provider == "claude" else f"{provider}_api_key"
        cloud[provider] = {
            "model": getattr(config, f"{provider}_model", "") or "",
            "configured": bool(getattr(config, key_attr, "") or ""),
        }
    return {
        "engine": local_engine.active_engine(),
        "base_url": local_engine.base_url(),
        "planner": (
            f"{getattr(config, 'orchestrator_cloud_model', '') or 'provider model'} "
            f"(cloud · {getattr(config, 'llm_provider', 'anthropic')})"
            if getattr(config, "llm_mode", "mixed") == "mixed"
            and getattr(config, "orchestrator_backend", "local") == "cloud"
            else getattr(config, "gemma_model", "")
        ),
        "executor": getattr(config, "qwen_model", ""),
        "voice": (getattr(config, "voice_model", "") or "") or f"{getattr(config, 'gemma_model', '')} (planner)",
        "cloud": cloud,
    }


# Approval requests become events on the same channel as tool events, so
# a CLI / SSE consumer learns a human is needed without polling.
tool_registry.on_approval = ws_manager.broadcast


@app.post("/tasks/{task_id}/cancel")
async def cancel_task(task_id: str) -> dict:
    """Cancel an in-flight task (Stop button from the UI), including one
    started from Telegram."""
    t = _running_tasks.get(task_id)
    if not t:
        try:
            from telegram_bridge import RUNNING as _tg_running
            t = _tg_running.get(task_id)
        except Exception:  # noqa: BLE001
            t = None
    if not t:
        raise HTTPException(
            status_code=404,
            detail="No running task with that id (already finished?)",
        )
    t.cancel()
    return {"cancelled": True, "task_id": task_id}


@app.post("/tasks/{task_id}/claude-fix", status_code=202)
async def claude_fix_task(task_id: str, body: Optional[dict] = None) -> dict:
    """User-triggered "Let Claude fix this" button.

    Loads the failed task + all subtask attempts, hands them to Claude
    with full tool access, and lets Claude drive the remaining work
    end-to-end. Responds immediately (202) and does the heavy lifting
    in the background; progress flows through the usual WebSocket
    tool_call / tool_result events so the UI can show what Claude's
    doing in real time.

    Optional body: {"hint": "...extra user guidance for Claude..."}.
    """
    task = await tracker.get_task(task_id)
    if not task:
        raise HTTPException(status_code=404, detail="Task not found")

    # Privacy guardrail: refuse the whole flow if the session is
    # local-only. This is the point at which task history (including
    # tool outputs that may contain uploaded file contents) would
    # otherwise be sent to Anthropic's API.
    session_id = task.get("session_id")
    if session_id:
        try:
            sess = await tracker.get_session(session_id)
            if sess and bool(sess.get("local_only")):
                raise HTTPException(
                    status_code=403,
                    detail=(
                        "This session is marked local-only. Claude escalation "
                        "is disabled to keep task data on this machine. "
                        "Turn off local-only in the chat header (🔒 → 🔓) if "
                        "you want to dispatch this task to Claude."
                    ),
                )
        except HTTPException:
            raise
        except Exception:  # noqa: BLE001
            pass

    subtasks_raw = await tracker.get_subtasks(task_id)
    # Tracker returns SubTask objects; normalise to plain dicts for the
    # escalation agent so it doesn't need to know the SubTask shape.
    subtasks = [s.model_dump() if hasattr(s, "model_dump") else dict(s) for s in subtasks_raw]
    user_hint = (body or {}).get("hint") if body else None

    # Apply the session's workspace context var so any shell commands
    # Claude runs land in the same dir as the original task.
    if session_id:
        try:
            sess = await tracker.get_session(session_id)
            if sess and sess.get("workspace_dir"):
                from config import set_session_workspace
                set_session_workspace(sess["workspace_dir"])
        except Exception:  # noqa: BLE001
            pass

    async def _run_claude_fix() -> None:
        try:
            result = await escalation_agent.resolve_whole_task(
                task=task,
                subtasks=subtasks,
                tool_registry=tool_registry,
                session_id=session_id,
                user_hint=user_hint,
                ws_callback=ws_manager.broadcast,
            )
            # A partial answer (out of turns, but it found things) is shown
            # as the answer; the failed steps keep the badge at "partial".
            ok = result.get("success") or result.get("partial")
            final_status = TaskStatus.COMPLETED if ok else TaskStatus.ESCALATED
            summary = result.get("summary") or "(Claude returned no summary)"
            # Prepend a marker so the user can tell which summary came
            # from a Claude fix vs the original local run.
            marked = f"🛠️ **Claude Fix**\n\n{summary}"
            if not ok and (task.get("summary") or "").strip():
                # Nothing better came back: keep the answer that was there.
                marked = f"{task['summary'].strip()}\n\n---\n🛠️ **Claude Fix**：{summary}"
            try:
                await tracker.update_task_status(task_id, final_status, marked)
            except Exception:  # noqa: BLE001
                pass
            await ws_manager.broadcast({
                "event":    "claude_fix_done",
                "task_id":  task_id,
                "status":   final_status.value,
                "summary":  marked,
                "partial":  bool(result.get("partial")),
                "turns":    result.get("turns"),
                "tools_used": result.get("tools_used", []),
            })
        except Exception as exc:  # noqa: BLE001
            logger.exception("claude-fix crashed for %s: %s", task_id, exc)
            await ws_manager.broadcast({
                "event":   "claude_fix_done",
                "task_id": task_id,
                "status":  "failed",
                "summary": f"🛠️ Claude Fix crashed: {exc}",
            })

    asyncio.create_task(_run_claude_fix())
    return {"ok": True, "task_id": task_id, "message": "Claude is taking over..."}


@app.get("/tasks/{task_id}", response_model=StatusResponse)
async def get_task_status(task_id: str) -> StatusResponse:
    task = await tracker.get_task(task_id)
    if not task:
        raise HTTPException(status_code=404, detail="Task not found")
    subtasks = await tracker.get_subtasks(task_id)
    return StatusResponse(
        task_id=task_id,
        status=TaskStatus(task["status"]),
        subtasks=subtasks,
        summary=task.get("summary"),
        session_id=task.get("session_id"),
        created_at=task.get("created_at"),
        updated_at=task.get("updated_at") or task.get("completed_at"),
    )


@app.get("/tasks/{task_id}/process")
async def get_task_process(task_id: str) -> dict:
    """The task's notes and actions on the way to its answer, for the
    folded "How it got there" under it. Private tasks keep none."""
    import privacy
    if privacy.hidden_from_web(task_id):
        return {"items": []}
    return {"items": await tracker.get_task_process(task_id)}


@app.get("/tasks", response_model=list)
async def list_tasks(
    limit: int = 20, session_id: Optional[str] = None,
) -> list:
    return await tracker.list_tasks(limit=limit, session_id=session_id)


# ── Session endpoints ─────────────────────────────────────────────────────────

# ── User-defined Agents (reusable role templates) ─────────────────────────────
# An agent = persona + bound resources (DB / workspace / privacy) on top of
# an existing mode. Sessions created from an agent copy its configuration;
# the persona is looked up live at task time. db_url is a SECRET: the API
# returns has_db + db_label only, never the raw URL.


def _agent_public(row: dict) -> dict:
    # db_url and api_credentials are secrets; schema_summary is not
    # secret but bulky — the list API carries booleans / names instead.
    out = {
        k: v for k, v in row.items()
        if k not in ("db_url", "schema_summary", "api_credentials", "api_docs")
    }
    out["local_only"] = bool(out.get("local_only"))
    out["has_db"] = bool((row.get("db_url") or "").strip())
    schema = (row.get("schema_summary") or "").strip()
    out["has_schema"] = bool(schema)
    # Credential NAMES only — the values never leave the server. The UI
    # shows which secrets exist; the model uses the names as
    # {{CRED:name}} placeholders.
    try:
        out["credential_names"] = sorted(
            json.loads(row.get("api_credentials") or "{}").keys()
        )
    except Exception:  # noqa: BLE001
        out["credential_names"] = []
    try:
        out["allowed_domains"] = json.loads(row.get("allowed_domains") or "[]")
    except Exception:  # noqa: BLE001
        out["allowed_domains"] = []
    # api_docs can be several KB — the list API carries a flag + size so
    # the UI can show "docs loaded (2.1 KB)" without shipping the text.
    _docs = row.get("api_docs") or ""
    out["has_api_docs"] = bool(_docs.strip())
    out["api_docs_chars"] = len(_docs)
    try:
        out["allowed_tools"] = json.loads(row.get("allowed_tools") or "[]")
    except Exception:  # noqa: BLE001
        out["allowed_tools"] = []
    import knowledge as _K
    out["knowledge_datasets"] = _K.agent_datasets(row)     # None = the owner's defaults, [] = none
    return out


async def _agent_datasets_in(refs: Optional[List[str]]) -> Optional[List[str]]:
    """An agent's `knowledge_datasets` as sent (names or ids) → ids; None stays
    None (the owner's defaults). An unknown name is a 400."""
    if refs is None:
        return None
    import knowledge as K
    try:
        return await K.resolve(refs)
    except Exception as exc:  # noqa: BLE001
        raise _kb_http(exc)


async def _capture_agent_schema(agent_id: str) -> bool:
    """Best-effort programmatic schema snapshot for an agent's bound DB.

    Called after create/update when a db_url is present. Failure (DB
    unreachable, bad credentials) is a WARNING, not an error — the agent
    still saves; planning just falls back to LLM-driven exploration until
    a later save succeeds. Returns True when a snapshot was stored."""
    row = await tracker.get_agent(agent_id)
    if not row or not (row.get("db_url") or "").strip():
        return False
    try:
        from db_schema import snapshot_schema
        summary = await snapshot_schema(row["db_url"])
    except Exception as exc:  # noqa: BLE001
        logger.warning("agent %s schema snapshot failed (non-fatal): %s",
                       agent_id, exc)
        return False
    await tracker.db.execute(
        "UPDATE agents SET schema_summary=? WHERE id=?", (summary, agent_id),
    )
    await tracker.db.commit()
    logger.info("agent %s schema snapshot stored (%d chars)",
                agent_id, len(summary))
    return True


@app.get("/agents")
async def list_agents() -> dict:
    return {"agents": [_agent_public(a) for a in await tracker.list_agents()]}


@app.post("/agents")
async def create_agent(body: CreateAgentRequest) -> dict:
    data = body.model_dump()
    data["allowed_tools"] = _validate_tool_scope(data.get("allowed_tools") or [])
    data["knowledge_datasets"] = await _agent_datasets_in(data.get("knowledge_datasets"))
    if data.get("api_docs"):
        import api_docs as _ad
        data["api_docs"] = _ad.condense(data["api_docs"])
    agent = AgentDefinition(**data)
    await tracker.upsert_agent(agent)
    schema_ok = await _capture_agent_schema(agent.id) if agent.db_url else False
    row = await tracker.get_agent(agent.id)
    out = _agent_public(row)
    out["schema_captured"] = schema_ok
    return {"agent": out}


@app.patch("/agents/{agent_id}")
async def update_agent(agent_id: str, body: UpdateAgentRequest) -> dict:
    row = await tracker.get_agent(agent_id)
    if not row:
        raise HTTPException(status_code=404, detail="Agent not found")
    data = body.model_dump(exclude_none=True)   # None = keep stored value
    merged = {**row, **data}
    merged["local_only"] = bool(merged.get("local_only"))
    # Credentials: a PATCH that omits them keeps what's stored; sending a
    # map REPLACES it (an empty map clears all secrets). An empty value
    # for an existing name means "keep this one" — so the UI can render
    # known names without ever holding the secret.
    _stored_creds = {}
    try:
        _stored_creds = json.loads(row.get("api_credentials") or "{}")
    except Exception:  # noqa: BLE001
        pass
    if body.api_credentials is None:
        _creds = _stored_creds
    else:
        _creds = {
            k: (v if v else _stored_creds.get(k, ""))
            for k, v in body.api_credentials.items()
        }
        _creds = {k: v for k, v in _creds.items() if v}
    try:
        _domains = (body.allowed_domains if body.allowed_domains is not None
                    else json.loads(row.get("allowed_domains") or "[]"))
    except Exception:  # noqa: BLE001
        _domains = body.allowed_domains or []

    if body.allowed_tools is None:
        try:
            _tool_scope = json.loads(row.get("allowed_tools") or "[]")
        except Exception:  # noqa: BLE001
            _tool_scope = []
    else:
        _tool_scope = _validate_tool_scope(body.allowed_tools)

    if body.api_docs is None:
        _docs = row.get("api_docs") or ""
    else:
        import api_docs as _ad
        _docs = _ad.condense(body.api_docs)

    # Datasets: left out keeps them; null sends the agent back to the
    # owner's defaults; a list (names or ids, [] = none) replaces them.
    if "knowledge_datasets" in body.model_fields_set:
        _kb = await _agent_datasets_in(body.knowledge_datasets)
    else:
        import knowledge as _K
        _kb = _K.agent_datasets(row)

    agent = AgentDefinition(
        **{k: merged[k] for k in (
            "id", "name", "description", "system_prompt", "mode",
            "workspace_dir", "local_only", "db_kind", "db_url", "db_label",
        )},
        schema_summary=(merged.get("schema_summary") or ""),
        api_credentials=_creds,
        allowed_domains=_domains,
        api_docs=_docs,
        allowed_tools=_tool_scope,
        knowledge_datasets=_kb,
        created_at=datetime.fromisoformat(row["created_at"]),
    )
    # Clearing the DB binding clears the snapshot too.
    if not agent.db_url:
        agent.schema_summary = ""
    await tracker.upsert_agent(agent)
    # Re-snapshot when the connection changed (a db_url was provided in
    # this PATCH) or a binding exists but no snapshot was ever captured.
    schema_ok = False
    if agent.db_url and ("db_url" in data or not agent.schema_summary):
        schema_ok = await _capture_agent_schema(agent_id)
    out = _agent_public(await tracker.get_agent(agent_id))
    out["schema_captured"] = schema_ok
    return {"agent": out}


@app.get("/agents/{agent_id}/api_docs")
async def get_agent_api_docs(agent_id: str) -> dict:
    """Return the stored (condensed) API docs so the UI can show/edit
    them. Not a secret — it's the endpoint list, no credentials."""
    row = await tracker.get_agent(agent_id)
    if not row:
        raise HTTPException(status_code=404, detail="Agent not found")
    return {"api_docs": row.get("api_docs") or ""}


@app.post("/agents/{agent_id}/api_docs/import")
async def import_agent_api_docs(
    agent_id: str,
    url: Optional[str] = Form(default=None),
    file: Optional[UploadFile] = File(default=None),
) -> dict:
    """Import API documentation from a URL or an uploaded file.

    Internal API docs are often behind auth or simply not published as
    OpenAPI, so all three input paths matter: paste (handled by the
    normal save), upload a .md/.json/.yaml, or fetch a URL. A URL fetch
    reuses the agent's OWN credentials when the host is on its
    allowed-domains list — that's what makes a login-gated internal doc
    reachable. Whatever arrives is condensed (api_docs.condense) and
    stored, so the model gets an endpoint list rather than 100 KB of
    schema boilerplate.
    """
    row = await tracker.get_agent(agent_id)
    if not row:
        raise HTTPException(status_code=404, detail="Agent not found")
    import api_docs as _ad

    if file is not None:
        raw = (await file.read()).decode("utf-8", errors="replace")
        source = file.filename or "upload"
    elif url:
        # Use the agent's credentials for an allowlisted internal host.
        headers = {}
        try:
            creds = json.loads(row.get("api_credentials") or "{}")
            domains = json.loads(row.get("allowed_domains") or "[]")
            from tools.http_tool import _host_allowed
            if creds and domains and _host_allowed(url, domains):
                # Bearer is the common case; a doc endpoint needing a
                # different scheme can still be uploaded as a file.
                first = next(iter(creds.values()), "")
                if first:
                    headers["Authorization"] = f"Bearer {first}"
        except Exception:  # noqa: BLE001
            pass
        try:
            import httpx
            async with httpx.AsyncClient(timeout=20.0, follow_redirects=True) as c:
                resp = await c.get(url, headers=headers)
                resp.raise_for_status()
                raw = resp.text
        except Exception as exc:  # noqa: BLE001
            raise HTTPException(
                status_code=400,
                detail=(f"Could not fetch {url}: {exc}. If the docs need a "
                        "login, upload the file instead."),
            )
        source = url
    else:
        raise HTTPException(status_code=400, detail="Provide a url or a file")

    condensed = _ad.condense(raw)
    if not condensed.strip():
        raise HTTPException(status_code=400, detail="No usable content found")
    await tracker.db.execute(
        "UPDATE agents SET api_docs=? WHERE id=?", (condensed, agent_id),
    )
    await tracker.db.commit()
    logger.info("Agent %s API docs imported from %s (%d → %d chars)",
                agent_id, source, len(raw), len(condensed))
    return {
        "ok": True, "source": source,
        "chars": len(condensed), "api_docs": condensed,
    }


@app.delete("/agents/{agent_id}")
async def delete_agent(agent_id: str) -> dict:
    ok = await tracker.delete_agent(agent_id)
    return {"deleted": ok}


@app.post("/agents/{agent_id}/sessions", response_model=Session)
async def create_session_from_agent(agent_id: str, body: dict = None) -> Session:
    """Spawn a new session pre-configured from an agent template."""
    row = await tracker.get_agent(agent_id)
    if not row:
        raise HTTPException(status_code=404, detail="Agent not found")
    session_id = str(uuid.uuid4())
    title = ((body or {}).get("title") or "").strip() or row["name"]
    await tracker.create_session_from_agent(session_id, row, title=title)
    sess = await tracker.get_session(session_id)
    return Session(
        id=session_id, title=title,
        mode=SessionMode(sess.get("mode") or "analytic"),
        workspace_dir=sess.get("workspace_dir"),
        local_only=bool(sess.get("local_only")),
    )


@app.get("/sessions", response_model=SessionListResponse)
async def list_sessions(limit: int = 50) -> SessionListResponse:
    rows = await tracker.list_sessions(limit=limit)
    for r in rows:
        if "local_only" in r:
            r["local_only"] = bool(r["local_only"])
    return SessionListResponse(sessions=[Session(**r) for r in rows])


@app.post("/sessions", response_model=Session)
async def create_session(body: CreateSessionRequest) -> Session:
    s = Session(
        title=body.title or "New session",
        mode=body.mode or SessionMode.CODE,
        workspace_dir=body.workspace_dir,
        local_only=bool(body.local_only) if body.local_only is not None else False,
    )
    await tracker.create_session(s.id, s.title, mode=s.mode.value)
    if s.workspace_dir:
        await tracker.update_session_workspace(s.id, s.workspace_dir)
    if s.local_only:
        await tracker.update_session_local_only(s.id, True)
    return s


@app.patch("/sessions/{session_id}", response_model=Session)
async def update_session(session_id: str, body: CreateSessionRequest) -> Session:
    # Update whichever fields the client sent. All are optional —
    # if none is provided we just return the current row.
    if body.title is not None:
        await tracker.rename_session(session_id, body.title or "Session")
    if body.mode is not None:
        await tracker.update_session_mode(session_id, body.mode.value)
    if body.workspace_dir is not None:
        # Empty string ⇒ clear the override (fall back to global default).
        ws = body.workspace_dir.strip() or None
        # Resolve relative user input against the global workspace so the
        # UI can stay terse ("my-project" → <global>/my-project), while
        # still accepting absolute paths verbatim (e.g. /home/me/repo).
        if ws and not os.path.isabs(ws):
            ws = os.path.abspath(os.path.join(config.agent_workspace_dir, ws))
        await tracker.update_session_workspace(session_id, ws)
    if body.local_only is not None:
        await tracker.update_session_local_only(session_id, bool(body.local_only))
    row = await tracker.get_session(session_id)
    if not row:
        raise HTTPException(status_code=404, detail="Session not found")
    # SQLite returns local_only as 0/1 int — coerce to bool so the
    # Pydantic model serialises cleanly.
    if "local_only" in row:
        row["local_only"] = bool(row["local_only"])
    return Session(**row)


@app.delete("/sessions/{session_id}")
async def delete_session(session_id: str) -> dict:
    await tracker.delete_session(session_id)
    # Also wipe any long-term memory tagged with this session so the
    # user doesn't see it resurface if they reuse the same id elsewhere.
    try:
        await memory_manager.clear_session(session_id)
    except Exception:  # noqa: BLE001
        pass
    return {"ok": True}


@app.get("/sessions/{session_id}/memory")
async def session_memory_stats(session_id: str) -> dict:
    """Count how many long-term memories are tagged with this session.

    Used by the chat header to show a small badge like "🧠 12" so the user
    can see how much accumulated context Gemma is pulling in — high
    numbers from an old project are the usual cause of cross-project
    contamination complaints.
    """
    count = await memory_manager.count_for_session(session_id)
    return {"session_id": session_id, "count": count}


@app.delete("/sessions/{session_id}/memory")
async def clear_session_memory(session_id: str) -> dict:
    """Clear just this session's long-term memory — the chat history in
    SQLite is preserved. Fixes "new project, same session" contamination
    without forcing the user to spin up a fresh session.
    """
    deleted = await memory_manager.clear_session(session_id)
    return {"ok": True, "deleted_count": deleted, "session_id": session_id}


# ── Session export ────────────────────────────────────────────────────────────
# Wired to the ⋯ kebab menu in the chat header. Users hit "Export" when
# they want to share a session with us for bug triage, or do offline
# analysis ("which subtasks took the longest", "did the cost spike on
# a particular tool call"). One endpoint, one file — no zip bundle —
# because a single JSON survives email attachments and pastebin-style
# sharing way better than a tarball.

# Tunable: shaves the export ceiling. A session with >10 000 tasks is
# almost certainly someone abusing the API, and exporting that much
# would block the event loop for several seconds during JSON encoding.
# If a real user hits this we'll know from the truncation flag and can
# raise it case by case.
_EXPORT_MAX_TASKS  = 10000
_EXPORT_MAX_MEMORY = 10000


def _mask_db_url_password(url: str) -> str:
    """Strip the password from a SQLAlchemy-style URL so it's safe to
    include in an export bundle. ``postgresql://alice:hunter2@db/foo``
    becomes ``postgresql://alice:****@db/foo``. Conservative: if the
    regex doesn't match (malformed URL, no password component) we
    return the input unchanged — no sensitive piece can leak from a
    string that didn't fit the pattern."""
    return re.sub(
        r"^([a-zA-Z][a-zA-Z0-9+.\-]*://[^:/?#]+:)([^@/?#]+)(@)",
        r"\1****\3",
        url,
        count=1,
    )


@app.get("/sessions/{session_id}/export")
async def export_session(session_id: str) -> Response:
    """Bundle everything tied to this session into a single JSON file.

    Includes:
      - Session metadata (id, title, mode, workspace, local_only flag,
        timestamps, etc.)
      - All tasks belonging to the session, each expanded with its
        subtasks and per-task usage / cost summary
      - Long-term memory entries tagged with this session (content +
        type + timestamp + importance)
      - DB connection settings if attached (password masked)
      - Top-level counts so a quick `jq '.counts'` tells you scale

    Returns a `Response` with `Content-Disposition: attachment`
    so browsers download it as a file instead of rendering it
    inline.  Filename is `openteddy-<safe-title>-<utc-timestamp>.json`.

    NOT included:
      - Anthropic API keys, ollama config, anything from `config.*` —
        the export is per-session, never user-global
      - Raw DB passwords (masked above)
      - Workspace file contents (the export should travel between
        machines via email / Slack; bundling user files would balloon
        the size and leak proprietary code)
    """
    session = await tracker.get_session(session_id)
    if not session:
        raise HTTPException(status_code=404, detail="Session not found")
    # SQLite int → bool coercion, same as the GET /sessions endpoint
    if "local_only" in session:
        session["local_only"] = bool(session["local_only"])

    # ── Tasks + subtasks + per-task usage ─────────────────────────────────────
    tasks_raw = await tracker.list_tasks(
        limit=_EXPORT_MAX_TASKS, session_id=session_id,
    )
    tasks_truncated = len(tasks_raw) >= _EXPORT_MAX_TASKS
    for t in tasks_raw:
        try:
            subs = await tracker.get_subtasks(t["id"])
            # Pydantic v2 model_dump(mode="json") → datetimes become ISO
            # strings, enums → values, UUIDs → strings. Saves us from
            # building a custom JSON encoder.
            t["subtasks"] = [s.model_dump(mode="json") for s in subs]
        except Exception as exc:  # noqa: BLE001
            logger.warning("export: get_subtasks(%s) failed: %s", t["id"], exc)
            t["subtasks"] = []
        try:
            t["usage"] = await tracker.get_task_usage(t["id"])
        except Exception as exc:  # noqa: BLE001
            logger.warning("export: get_task_usage(%s) failed: %s", t["id"], exc)
            t["usage"] = None

    # ── Memory entries tagged with this session ───────────────────────────────
    # list_memories returns everything (paginated, but we ask for a huge
    # page); we filter to this session client-side. For users with
    # thousands of memories across many sessions this is wasteful, but
    # at our actual scale (hundreds of records per session) it's fine
    # and avoids adding a new ChromaDB query path just for export.
    session_mem: list[dict] = []
    memory_truncated = False
    try:
        bundle = await memory_manager.list_memories(
            page=1, page_size=_EXPORT_MAX_MEMORY,
        )
        items = bundle.get("items", [])
        session_mem = [m for m in items if m.get("session_id") == session_id]
        memory_truncated = bundle.get("total", 0) >= _EXPORT_MAX_MEMORY
    except Exception as exc:  # noqa: BLE001
        logger.warning("export: list_memories failed: %s", exc)

    # ── DB connection (password masked) ───────────────────────────────────────
    db_conn: Optional[dict] = None
    try:
        raw_db = await tracker.get_session_db_connection(session_id)
        if raw_db and raw_db.get("url"):
            db_conn = {
                "kind":  raw_db.get("kind"),
                "label": raw_db.get("label"),
                "url":   _mask_db_url_password(raw_db["url"]),
            }
    except Exception as exc:  # noqa: BLE001
        logger.warning("export: get_session_db_connection failed: %s", exc)

    payload = {
        "openteddy_export_version": 1,
        "exported_at": datetime.utcnow().isoformat() + "Z",
        "openteddy_version": OPENTEDDY_VERSION,
        "session": session,
        "tasks": tasks_raw,
        "memory": session_mem,
        "db_connection": db_conn,
        "counts": {
            "tasks":    len(tasks_raw),
            "subtasks": sum(len(t.get("subtasks") or []) for t in tasks_raw),
            "memory":   len(session_mem),
        },
        "truncation": {
            "tasks":  tasks_truncated,
            "memory": memory_truncated,
        },
    }

    # Stamp a stable, filesystem-safe filename. Title may contain
    # spaces / punctuation / CJK — strip to ASCII + underscore so the
    # browser's Save-As dialog doesn't choke. Length cap keeps things
    # readable; if the title is empty we fall back to "session".
    title = (session.get("title") or "session").strip() or "session"
    safe_title = re.sub(r"[^A-Za-z0-9._-]+", "_", title)[:60].strip("_") or "session"
    date_part = datetime.utcnow().strftime("%Y%m%d-%H%M%S")
    filename = f"openteddy-{safe_title}-{date_part}.json"

    body = json.dumps(
        payload, ensure_ascii=False, indent=2, default=str,
    )
    return Response(
        content=body,
        media_type="application/json; charset=utf-8",
        headers={
            "Content-Disposition": f'attachment; filename="{filename}"',
            # Prevent intermediate caches (CDN, browser) from holding on
            # to a stale export if the same session is re-exported a
            # minute later. Session content changes on every task.
            "Cache-Control": "no-store",
        },
    )


# ── Per-session DB connection (Analytic mode "Connect database" flow) ──────
#
# Three endpoints power the Settings-less, session-scoped database flow:
#
#   GET    /sessions/{id}/db_connect    → does this session have a DB?
#                                         returns {connected, kind, label}
#                                         — NEVER the URL.
#   POST   /sessions/{id}/db_connect    → test + persist a connection.
#                                         body: {kind, url}
#                                         tests with SELECT 1 before saving
#                                         so we never persist a broken URL.
#   DELETE /sessions/{id}/db_connect    → detach. Same effect as setting
#                                         url to empty; useful when the user
#                                         wants to clear a leaked key.
#
# URLs are write-only from the server's perspective — they go in via POST,
# get stored on the session row, get used by db_tool when building the
# session's engine, but never come back out via any API. Diagnostics
# zips redact them.

class DBConnectRequest(BaseModel):
    """Body for POST /sessions/{id}/db_connect.

    kind: one of postgres / mysql / sqlite / mssql / oracle / duckdb.
          Used purely for the UI chip label + (future) driver-specific
          help text. The actual driver is determined by the URL prefix
          SQLAlchemy parses.
    url:  full SQLAlchemy async URL, e.g.
          'postgresql+asyncpg://user:pass@host:5432/dbname'.
          Stored as a secret on the session row.
    """
    kind: str
    url:  str


def _derive_db_label(kind: str, url: str) -> str:
    """Build a friendly chip label from the URL — host + db name,
    minus credentials. Falls back to '<kind> connection' if the URL
    doesn't parse cleanly."""
    try:
        from urllib.parse import urlparse
        # SQLAlchemy URLs have a + in the scheme (e.g. postgresql+asyncpg);
        # urlparse handles them but the scheme captures everything up to ://
        p = urlparse(url)
        host = p.hostname or ""
        # path is "/dbname" — strip the leading slash
        db = (p.path or "").lstrip("/").split("?", 1)[0]
        # Format: "dbname @ host" if both present; just one of them otherwise.
        if host and db:
            return f"{db} @ {host}"
        if db:
            return db
        if host:
            return host
    except Exception:  # noqa: BLE001
        pass
    return f"{kind} connection"


def _db_url_details(url: str) -> dict:
    """Split a stored DB URL into its NON-SECRET parts so the connect
    dialog can show what a session is actually attached to.

    The password is never included — everything else (host, port,
    database, username, or the file path for sqlite/duckdb) is
    connection metadata the UI already half-exposes through the chip
    label, and showing it is what every DB client does. Without this the
    dialog opened blank on a connected session (notably one created from
    an agent), which reads as "nothing is configured".
    """
    out = {"host": "", "port": "", "database": "", "username": "", "file_path": ""}
    if not url:
        return out
    try:
        from urllib.parse import urlparse, unquote
        p = urlparse(url)
        path = (p.path or "").lstrip("/")
        if not p.hostname:
            # File-backed engines (sqlite:///path, duckdb:///path)
            out["file_path"] = "/" + path if path and not path.startswith(":") else path
            return out
        out["host"]     = p.hostname or ""
        out["port"]     = str(p.port) if p.port else ""
        out["username"] = unquote(p.username or "")
        # Oracle carries the service name as ?service_name=foo
        if "service_name=" in (p.query or ""):
            from urllib.parse import parse_qs
            out["database"] = (parse_qs(p.query).get("service_name") or [""])[0]
        else:
            out["database"] = unquote(path.split("?", 1)[0])
    except Exception:  # noqa: BLE001
        pass
    return out


def _merge_stored_password(new_url: str, stored_url: str) -> str:
    """When the user re-submits the connect form without retyping the
    password, splice the stored one back in — but ONLY when the target
    is unmistakably the same connection (same host, port, database and
    username). Anything else means they're pointing at a different DB and
    must supply its own credentials."""
    if not stored_url or not new_url:
        return new_url
    try:
        from urllib.parse import urlparse
        n, s = urlparse(new_url), urlparse(stored_url)
        if n.password:                      # user typed one — respect it
            return new_url
        same = (
            n.hostname == s.hostname and n.port == s.port
            and (n.path or "") == (s.path or "")
            and (n.username or "") == (s.username or "")
        )
        if not same or not s.password:
            return new_url
        # Rebuild netloc with the stored password.
        userinfo = f"{n.username}:{s.password}" if n.username else ""
        hostport = n.hostname + (f":{n.port}" if n.port else "")
        netloc = f"{userinfo}@{hostport}" if userinfo else hostport
        return n._replace(netloc=netloc).geturl()
    except Exception:  # noqa: BLE001
        return new_url


async def _db_smoke_test(url: str) -> Optional[str]:
    """Run SELECT 1 against a candidate DB URL. Returns None on success,
    a user-facing error string on failure. Shared by both the dry-run
    /db_test endpoint and the persist-on-success /db_connect endpoint."""
    try:
        from sqlalchemy.ext.asyncio import create_async_engine
        from sqlalchemy import text
    except ImportError:
        return "sqlalchemy[asyncio] not installed in this build"
    try:
        test_engine = create_async_engine(url, pool_pre_ping=True)
        async with test_engine.connect() as conn:
            await conn.execute(text("SELECT 1"))
        await test_engine.dispose()
    except Exception as exc:  # noqa: BLE001
        return str(exc)
    return None


@app.post("/sessions/{session_id}/db_test")
async def test_session_db_connect(session_id: str, body: DBConnectRequest) -> dict:
    """Dry-run: SELECT 1 against the URL WITHOUT persisting to the
    session row. Used by the modal's [Test connection] button so the
    user can verify their fields are right before committing.

    The session_id in the path is currently unused (no per-session state
    is touched), but we keep it in the URL so the endpoint shape mirrors
    /db_connect — easier for the frontend to swap.
    """
    if not body.kind or not body.url:
        from fastapi import HTTPException
        raise HTTPException(status_code=400, detail="kind and url are required")
    # Blank password + same target as the stored connection → reuse the
    # saved secret, so "Test connection" works after the dialog prefills
    # host/user/db without exposing the password.
    _stored = await tracker.get_session_db_connection(session_id)
    _url = _merge_stored_password(body.url, (_stored or {}).get("url") or "")
    err = await _db_smoke_test(_url)
    if err:
        from fastapi import HTTPException
        raise HTTPException(status_code=400, detail=f"Connection failed: {err}")
    return {
        "ok":    True,
        "kind":  body.kind,
        "label": _derive_db_label(body.kind, _url),
    }


@app.get("/sessions/{session_id}/db_connect")
async def get_session_db_connect(session_id: str) -> dict:
    """Return whether the session has a DB attached. NEVER returns the
    URL — only the kind + label. Used by the iframe to render the
    'connected' chip in the chat header on session-switch."""
    conn = await tracker.get_session_db_connection(session_id)
    if not conn:
        return {"connected": False, "kind": "", "label": "", "details": {}}
    return {
        "connected": True,
        "kind":  conn["kind"],
        "label": conn["label"],
        # Non-secret connection details so the dialog can show WHAT is
        # attached (host / port / db / user). Password is never included.
        "details": _db_url_details(conn.get("url") or ""),
    }


@app.post("/sessions/{session_id}/db_connect")
async def set_session_db_connect(session_id: str, body: DBConnectRequest) -> dict:
    """Attach a DB to the session.

    Tests the connection with a ``SELECT 1`` before persisting so we
    never write a broken URL to the row. On success, kicks off the
    auto-discovery task (server-side hidden task that lists tables +
    describes each + posts a summary back into the chat as the
    assistant's first message of the session) — see fire-and-forget
    below.
    """
    if not body.kind or not body.url:
        from fastapi import HTTPException
        raise HTTPException(status_code=400, detail="kind and url are required")

    # Blank password + same target as the stored connection → reuse the
    # saved secret (the dialog prefills host/user/db but never the
    # password, so re-saving after an edit must not wipe the credential).
    _stored = await tracker.get_session_db_connection(session_id)
    _url = _merge_stored_password(body.url, (_stored or {}).get("url") or "")

    # Smoke-test the connection BEFORE persisting. _db_smoke_test
    # returns None on success or the driver's actual error string —
    # "password authentication failed", "could not translate host
    # name", etc. — so the user can fix their input without guessing.
    err = await _db_smoke_test(_url)
    if err:
        from fastapi import HTTPException
        raise HTTPException(status_code=400, detail=f"Connection failed: {err}")

    label = _derive_db_label(body.kind, _url)
    await tracker.set_session_db_connection(
        session_id, body.kind, _url, label,
    )

    # Fire-and-forget the auto-discovery task. Submitted as a normal
    # task tied to this session so the result streams into chat as an
    # assistant message — the user sees "I see 12 tables…" without
    # having to ask.
    async def _kick_discovery():
        try:
            discovery_goal = (
                "I just attached a database to this session. "
                "Briefly: (1) list every table, (2) describe each table's "
                "purpose in one sentence based on its columns, and (3) "
                "suggest 2-3 useful analyses I could run. Keep it under "
                "200 words. Use db_list_tables + db_describe_table."
            )
            from models import TaskRequest, SessionMode
            disc_req = TaskRequest(
                id=str(uuid.uuid4()),
                goal=discovery_goal,
                context={},
                # Same as the webhook path — value persisted only, no
                # scheduler reads it yet. See config.default_priority.
                priority=config.default_priority,
                session_id=session_id,
                mode=SessionMode.ANALYTIC,
            )
            await orchestrator.run(disc_req)
        except Exception as exc:  # noqa: BLE001
            logger.warning("DB auto-discovery failed for %s: %s", session_id, exc)

    asyncio.create_task(_kick_discovery())

    return {
        "ok":        True,
        "connected": True,
        "kind":      body.kind,
        "label":     label,
    }


@app.delete("/sessions/{session_id}/db_connect")
async def clear_session_db_connect(session_id: str) -> dict:
    """Detach the session's DB. Future tool calls error with the
    "no database attached" message until the user attaches a new
    one. Engine cache stays warm — sqlalchemy connection pools
    are cheap to keep around and there might be other sessions
    pointed at the same URL."""
    await tracker.clear_session_db_connection(session_id)
    return {"ok": True, "connected": False}


@app.get("/skills", response_model=SkillListResponse)
async def list_skills() -> SkillListResponse:
    skills = await skill_factory.list_all_skills()
    return SkillListResponse(skills=skills)


@app.post("/skills/generate")
async def generate_skill(name: str, description: str) -> dict:
    try:
        skill = await skill_factory.generate_skill(name, description)
        return {
            "name":    skill.name,
            "status":  skill.status,
            "message": f"Skill '{name}' generated and saved.",
        }
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=500, detail=str(exc)) from exc


class _SkillRunBody(BaseModel):
    input: dict[str, Any] = {}


@app.post("/skills/{name}/run")
async def run_skill(name: str, body: _SkillRunBody) -> dict:
    """Invoke one skill directly with the given input — no planner, no
    model. This is the Runtime's "call a capability by name" door for
    CLI and external programs; the orchestrator keeps choosing skills on
    its own for natural-language tasks."""
    if not await tracker.get_skill(name):
        raise HTTPException(status_code=404, detail=f"Skill '{name}' not found")
    import time as _time
    t0 = _time.monotonic()
    ok, output = await skill_factory.invoke_skill(
        name, subtask_id=f"direct-{uuid.uuid4().hex[:8]}", input_data=body.input,
    )
    return {"name": name, "success": ok, "output": output,
            "duration_ms": int((_time.monotonic() - t0) * 1000)}


@app.post("/skills/{name}/promote")
async def promote_skill(name: str) -> dict:
    """Manually move a TESTING skill to ACTIVE without waiting for the
    success-count threshold. UI-triggered from the skill dashboard when
    the user has reviewed the code and trusts it."""
    from models import SkillStatus
    ok = await tracker.set_skill_status(name, SkillStatus.ACTIVE)
    if not ok:
        raise HTTPException(status_code=404, detail=f"Skill '{name}' not found")
    return {"name": name, "status": "active", "message": "Promoted to ACTIVE."}


@app.post("/skills/{name}/demote")
async def demote_skill(name: str) -> dict:
    """Move an ACTIVE skill back to TESTING (e.g. you noticed it
    misbehaving and want to gate it again without deleting outright)."""
    from models import SkillStatus
    ok = await tracker.set_skill_status(name, SkillStatus.TESTING)
    if not ok:
        raise HTTPException(status_code=404, detail=f"Skill '{name}' not found")
    return {"name": name, "status": "testing", "message": "Demoted to TESTING."}


@app.delete("/skills/{name}")
async def delete_skill(name: str) -> dict:
    """Remove a skill from both the DB and the on-disk skills/<name>.py
    file. Idempotent — missing file is silently OK so a half-cleaned
    state can still be tidied up via the UI."""
    ok = await tracker.delete_skill(name)
    # Always try to remove the file too — handles cases where the file
    # exists but the DB row doesn't (and vice versa).
    try:
        skill_path = os.path.join(config.skills_dir, f"{name}.py")
        if os.path.isfile(skill_path):
            os.remove(skill_path)
    except Exception as exc:  # noqa: BLE001
        logger.warning("delete_skill: failed to unlink %s.py: %s", name, exc)
    # Evict from in-memory factory cache so the next match attempt
    # doesn't pick up the now-deleted skill.
    try:
        skill_factory._loaded.pop(name, None)  # type: ignore[attr-defined]
    except Exception:  # noqa: BLE001
        pass
    if not ok:
        # Neither DB nor file existed — caller probably already deleted
        # it via the UI in another tab. Don't 404; return a friendly OK.
        return {"name": name, "deleted": False, "message": "Skill was not present."}
    return {"name": name, "deleted": True, "message": "Skill deleted."}


# ── Tool endpoints ────────────────────────────────────────────────────────────

@app.get("/tools")
async def list_tools() -> dict:
    """List all registered tools with their risk level and parameter schemas."""
    return {"tools": tool_registry.list_tools()}


# ── Approval endpoints ────────────────────────────────────────────────────────

@app.get("/approvals")
async def list_approvals() -> dict:
    """Return all pending tool approvals awaiting human review."""
    pending = await approval_store.get_pending()
    return {"approvals": [a.to_dict() for a in pending]}


@app.post("/approvals/{approval_id}/approve")
async def approve_tool(approval_id: str, always: bool = False) -> dict:
    """Approve a pending high-risk tool call. The waiting task will resume.

    always=true is the card's "Always allow": this tool stops asking for
    the rest of the session, decided here on the server so it holds while
    the page is closed or asleep. Other calls of that tool already waiting
    in the same session are approved with it."""
    a = await approval_store.get(approval_id)
    resolved = await approval_store.resolve(approval_id, approved=True)
    if not resolved:
        raise HTTPException(
            status_code=404,
            detail="Approval not found or already resolved.",
        )
    also = 0
    if always and a is not None and a.session_id:
        approval_store.allow_always(a.session_id, a.tool_name)
        for other in await approval_store.get_pending():
            if other.session_id == a.session_id and other.tool_name == a.tool_name:
                if await approval_store.resolve(other.id, approved=True):
                    also += 1
    return {"status": "approved", "approval_id": approval_id, "also_approved": also}


@app.post("/approvals/{approval_id}/reject")
async def reject_tool(approval_id: str) -> dict:
    """Reject a pending high-risk tool call. The agent will receive an error and try an alternative."""
    resolved = await approval_store.resolve(approval_id, approved=False)
    if not resolved:
        raise HTTPException(
            status_code=404,
            detail="Approval not found or already resolved.",
        )
    return {"status": "rejected", "approval_id": approval_id}


# ── Memory endpoints ──────────────────────────────────────────────────────────

@app.get("/memory")
async def list_memory(
    page:      int = Query(default=1,  ge=1),
    page_size: int = Query(default=20, ge=1, le=100),
) -> dict:
    """Paginated list of long-term memories."""
    return await memory_manager.list_memories(page=page, page_size=page_size)


@app.delete("/memory/{memory_id}")
async def delete_memory(memory_id: str) -> dict:
    """Delete a single memory entry by ID."""
    success = await memory_manager.delete_memory(memory_id)
    if not success:
        raise HTTPException(
            status_code=404,
            detail="Memory not found or could not be deleted.",
        )
    return {"status": "deleted", "id": memory_id}


@app.delete("/memory")
async def clear_memory() -> dict:
    """Delete ALL memories. This action is irreversible."""
    deleted = await memory_manager.clear_all()
    return {"status": "cleared", "deleted_count": deleted}


# ── Usage endpoints ───────────────────────────────────────────────────────────

@app.get("/usage")
async def get_usage(
    page:          int           = Query(default=1,    ge=1),
    page_size:     int           = Query(default=20,   ge=1, le=100),
    provider:      Optional[str] = Query(default=None),
    date_from:     Optional[str] = Query(default=None, description="YYYY-MM-DD"),
    date_to:       Optional[str] = Query(default=None, description="YYYY-MM-DD"),
) -> dict:
    """Paginated API usage records with optional filters."""
    return await tracker.get_usage_paginated(
        page=page,
        page_size=page_size,
        provider_filter=provider,
        date_from=date_from,
        date_to=date_to,
    )


@app.get("/usage/summary")
async def get_usage_summary() -> dict:
    """Aggregated usage statistics (totals, cost by model, cost by day)."""
    return await tracker.get_usage_summary()


@app.get("/admin/perf")
async def get_perf_stats(days: int = 30, slowest_n: int = 10) -> dict:
    """Per-mode time-to-result aggregates for the Performance card in
    the Usage tab.

    Window defaults to 30 days, slowest list defaults to 10. The user
    can pass ``?days=7`` to scope to a quicker recency window when
    benchmarking a specific change. Capped at 365 days + 100 slowest
    to keep one accidental URL from triggering a megabyte response.
    """
    days      = max(1, min(int(days),      365))
    slowest_n = max(1, min(int(slowest_n), 100))
    return await tracker.get_perf_stats(days=days, slowest_n=slowest_n)


# ── Settings endpoints ────────────────────────────────────────────────────────

@app.get("/settings")
async def get_settings() -> dict:
    """Return all settings values, metadata, and current config snapshot."""
    try:
        values = await settings_store.get_all()
        result = {}
        for key, meta in SETTINGS_META.items():
            result[key] = {
                **meta,
                "value": values.get(key, ""),
            }
        return {"success": True, "data": result, "error": None}
    except Exception as exc:  # noqa: BLE001
        logger.error("GET /settings error: %s", exc)
        return {"success": False, "data": None, "error": str(exc)}


# ── Fleet operator endpoints ──────────────────────────────────────────────────
# Only meaningful on a node running as the fleet orchestrator. On a
# single-machine install (role=none) get_orchestrator() returns None and
# these return a clear 409 instead of pretending to be a fleet.


@app.get("/fleet")
async def fleet_console() -> FileResponse:
    """Serve the fleet control console (static/fleet.html). Works on any
    node — on a non-orchestrator it just shows 'fleet not enabled' since
    /fleet/nodes returns fleet_enabled:false there."""
    path = os.path.join(_static_dir, "fleet.html")
    if not os.path.isfile(path):
        from fastapi import HTTPException
        raise HTTPException(status_code=404, detail="fleet console not found")
    return FileResponse(path, media_type="text/html")


@app.get("/fleet/nodes")
async def fleet_nodes() -> dict:
    """List nodes known to this orchestrator + their online/role/load."""
    try:
        from fleet.orchestrator import get_orchestrator
    except Exception:  # noqa: BLE001
        return {"fleet_enabled": False, "nodes": []}
    orch = get_orchestrator()
    if orch is None:
        return {"fleet_enabled": False, "nodes": []}
    return {"fleet_enabled": True, "nodes": orch.registry()}


@app.get("/fleet/alerts")
async def fleet_alerts(limit: int = 50) -> dict:
    """Recent proactive alerts pushed by workers' watcher loops, newest
    first. Returns fleet_enabled:false on a non-orchestrator node."""
    try:
        from fleet.orchestrator import get_orchestrator
    except Exception:  # noqa: BLE001
        return {"fleet_enabled": False, "alerts": []}
    orch = get_orchestrator()
    if orch is None:
        return {"fleet_enabled": False, "alerts": []}
    return {"fleet_enabled": True, "alerts": orch.alerts(limit=limit)}


@app.post("/fleet/dispatch")
async def fleet_dispatch(body: dict) -> dict:
    """Dispatch a goal to a specific worker node and await its result.

    Body: {"node_id": "...", "goal": "...", "mode": "code", "timeout_s": 600}
    """
    try:
        from fleet.orchestrator import get_orchestrator
    except Exception:  # noqa: BLE001
        from fastapi import HTTPException
        raise HTTPException(status_code=409, detail="fleet not enabled on this node")
    orch = get_orchestrator()
    if orch is None:
        from fastapi import HTTPException
        raise HTTPException(status_code=409,
                            detail="this node is not a fleet orchestrator")
    node_id = (body.get("node_id") or "").strip()
    goal = (body.get("goal") or "").strip()
    if not goal:
        from fastapi import HTTPException
        raise HTTPException(status_code=400, detail="goal is required")

    # Auto-select a node when the operator didn't pick one (node_id empty
    # or the literal "auto"). Prefers an idle worker; falls back to the
    # least-loaded online worker so the goal queues rather than failing.
    auto_selected = False
    if not node_id or node_id.lower() == "auto":
        node_id = orch.pick_node(role=(body.get("role") or None)) or ""
        auto_selected = True
        if not node_id:
            return {"success": False, "result": None,
                    "error": "no online worker available to take the task"}
    try:
        result = await orch.dispatch(
            node_id, goal,
            mode=body.get("mode", "code"),
            context=body.get("context") or {},
            timeout_s=float(body.get("timeout_s", 600)),
        )
        # Echo which node actually ran it (matters for the auto path so
        # the UI can show "→ dgx-02 picked it up").
        return {"success": True, "result": result,
                "dispatched_to": node_id, "auto_selected": auto_selected,
                "error": None}
    except (ValueError, TimeoutError) as exc:
        return {"success": False, "result": None,
                "dispatched_to": node_id, "auto_selected": auto_selected,
                "error": str(exc)}


@app.get("/printers")
async def list_printers_endpoint() -> dict:
    """Printers this machine can print to, the default, and its status
    (state, toner, warnings) — for Settings → Printer."""
    import printing
    try:
        printers = await asyncio.to_thread(printing.list_printers)
    except printing.PrintError as exc:
        return {"success": False, "printers": [], "default": "", "status": None, "error": str(exc)}
    try:
        default = await asyncio.to_thread(printing.default_printer)
    except printing.PrintError as exc:
        return {"success": True, "printers": printers, "default": "", "status": None, "error": str(exc)}
    status = None
    try:
        status = await asyncio.wait_for(asyncio.to_thread(printing.printer_status, default), 10)
        status["warnings"] = printing.status_warnings(status, zh=True)
    except Exception as exc:  # noqa: BLE001
        logger.info("printer status for %s failed: %s", default, exc)
    return {"success": True, "printers": printers, "default": default, "status": status, "error": None}


class _NotifyBody(BaseModel):
    text: str


@app.post("/notify")
async def notify_endpoint(body: _NotifyBody) -> dict:
    """Send the owner a Telegram message (Settings → Telegram Default Chat
    ID) — used by the MCP server's notify_me so Claude Code can say
    "deploy done" to a phone."""
    chat = (getattr(config, "telegram_default_chat_id", "") or "").strip()
    if not chat or not (getattr(config, "telegram_bot_token", "") or "").strip():
        return {"success": False, "error": "Telegram isn't set up: Settings → Telegram bot token and Default Chat ID."}
    from telegram_bridge import _send_rich
    await _send_rich(chat, body.text[:8000])
    return {"success": True, "error": None}


@app.get("/claude-code/jobs")
async def claude_code_jobs_endpoint() -> dict:
    """Claude Code jobs started from OpenTeddy (running / done / failed)."""
    import claude_code
    return {"jobs": claude_code.jobs(20), "binary": claude_code.find_binary()}


@app.get("/review")
async def self_review_endpoint(days: int = 7) -> dict:
    """每週自我體檢: what went wrong in the last `days` days, from the
    task records — repeats, give-ups, hijacking skills, failures,
    schedules, compute time, environment. No model call."""
    import self_review
    rep = await self_review.build_report(tracker, days=days)
    return {"success": True, "days": rep["days"], "text": rep["text"], "findings": rep["findings"]}


@app.get("/personal/status")
async def personal_status_endpoint() -> dict:
    """Settings → Google → Test: is the OAuth client set, and how many
    people linked their account (a count — no names, no data)."""
    import google_personal as G
    return {"success": True, **(await G.status()), "error": None}


@app.get("/reminders")
async def reminders_endpoint() -> dict:
    """Pending one-shot reminders."""
    import reminders as R
    rows = await R.pending()
    return {"success": True, "reminders": [
        {"id": r["id"], "fire_at": r["fire_at_local"].isoformat(), "text": r["text"], "via": r["via"],
         "session_id": r["session_id"]} for r in rows]}


@app.get("/briefing")
async def briefing_endpoint() -> dict:
    """The morning briefing, as it would be sent now (no conversation's
    reminders: those belong to whoever set them)."""
    import briefing
    return {"success": True, "text": await briefing.morning_briefing()}


@app.get("/home/status")
async def home_status_endpoint() -> dict:
    """Home Assistant connection check for Settings → Home Assistant:
    reachable, version, how many devices, which speaker is 小愛."""
    import home_assistant as HA
    try:
        return {"success": True, **(await HA.status()), "error": None}
    except HA.HAError as exc:
        return {"success": False, "configured": HA.configured(), "reachable": False, "error": str(exc)}


@app.post("/settings")
async def update_settings(body: dict) -> dict:
    """Persist new setting values and hot-reload config — no restart needed."""
    try:
        # Validate keys
        unknown = [k for k in body if k not in SETTINGS_META]
        if unknown:
            return {
                "success": False,
                "data": None,
                "error": f"Unknown setting keys: {unknown}",
            }

        await settings_store.update_many({k: str(v) for k, v in body.items()})
        await config.reload_from_store(settings_store)

        # Return fresh values
        values = await settings_store.get_all()
        result = {}
        for key, meta in SETTINGS_META.items():
            result[key] = {**meta, "value": values.get(key, "")}

        logger.info("Settings updated: %s", list(body.keys()))
        return {"success": True, "data": result, "error": None}
    except Exception as exc:  # noqa: BLE001
        logger.error("POST /settings error: %s", exc)
        return {"success": False, "data": None, "error": str(exc)}


# ── Ollama management endpoints ───────────────────────────────────────────────

def _ollama_url() -> str:
    """Use the currently configured Ollama base URL."""
    return config.gemma_base_url.rstrip("/")


class _CloudModelsBody(BaseModel):
    provider: str
    api_key: Optional[str] = None     # an unsaved key typed in the form
    refresh: bool = False


@app.post("/settings/cloud/models")
async def cloud_models(body: _CloudModelsBody) -> dict:
    """Live model list for a cloud provider (see cloud_models.py). Uses
    the key typed in the form when given, else the stored one. Falls back
    to a short built-in list — never blocks the field, which stays free
    text."""
    import cloud_models as _cm
    return await _cm.list_models(body.provider, refresh=body.refresh, api_key=body.api_key)


@app.get("/settings/ollama/status")
async def ollama_status() -> dict:
    """Ping Ollama to check whether it is reachable."""
    import httpx as _httpx

    url = _ollama_url()
    try:
        async with _httpx.AsyncClient(timeout=5) as client:
            resp = await client.get(f"{url}/api/tags")
            online = resp.status_code == 200
    except Exception:  # noqa: BLE001
        online = False

    return {"success": True, "data": {"online": online, "url": url}, "error": None}


@app.get("/settings/engines")
async def settings_engines() -> dict:
    """Where each model role's calls really go (Ollama, vLLM, the cloud,
    the voice service) and whether that is up — engines.py."""
    import engines
    return await engines.snapshot()


# ── Settings → vLLM: the executor on vLLM, or back on Ollama (vllm_setup.py) ──
# Only the executor moves: it gets a route of its own in vllm_models, so the
# planner, vision and embeddings stay on Ollama. local_engine is left alone
# (set to vllm it would send every model without a route to vLLM as well).
# vllm_managed (JSON) remembers what to give back: the executor model it had,
# and a route the new one replaced.

def _vllm_state() -> dict:
    try:
        d = json.loads(getattr(config, "vllm_managed", "") or "{}")
    except ValueError:
        return {}
    return d if isinstance(d, dict) else {}


def _vllm_routes_text(routes: dict) -> str:
    return ", ".join(f"{m}={u}" for m, u in routes.items())


async def _vllm_save(updates: dict) -> None:
    await settings_store.update_many(updates)
    await config.reload_from_store(settings_store)


async def _vllm_served(url: str) -> list:
    """The models a vLLM server at `url` serves ([] when it doesn't answer)."""
    try:
        async with httpx.AsyncClient(timeout=3.0) as c:
            r = await c.get(f"{url.rstrip('/')}/v1/models")
            if r.status_code == 200:
                return [m.get("id") for m in (r.json().get("data") or []) if m.get("id")]
    except Exception:  # noqa: BLE001
        pass
    return []


async def _ollama_loaded_gb(model: str) -> float:
    """The memory Ollama holds for `model` now; 0 when it isn't loaded."""
    try:
        async with httpx.AsyncClient(timeout=3.0) as c:
            r = await c.get(f"{config.qwen_base_url.rstrip('/')}/api/ps")
            for m in (r.json().get("models") or []):
                if model in (m.get("name"), m.get("model")):
                    return float(m.get("size") or 0) / 1e9
    except Exception:  # noqa: BLE001
        pass
    return 0.0


async def _ollama_models() -> set:
    """The models Ollama has ("name" and "name:latest" both); empty when it
    doesn't answer."""
    try:
        async with httpx.AsyncClient(timeout=3.0) as c:
            r = await c.get(f"{config.qwen_base_url.rstrip('/')}/api/tags")
            names = {m.get("name") or m.get("model") for m in (r.json().get("models") or [])}
    except Exception:  # noqa: BLE001
        return set()
    names.discard(None)
    return names | {n[:-7] for n in names if n.endswith(":latest")}


def _executor_on_ollama() -> str:
    """The executor model when Ollama serves it and nothing else uses it."""
    import local_engine
    model = (config.qwen_model or "").strip()
    if not model or local_engine.is_vllm(model) or model in {config.gemma_model, config.vision_model}:
        return ""
    return model


async def _vllm_free_executor() -> float:
    """Before vLLM loads: Ollama lets go of the executor model, whose memory
    is what vLLM needs. Returns the GB given back."""
    model = _executor_on_ollama()
    gb = await _ollama_loaded_gb(model) if model else 0.0
    if gb <= 0:
        return 0.0
    try:
        async with httpx.AsyncClient(timeout=30.0) as c:
            await c.post(f"{config.qwen_base_url.rstrip('/')}/api/generate", json={"model": model, "keep_alive": 0})
    except Exception:  # noqa: BLE001
        return 0.0
    return gb


async def _vllm_point_executor(model: str, url: str) -> None:
    """The executor now runs `model` on the vLLM server at `url`."""
    import local_engine
    state = _vllm_state()
    routes = local_engine.vllm_routes()
    prev = config.qwen_model
    if state.get("on") and prev == state.get("model"):
        # Already on vLLM through here: what goes back later stays what it was.
        prev = state.get("prev_executor") or prev
        if routes.get(state["model"]) == state.get("url"):
            routes.pop(state["model"], None)
            if state.get("replaced_route"):
                routes[state["model"]] = state["replaced_route"]
    replaced = routes.get(model, "")
    routes[model] = url
    await _vllm_save({
        "vllm_models": _vllm_routes_text(routes),
        "executor_model": model,
        "vllm_managed": json.dumps({"on": True, "model": model, "url": url, "prev_executor": prev,
                                    "replaced_route": "" if replaced == url else replaced}, ensure_ascii=False),
    })
    logger.info("vLLM: executor %s → %s at %s", prev, model, url)


@app.get("/vllm/status")
async def vllm_status() -> dict:
    """Is the executor on vLLM, and what 下載並啟用 would do on this
    machine for each model (vllm_setup.CHOICES), and how far it is."""
    import local_engine
    import vllm_setup as V
    state = _vllm_state()
    executor = config.qwen_model
    url = local_engine.vllm_routes().get(executor) or (
        config.vllm_base_url if local_engine.active_engine() == "vllm" else "")
    on = bool(url)
    out: dict = {
        "on": on, "url": url, "managed": on and url == V.URL, "executor": executor,
        "prev_executor": (state.get("prev_executor") or "") if state.get("on") else "",
        "last_model": state.get("model") or "", "ready": False,
    }
    if on:
        out["ready"] = executor in await _vllm_served(url)
    reclaim = 0.0 if on else (await _ollama_loaded_gb(_executor_on_ollama()) if _executor_on_ollama() else 0.0)
    out["setup"] = {**await V.check(reclaim_gb=reclaim), "job": V.job()}
    return out


class _VllmSetupBody(BaseModel):
    model: str = "inkling-2-mini"


@app.post("/vllm/setup")
async def vllm_setup_start(body: _VllmSetupBody) -> dict:
    """下載並啟用: start vLLM with one of vllm_setup.CHOICES on this
    machine (pulling and downloading what's missing), then run the executor
    on it. In the background; GET /vllm/status shows how far it is. Only
    ever started by the person pressing it."""
    import vllm_setup as V
    if body.model not in V.CHOICES:
        raise HTTPException(status_code=400, detail=f"unknown model: {body.model}")

    async def on_ready(choice) -> None:
        await _vllm_point_executor(choice.id, V.URL)
    return {"job": V.begin(body.model, on_ready, before=_vllm_free_executor)}


class _VllmUseBody(BaseModel):
    url: str


@app.post("/vllm/use")
async def vllm_use(body: _VllmUseBody) -> dict:
    """Run the executor on a vLLM server that already runs (another
    machine, or one started by hand): the model it serves."""
    import vllm_setup as V
    url = (body.url or "").strip().rstrip("/")
    if not re.match(r"^https?://[^\s/]+", url):
        raise HTTPException(status_code=400, detail="the address must start with http:// or https://")
    if V.running():
        return {"ok": False, "error": "vLLM is being set up on this machine; wait until it finishes"}
    served = await _vllm_served(url)
    if not served:
        return {"ok": False, "error": f"no vLLM server answers at {url}"}
    state = _vllm_state()
    if url != V.URL and state.get("on") and state.get("url") == V.URL:
        await V.stop()                    # this machine's own one: its memory back
    await _vllm_point_executor(served[0], url)
    return {"ok": True, "model": served[0]}


@app.post("/vllm/off")
async def vllm_off() -> dict:
    """Back to Ollama: the executor gets the model it had before vLLM, and
    this machine's vLLM container stops (memory back; image and weights stay,
    so switching again is a start, not a download). A vLLM server this
    machine doesn't run for it is only no longer used, never stopped."""
    import local_engine
    import vllm_setup as V
    state = _vllm_state()
    routes = local_engine.vllm_routes()
    executor = config.qwen_model
    updates: dict = {}
    stopped = False
    if state.get("on"):
        if routes.get(state.get("model")) == state.get("url"):
            routes.pop(state["model"], None)
            if state.get("replaced_route"):
                routes[state["model"]] = state["replaced_route"]
        if state.get("prev_executor") and executor == state.get("model"):
            updates["executor_model"] = state["prev_executor"]
        updates["vllm_managed"] = json.dumps({**state, "on": False}, ensure_ascii=False)
    else:
        routes.pop(executor, None)        # set by hand: just stop using it
    routes = {m: u for m, u in routes.items() if u != V.URL}
    updates["vllm_models"] = _vllm_routes_text(routes)
    if local_engine.active_engine() == "vllm":
        updates["local_engine"] = "ollama"
    # The executor must be a model Ollama has. A vLLM set up by hand left no
    # record of the one before; then the planner's model stands in, and
    # Settings says so.
    after = updates.get("executor_model", executor)
    fallback = False
    if after not in routes:
        have = await _ollama_models()
        if have and after not in have and config.gemma_model in have:
            updates["executor_model"], fallback = config.gemma_model, True
    if state.get("url") == V.URL or V.running():
        stopped = await V.stop()
    else:
        status, _ = await V.container()
        if status == "running" and not any(u == V.URL for u in routes.values()):
            stopped = await V.stop()
    await _vllm_save(updates)
    logger.info("vLLM off: executor %s → %s (container stopped: %s)", executor, config.qwen_model, stopped)
    return {"ok": True, "stopped": stopped, "executor": config.qwen_model, "fallback": fallback}


# ── Scheduled tasks (cron-driven recurring runs) ──────────────────────────────
# See scheduler.py for the runtime; these are just the thin HTTP wrappers
# around the public surface. Request / response shapes are deliberately
# flat dicts (not Pydantic models) so curl-based usage stays trivial — the
# UI work is a v2 concern.

class _VoiceAskBody(BaseModel):
    question: str
    session_id: Optional[str] = None
    hours: int = 24
    # Optional override so a client can compare small models for latency
    # without touching config.
    model: Optional[str] = None


class _DecisionOutcomeBody(BaseModel):
    outcome: str


@app.get("/decisions/stats")
async def decisions_stats(hours: int = 168) -> dict:
    """Evidence for promoting a decision kind from shadow to active:
    per-kind volume, provider mix, Laya agreement with the real verdict,
    how often it was confident, latencies. See decide.py."""
    import decide as _decide
    stats = await tracker.decision_stats(hours=hours)
    stats["engine"] = _decide.provider_status()
    return stats


class _DecisionProbeBody(BaseModel):
    state: str
    instructions: str
    dtype: str = "noul"                 # noul | choice
    criteria: Optional[dict] = None     # for choice: {label: description}
    kind: str = "probe.adhoc"


@app.post("/decisions/probe")
async def decisions_probe(body: _DecisionProbeBody) -> dict:
    """Ask Laya directly, without deciding anything — an operator's way to
    see what the decision model would say about their own data, and a
    latency check inside the running process. Logged like any probe."""
    import decide as _decide
    if body.dtype == "choice":
        if not body.criteria:
            raise HTTPException(status_code=400, detail="choice needs criteria {label: description}")
        p = await _decide.probe_choice(body.kind, body.state, body.instructions, body.criteria)
    else:
        p = await _decide.probe_yes_no(body.kind, body.state, body.instructions)
    return {"kind": p.kind, "dtype": p.dtype, "answer": p.answer, "confidence": p.confidence,
            "raw_confidence": p.raw_confidence, "probabilities": p.probabilities,
            "latency_ms": p.latency_ms, "model": p.model, "input_tokens": p.input_tokens,
            "error": p.error or None, "mode": p.mode, "engine": _decide.provider_status()["status"]}


@app.post("/decisions/{decision_id}/outcome")
async def decision_outcome(decision_id: str, body: _DecisionOutcomeBody) -> dict:
    """Attach ground truth to a logged decision (e.g. the owner marked an
    alert as noise, a judge verdict was overturned). This is the label
    set a kind is fine-tuned on."""
    ok = await tracker.record_decision_outcome(decision_id, body.outcome.strip()[:64])
    if not ok:
        raise HTTPException(status_code=404, detail="decision not found")
    return {"id": decision_id, "outcome": body.outcome}


@app.get("/voice/status")
async def voice_status(setup: bool = False) -> dict:
    """Is the 🎙 voice mode usable: turned on, the voice service set and
    answering. When it isn't (or ?setup=1), also what 下載並啟用 would do on
    this machine and how far a running install is (voice_setup.py)."""
    import voice_bridge
    import voice_setup
    url = (getattr(config, "voice_service_url", "") or "").strip()
    out: dict = {"enabled": voice_bridge.enabled(), "configured": bool(url), "url": url,
                 "managed": voice_setup.managed(url), "ok": False}
    if url:
        try:
            h = await voice_bridge.health(timeout=3.0)
            out.update(ok=bool(h.get("ok")), stage=h.get("stage") or ("ready" if h.get("ok") else ""),
                       asr=h.get("asr"), tts=h.get("tts"), voices=h.get("voices") or [], device=h.get("device"))
        except Exception as exc:  # noqa: BLE001
            out["error"] = f"{type(exc).__name__}: {exc}"
    if setup or not (out["enabled"] and out["ok"]) or voice_setup.running():
        out["setup"] = {**await voice_setup.check(), "job": voice_setup.job()}
    return out


async def _voice_turn_on(url: str) -> None:
    await settings_store.update_many({"voice_enabled": "true", "voice_service_url": url})
    await config.reload_from_store(settings_store)


@app.post("/voice/setup")
async def voice_setup_start() -> dict:
    """下載並啟用: build and start the voice service on this machine, then
    turn voice mode on. Runs in the background — GET /voice/status?setup=1
    shows how far it is. Only ever started by the person pressing it."""
    import voice_setup
    return {"job": voice_setup.begin(_voice_turn_on)}


class _VoiceEnableBody(BaseModel):
    url: Optional[str] = None      # a voice service elsewhere; empty = the one already set


@app.post("/voice/enable")
async def voice_enable(body: _VoiceEnableBody) -> dict:
    """Turn voice mode on with a voice service that is already running
    (another machine, or this one's, started before)."""
    import voice_bridge
    if body.url is not None:
        url = body.url.strip().rstrip("/")
        if url and not re.match(r"^https?://[^\s/]+", url):
            raise HTTPException(status_code=400, detail="voice service address must start with http:// or https://")
        await settings_store.update_many({"voice_service_url": url})
        await config.reload_from_store(settings_store)
    if not voice_bridge.configured():
        return {"ok": False, "error": "no voice service address"}
    try:
        h = await voice_bridge.health(timeout=5.0)
    except Exception as exc:  # noqa: BLE001
        return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
    if not h.get("ok"):
        return {"ok": False, "error": f"the voice service is not ready yet ({h.get('stage') or 'starting'})"}
    await settings_store.update_many({"voice_enabled": "true"})
    await config.reload_from_store(settings_store)
    return {"ok": True}


@app.post("/voice/disable")
async def voice_disable() -> dict:
    """Turn voice mode off. The voice service this machine runs for it is
    stopped too — its GPU memory back; the models stay for next time."""
    import voice_setup
    await settings_store.update_many({"voice_enabled": "false"})
    await config.reload_from_store(settings_store)
    stopped = False
    if voice_setup.managed(getattr(config, "voice_service_url", "") or "") or voice_setup.running():
        stopped = await voice_setup.stop()
    return {"ok": True, "stopped": stopped}


# ── Settings → 🎙 the voices: pick one, hear it, add one from a recording ──

MAX_VOICE_UPLOAD = 4 * 1024 * 1024        # the page sends ≤ 15 s of 24 kHz WAV (~0.7 MB)
VOICE_PREVIEW_TEXT = "你好，我是 OpenTeddy。很高興認識你，有什麼我可以幫忙的嗎？"


async def _voice_library_view() -> dict:
    import voice_bridge
    if not voice_bridge.configured():
        raise HTTPException(status_code=400, detail="no voice service address")
    try:
        lib = await voice_bridge.library()
    except voice_bridge.ServiceError as exc:
        raise HTTPException(status_code=exc.status, detail=str(exc))
    names = [str(v) for v in lib.get("voices") or []]
    details = lib.get("details")
    return {"voices": details if isinstance(details, list) else [{"name": n, "builtin": True} for n in names],
            "selected": getattr(config, "voice_name", "") or "",
            "default": voice_bridge.default_voice(names),
            "can_add": isinstance(details, list)}      # a voice service from before can't add voices


@app.get("/voice/voices")
async def voice_voices() -> dict:
    """The voice service's voices; `selected` is Settings' choice (empty:
    `default`, the first one, speaks)."""
    return await _voice_library_view()


@app.post("/voice/voices")
async def voice_add(name: str = Form(...), text: str = Form(...), consent: str = Form(""),
                    file: UploadFile = File(...)) -> dict:
    """A new voice from a recording: the page cuts it to a few seconds of
    speech and sends it as a WAV, with what is said in it. Only with the
    person's word that the voice is theirs or theirs to use."""
    import voice_bridge
    if consent.strip().lower() not in {"1", "true", "yes", "on"}:
        raise HTTPException(status_code=400, detail="consent: confirm the voice is yours, or that you may use it")
    data = await file.read(MAX_VOICE_UPLOAD + 1)
    if len(data) > MAX_VOICE_UPLOAD:
        raise HTTPException(status_code=413, detail="the recording is too large")
    before = await _voice_library_view()
    try:
        await voice_bridge.add_voice(name.strip(), text, data)
    except voice_bridge.ServiceError as exc:
        raise HTTPException(status_code=exc.status, detail=str(exc))
    # With no voice chosen, the first one speaks; a new one whose name sorts
    # first would take over every call. The voice that spoke until now stays.
    if not before["selected"] and before["default"]:
        await settings_store.update_many({"voice_name": before["default"]})
        await config.reload_from_store(settings_store)
    return await _voice_library_view()


@app.delete("/voice/voices/{name}")
async def voice_remove(name: str) -> dict:
    import voice_bridge
    if not voice_bridge.configured():
        raise HTTPException(status_code=400, detail="no voice service address")
    try:
        await voice_bridge.remove_voice(name)
    except voice_bridge.ServiceError as exc:
        raise HTTPException(status_code=exc.status, detail=str(exc))
    if (getattr(config, "voice_name", "") or "") == name:
        await settings_store.update_many({"voice_name": ""})
        await config.reload_from_store(settings_store)
    return await _voice_library_view()


@app.post("/voice/transcribe")
async def voice_transcribe(request: Request) -> dict:
    """The words in a recording (a WAV) — Settings fills in what a new voice says."""
    import voice_bridge
    body = await request.body()
    if not body:
        raise HTTPException(status_code=400, detail="no recording")
    if len(body) > MAX_VOICE_UPLOAD:
        raise HTTPException(status_code=413, detail="the recording is too large")
    if not voice_bridge.configured():
        raise HTTPException(status_code=400, detail="no voice service address")
    try:
        heard = await voice_bridge.transcribe_wav(body)
    except voice_bridge.ServiceError as exc:
        raise HTTPException(status_code=exc.status, detail=str(exc))
    return {"text": heard.get("text") or "", "language": heard.get("language") or "",
            "speech": heard.get("speech", True) is not False}


class _VoicePreviewBody(BaseModel):
    voice: str
    text: Optional[str] = None


@app.post("/voice/preview")
async def voice_preview(body: _VoicePreviewBody) -> Response:
    """A sentence in one voice, as a WAV, for Settings' ▶."""
    import voice_bridge
    if not voice_bridge.configured():
        raise HTTPException(status_code=400, detail="no voice service address")
    try:
        h = await voice_bridge.health()
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=502, detail=f"the voice service didn't answer: {exc}")
    if body.voice not in (h.get("voices") or []):
        raise HTTPException(status_code=404, detail=f"no voice named {body.voice}")
    text = " ".join((body.text or "").split())[:200] or VOICE_PREVIEW_TEXT
    rate = int(h.get("tts_sample_rate") or 24000)
    try:
        async with httpx.AsyncClient(timeout=httpx.Timeout(60.0, connect=5.0)) as c:
            pcm = b"".join([chunk async for chunk in voice_bridge.speak(text, c, voice=body.voice)])
    except httpx.HTTPError as exc:
        raise HTTPException(status_code=502, detail=f"the voice service didn't answer: {exc}")
    return Response(voice_bridge.wav(pcm, rate), media_type="audio/wav")


@app.websocket("/voice/ws")
async def voice_ws(ws: WebSocket) -> None:
    """The 🎙 voice mode's conversation (voice_bridge.py): utterances in,
    spoken answers out, through the same task path as POST /tasks."""
    import urllib.parse
    import voice_bridge
    # A WebSocket isn't held back by CORS: only OpenTeddy's own page (or a
    # client that sends no Origin, like the CLI) may talk through it. Behind
    # a proxy (a Cloudflare tunnel to an https domain) the page's address is
    # the forwarded host.
    origin = ws.headers.get("origin", "")
    hosts = {ws.headers.get("host", "").lower()} | {
        h.strip().lower() for h in ws.headers.get("x-forwarded-host", "").split(",") if h.strip()}
    if origin and urllib.parse.urlsplit(origin).netloc.lower() not in hosts:
        await ws.close(code=4403)
        return
    await ws.accept()
    await voice_bridge.Conversation(ws, start_task=_start_task, await_task=_await_task).run()
    try:
        await ws.close()
    except Exception:  # noqa: BLE001
        pass


@app.post("/voice/ask")
async def voice_ask(body: _VoiceAskBody) -> dict:
    """Voice fast path: one spoken question → one SPOKEN answer, fast.

    Routes to the cheapest lane that can answer (template / small model /
    background work) and returns per-lane timings so latency is measured
    rather than assumed. When the answer needs real work, the job is
    dispatched to the orchestrator and `task_id` comes back immediately;
    completion arrives on the normal task WebSocket. See voice_fastpath.py.
    """
    from voice_fastpath import ask as _voice_ask
    try:
        return await _voice_ask(
            body.question, session_id=body.session_id,
            hours=body.hours, model=body.model,
        )
    except Exception as exc:  # noqa: BLE001
        # httpx timeouts stringify to "" — keep the type so the log says
        # what actually happened.
        logger.error("voice_ask failed: %s: %s", type(exc).__name__, exc,
                     exc_info=True)
        raise HTTPException(status_code=502, detail=f"{type(exc).__name__}: {exc}")


class _ScheduleCreateBody(BaseModel):
    session_id: str
    cron: str                   # 5-field crontab: "30 9 * * *"
    goal: str
    max_failures: Optional[int] = 3
    # "Only call me when it matters" — see notify_gate.py. Empty = every run.
    notify_when: str = ""


class _ScheduleUpdateBody(BaseModel):
    cron: Optional[str] = None
    goal: Optional[str] = None
    enabled: Optional[bool] = None
    notify_when: Optional[str] = None


@app.post("/schedules")
async def create_schedule(body: _ScheduleCreateBody) -> dict:
    """Create a new schedule. The bound session keeps its memory,
    workspace, mode, and Telegram chat binding — so a schedule attached
    to a Telegram-bound session pushes results back automatically when
    it fires. Cron parsing is validated synchronously; a bad expression
    returns 400 with a helpful message."""
    try:
        from scheduler import add_schedule as _add
        row = await _add(
            session_id=body.session_id,
            cron=body.cron.strip(),
            goal=body.goal,
            max_failures=int(body.max_failures or 3),
            notify_when=body.notify_when or "",
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    return {"success": True, "data": row, "error": None}


@app.get("/digest")
async def get_digest(hours: int = 24) -> dict:
    """Latest run of every enabled schedule, across all sessions.

    Backs both the "how are things today" question (via the
    read_schedule_digest tool) and any external dashboard. Failed and
    silent jobs come back flagged rather than filtered — a schedule that
    quietly stopped firing is the single most important thing to surface,
    and omitting it would make a broken job look like good news."""
    rows = await tracker.schedule_digest(hours=hours)
    return {
        "success": True,
        "data": {
            "window_hours": hours,
            "total": len(rows),
            "needs_attention": [
                r for r in rows
                if r.get("last_status") == "failure" or r.get("stale")
            ],
            "schedules": rows,
        },
        "error": None,
    }


@app.get("/schedules")
async def list_schedules(session_id: Optional[str] = None) -> dict:
    """List schedules. Filter by session_id if supplied (e.g. the UI
    "schedules for THIS session" view); otherwise returns everything."""
    rows = await tracker.list_scheduled_tasks(session_id=session_id)
    return {"success": True, "data": rows, "error": None}


@app.patch("/schedules/{schedule_id}")
async def update_schedule(schedule_id: str, body: _ScheduleUpdateBody) -> dict:
    """Patch any combination of cron / goal / enabled. Cron changes
    re-register the APScheduler job with the new trigger; enabled flips
    add or remove the job. Returns the updated row."""
    if body.cron is not None:
        # Validate before persisting so we don't leave a half-applied
        # state where SQLite has the new cron but APScheduler doesn't.
        try:
            from scheduler import _validate_cron  # type: ignore[attr-defined]
            _validate_cron(body.cron.strip())
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    await tracker.update_scheduled_task(
        schedule_id,
        cron=body.cron.strip() if body.cron is not None else None,
        goal=body.goal,
        enabled=body.enabled,
        notify_when=body.notify_when,
    )

    # Re-register / unregister with APScheduler based on the new state.
    from scheduler import _register_job, _unregister_job  # type: ignore[attr-defined]
    from scheduler import set_enabled as _set_enabled
    if body.enabled is not None:
        await _set_enabled(schedule_id, body.enabled)
    elif body.cron is not None:
        # cron changed but enabled wasn't touched — re-register so the
        # APScheduler trigger uses the new cron immediately.
        row = await tracker.get_scheduled_task(schedule_id)
        if row and row.get("enabled"):
            _register_job(row)

    row = await tracker.get_scheduled_task(schedule_id)
    if not row:
        raise HTTPException(status_code=404, detail="Schedule not found")
    return {"success": True, "data": row, "error": None}


@app.delete("/schedules/{schedule_id}")
async def delete_schedule(schedule_id: str) -> dict:
    """Remove a schedule from both SQLite and APScheduler."""
    from scheduler import delete_schedule as _del
    deleted = await _del(schedule_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="Schedule not found")
    return {"success": True, "data": {"id": schedule_id, "deleted": True}, "error": None}


@app.post("/schedules/{schedule_id}/run-now")
async def run_schedule_now(schedule_id: str) -> dict:
    """Trigger a schedule out-of-band. Useful for testing a new
    schedule without waiting until tomorrow morning. The next cron-
    scheduled fire is NOT bumped — APScheduler's queue stays unchanged."""
    from scheduler import run_now as _run_now
    res = await _run_now(schedule_id)
    if res is None:
        raise HTTPException(status_code=404, detail="Schedule not found")
    return {"success": True, "data": {"id": schedule_id, "triggered": True}, "error": None}


@app.get("/admin/telegram/status")
async def telegram_bridge_status() -> dict:
    """Diagnose the Telegram inbound bridge in one round-trip.

    Returns the bridge's current runtime state plus the most-recent
    `chat_id` we silently dropped (because it wasn't on the whitelist) —
    the single most useful piece of info for someone setting up inbound
    for the first time and wondering "why doesn't my message arrive?".

    Typical answers this surfaces:
      - running=False, blocked_reason="inbound disabled in Settings"
        → flip the toggle
      - running=True, last_dropped_chat_id="987654" and your whitelist
        is ["123456"] → your @userinfobot chat_id is "987654", paste it
        into the whitelist
      - running=True, last_dropped_chat_id=null, in_flight_chats=["..."]
        → it's already processing, just wait

    Safe to expose: never returns the bot token (only `token_set: bool`),
    never reveals chats it didn't already receive a message from.
    """
    try:
        from telegram_bridge import status as _bridge_status
        return {"success": True, "data": _bridge_status(), "error": None}
    except Exception as exc:  # noqa: BLE001
        return {"success": False, "data": None, "error": f"status snapshot failed: {exc}"}


@app.post("/settings/telegram/test")
async def telegram_test_ping() -> dict:
    """Send a one-shot 'OpenTeddy is connected' message to the
    configured Telegram default chat. Wired to the Settings → Telegram
    inbound → 'Test ping' button so the user can verify their bot
    token + chat_id are correct without spinning up a full task.

    Returns {success, data: {message_id, sent_to}, error}. On
    misconfiguration (no token, no chat_id, Telegram rejects) returns
    success=False with a clear error string so the UI can surface it
    inline instead of as an opaque red toast."""
    import httpx as _httpx

    token = (getattr(config, "telegram_bot_token", "") or "").strip()
    if not token:
        return {
            "success": False, "data": None,
            "error": "telegram_bot_token is empty — set it above first.",
        }
    chat_id = (getattr(config, "telegram_default_chat_id", "") or "").strip()
    if not chat_id:
        return {
            "success": False, "data": None,
            "error": (
                "telegram_default_chat_id is empty — set it so the bot "
                "knows where to send the ping. Find your chat_id by "
                "sending any message to @userinfobot on Telegram."
            ),
        }

    text = (
        "🐻 OpenTeddy ping — bot token + chat_id are working.\n"
        "If inbound polling is enabled and this chat is whitelisted, "
        "you can now send goals here."
    )
    try:
        async with _httpx.AsyncClient(timeout=10.0) as client:
            resp = await client.post(
                f"https://api.telegram.org/bot{token}/sendMessage",
                json={"chat_id": chat_id, "text": text},
            )
        data = resp.json() if resp.status_code < 500 else {}
    except Exception as exc:  # noqa: BLE001
        return {
            "success": False, "data": None,
            "error": f"network error talking to Telegram: {exc}",
        }

    if resp.status_code == 200 and data.get("ok"):
        message_id = (data.get("result") or {}).get("message_id")
        return {
            "success": True,
            "data": {"message_id": message_id, "sent_to": chat_id},
            "error": None,
        }
    # Translate Telegram's terse description into multi-line, actionable
    # text. The original raw error is preserved at the tail of the
    # message so unknown failure modes still get surfaced verbatim and
    # the user can copy-paste for support without losing detail.
    description = data.get("description") or f"HTTP {resp.status_code}"
    from telegram_bridge import friendly_telegram_error
    return {
        "success": False, "data": None,
        "error": friendly_telegram_error(description),
    }


@app.get("/settings/ollama/models")
async def list_ollama_models() -> dict:
    """Return the list of locally installed Ollama models with size and family info."""
    import httpx as _httpx

    url = _ollama_url()
    try:
        async with _httpx.AsyncClient(timeout=10) as client:
            resp = await client.get(f"{url}/api/tags")
            resp.raise_for_status()
            raw = resp.json()

        models = []
        for m in raw.get("models", []):
            details = m.get("details", {})
            size_bytes = m.get("size", 0)
            size_gb = round(size_bytes / 1_073_741_824, 2) if size_bytes else None
            models.append({
                "name":   m.get("name", ""),
                "size":   size_gb,
                "family": details.get("family", ""),
                "format": details.get("format", ""),
                "modified_at": m.get("modified_at", ""),
            })

        return {"success": True, "data": {"models": models}, "error": None}
    except Exception as exc:  # noqa: BLE001
        logger.warning("Ollama model list error: %s", exc)
        return {"success": False, "data": {"models": []}, "error": str(exc)}


@app.post("/settings/ollama/pull")
async def pull_ollama_model(body: dict) -> dict:
    """Trigger an Ollama model pull; streams progress to WebSocket clients."""
    import asyncio as _asyncio
    import httpx as _httpx
    import json as _json

    model_name: str = (body.get("model") or "").strip()
    if not model_name:
        return {"success": False, "data": None, "error": "model name required"}

    url = _ollama_url()

    async def _stream_pull() -> None:
        try:
            async with _httpx.AsyncClient(timeout=None) as client:
                async with client.stream(
                    "POST",
                    f"{url}/api/pull",
                    json={"name": model_name, "stream": True},
                ) as resp:
                    async for line in resp.aiter_lines():
                        line = line.strip()
                        if not line:
                            continue
                        try:
                            chunk = _json.loads(line)
                        except _json.JSONDecodeError:
                            continue

                        completed = chunk.get("completed", 0) or 0
                        total     = chunk.get("total", 0) or 0
                        pct       = int(completed / total * 100) if total else 0

                        await ws_manager.broadcast({
                            "type":      "pull_progress",
                            "model":     model_name,
                            "status":    chunk.get("status", ""),
                            "completed": completed,
                            "total":     total,
                            "percent":   pct,
                        })

                        if chunk.get("status") == "success":
                            break

            # Signal completion
            await ws_manager.broadcast({
                "type":    "pull_progress",
                "model":   model_name,
                "status":  "success",
                "percent": 100,
            })
        except Exception as exc:  # noqa: BLE001
            logger.error("Ollama pull error for '%s': %s", model_name, exc)
            await ws_manager.broadcast({
                "type":   "pull_progress",
                "model":  model_name,
                "status": "error",
                "error":  str(exc),
            })

    # Fire-and-forget; client tracks progress via WebSocket
    import asyncio as _asyncio
    _asyncio.create_task(_stream_pull())

    return {
        "success": True,
        "data":    {"model": model_name, "message": "Pull started, track via WebSocket"},
        "error":   None,
    }


@app.delete("/settings/ollama/models/{name:path}")
async def delete_ollama_model(name: str) -> dict:
    """Delete a locally installed Ollama model."""
    import httpx as _httpx

    url = _ollama_url()
    try:
        async with _httpx.AsyncClient(timeout=30) as client:
            resp = await client.request(
                "DELETE",
                f"{url}/api/delete",
                json={"name": name},
            )
            if resp.status_code not in (200, 204):
                return {
                    "success": False,
                    "data":    None,
                    "error":   f"Ollama returned {resp.status_code}: {resp.text}",
                }
        return {
            "success": True,
            "data":    {"deleted": name},
            "error":   None,
        }
    except Exception as exc:  # noqa: BLE001
        logger.error("Ollama delete error: %s", exc)
        return {"success": False, "data": None, "error": str(exc)}


# ── API keys (Settings → API 金鑰) and the /v1 API they open ─────────────────
# These three are the web UI's, like every other /settings-ish route: the
# API-only port (OPENTEDDY_API_PORT) serves /v1 and never them.

class _ApiKeyCreate(BaseModel):
    name: str


@app.get("/api-keys")
async def api_keys_list() -> dict:
    import api_keys
    import public_api
    return {"keys": await api_keys.list_keys(), "api_port": public_api.port()}


@app.post("/api-keys")
async def api_keys_create(body: _ApiKeyCreate) -> dict:
    """A new key. The key itself is in this answer and nowhere else, ever."""
    import api_keys
    try:
        row, token = await api_keys.create(body.name)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    logger.info("API key %s (%s) created", row["id"], row["name"])
    return {"key": row, "token": token}


@app.delete("/api-keys/{key_id}")
async def api_keys_revoke(key_id: str) -> dict:
    import api_keys
    if not await api_keys.revoke(key_id):
        raise HTTPException(status_code=404, detail="No such key, or it was already revoked")
    logger.info("API key %s revoked", key_id)
    return {"revoked": key_id}


import public_api  # noqa: E402 — needs the routes above defined

public_api.install(app, start_task=_start_task, await_task=_await_task, tracker=lambda: tracker,
                   approvals=task_approvals, approve=approve_task, reject=reject_task, cancel=cancel_task)


# ── CLI entry point ───────────────────────────────────────────────────────────
if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "main:app",
        host=config.api_host,
        port=config.api_port,
        reload=True,
        log_level="info",
    )
