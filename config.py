"""
OpenTeddy Configuration
Central configuration management using environment variables.
"""

import contextvars
import logging
import os
from dataclasses import dataclass, field
from typing import Optional
from dotenv import load_dotenv

load_dotenv()


# ── Session-scoped workspace override ─────────────────────────────────────────
# A Code-mode session can point at a specific directory (e.g. the user's
# real project checkout) instead of the shared agent-workspace sandbox.
# The orchestrator sets this ContextVar at the start of each task; every
# shell / deploy tool reads it via `effective_workspace_dir()` and falls
# back to the global default when unset. ContextVars are task-local in
# asyncio, so concurrent sessions don't stomp on each other.
_session_workspace_var: contextvars.ContextVar[Optional[str]] = contextvars.ContextVar(
    "openteddy_session_workspace", default=None,
)

# Privacy guardrail. When the orchestrator starts a task for a
# local-only session, it sets this to True and every code path that
# might dispatch work to Claude checks it via `is_session_local_only()`.
_session_local_only_var: contextvars.ContextVar[bool] = contextvars.ContextVar(
    "openteddy_session_local_only", default=False,
)


def set_session_workspace(path: Optional[str]) -> None:
    """Orchestrator calls this at the start of a task. Pass None to clear."""
    _session_workspace_var.set(path or None)


def set_session_local_only(flag: bool) -> None:
    """Orchestrator calls this at the start of a task so downstream
    code paths (auto-escalation, skill factory Claude calls) can
    cheaply check the guardrail without re-fetching the session row.
    """
    _session_local_only_var.set(bool(flag))


def is_session_local_only() -> bool:
    """Returns True when the current async task is running under a
    session that has opted out of all Anthropic API calls."""
    return bool(_session_local_only_var.get())


# ── LLM mode helpers (read by orchestrator/executor for routing) ─────────
# These read from the singleton AFTER it's constructed below, so they
# stay in sync with reload_from_store() — no need to recompute on each
# settings change.
def is_local_mode() -> bool:
    """True iff llm_mode == 'local' (or session-level local-only is set)."""
    return is_session_local_only() or config.llm_mode == "local"


def is_cloud_mode() -> bool:
    """True iff llm_mode == 'cloud' AND no session-level local-only override.
    Session privacy guardrail always wins over the global mode."""
    return config.llm_mode == "cloud" and not is_session_local_only()


def orchestrator_on_cloud() -> bool:
    """True when the orchestrator's calls go to the Cloud LLM Provider:
    always in cloud mode; in mixed mode only when the operator picked a
    cloud orchestrator — and never for a local_only session."""
    if is_session_local_only():
        return False
    if config.llm_mode == "cloud":
        return True
    return config.llm_mode == "mixed" and getattr(config, "orchestrator_backend", "local") == "cloud"


def is_mixed_mode() -> bool:
    """True iff llm_mode == 'mixed' (default)."""
    return config.llm_mode == "mixed"


def effective_workspace_dir() -> str:
    """Return the workspace the current async task should use.

    Priority:
      1. Session override (set via ``set_session_workspace``)
      2. Global ``config.agent_workspace_dir`` (absolute after init)
    Always returns an absolute path.
    """
    override = _session_workspace_var.get()
    if override:
        return override if os.path.isabs(override) else os.path.abspath(override)
    return config.agent_workspace_dir

# Resolve the project root from THIS file's location, not from the uvicorn
# process cwd. Users launching `uvicorn main:app` from anywhere (home dir,
# /tmp, a venv bin/) must still get the same workspace, otherwise git clones
# scatter across the filesystem depending on where you happened to `cd` to
# before starting the server.
_PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))


def _resolve_default_workspace() -> str:
    """Pick the absolute default for AGENT_WORKSPACE_DIR.

    Priority:
      1. Env var AGENT_WORKSPACE_DIR (absolute wins, relative joined to
         project root — so `./foo` resolves to <OpenTeddy>/foo, never
         to whatever dir you launched uvicorn from).
      2. Project root's ``agent-workspace/`` subdir.
    """
    raw = os.getenv("AGENT_WORKSPACE_DIR")
    if raw:
        return raw if os.path.isabs(raw) else os.path.abspath(os.path.join(_PROJECT_ROOT, raw))
    return os.path.join(_PROJECT_ROOT, "agent-workspace")


def _default_qwen_ctx() -> int:
    """Executor context window when QWEN_NUM_CTX isn't set: 32K on a
    machine with 64 GB+ of RAM, 16K below (see Config.qwen_num_ctx)."""
    try:
        ram = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    except (ValueError, OSError, AttributeError):
        return 16384
    return 32768 if ram >= 64 * 1024 ** 3 else 16384


def _json_env(name: str, default):
    """Parse a JSON object from an env var; malformed → default."""
    raw = os.getenv(name, "")
    if not raw.strip():
        return default
    try:
        import json as _json
        v = _json.loads(raw)
        return v if isinstance(v, type(default)) else default
    except Exception:  # noqa: BLE001
        return default


@dataclass
class Config:
    # ── Model endpoints ──────────────────────────────────────────────────────
    # Gemma 4 Orchestrator (local Ollama or remote)
    gemma_base_url: str = field(
        default_factory=lambda: os.getenv("GEMMA_BASE_URL", "http://localhost:11434")
    )
    gemma_model: str = field(
        default_factory=lambda: os.getenv("GEMMA_MODEL", "gemma4:e2b")
    )

    # Qwen 3 Executor (local Ollama or remote)
    qwen_base_url: str = field(
        default_factory=lambda: os.getenv("QWEN_BASE_URL", "http://localhost:11434")
    )
    qwen_model: str = field(
        default_factory=lambda: os.getenv("QWEN_MODEL", "qwen3.5:2b")
    )

    # Voice fast path — the SMALL model that answers spoken questions
    # (voice_fastpath.py). Empty = reuse the planner model, which is
    # already resident. It used to fall back to the QWEN_MODEL env var,
    # which on a DGX pointed at a stale 35B model — and boot pre-warmed it,
    # putting a third large model into memory next to planner + executor.
    voice_model: str = field(default_factory=lambda: os.getenv("VOICE_MODEL", "").strip())

    # Vision model for the person's own browser (tools/browser_ext_tool.py):
    # finds what the page text can't name — an icon-only button, something
    # drawn on a canvas — on a screenshot. An *instruct* build: the thinking
    # one spends seconds to minutes per lookup. Empty = those tools are off.
    vision_model: str = field(default_factory=lambda: os.getenv("VISION_MODEL", "qwen3-vl:8b-instruct").strip())
    # Optional pointing service for browser_click_at, run and installed by
    # the owner (e.g. contrib/locateanything/ — NVIDIA's non-commercial
    # license, see README). Empty = the vision model points, the default.
    grounding_url: str = field(default_factory=lambda: os.getenv("GROUNDING_URL", "").strip())
    # web_search in the asking person's own Chrome, when it's connected
    # (tools/search_tool.py): the results page this address gives, {q} the
    # query. Their Chrome's language and region apply.
    browser_search_url: str = field(default_factory=lambda: os.getenv(
        "BROWSER_SEARCH_URL", "https://www.google.com/search?q={q}").strip())

    # ── Ad-spend guard (spend_guard.py) ──────────────────────────────────
    # Hard caps on ad-platform calls that spend money, enforced on every
    # http_post regardless of approval. Amounts are in the platform's
    # minor units (Meta: cents). 0 = budget changes refused until the
    # operator sets a cap on purpose.
    ad_max_daily_budget: int = field(
        default_factory=lambda: int(os.getenv("OPENTEDDY_AD_MAX_DAILY_BUDGET", "0") or 0)
    )
    ad_max_lifetime_budget: int = field(
        default_factory=lambda: int(os.getenv("OPENTEDDY_AD_MAX_LIFETIME_BUDGET", "0") or 0)
    )
    ad_max_budget_changes_per_day: int = field(
        default_factory=lambda: int(os.getenv("OPENTEDDY_AD_MAX_BUDGET_CHANGES_PER_DAY", "3") or 3)
    )
    # Orchestrator (planning, chat answers, intent classification, summaries)
    # backend in MIXED mode: "local" = the Ollama orchestrator model above;
    # "cloud" = the configured Cloud LLM Provider, with
    # orchestrator_cloud_model (empty → the provider's own model). The
    # executor stays local. local_only sessions always stay local; "cloud"
    # mode routes everything to the cloud regardless of this setting.
    orchestrator_backend: str = field(
        default_factory=lambda: os.getenv("OPENTEDDY_ORCHESTRATOR_BACKEND", "local").strip().lower()
    )
    orchestrator_cloud_model: str = field(
        default_factory=lambda: os.getenv("OPENTEDDY_ORCHESTRATOR_CLOUD_MODEL", "").strip()
    )

    # Reasoning models (qwen3*, gemma4*, deepseek-r1, gpt-oss…) think before
    # answering by default on Ollama. On a bandwidth-bound box that is
    # thousands of hidden tokens per call — a 27B planner spent minutes
    # "thinking" about what day it was. Off by default for the planner and
    # executor; OLLAMA_THINK=true restores the model default.
    ollama_think: bool = field(
        default_factory=lambda: os.getenv("OLLAMA_THINK", "false").strip().lower() in ("1", "true", "yes")
    )

    # ── Decision engine (decide.py) ─────────────────────────────────────
    # Typed decisions (judge / notify gate / schedule intent / voice route)
    # go rule → Laya → fallback. Mode: off | shadow | active. Shadow is the
    # default: Laya runs and is logged next to the real verdict but never
    # decides — promote a kind to active only after logged agreement and a
    # fitted temperature say it is safe.
    decision_mode: str = field(
        default_factory=lambda: os.getenv("OPENTEDDY_DECISION_MODE", "shadow").strip().lower()
    )
    decision_active_kinds: list = field(
        default_factory=lambda: [k.strip() for k in os.getenv("OPENTEDDY_DECISION_ACTIVE_KINDS", "").split(",") if k.strip()]
    )
    decision_off_kinds: list = field(
        default_factory=lambda: [k.strip() for k in os.getenv("OPENTEDDY_DECISION_OFF_KINDS", "").split(",") if k.strip()]
    )
    decision_min_confidence: float = field(
        default_factory=lambda: float(os.getenv("OPENTEDDY_DECISION_MIN_CONFIDENCE", "0.85") or 0.85)
    )
    # Per-kind temperature for calibration, JSON: {"judge.deliverable": 1.6}
    decision_temperatures: dict = field(
        default_factory=lambda: _json_env("OPENTEDDY_DECISION_TEMPERATURES", {})
    )
    decision_device: str = field(default_factory=lambda: os.getenv("OPENTEDDY_DECISION_DEVICE", ""))
    decision_preload: bool = field(
        default_factory=lambda: os.getenv("OPENTEDDY_DECISION_PRELOAD", "true").strip().lower() in ("1", "true", "yes")
    )

    # Agents create/edit PAUSED; a human activates in Ads Manager.
    ad_allow_activate: bool = field(
        default_factory=lambda: os.getenv("OPENTEDDY_AD_ALLOW_ACTIVATE", "false").strip().lower()
        in ("1", "true", "yes")
    )

    # Ollama `keep_alive` — how long Ollama keeps a loaded model in VRAM
    # after the last request. Default 5 min unloads aggressively, which
    # forces a 5-15 s cold reload every time the user pauses for coffee.
    # 24 h matches what most everyday users want: model stays hot all
    # day, only reloads on machine reboot. Power users tweaking VRAM
    # contention can drop to "5m" / "0" from Settings.
    #
    # Passed as the `keep_alive` field in every Ollama API request (the
    # daemon honours per-request overrides regardless of its own
    # OLLAMA_KEEP_ALIVE env var), so OpenTeddy users get a sane default
    # without having to touch Ollama's service file.
    #
    # Accepts any Ollama-recognised duration string: "24h", "1h", "30m",
    # "5m", "0" (unload immediately), "-1" (keep forever).
    ollama_keep_alive: str = field(
        default_factory=lambda: os.getenv("OLLAMA_KEEP_ALIVE", "24h")
    )

    # ── Local inference engine ────────────────────────────────────────────────
    # Which backend serves the local (non-cloud) executor model:
    #   "ollama" (default) — cross-platform, works on macOS / Linux / Windows.
    #                        Hits Ollama's native /api/chat with per-request
    #                        num_ctx + keep_alive.
    #   "vllm"             — Linux + CUDA only (NVIDIA). ~3-5x throughput on
    #                        DGX-class hardware via continuous batching +
    #                        automatic prefix caching (huge win given
    #                        OpenTeddy's ~2k-token system prompts get
    #                        re-prefilled on every call). Hits vLLM's
    #                        OpenAI-compatible /v1/chat/completions.
    # macOS is hard-gated to "ollama" at runtime in local_engine.py —
    # vLLM has no Metal backend and won't even install on a Mac — so a
    # stale "vllm" setting carried over from a Linux config can't break a
    # Mac install.
    local_engine: str = field(
        default_factory=lambda: os.getenv("OPENTEDDY_LOCAL_ENGINE", "ollama").lower()
    )
    # Base URL of the vLLM OpenAI-compatible server. Only consulted when
    # local_engine == "vllm". vLLM's default serve port is 8000; we use
    # 8001 in the bundled scripts/setup-vllm.sh to avoid colliding with
    # OpenTeddy's own uvicorn on 8000.
    vllm_base_url: str = field(
        default_factory=lambda: os.getenv("VLLM_BASE_URL", "http://127.0.0.1:8001")
    )
    # Models with a vLLM server of their own, as "model=url" pairs:
    # "qwen3.6:35b=http://127.0.0.1:8001, gemma4:e4b=http://127.0.0.1:8002".
    # A listed model goes to its server whatever local_engine says; the
    # rest stay where they are. One vLLM server serves one model, so this
    # is how a planner and an executor split across engines or servers.
    vllm_models: str = field(default_factory=lambda: os.getenv("VLLM_MODELS", ""))
    # Settings → vLLM (vllm_setup.py) keeps here, as JSON, the model this
    # machine's openteddy-vllm-executor serves, whether the executor is on it, and the
    # executor model to give back when Ollama is chosen again.
    vllm_managed: str = ""

    # Knowledge base (knowledge.py): off until the owner turns it on. The
    # embedding model (an Ollama one, e.g. bge-m3) adds meaning search;
    # empty = keyword search only.
    knowledge_enabled: bool = field(
        default_factory=lambda: os.getenv("KNOWLEDGE_ENABLED", "false").strip().lower()
        in {"1", "true", "yes", "on"})
    knowledge_embed_model: str = field(default_factory=lambda: os.getenv("KNOWLEDGE_EMBED_MODEL", "").strip())

    # Voice mode (voice_bridge.py): the voice service (contrib/voice — speech
    # recognition + synthesis). Off until the person turns it on — the 🎙
    # button asks, and can install the service on this machine (voice_setup.py).
    voice_enabled: bool = field(
        default_factory=lambda: os.getenv("VOICE_ENABLED", "false").strip().lower()
        in {"1", "true", "yes", "on"})
    voice_service_url: str = field(default_factory=lambda: os.getenv("VOICE_SERVICE_URL", "").strip())
    voice_name: str = field(default_factory=lambda: os.getenv("VOICE_NAME", "").strip())

    # Claude upgrade / escalation
    anthropic_api_key: str = field(
        default_factory=lambda: os.getenv("ANTHROPIC_API_KEY", "")
    )
    claude_model: str = field(
        # Default rolls forward with each Claude generation. Existing
        # installs that pinned a specific model via Settings keep it —
        # this default only fires for fresh installs and env-var-only
        # configs.
        default_factory=lambda: os.getenv("CLAUDE_MODEL", "claude-opus-5-5")
    )

    # ── Cloud LLM provider switch ────────────────────────────────────────────
    # Which LLMProvider implementation handles cloud-side calls (escalation,
    # skill generation, prompt optimiser, summary synthesis). See
    # llm_provider.PROVIDER_REGISTRY for the full set of recognised values.
    #   "anthropic"  — direct Anthropic API (default; uses anthropic_api_key
    #                  + claude_model above)
    #   "openrouter" — OpenAI-compat aggregator at openrouter.ai (one key,
    #                  100+ models including GPT-4o / Gemini / Llama /
    #                  Claude-via-OR / Deepseek)
    #   "openai"     — direct ChatGPT API at api.openai.com
    #   "gemini"     — Google Gemini's OpenAI-compat endpoint
    #   "deepseek"   — direct Deepseek API (cheapest tier for tool use)
    llm_provider: str = field(
        default_factory=lambda: os.getenv("LLM_PROVIDER", "anthropic")
    )

    # OpenRouter — multi-vendor aggregator
    openrouter_api_key: str = field(
        default_factory=lambda: os.getenv("OPENROUTER_API_KEY", "")
    )
    openrouter_model: str = field(
        default_factory=lambda: os.getenv("OPENROUTER_MODEL", "anthropic/claude-sonnet-4-7")
    )

    # OpenAI direct (ChatGPT)
    openai_api_key: str = field(
        default_factory=lambda: os.getenv("OPENAI_API_KEY", "")
    )
    openai_model: str = field(
        # GPT-5 is OpenAI's current flagship (June 2026). Existing
        # installs that pinned gpt-4o etc. via Settings keep their
        # choice — this default only applies to fresh installs.
        default_factory=lambda: os.getenv("OPENAI_MODEL", "gpt-5")
    )

    # Google Gemini direct (OpenAI-compat endpoint)
    gemini_api_key: str = field(
        default_factory=lambda: os.getenv("GEMINI_API_KEY", "")
    )
    gemini_model: str = field(
        # Gemini 2.5 is current (June 2026). Flash variant balances
        # cost + 1M context — the right baseline for everyday agent work.
        default_factory=lambda: os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
    )

    # Deepseek direct (OpenAI-compat)
    deepseek_api_key: str = field(
        default_factory=lambda: os.getenv("DEEPSEEK_API_KEY", "")
    )
    deepseek_model: str = field(
        default_factory=lambda: os.getenv("DEEPSEEK_MODEL", "deepseek-chat")
    )
    # Brave Search API key — powers the web_search tool, which is the
    # only tool exposed in chat mode. Without it the tool is registered
    # but returns an explanatory error so chat mode degrades gracefully
    # (model answers from training data, warns about staleness). Free
    # tier covers 2K queries/month. https://brave.com/search/api/
    brave_search_api_key: str = field(
        default_factory=lambda: os.getenv("BRAVE_SEARCH_API_KEY", "")
    )
    # ── LLM mode (three-way) ────────────────────────────────────────────────
    # Replaces the old `escalation_enabled` bool with an explicit choice:
    #
    #   "local"  → fully local. Gemma plans, Qwen executes, NEVER call cloud.
    #              Same as legacy escalation_enabled=false. Best for
    #              air-gapped / privacy / no-cloud-spend workflows.
    #
    #   "mixed"  → local-first with cloud safety net. Default. Qwen takes
    #              the first shot at every subtask; cloud LLM (configured
    #              via llm_provider) takes over on low confidence,
    #              repeated failure, or timeout. Same as legacy
    #              escalation_enabled=true.
    #
    #   "cloud"  → cloud-first. The orchestrator's subtask runner bypasses
    #              Qwen entirely and routes straight to the cloud LLM via
    #              escalation.resolve(). Planning (Gemma) still runs
    #              locally — see roadmap for full-cloud planning. Good
    #              when you want max quality and don't mind the per-call
    #              cost.
    #
    # The legacy `escalation_enabled` field below is derived from this
    # for backward compat (any code path still reading it gets the
    # mixed-mode answer in mixed, false otherwise).
    llm_mode: str = field(
        default_factory=lambda: os.getenv("OPENTEDDY_LLM_MODE", "mixed").strip().lower()
    )

    # Derived legacy flag — kept so any code path still checking
    # config.escalation_enabled keeps working. Auto-synced in
    # reload_from_store / apply_to_config when llm_mode changes.
    # Semantics: "may escalation.resolve() actually run?"
    #   local → No (privacy)
    #   mixed → Yes (failure fallback)
    #   cloud → Yes (primary path)
    escalation_enabled: bool = field(
        default_factory=lambda: os.getenv("OPENTEDDY_LLM_MODE", "mixed").strip().lower() != "local"
        if os.getenv("OPENTEDDY_LLM_MODE")
        else os.getenv("ESCALATION_ENABLED", "true").strip().lower()
        not in {"0", "false", "no", "off"}
    )
    # Stream LLM tokens to the chat as they generate. Massive perceived
    # latency win on small thinking models — the user sees the answer
    # forming instead of staring at a spinner. When OFF, the server
    # waits for the full response and returns it in one shot (legacy).
    streaming_enabled: bool = field(
        default_factory=lambda: os.getenv("STREAMING_ENABLED", "true").strip().lower()
        not in {"0", "false", "no", "off"}
    )
    # #2 Per-step deliverable verification — LLM-as-judge call after each
    # successful subtask to confirm the produced file matches the goal.
    # Catches the "small model wrote a report instead of a working artifact"
    # failure mode, but adds one extra LLM call per subtask. On big models
    # (DGX Spark / qwen3.5:35b) each call is 5–60s; for multi-step CSV
    # report plans that adds minutes. Set to "false" to skip — the agent
    # will trust whatever the executor reports as success.
    verification_enabled: bool = field(
        default_factory=lambda: os.getenv("VERIFICATION_ENABLED", "true").strip().lower()
        not in {"0", "false", "no", "off"}
    )
    # Ollama "num_ctx" — how many tokens of input the model is willing
    # to read each turn. Default 16K is a sweet spot for thinking models
    # (qwen3.5 / gemma4): big enough to hold ~10 tool rounds, small
    # enough that Ollama doesn't fall back to CPU layers on a 16 GB Mac.
    # When prompt_eval_count approaches this, the executor compresses
    # older turns (#4 Context watchdog).
    # 16K is for small machines. On a big one (gx10: 119 GB) the executor's
    # fixed prompt — system + ~70 tool schemas — is ~13K tokens, so 16K left
    # ~3K for the actual work, and rounds hit 16.3K: Ollama drops the start
    # of the input past num_ctx (2026-11-08). 32K there; still 16K below 64 GB.
    qwen_num_ctx: int = field(
        default_factory=lambda: int(os.getenv("QWEN_NUM_CTX", "") or _default_qwen_ctx())
    )
    gemma_num_ctx: int = field(
        default_factory=lambda: int(os.getenv("GEMMA_NUM_CTX", "16384"))
    )
    # Trigger compression when the most recent prompt_eval_count crosses
    # this fraction of num_ctx. 0.7 leaves 30% headroom for the next
    # tool result + thinking tokens before the model truncates input.
    context_compress_at: float = field(
        default_factory=lambda: float(os.getenv("CONTEXT_COMPRESS_AT", "0.7"))
    )

    # ── Database ─────────────────────────────────────────────────────────────
    db_path: str = field(
        default_factory=lambda: os.getenv("DB_PATH", "openteddy.db")
    )

    # ── Memory (ChromaDB) ────────────────────────────────────────────────────
    memory_db_path: str = field(
        default_factory=lambda: os.getenv("MEMORY_DB_PATH", "./memory_db")
    )

    # ── Skill Factory ────────────────────────────────────────────────────────
    skills_dir: str = field(
        default_factory=lambda: os.getenv("SKILLS_DIR", "skills")
    )

    # ── Notification credentials (Slice 1: agent-as-service) ────────────────
    # Used by tools/notify_tool.py. All blank by default — the tools
    # return a "credential not configured" error pointing at Settings
    # if the agent tries to use them before the user fills these in.
    telegram_bot_token: str = field(
        default_factory=lambda: os.getenv("TELEGRAM_BOT_TOKEN", "")
    )
    telegram_default_chat_id: str = field(
        default_factory=lambda: os.getenv("TELEGRAM_DEFAULT_CHAT_ID", "")
    )
    # Printing (printing.py). Empty printer_name = the CUPS default, or the
    # only printer there is. print_max_copies caps one job.
    printer_name: str = field(default_factory=lambda: os.getenv("PRINTER_NAME", ""))
    print_max_copies: int = field(
        default_factory=lambda: int(os.getenv("PRINT_MAX_COPIES", "20") or 20)
    )
    # Home Assistant (home_assistant.py). Token = a long-lived access token
    # from the HA profile page. ha_confirm_domains are held for "確認 <code>".
    ha_url: str = field(default_factory=lambda: os.getenv("HA_URL", "http://127.0.0.1:8123"))
    ha_token: str = field(default_factory=lambda: os.getenv("HA_TOKEN", ""))
    ha_language: str = field(default_factory=lambda: os.getenv("HA_LANGUAGE", "zh-tw"))
    ha_confirm_domains: str = field(default_factory=lambda: os.getenv(
        "HA_CONFIRM_DOMAINS", "lock,alarm_control_panel,valve,siren,water_heater"))
    xiaoai_entity: str = field(default_factory=lambda: os.getenv("XIAOAI_ENTITY", ""))
    # Claude Code delegation (claude_code.py). Empty bin = find `claude` on
    # PATH or ~/.local/bin; empty allowed_tools = the built-in allowlist.
    claude_code_bin: str = field(default_factory=lambda: os.getenv("CLAUDE_CODE_BIN", ""))
    claude_code_default_dir: str = field(default_factory=lambda: os.getenv("CLAUDE_CODE_DEFAULT_DIR", ""))
    claude_code_allowed_tools: str = field(default_factory=lambda: os.getenv("CLAUDE_CODE_ALLOWED_TOOLS", ""))
    claude_code_timeout: int = field(default_factory=lambda: int(os.getenv("CLAUDE_CODE_TIMEOUT", "1800") or 1800))
    # Google OAuth client (google_auth.py) — one per install; each person
    # links their own account from their Telegram private chat.
    google_client_id: str = field(default_factory=lambda: os.getenv("GOOGLE_CLIENT_ID", ""))
    google_client_secret: str = field(default_factory=lambda: os.getenv("GOOGLE_CLIENT_SECRET", ""))
    # Event triggers (watchers.py): each on / off, plus their thresholds.
    watch_typhoon: str = field(default_factory=lambda: os.getenv("WATCH_TYPHOON", "true"))
    watch_meeting: str = field(default_factory=lambda: os.getenv("WATCH_MEETING", "true"))
    watch_offline: str = field(default_factory=lambda: os.getenv("WATCH_OFFLINE", "true"))
    watch_mail: str = field(default_factory=lambda: os.getenv("WATCH_MAIL", "true"))
    watch_quiet_hours: str = field(default_factory=lambda: os.getenv("WATCH_QUIET_HOURS", "23-7"))
    watch_meeting_minutes: str = field(default_factory=lambda: os.getenv("WATCH_MEETING_MINUTES", "15"))
    watch_offline_minutes: str = field(default_factory=lambda: os.getenv("WATCH_OFFLINE_MINUTES", "60"))
    watch_offline_ignore: str = field(default_factory=lambda: os.getenv("WATCH_OFFLINE_IGNORE", ""))
    # Inbound (Telegram → OpenTeddy) — long-polling bridge.
    # When `telegram_inbound_enabled` is True AND `telegram_bot_token`
    # is set AND `telegram_inbound_chat_id_whitelist` is non-empty,
    # telegram_bridge.py spawns a background task at startup that polls
    # `getUpdates`, routes whitelisted messages to a per-chat persistent
    # session, runs them through the orchestrator, and pushes the
    # result back via telegram_send. See telegram_bridge.py docstring
    # for the full lifecycle.
    #
    # Whitelist format: comma-separated chat_ids (numeric or "@username"
    # for public channels). Empty = inbound disabled even if the toggle
    # is on — we refuse to listen on an open bot, since any stranger
    # could spawn tasks otherwise.
    telegram_inbound_enabled: bool = field(
        default_factory=lambda: os.getenv("TELEGRAM_INBOUND_ENABLED", "false").strip().lower()
                                in {"1", "true", "yes", "on"}
    )
    telegram_inbound_chat_id_whitelist: str = field(
        default_factory=lambda: os.getenv("TELEGRAM_INBOUND_WHITELIST", "")
    )
    smtp_host: str = field(default_factory=lambda: os.getenv("SMTP_HOST", ""))
    smtp_port: int = field(
        default_factory=lambda: int(os.getenv("SMTP_PORT", "587") or "587")
    )
    smtp_user: str = field(default_factory=lambda: os.getenv("SMTP_USER", ""))
    smtp_password: str = field(default_factory=lambda: os.getenv("SMTP_PASSWORD", ""))
    smtp_from: str = field(default_factory=lambda: os.getenv("SMTP_FROM", ""))

    # Webhook shared-secret. If set, POST /webhooks/{session_id} requires
    # either `X-OpenTeddy-Webhook-Secret: <this>` header or ?secret=<this>
    # query param. Empty = endpoint is OPEN (anyone on the network can
    # trigger); the UI surfaces a clear warning in that case.
    webhook_secret: str = field(
        default_factory=lambda: os.getenv("WEBHOOK_SECRET", "")
    )

    # ── Agent workspace ──────────────────────────────────────────────────────
    # Default working directory for shell_exec_* in Code / Analytic modes.
    # Any command that doesn't specify its own working_dir lands here, so
    # `git clone`, `pip install -t .`, file writes etc. don't scatter across
    # the host.
    #
    # IMPORTANT: resolved via ``_resolve_default_workspace`` so the path
    # is ALWAYS absolute AND anchored to the OpenTeddy project root (the
    # directory containing this config.py). Running `uvicorn main:app`
    # from your home dir, /tmp, or a cron script — they all produce the
    # same workspace. Before this change, `./agent-workspace` resolved
    # against the uvicorn process cwd, which caused `git clone` to land
    # in one place while `docker_project_detect` looked in another.
    agent_workspace_dir: str = field(default_factory=_resolve_default_workspace)

    # ── Per-session workspace isolation ─────────────────────────────────────
    # When True (default), every NEW session created via /run or /sessions
    # gets its own subdirectory under {agent_workspace_dir}/sessions/<id>/
    # so its files don't bleed into other sessions. Before this default
    # shipped, a new session asking "analyse this CSV" would happily pick
    # up files left over from a previous session that happened to be in
    # the shared root — confusing the agent and producing wrong answers
    # on real-world workflows (user-reported 2026-05-14).
    #
    # Existing sessions are NEVER auto-migrated (their workspace_dir
    # stays whatever it was), so this only affects sessions created
    # after the upgrade. Users who prefer the old "shared root" model
    # (e.g. iterating on one long-running project across sessions) can
    # turn this OFF in Settings.
    session_workspace_isolation: bool = field(
        default_factory=lambda: os.getenv(
            "SESSION_WORKSPACE_ISOLATION", "true"
        ).strip().lower() not in {"0", "false", "no", "off"}
    )

    # ── Token limits ────────────────────────────────────────────────────────
    gemma_max_tokens: int = field(
        default_factory=lambda: int(os.getenv("GEMMA_MAX_TOKENS", "4096"))
    )
    qwen_max_tokens: int = field(
        default_factory=lambda: int(os.getenv("QWEN_MAX_TOKENS", "4096"))
    )

    # ── Sampling temperatures ───────────────────────────────────────────────
    # Lower = more deterministic (less "let me try a different path"
    # randomness). For tool-use-heavy tasks like deploys, 0.0–0.1 is a
    # reasonable floor — reduces the chance the executor decides to
    # re-run an already-done step on a lucky token roll. Raise these
    # for more creative tasks (writing, brainstorming).
    gemma_temperature: float = field(
        default_factory=lambda: float(os.getenv("GEMMA_TEMPERATURE", "0.1"))
    )
    qwen_temperature: float = field(
        default_factory=lambda: float(os.getenv("QWEN_TEMPERATURE", "0.2"))
    )

    # ── Escalation thresholds ────────────────────────────────────────────────
    # If Qwen confidence < this value, escalate to Claude
    escalation_confidence_threshold: float = field(
        default_factory=lambda: float(os.getenv("ESCALATION_THRESHOLD", "0.6"))
    )
    # If executor fails this many times in a row, escalate
    escalation_failure_limit: int = field(
        default_factory=lambda: int(os.getenv("ESCALATION_FAILURE_LIMIT", "3"))
    )
    # Max seconds to wait for a single subtask before treating it as hung.
    # This is the **wall-clock** escape hatch — the real timeout mechanism
    # for shell commands is the silence-based one below. 900s (15 min)
    # gives a legitimate `docker compose up --build` enough rope; the
    # silence detector catches actual hangs in ~90s.
    subtask_timeout: int = field(
        default_factory=lambda: int(os.getenv("SUBTASK_TIMEOUT", "900"))
    )

    # Seconds of silence (no stdout/stderr activity) before a shell command
    # is considered hung and killed. This is the PRIMARY guard for
    # long-running docker builds (wall-clock timeout is disabled for
    # them entirely in shell_tool). 180s is roomy enough for npm install
    # / cargo compile pauses during dep resolution or heavy compile
    # phases while still catching real hangs (DNS stuck, interactive
    # prompt, lock contention) in a few minutes. Set to 0 to disable.
    shell_silence_timeout: int = field(
        default_factory=lambda: int(os.getenv("SHELL_SILENCE_TIMEOUT", "180"))
    )

    # ── API server ───────────────────────────────────────────────────────────
    api_host: str = field(
        default_factory=lambda: os.getenv("API_HOST", "0.0.0.0")
    )
    api_port: int = field(
        default_factory=lambda: int(os.getenv("API_PORT", "8000"))
    )

    # ── Approval auto-resolve ────────────────────────────────────────────────
    # When > 0, HIGH-risk tool approval prompts auto-approve if the user
    # doesn't click within this many seconds. 0 = disabled (current
    # behaviour: 300 s timeout → automatic REJECTION).
    #
    # Trade-off: the manual approval gate exists precisely to stop the
    # agent from running shell_exec_write / delete_file / rm_rf without
    # human review. Flipping the timeout from "reject" to "approve"
    # turns the gate from "fail-safe" to "fail-permissive". Default 0
    # so the safer behaviour stays in place; the user has to explicitly
    # opt in via Settings → "Auto-approve after seconds".
    #
    # Recommended range when enabled: 15-60 s. Higher means more
    # supervision; lower means the agent can grind through routine
    # write-file work without you babysitting.
    approval_auto_approve_after: int = field(
        default_factory=lambda: int(os.getenv("APPROVAL_AUTO_APPROVE_AFTER", "0"))
    )

    # How long (seconds) to wait for the user to click before flipping
    # an unanswered HIGH-risk approval to REJECTED. Was 300 (5 min), then
    # 1800 (30 min); now 86400 (24 h) — a waiting task holds no model or
    # slot, only a coroutine, so there's no reason to fail a task because
    # its person answered after a meeting or the next morning. Range 60 s
    # – 604800 s (7 days), clamped in reload_from_store().
    #
    # Independent of approval_auto_approve_after: when auto-approve is
    # > 0, that wins (fires earlier, marks as APPROVED). When it's 0,
    # this is the deadline that marks REJECTED.
    approval_wait_timeout: int = field(
        default_factory=lambda: int(os.getenv("APPROVAL_WAIT_TIMEOUT", "86400"))
    )

    # ── Task scheduling (currently a no-op — kept for forward-compat) ───────
    # Default priority recorded on tasks created from the chat input. Was
    # hard-coded to 5 in the static UI, which forced every send through a
    # number-input the user effectively never changed.
    #
    # HONEST STATUS: no current code path reads tasks.priority back to
    # reorder execution. /run dispatches every request as a plain
    # `asyncio.create_task` in arrival order, and no scheduler / polling
    # worker exists. The field stays on the API surface (a) so existing
    # webhook / API callers that already send `priority` don't break, and
    # (b) so the column is populated for a future priority-aware
    # scheduler — schema-side it's already in place.
    #
    # Range 1–10, clamped by the Pydantic Task model and again in
    # reload_from_store() so a hand-edited DB row can't crash /run.
    default_priority: int = field(
        default_factory=lambda: int(os.getenv("OPENTEDDY_DEFAULT_PRIORITY", "1"))
    )

    # ── Self-growth ──────────────────────────────────────────────────────────
    # Minimum number of successful task runs before a skill is promoted
    skill_promotion_threshold: int = field(
        default_factory=lambda: int(os.getenv("SKILL_PROMOTION_THRESHOLD", "5"))
    )
    # Maximum tokens for skill code generation
    max_skill_tokens: int = field(
        default_factory=lambda: int(os.getenv("MAX_SKILL_TOKENS", "2048"))
    )
    # Minimum similarity score to reuse an existing skill (0.0–1.0)
    skill_match_threshold: float = field(
        default_factory=lambda: float(os.getenv("SKILL_MATCH_THRESHOLD", "0.4"))
    )

    # ── Intent classifier (fast-path for pure-chat goals) ──────────────────
    # Added 2026-05-19. Before paying for the full plan → execute → summary
    # loop on goals that obviously don't need tools ("what is X", "explain
    # how Y works", "recommend a Z"), classify the goal in ~100ms and
    # short-circuit to a single-turn LLM response.
    #
    # Set to False to disable entirely — every task then goes through the
    # full loop (the pre-2026-05-19 behaviour). Useful if you're seeing
    # the classifier mis-route a goal that DOES need tools as pure chat,
    # or just want predictable timing.
    intent_classifier_enabled: bool = field(
        default_factory=lambda: os.getenv(
            "INTENT_CLASSIFIER_ENABLED", "true"
        ).strip().lower() not in {"0", "false", "no", "off"}
    )

    # ── Enterprise worker mode (enterprise-ai-os ADR-0001) ───────────────────
    # When OpenTeddy runs as a worker inside an enterprise sandbox, its task
    # text is untrusted content from monitoring systems. Worker mode:
    #   * skips every goal-text shortcut (Claude Code, reminders, Google,
    #     printing, weather, Home Assistant, chat fast paths) and the
    #     scheduling detector — the goal always goes to plan → execute;
    #   * checks only the path, not the file text, of write_file / edit_file
    #     against the unattended destructive denylist (code legitimately
    #     says "rm" or "unlink");
    #   * starts none of the home features (Telegram, scheduler, reminders,
    #     Google, browser pairing, watchers, titler, warm-ups, downloads,
    #     fleet).
    # Environment only, never the settings store: a running personal
    # install cannot be switched into it from the UI. Off by default.
    # Base number of tool rounds per executor loop (executor._MAX_TOOL_ROUNDS
    # is the floor). Environment only.
    max_tool_rounds: int = field(
        default_factory=lambda: int(os.getenv("OPENTEDDY_MAX_TOOL_ROUNDS", "10") or 10)
    )

    worker_mode: bool = field(
        default_factory=lambda: os.getenv(
            "OPENTEDDY_WORKER_MODE", ""
        ).strip().lower() in {"1", "true", "yes", "on"}
    )

    # ── Skill test-before-register + regenerate-on-failure (Loop A) ──────────
    # Before a generated skill is registered, run it once against an
    # LLM-suggested test input; only behaviour-tested skills are stored (and
    # they register ACTIVE — the passed test IS the success evidence, which
    # also breaks the old deadlock where TESTING skills could never be
    # matched and therefore never promoted). Generation failures repair
    # themselves: the error is fed back to the LLM for up to 2 fix attempts.
    # OPENTEDDY_SKILL_TEST=0 restores the old syntax-check-only behaviour.
    skill_test_before_register: bool = field(
        default_factory=lambda: os.getenv(
            "OPENTEDDY_SKILL_TEST", "1"
        ).strip().lower() not in {"0", "false", "no", "off", ""}
    )
    # When a stored skill raises at invocation time, it self-repairs in the
    # background (error + real failing input → LLM fix → re-test → new
    # version). This caps how many versions a skill may reach through
    # self-repair; at the cap the next failure RETIRES it instead (stops it
    # being matched) so a hopeless skill can't churn regenerations forever.
    skill_regen_max_versions: int = field(
        default_factory=lambda: int(os.getenv("OPENTEDDY_SKILL_REGEN_MAX", "3"))
    )

    # ── Failure post-mortem lessons (self-improvement Loop B) ────────────────
    # After a task ends FAILED (or any subtask failed / was escalated), run
    # ONE post-mortem LLM call that distills a reusable lesson — root cause +
    # what to do differently — into long-term memory. Future plans on similar
    # goals get the lesson injected as a ⚠️ warning block, so the agent steps
    # in each pit only once instead of repeating the mistake every session.
    # Fire-and-forget after the user already has their result: costs one extra
    # LLM call per FAILED task, zero on success. OPENTEDDY_FAILURE_LESSONS=0
    # to disable.
    failure_lessons_enabled: bool = field(
        default_factory=lambda: os.getenv(
            "OPENTEDDY_FAILURE_LESSONS", "1"
        ).strip().lower() not in {"0", "false", "no", "off", ""}
    )

    # ── ReAct lane (single-loop, "Hermes shape") ────────────────────────────
    # When ON, a tool-using goal skips the separate Gemma planner AND the
    # separate Gemma summary: the whole goal runs through ONE executor
    # tool-loop (model → tool → result → repeat → final answer), exactly
    # the lean loop that makes harnesses like Hermes feel fast. Removes
    # ~2 scaffolding round-trips (plan + summary ≈ 24s on a 26B planner)
    # and streams continuously so it feels alive. Safe: if the single
    # loop returns empty / fails, the orchestrator degrades to the full
    # plan→execute→summary flow rather than failing the task. Needs a
    # capable executor (20B+ / MoE) — a tiny model still wants the
    # planner's scaffolding, which is why this is opt-in (default OFF).
    # Pure-chat goals still take the cheaper fast-chat path; this lane
    # only replaces the plan→execute→summary pipeline for tool work.
    react_lane_enabled: bool = field(
        default_factory=lambda: os.getenv(
            "OPENTEDDY_REACT_LANE", "false"
        ).strip().lower() not in {"0", "false", "no", "off", ""}
    )

    # ── Skill auto-detection (embedding-based pattern promotion) ─────────────
    # Pre-2026-05-18 skill creation depended entirely on Qwen self-flagging
    # `skill_needed` in its JSON output, which 2-3B models almost never do
    # → 0 skills generated in a month of real usage. The new mechanism scans
    # past task_result memories after each successful task; when N+ past
    # goals match the current one at ≥ similarity threshold, we synthesise
    # a skill name + description via the orchestrator LLM and hand it to
    # SkillFactory. Set min_repeats to 0 to disable entirely.
    skill_auto_detect_min_repeats: int = field(
        default_factory=lambda: int(os.getenv("SKILL_AUTO_DETECT_MIN_REPEATS", "3"))
    )
    # Empirically calibrated: ChromaDB's default MiniLM embedder
    # rates "analyse sales.csv compute repurchase rate" vs "analyse
    # 2026_data.csv compute repurchase rate" at ~0.83 — obviously the
    # same pattern but well below the human-intuitive 0.9. 0.75 catches
    # all the right clusters without lumping random tasks together.
    # Tune upward if you see junk skills, downward if expected patterns
    # don't trigger.
    skill_auto_detect_similarity: float = field(
        default_factory=lambda: float(
            os.getenv("SKILL_AUTO_DETECT_SIMILARITY", "0.75")
        )
    )

    def validate(self) -> None:
        """Raise ValueError for obviously broken configuration."""
        if not self.anthropic_api_key:
            raise ValueError(
                "ANTHROPIC_API_KEY is required for Claude escalation. "
                "Set it in your .env file."
            )

    async def reload_from_store(self, store: "SettingsStore") -> None:  # type: ignore[name-defined]  # noqa: F821
        """Pull all settings from the DB store into this config instance.

        This is the hot-reload path — called at startup and after POST /settings.
        No server restart required.
        """
        settings = await store.get_all()

        def _s(k: str) -> str | None:
            return settings.get(k)

        def _f(k: str) -> float | None:
            try:
                return float(settings[k])
            except (KeyError, ValueError, TypeError):
                return None

        def _i(k: str) -> int | None:
            try:
                return int(settings[k])
            except (KeyError, ValueError, TypeError):
                return None

        if _s("orchestrator_model"):
            self.gemma_model = settings["orchestrator_model"]
        if _s("executor_model"):
            self.qwen_model = settings["executor_model"]
        if "vision_model" in settings:
            self.vision_model = (settings["vision_model"] or "").strip()
        if "grounding_url" in settings:
            self.grounding_url = (settings["grounding_url"] or "").strip()
        if _s("claude_model"):
            self.claude_model = settings["claude_model"]
        if _s("gemma_base_url"):
            self.gemma_base_url = settings["gemma_base_url"]
        if _s("qwen_base_url"):
            self.qwen_base_url = settings["qwen_base_url"]
        if _s("ollama_keep_alive"):
            self.ollama_keep_alive = settings["ollama_keep_alive"]
        if _s("local_engine"):
            self.local_engine = settings["local_engine"].lower()
        if _s("vllm_base_url"):
            self.vllm_base_url = settings["vllm_base_url"]
        if "vllm_models" in settings:     # empty is a value: everything back on Ollama
            self.vllm_models = (settings["vllm_models"] or "").strip()
        if "vllm_managed" in settings:
            self.vllm_managed = (settings["vllm_managed"] or "").strip()
        if "knowledge_enabled" in settings:
            self.knowledge_enabled = str(settings["knowledge_enabled"]).strip().lower() in {"1", "true", "yes", "on"}
        if "knowledge_embed_model" in settings:
            self.knowledge_embed_model = (settings["knowledge_embed_model"] or "").strip()
        if "voice_enabled" in settings:
            self.voice_enabled = str(settings["voice_enabled"]).strip().lower() in {"1", "true", "yes", "on"}
        if "voice_service_url" in settings:
            self.voice_service_url = (settings["voice_service_url"] or "").strip()
        if "voice_name" in settings:
            self.voice_name = (settings["voice_name"] or "").strip()

        # Claude API key — only overwrite when the user actually saved one
        # in the UI. Empty string keeps the env-var fallback.
        if settings.get("anthropic_api_key"):
            self.anthropic_api_key = settings["anthropic_api_key"]

        # ── Cloud LLM provider switch ──────────────────────────────────────
        # Provider switch — drives which LLMProvider implementation
        # get_default_provider() returns. See llm_provider.PROVIDER_REGISTRY
        # for recognised values.
        if _s("llm_provider"):
            self.llm_provider = settings["llm_provider"].lower()

        # API keys + model ids for the four OpenAI-compat providers.
        # Same "only overwrite on truthy" pattern as the Anthropic key
        # so an empty DB row doesn't wipe an env var the user might
        # have set instead of using Settings UI.
        if settings.get("openrouter_api_key"):
            self.openrouter_api_key = settings["openrouter_api_key"]
        if _s("openrouter_model"):
            self.openrouter_model = settings["openrouter_model"]
        if settings.get("openai_api_key"):
            self.openai_api_key = settings["openai_api_key"]
        if _s("openai_model"):
            self.openai_model = settings["openai_model"]
        if settings.get("gemini_api_key"):
            self.gemini_api_key = settings["gemini_api_key"]
        if _s("gemini_model"):
            self.gemini_model = settings["gemini_model"]
        if settings.get("deepseek_api_key"):
            self.deepseek_api_key = settings["deepseek_api_key"]
        if _s("deepseek_model"):
            self.deepseek_model = settings["deepseek_model"]

        # Brave Search API key — same pattern as Anthropic; empty string
        # leaves the env-var fallback alone so removing the row in the
        # DB doesn't accidentally wipe a key set via .env.
        if settings.get("brave_search_api_key"):
            self.brave_search_api_key = settings["brave_search_api_key"]

        # Boolean toggles. We treat anything other than the explicit
        # "off" tokens as truthy so an accidentally-stored "True" / "yes"
        # from a different code path still works.
        _OFF = {"0", "false", "no", "off", ""}

        # ── LLM mode (3-way) — new canonical setting ─────────────────
        # Priority order:
        #   1. Explicit llm_mode in DB → use it
        #   2. Else derive from legacy escalation_enabled (pre-llm_mode DBs)
        #   3. Else keep current attribute (env-var default)
        if _s("orchestrator_backend"):
            ob = settings["orchestrator_backend"].strip().lower()
            if ob in {"local", "cloud"}:
                self.orchestrator_backend = ob
        if "orchestrator_cloud_model" in settings:
            self.orchestrator_cloud_model = (settings["orchestrator_cloud_model"] or "").strip()

        if _s("llm_mode"):
            raw_mode = settings["llm_mode"].strip().lower()
            if raw_mode in {"local", "mixed", "cloud"}:
                self.llm_mode = raw_mode
            # Out-of-range values are silently clamped to whatever was
            # already loaded — avoids a settings-corruption restart loop.
        elif "escalation_enabled" in settings:
            on = str(settings["escalation_enabled"]).strip().lower() not in _OFF
            self.llm_mode = "mixed" if on else "local"

        # Legacy bool is now a pure derivative of llm_mode. Semantics:
        # "may escalation.resolve() actually call the cloud LLM?"
        #   local → No (privacy guardrail)
        #   mixed → Yes (it's the failure fallback)
        #   cloud → Yes (it's the PRIMARY execution path — bug fix
        #               for the earlier "only mixed" derivation, which
        #               left cloud mode tripping _escalation_blocked()
        #               and returning a disabled-message instead of
        #               actually answering)
        self.escalation_enabled = (self.llm_mode != "local")
        if "streaming_enabled" in settings:
            self.streaming_enabled = (
                str(settings["streaming_enabled"]).strip().lower() not in _OFF
            )
        if "verification_enabled" in settings:
            self.verification_enabled = (
                str(settings["verification_enabled"]).strip().lower() not in _OFF
            )

        v = _f("escalation_threshold")
        if v is not None:
            self.escalation_confidence_threshold = v

        v2 = _i("escalation_failure_limit")
        if v2 is not None:
            self.escalation_failure_limit = v2

        v3 = _i("gemma_max_tokens")
        if v3 is not None:
            self.gemma_max_tokens = v3

        v4 = _i("qwen_max_tokens")
        if v4 is not None:
            self.qwen_max_tokens = v4

        vgt = _f("gemma_temperature")
        if vgt is not None:
            self.gemma_temperature = vgt
        vqt = _f("qwen_temperature")
        if vqt is not None:
            self.qwen_temperature = vqt

        v5 = _f("skill_match_threshold")
        if v5 is not None:
            self.skill_match_threshold = v5

        v6 = _i("skill_promotion_threshold")
        if v6 is not None:
            self.skill_promotion_threshold = v6

        if "intent_classifier_enabled" in settings:
            self.intent_classifier_enabled = (
                str(settings["intent_classifier_enabled"]).strip().lower() not in _OFF
            )

        if "react_lane_enabled" in settings:
            self.react_lane_enabled = (
                str(settings["react_lane_enabled"]).strip().lower() not in _OFF
            )

        vsd = _i("skill_auto_detect_min_repeats")
        if vsd is not None:
            self.skill_auto_detect_min_repeats = max(0, vsd)
        vss = _f("skill_auto_detect_similarity")
        if vss is not None:
            self.skill_auto_detect_similarity = max(0.0, min(1.0, vss))

        vdp = _i("default_priority")
        if vdp is not None:
            # Clamp 1–10 to match the Pydantic constraint on Task.priority.
            self.default_priority = max(1, min(10, vdp))

        vaa = _i("approval_auto_approve_after")
        if vaa is not None:
            # Clamp 0–300 — 0 = disabled, 300 = the existing
            # rejection-timeout ceiling. Anything higher and the agent
            # could deadlock waiting on a phantom approval that's about
            # to flip to auto-approve anyway.
            self.approval_auto_approve_after = max(0, min(300, vaa))

        vwt = _i("approval_wait_timeout")
        if vwt is not None:
            # Clamp 60 s – 7 days. Under 60 s the gate is useless (you
            # can't realistically click in time); a waiting approval
            # costs only a coroutine, so the upper bound is generous.
            self.approval_wait_timeout = max(60, min(604800, vwt))

        v7 = _i("subtask_timeout")
        if v7 is not None:
            self.subtask_timeout = v7

        v8 = _i("shell_silence_timeout")
        if v8 is not None:
            self.shell_silence_timeout = v8

        if _s("agent_workspace_dir"):
            # Always store as absolute — keeps every downstream resolution
            # consistent regardless of what cwd uvicorn happens to be in.
            self.agent_workspace_dir = os.path.abspath(settings["agent_workspace_dir"])

        if "session_workspace_isolation" in settings:
            self.session_workspace_isolation = (
                str(settings["session_workspace_isolation"]).strip().lower() not in _OFF
            )

        if "printer_name" in settings:
            self.printer_name = (settings["printer_name"] or "").strip()
        for k in ("ha_url", "ha_token", "ha_language", "ha_confirm_domains", "xiaoai_entity",
                  "claude_code_bin", "claude_code_default_dir", "claude_code_allowed_tools",
                  "google_client_id", "google_client_secret",
                  "watch_typhoon", "watch_meeting", "watch_offline", "watch_mail",
                  "watch_quiet_hours", "watch_meeting_minutes", "watch_offline_minutes", "watch_offline_ignore"):
            if k in settings:
                setattr(self, k, (settings[k] or "").strip())
        if (settings.get("claude_code_timeout") or "").strip().isdigit():
            self.claude_code_timeout = max(60, min(14400, int(settings["claude_code_timeout"])))
        if (settings.get("print_max_copies") or "").strip().isdigit():
            self.print_max_copies = max(1, min(200, int(settings["print_max_copies"])))

        # Notification credentials — strings only (port parsed as int).
        for k in ("telegram_bot_token", "telegram_default_chat_id",
                  "telegram_inbound_chat_id_whitelist",
                  "smtp_host", "smtp_user", "smtp_password", "smtp_from",
                  "webhook_secret"):
            if k in settings:
                setattr(self, k, settings[k] or "")
        # Inbound bridge toggle — bool, accepts the conventional
        # truthy strings. Without this branch, the polling loop sees
        # `inbound disabled in Settings` at every restart even when
        # the user ticked the box in the UI; we caught this in real
        # use on 2026-06-03 with a server log clearly saying "Settings
        # loaded from DB" followed by "inbound bridge NOT started".
        if "telegram_inbound_enabled" in settings:
            self.telegram_inbound_enabled = (
                str(settings["telegram_inbound_enabled"]).strip().lower()
                in {"1", "true", "yes", "on"}
            )
        smtp_port_val = _i("smtp_port")
        if smtp_port_val is not None:
            self.smtp_port = smtp_port_val


# Module-level singleton
config = Config()
