#!/usr/bin/env python3
"""
Nova-Claw Configuration
Tailored for Apple Silicon (Mac M5, 32GB Unified Memory Architecture).
Includes +5% tightened safety constraints, Desktop note storage,
model auto-tuning registry, and Whisper / Voice Clone configuration.
"""

import os
import json
import shlex
import urllib.request
from pathlib import Path
from typing import Dict, Any, List, Optional

# System Directories
APP_DIR = Path.home() / ".deepclaw"

# Dedicated Desktop folder for creating notes and saving text/artifacts
DESKTOP_DIR = Path.home() / "Desktop"
DESKTOP_STORAGE_DIR = Path(
    os.getenv("NOVA_DESKTOP_STORAGE_DIR", str(DESKTOP_DIR / "DeepClaw_Notes"))
).expanduser()
RESEARCH_STORAGE_DIR = Path(
    os.getenv("NOVA_RESEARCH_DIR", str(DESKTOP_DIR / "Nova-Claw_Research"))
).expanduser()
SESSION_LOG_DIR = Path(
    os.getenv("NOVA_SESSION_LOG_DIR", str(Path.home() / "projects" / "Nova-Claw_Sessions"))
).expanduser()
SESSION_LOG_ENABLED = os.getenv("NOVA_SESSION_LOG_ENABLED", "1").strip().lower() not in (
    "0",
    "false",
    "no",
    "off",
)

WORKSPACE_ROOTS = [
    Path.home() / "workspace",
    Path.home() / "projects",
    DESKTOP_DIR,
    DESKTOP_STORAGE_DIR,
    Path.home() / "Documents" / "DeepClaw",
    APP_DIR,
    Path("/tmp"),
] + [
    Path(p).expanduser().resolve()
    for p in os.getenv("NOVA_WORKSPACE_ROOTS", "").split(os.pathsep)
    if p.strip()
]
COMPACTOR_ROOTS = [
    Path(p).expanduser().resolve()
    for p in os.getenv("NOVA_COMPACTOR_ROOTS", "").split(os.pathsep)
    if p.strip()
]

def ensure_desktop_storage_dir(subfolder: str = "") -> Path:
    """Ensures the Desktop storage folder exists for notes and saved text."""
    target = DESKTOP_STORAGE_DIR / subfolder if subfolder else DESKTOP_STORAGE_DIR
    try:
        target.mkdir(parents=True, exist_ok=True)
        return target
    except Exception:
        fallback = APP_DIR / "Desktop_Notes" / subfolder if subfolder else APP_DIR / "Desktop_Notes"
        fallback.mkdir(parents=True, exist_ok=True)
        return fallback

def _resolve_safe_db_path(default_path: Path) -> Path:
    env_override = os.getenv("NOVA_DB_PATH")
    if env_override:
        return Path(env_override)
    return default_path

# Database & Storage
DB_PATH = _resolve_safe_db_path(APP_DIR / "nova_memory.db")
TRAINING_DIR = APP_DIR / "training"
SKILLS_DIR = APP_DIR / "skills"
PLUGINS_DIR = APP_DIR / "plugins"
MODELS_DIR = Path(os.getenv("NOVA_MODELS_DIR", str(DESKTOP_DIR / "DeepClaw_Models"))).expanduser()
LOGS_DIR = APP_DIR / "logs"
MEMORY_MARKDOWN_PATH = APP_DIR / "memory.md"
LT_MEMORY_MARKDOWN_PATH = Path(os.getenv("NOVA_LT_MEMORY_PATH", str(APP_DIR / "lt-memory.md"))).expanduser()
MODEL_STATE_PATH = APP_DIR / "model_state.json"
ONBOARD_CONFIG_PATH = Path(os.getenv("NOVA_ONBOARD_CONFIG", str(APP_DIR / "onboard_config.json"))).expanduser()
PERMISSIONS_PATH = Path(os.getenv("NOVA_PERMISSIONS_PATH", str(APP_DIR / "permissions.json"))).expanduser()
OBSIDIAN_VAULTS = [
    Path(p).expanduser().resolve()
    for p in os.getenv("NOVA_OBSIDIAN_VAULTS", "").split(os.pathsep)
    if p.strip()
]
MCP_SERVERS_PATH = Path(os.getenv("NOVA_MCP_SERVERS", str(APP_DIR / "mcp_servers.json"))).expanduser()
LAST_RUN_STATE_PATH = Path(os.getenv("NOVA_LAST_RUN_STATE", str(APP_DIR / "last_run_state.json"))).expanduser()
INDEX_DB_PATH = Path(os.getenv("NOVA_INDEX_DB", str(APP_DIR / "nova_index.db"))).expanduser()

# +5% Tightened Constraint Factor (0.95 ceiling / 1.05 reserve)
STRICTNESS_FACTOR = 0.95
RESERVE_STRICTNESS_FACTOR = 1.05

# 32GB Unified Memory Safety Thresholds (in MB) — tightened by 5%
TOTAL_RAM_MB = 32768.0
MAX_SAFE_RAM_MB = round(28160.0 * STRICTNESS_FACTOR, 1)        # 26752.0 MB (~6.0GB headroom)
RESERVE_RAM_MB = round(3072.0 * RESERVE_STRICTNESS_FACTOR, 1)  # 3225.6 MB minimum reserve before hard throttle
MAX_SWAP_MB = round(2048.0 * STRICTNESS_FACTOR, 1)             # 1945.6 MB swap trigger point
BASE_DYNAMIC_DELAY = round(0.05 * RESERVE_STRICTNESS_FACTOR, 4) # 0.0525s base interval

# Context/memory lifecycle — 64K default baseline (models with 262K profiles scale dynamically)
MAX_CONTEXT_TOKENS = int(os.getenv("NOVA_MAX_CONTEXT_TOKENS", "65536"))
MAX_HISTORY_MESSAGES = max(12, int(os.getenv("NOVA_MAX_HISTORY_MESSAGES", "64")))
CONTEXT_ROLLOVER_RATIO = float(os.getenv("NOVA_CONTEXT_ROLLOVER_RATIO", "0.80"))   # 80% context rollover trigger
CONTEXT_ROLLOVER_FRACTION = float(os.getenv("NOVA_CONTEXT_ROLLOVER_FRACTION", "0.40"))
MEMORY_COMPACTION_INTERVAL_SECONDS = int(os.getenv("NOVA_MEMORY_COMPACTION_INTERVAL", "3420"))  # 5% stricter than 3600
MEMORY_COMPACTION_MAX_CHARS = int(os.getenv("NOVA_MEMORY_MAX_CHARS", "64000"))
MEMORY_INJECT_MAX_CHARS = int(os.getenv("NOVA_MEMORY_INJECT_MAX_CHARS", "4096"))
MAX_AGENT_STEPS = min(950, max(1, int(os.getenv("NOVA_MAX_AGENT_STEPS", "95"))))    # 5% stricter than 100/1000
MAX_COMMAND_TIMEOUT_SECONDS = 1800
DEFAULT_COMMAND_TIMEOUT_SECONDS = min(
    MAX_COMMAND_TIMEOUT_SECONDS,
    max(1, int(os.getenv("NOVA_COMMAND_TIMEOUT_SECONDS", "114"))),                  # 5% stricter than 120s
)
METAL_LEASE_WAIT_SECONDS = max(0.0, float(os.getenv("NOVA_METAL_LEASE_WAIT_SECONDS", "5.0")))
MAX_TOOL_OUTPUT_CHARS = int(os.getenv("NOVA_MAX_TOOL_OUTPUT_CHARS", "16000"))
MAX_TRACE_RESULT_CHARS = int(os.getenv("NOVA_MAX_TRACE_RESULT_CHARS", "8000"))

# KV prefix cache budget — tightened by 5%
KV_CACHE_SLOTS = int(os.getenv("NOVA_KV_SLOTS", "8"))
KV_CACHE_MAX_BYTES = int(MAX_SAFE_RAM_MB * (0.25 * STRICTNESS_FACTOR) * 1024 * 1024)

# Curated Model Catalog for Choice, Download & Auto-Tuning
def _evr_max_tokens(default: int, *, floor: int = 1, ceiling: Optional[int] = None) -> int:
    """Per-model EVR generation budget. NOVA_EVR_MAX_TOKENS overrides catalog defaults."""
    raw = os.getenv("NOVA_EVR_MAX_TOKENS")
    value = default
    if raw not in (None, ""):
        try:
            value = int(raw)
        except ValueError:
            raise ValueError(f"NOVA_EVR_MAX_TOKENS must be an integer, got {raw!r}") from None
    value = max(floor, value)
    if ceiling is not None:
        value = min(ceiling, value)
    return value


MODEL_CATALOG: Dict[str, Dict[str, Any]] = {
    "EVR-LUNI": {
        "family": "evr",
        "variant": "deepseek-v4-pro-qwen3.5-9b-heretic-optiq-4bit",
        "repo_id": "EVR-LUNI",
        "omlx_id": "EVR-LUNI",
        "aliases": ["evr-luni", "evrluni", "luni", "evr-luni:9b"],
        "backend": "omlx",
        "temperature": 0.3,
        "top_p": 0.9,
        "max_tokens": _evr_max_tokens(4096),
        "max_context_tokens": 262144,
        "kv_slots": 4,
        "enable_thinking": False,
        "capabilities": ["coding", "tools", "reasoning", "system", "uncensored"],
        "required_memory_mb": 8400,
        "description": "EVR-LUNI (DeepSeek-V4-Pro-Qwen3.5-9B-UNCENSORED-heretic OptiQ-4bit MLX, 262K ctx) via evrd.",
    },
    "EvrQwenHeretic": {
        "family": "qwen",
        "variant": "qwen3.8-27b-uncensored-q4_k_m",
        "repo_id": "EvrQwenHeretic",
        "omlx_id": "EvrQwenHeretic",
        "aliases": ["evrqwenheretic", "evrqwenheritic", "evr-qwen-heretic", "evr-qwen:heretic"],
        "backend": "omlx",
        "temperature": 0.2,
        "top_p": 0.9,
        "max_tokens": _evr_max_tokens(4096),
        "max_context_tokens": 65536,
        "kv_slots": 4,
        "enable_thinking": False,
        "capabilities": ["coding", "tools", "reasoning", "system", "uncensored"],
        "required_memory_mb": 17200,
        "description": "EvrQwenHeretic (Qwen 3.8 27B Uncensored Q4_K_M noMTP OpenCode-Safe GGUF, 262K capable / 64K default) via evrd.",
    },
    "evr-qwen:3.5": {
        "family": "evr",
        "variant": "qwen3.5-9b-8bit",
        "repo_id": "evr-qwen:3.5",
        "omlx_id": "evr-qwen:3.5",
        "aliases": ["evr-qwen:3.5", "evr-qwen-3.5", "evr-qwen35-9b", "qwen3.5-9b", "qwen35-9b"],
        "backend": "omlx",
        "temperature": 0.2,
        "top_p": 0.9,
        "max_tokens": _evr_max_tokens(4096),
        "max_context_tokens": 262144,
        "kv_slots": 4,
        "enable_thinking": False,
        "capabilities": ["coding", "tools", "reasoning", "system"],
        "required_memory_mb": 10035,
        "description": "EVR-Qwen 3.5 (9B 8-bit MLX daily driver, 262K ctx, native tool calling) via evrd.",
    },
    "evr-qwen:3-coder": {
        "family": "evr",
        "variant": "qwen3-coder-30b-a3b-4bit",
        "repo_id": "evr-qwen:3-coder",
        "omlx_id": "evr-qwen:3-coder",
        "aliases": ["evr-qwen:3-coder", "evr-qwen-3-coder", "evr-qwen3-coder-30b", "qwen3-coder-30b", "qwen3-coder"],
        "backend": "omlx",
        "temperature": 0.2,
        "top_p": 0.8,
        "max_tokens": _evr_max_tokens(4096),
        "max_context_tokens": 262144,
        "kv_slots": 4,
        "enable_thinking": False,
        "capabilities": ["coding", "tools", "reasoning", "system"],
        "required_memory_mb": 17408,
        "description": "EVR-Qwen 3-Coder (30B-A3B MoE 4-bit DWQ MLX heavy coder & teacher) via evrd.",
    },
    "evr-qwen": {
        "family": "evr",
        "variant": "qwen2.5-coder-7b-4bit",
        "repo_id": "evr-qwen",
        "omlx_id": "evr-qwen",
        "aliases": ["evr-qwen", "evr:qwen", "qwen-evr"],
        "backend": "omlx",
        "temperature": 0.25,
        "top_p": 0.8,
        "max_tokens": _evr_max_tokens(2048),
        "max_context_tokens": 32768,
        "kv_slots": 8,
        "enable_thinking": False,
        "capabilities": ["coding", "tools", "reasoning", "system"],
        "required_memory_mb": 4776,
        "description": "EVR-Qwen (4-bit MLX Qwen2.5-Coder-7B-Instruct benchmark & interim workhorse) via evrd.",
    },
    "evr-local": {
        "family": "evr",
        "variant": "v3-deltanet",
        "repo_id": "evr-local",
        "omlx_id": "evr-local",
        "aliases": ["evr-local", "evr:v3", "evr-v3", "evr-v3-200m-code", "evr"],
        "backend": "omlx",
        "temperature": 0.2,
        "top_p": 0.95,
        "max_tokens": _evr_max_tokens(256),
        "max_context_tokens": 4096,
        "kv_slots": 8,
        "enable_thinking": False,
        "capabilities": ["coding", "tools", "system"],
        "required_memory_mb": 350,
        "description": "EVRv3 200M Gated DeltaNet (int8, Metal) native via evrd.",
    },
    "evr-code": {
        "family": "evr",
        "variant": "code",
        "repo_id": "evr/evr-model-b-code",
        "omlx_id": "evr/evr-model-b-code",
        "aliases": ["evr:code", "evr-code", "evr-model-b-code", "evr/evr-model-b-code", "evr:b"],
        "backend": "omlx",
        "temperature": 0.2,
        "top_p": 0.95,
        "max_tokens": _evr_max_tokens(2048),
        "max_context_tokens": 32768,
        "kv_slots": 8,
        "enable_thinking": False,
        "capabilities": ["coding", "tools", "system"],
        "required_memory_mb": 14000,
        "description": "EVR Model B Code (Stage-5 int8) via evrd.",
    },
    "evr-chat": {
        "family": "evr",
        "variant": "chat",
        "repo_id": "evr/evr-model-a-chat",
        "omlx_id": "evr/evr-model-a-chat",
        "aliases": ["evr:chat", "evr-chat", "evr-model-a-chat", "evr/evr-model-a-chat", "evr:a"],
        "backend": "omlx",
        "temperature": 0.7,
        "top_p": 0.95,
        "max_tokens": _evr_max_tokens(512),
        "max_context_tokens": 32768,
        "kv_slots": 8,
        "enable_thinking": False,
        "capabilities": ["chat", "creative"],
        "required_memory_mb": 14000,
        "description": "EVR Model A Chat (Stage-5 int8) via evrd.",
    },
    "evr-auto": {
        "family": "evr",
        "variant": "auto",
        "repo_id": "evr/auto",
        "omlx_id": "evr/auto",
        "aliases": ["evr:auto", "evr-auto", "evr/auto"],
        "backend": "omlx",
        "router_only": True,
        "temperature": 0.4,
        "top_p": 0.95,
        "max_tokens": _evr_max_tokens(512),
        "max_context_tokens": 32768,
        "kv_slots": 8,
        "enable_thinking": False,
        "capabilities": ["routing"],
        "required_memory_mb": 14000,
        "description": "EVR Neural Auto-Router (router-only; delegates generation to a resident EVR/teacher model).",
    },
    "gemma4": {
        "family": "gemma",
        "variant": "gemma4",
        "repo_id": "google/gemma-4-e4b-it",
        "aliases": ["gemma4", "gemma-4", "gemma-4-e4b"],
        "backend": "omlx",
        "temperature": 0.3,
        "top_p": 0.92,
        "max_tokens": _evr_max_tokens(4096),
        "max_context_tokens": 65536,
        "kv_slots": 6,
        "enable_thinking": False,
        "capabilities": ["general", "reasoning", "tools"],
        "required_memory_mb": 8000,
        "description": "Official Google Gemma 4 E4B Instruct (Kaggle google/gemma-4) — fast local teacher & assistant.",
    },
    "gemma4-26b": {
        "family": "gemma",
        "variant": "gemma4-26b",
        "repo_id": "google/gemma-4-26b-a4b-it",
        "aliases": ["gemma4-26b", "gemma-4-26b", "gemma-26b-a4b"],
        "backend": "omlx",
        "temperature": 0.25,
        "top_p": 0.92,
        "max_tokens": _evr_max_tokens(4096),
        "max_context_tokens": 65536,
        "kv_slots": 8,
        "enable_thinking": False,
        "capabilities": ["coding", "reasoning", "tools"],
        "required_memory_mb": 16000,
        "description": "Official Google Gemma 4 26B-A4B MoE (Kaggle google/gemma-4) — high-accuracy coding & reasoning teacher.",
    },
    "gemma": {
        "family": "gemma",
        "variant": "gemma4",
        "repo_id": "google/gemma-4-e4b-it",
        "aliases": ["gemma"],
        "backend": "omlx",
        "temperature": 0.3,
        "top_p": 0.92,
        "max_tokens": _evr_max_tokens(4096),
        "max_context_tokens": 65536,
        "kv_slots": 6,
        "enable_thinking": False,
        "capabilities": ["general", "tools"],
        "required_memory_mb": 8000,
        "description": "Official Google Gemma 4 Instruct (Kaggle google/gemma-4).",
    },
    "gpt-oss": {
        "family": "gpt-oss",
        "variant": "gpt-oss",
        "repo_id": "gpt-oss:20b",
        "aliases": ["gpt-oss", "gpt-oss:20b", "gpt-oss-20b", "get-oss", "gpt_oss", "get_oss", "openai-oss", "gpt"],
        "backend": "omlx",
        "temperature": 0.25,
        "top_p": 0.90,
        "max_tokens": _evr_max_tokens(4096),
        "max_context_tokens": 65536,
        "kv_slots": 8,
        "enable_thinking": False,
        "capabilities": ["structured_tools", "coding", "reasoning"],
        "required_memory_mb": 16000,
        "description": "GPT-OSS 20B — structured tool use, coding, and local distillation teacher.",
    },
    "spacexsi/grok-4.7": {
        "family": "grok",
        "variant": "grok-4.7",
        "repo_id": "spacexsi/grok-4.7",
        "omlx_id": "spacexsi/grok-4.7",
        "aliases": ["grok", "grok-4.7", "spacexsi/grok-4.7", "spacexsi/grok"],
        "backend": "omlx",
        "temperature": 0.3,
        "top_p": 0.95,
        "max_tokens": _evr_max_tokens(128000),
        "max_context_tokens": 500000,
        "kv_slots": 8,
        "enable_thinking": True,
        "capabilities": ["coding", "tools", "reasoning", "system"],
        "required_memory_mb": 0,
        "description": "SpaceXSI Grok 4.7 via evrd Responses API (500K ctx). Select explicitly; local models stay the default.",
    },
}

def _local_omlx_api_key() -> str:
    """Reuse a legacy local oMLX key only as a last-resort compatibility source."""
    settings_path = Path.home() / ".omlx" / "settings.json"
    try:
        settings = json.loads(settings_path.read_text(encoding="utf-8"))
        return str(settings.get("auth", {}).get("api_key", ""))
    except (OSError, ValueError, TypeError):
        return ""

VALID_MODEL_BACKENDS = frozenset({"omlx"})
DEFAULT_EVR_MODEL = "evr/auto"


def normalize_backend(value: Optional[str] = None) -> str:
    """Return the only supported runtime backend ('omlx') or raise an explicit error."""
    candidate = (value if value is not None else os.getenv("NOVA_MODEL_BACKEND", "omlx")) or "omlx"
    candidate = str(candidate).strip().lower()
    if candidate not in VALID_MODEL_BACKENDS:
        raise ValueError(
            f"Unsupported inference backend '{candidate}': Nova-Claw is EVR-native and only 'omlx' "
            f"(EVR Universe at {os.getenv('OMLX_URL', 'http://127.0.0.1:8080')}) is available. "
            "Embedded/MLX/Ollama backends were archived at tag archive/embedded-backends."
        )
    return candidate


def is_grok_model_id(model_name: Optional[str]) -> bool:
    low = str(model_name or "").strip().lower()
    return low.startswith("spacexsi/") or "grok" in low


def is_evr_model_id(model_name: Optional[str]) -> bool:
    """True when a persisted model id belongs to the EVR Universe namespace."""
    low = str(model_name or "").strip().lower()
    return (
        low in {"evr-local", "evr-qwen", "evr-qwen:3.5", "evr-qwen:3-coder", "evrqwenheretic", "evrqwenheritic", "evr-luni", "evrluni"}
        or low.startswith("evr/")
        or low.startswith("evr:")
        or low.startswith("evr-qwen:")
        or is_grok_model_id(low)
    )


def load_persisted_model_state() -> Dict[str, Any]:
    try:
        if MODEL_STATE_PATH.is_file():
            state = json.loads(MODEL_STATE_PATH.read_text(encoding="utf-8"))
            return state if isinstance(state, dict) else {}
    except Exception:
        pass
    return {}

# Model & Neural Runtime
MODEL_BACKEND = normalize_backend(os.getenv("NOVA_MODEL_BACKEND"))
OMLX_URL = os.getenv("OMLX_URL", "http://127.0.0.1:8080").rstrip("/")
OMLX_API_KEY = os.getenv("OMLX_API_KEY") or _local_omlx_api_key()
ENABLE_OFFLINE_FALLBACK = os.getenv("NOVA_ENABLE_OFFLINE_FALLBACK", "0") == "1"
ENABLE_EXTERNAL_SKILLS = os.getenv("NOVA_ENABLE_EXTERNAL_SKILLS", "1") == "1"
ENABLE_DYNAMIC_SKILLS = os.getenv("NOVA_ENABLE_DYNAMIC_SKILLS", "0") == "1"
AUTO_TUNE_ENABLED = os.getenv("NOVA_AUTO_TUNE", "1") == "1"
MODEL_ROUTING_MODE = os.getenv("NOVA_MODEL_ROUTING", "auto").lower()


_NON_CHAT_MODEL_TOKENS = (
    "embed", "bge-", "e5-", "minilm", "rerank", "whisper", "kokoro", "tts",
    "flux", "sdxl", "diffusion",
)


def list_advertised_chat_models() -> List[str]:
    """Return chat model ids currently advertised by evrd at /v1/models."""
    api_key = os.getenv("OMLX_API_KEY") or OMLX_API_KEY or _local_omlx_api_key()
    headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
    url = (os.getenv("OMLX_URL") or OMLX_URL).rstrip("/") + "/v1/models"
    try:
        req = urllib.request.Request(url, headers=headers, method="GET")
        with urllib.request.urlopen(req, timeout=1.0) as resp:
            payload = json.loads(resp.read().decode("utf-8")) or {}
    except Exception:
        return []
    ids: List[str] = []
    for item in payload.get("data", []) if isinstance(payload, dict) else []:
        if not isinstance(item, dict):
            continue
        mid = str(item.get("id") or "").strip()
        if not mid or mid.lower() == "nova-claw":
            continue
        low = mid.lower()
        if any(token in low for token in _NON_CHAT_MODEL_TOKENS):
            continue
        ids.append(mid)
    return ids


def _saved_runtime_model() -> str:
    saved = load_persisted_model_state()
    saved_model = str(saved.get("model_name", "")).strip()
    saved_backend = str(saved.get("backend", "")).lower()
    # Archived/invalid backends must not override the active runtime.
    # Non-EVR ids such as mlx-community/gpt-oss-20b-MXFP4-Q8 are valid when
    # the persisted backend is omlx (or omitted).
    if saved_model and (not saved_backend or saved_backend in VALID_MODEL_BACKENDS):
        return saved_model
    return ""


def resolve_launcher_model(advertised: Optional[List[str]] = None) -> str:
    """Precedence: existing NOVA_MODEL env > saved model_state > evrd /v1/models.

    Does not invent a model id that the server is not advertising when a live
    model list is available.
    """
    explicit = os.getenv("NOVA_OMLX_MODEL") or os.getenv("NOVA_MODEL")
    if explicit and explicit.strip():
        return explicit.strip()
    if os.getenv("NOVA_IGNORE_MODEL_STATE") != "1":
        saved_model = _saved_runtime_model()
        if saved_model:
            return saved_model
    listed = list(advertised) if advertised is not None else list_advertised_chat_models()
    if listed:
        return listed[0]
    return ""


def _resolve_default_model() -> str:
    """Precedence: NOVA_OMLX_MODEL > NOVA_MODEL > saved model_state > listed/offline default."""
    resolved = resolve_launcher_model(advertised=[])
    if resolved:
        return resolved
    return DEFAULT_EVR_MODEL


DEFAULT_MODEL = _resolve_default_model()
OMLX_MODEL = DEFAULT_MODEL
# Legacy aliases kept so third-party callers do not break; both now point at the EVR model.
EMBEDDED_MODEL = DEFAULT_MODEL
MLX_MODEL_PATH = DEFAULT_MODEL

# Retained for callers that still use the legacy Ollama configuration name.
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://127.0.0.1:11434")

# BrightKB offline knowledge utility-belt server
BRIGHTKB_URL = os.getenv("NOVA_BRIGHTKB_URL", "http://127.0.0.1:9835").rstrip("/")
BRIGHTKB_TIMEOUT_SECONDS = float(os.getenv("NOVA_BRIGHTKB_TIMEOUT", "5.0"))
if os.getenv("NOVA_OFFLINE", "0") == "1":
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
MODEL_KEEP_ALIVE = 99

# Voice, Open-Source Whisper STT & Voice Clone TTS
WAKE_WORDS = ["nova", "hey nova", "claw", "deepclaw"]
VOICE_NAME = os.getenv("NOVA_VOICE_NAME", "Samantha")
SPEECH_INPUT_DEVICE = os.getenv("NOVA_SPEECH_INPUT_DEVICE") or None
WHISPER_MODEL = os.getenv("NOVA_WHISPER_MODEL", "base.en")
WHISPER_BACKEND = os.getenv("NOVA_WHISPER_BACKEND", "auto")  # auto | whisperkit_ane | mlx_whisper | openai_whisper | faster_whisper | whisper_cpp
TTS_BACKEND = os.getenv("NOVA_TTS_BACKEND", "auto")          # auto | voice_clone | mlx_audio | xtts | piper | macos_say
VOICE_CLONE_MODEL = os.getenv("NOVA_VOICE_CLONE_MODEL", "")  # e.g. mlx-community/F5-TTS or chatterbox or xtts_v2
VOICE_CLONE_REF_AUDIO = os.getenv("NOVA_VOICE_CLONE_REF", "")
VOICE_CLONE_REF_TEXT = os.getenv("NOVA_VOICE_CLONE_TEXT", "")
VOICE_MODE = os.getenv("NOVA_VOICE_MODE", "hands-free")
VOICE_RECORD_SECONDS = int(os.getenv("NOVA_VOICE_RECORD_SECONDS", "4"))
ADDITIONAL_FLAGS: List[str] = shlex.split(os.getenv("NOVA_ADDITIONAL_FLAGS", ""))

def parse_additional_flags(raw_flags: Any) -> List[str]:
    """Parses --additional-flags strings or lists into clean token lists."""
    if not raw_flags:
        return []
    if isinstance(raw_flags, str):
        return shlex.split(raw_flags)
    if isinstance(raw_flags, (list, tuple)):
        out: List[str] = []
        for item in raw_flags:
            out.extend(shlex.split(str(item)))
        return out
    return []

# Computer Control Safety (+5% stricter path and argument validation)
RESTRICTED_SYSTEM_PATHS = [
    "/System", "/usr/bin", "/usr/sbin", "/bin", "/sbin",
    "/Applications/Utilities", "/private/var", "/private/etc",
    "/Library/LaunchDaemons", "/Library/Security",
]
