#!/usr/bin/env python3
"""
core/model_discovery.py — Inference server auto-discovery, hardware-based
"fastest accurate" recommendation/tuning, and official Google / Kaggle Gemma sourcing.
"""
from __future__ import annotations

import json
import os
import platform
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional

import config
from core.harness import auto_tune_environment
from core.model_manager import resolve_model_choice
from core.residency import ModelResidencyManager
from core.telemetry import get_system_metrics


def list_omlx_models() -> List[Dict[str, str]]:
    """Query the configured OpenAI-compatible/universal server (/v1/models) and return model entries."""
    api_key = ModelResidencyManager._resolve_omlx_api_key()
    headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
    try:
        req = urllib.request.Request(f"{config.OMLX_URL}/v1/models", headers=headers, method="GET")
        with urllib.request.urlopen(req, timeout=1.0) as resp:
            payload = json.loads(resp.read().decode("utf-8")) or {}
    except Exception:
        return []
    entries: List[Dict[str, str]] = []
    for item in payload.get("data", []):
        if not isinstance(item, dict):
            continue
        mid = str(item.get("id") or "").strip()
        if not mid or mid.lower() == "nova-claw":
            continue
        entries.append({"id": mid, "owned_by": str(item.get("owned_by") or "server")})
    entries.sort(key=lambda e: (0 if e["id"] == "evr-local" else 1, e["id"].lower()))
    return entries


def discover_inference_servers() -> List[Dict[str, Any]]:
    """Probe EVR Universe and list the models it actually advertises at /v1/models."""
    mgr = ModelResidencyManager.__new__(ModelResidencyManager)
    mgr.model_name = config.DEFAULT_MODEL
    probe = mgr._probe_omlx_status()
    models: List[str] = []
    if probe.get("status") == "available":
        models = [entry["id"] for entry in list_omlx_models()]
    return [{
        "backend": "omlx",
        "available": probe.get("status") == "available",
        "status": probe.get("status", "unavailable"),
        "endpoint": config.OMLX_URL,
        "detail": probe.get("detail", ""),
        "models": models,
    }]


def apply_fastest_accurate_tuning(repo_id: str, persist: bool = True) -> Dict[str, Any]:
    """Tune the runtime for the selected EVR model; model-specific sampling is preserved."""
    tuned = auto_tune_environment(repo_id, persist=False)
    tuned["goal"] = "fastest_accurate"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    if persist:
        try:
            config.MODEL_STATE_PATH.write_text(json.dumps(tuned, indent=2), encoding="utf-8")
        except Exception:
            pass
    return tuned


def recommend_best_model(
    *,
    goal: str = "fastest_accurate",
    metrics: Optional[Dict[str, Any]] = None,
    servers: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Recommend an EVR model that the live server actually advertises (never a catalog-only phantom)."""
    hw = metrics if metrics is not None else get_system_metrics()
    avail_mb = float(hw.get("avail_ram_mb", 0.0))
    total_mb = float(hw.get("total_ram_mb", getattr(config, "TOTAL_RAM_MB", 32768.0)))
    srv_list = servers if servers is not None else discover_inference_servers()
    srv_map = {s["backend"]: s for s in srv_list}

    hardware = {
        "os": os.uname().sysname,
        "arch": platform.machine(),
        "total_ram_mb": round(total_mb, 1),
        "avail_ram_mb": round(avail_mb, 1),
        "swap_used_mb": round(float(hw.get("swap_used_mb", 0.0)), 1),
    }

    evr = srv_map.get("omlx", {})
    advertised = list(evr.get("models") or [])
    advertised_set = set(advertised)

    chosen_key: Optional[str] = None
    for key in ("evr-qwen", "evr-local", "evr-auto", "evr-chat", "evr-code"):
        entry = config.MODEL_CATALOG.get(key)
        if not entry:
            continue
        model_id = entry.get("omlx_id") or entry.get("repo_id")
        if model_id not in advertised_set:
            continue
        needed = int(entry.get("required_memory_mb", 0)) + config.RESERVE_RAM_MB
        if avail_mb >= needed:
            chosen_key = key
            break

    verified = chosen_key is not None
    if chosen_key is None and advertised:
        chosen_key = advertised[0]
        verified = True
    if chosen_key is None:
        # No live server: name the catalog default but mark it unverified.
        chosen_key = "evr-auto"

    resolved = resolve_model_choice(chosen_key)
    tuning = apply_fastest_accurate_tuning(resolved["repo_id"], persist=False)
    return {
        "goal": goal,
        "recommended_key": chosen_key,
        "recommended_model": resolved["repo_id"],
        "recommended_backend": "omlx",
        "recommended_verified": verified and resolved["repo_id"] in advertised_set,
        "advertised_models": advertised,
        "hardware": hardware,
        "tuning": tuning,
        "servers": srv_list,
    }


def _model_picker_rank_and_tag(model_id: str) -> tuple[int, str]:
    low = model_id.lower()
    if low == "evr-qwen":
        return (0, "EVR-Qwen · MLX 4-bit · benchmark")
    if low == "evr-local":
        return (1, "EVR v3 DeltaNet · Metal · native")
    if "qwen" in low and "mlx" in low:
        return (2, "MLX")
    if low.startswith(("mlx-community/", "omlx/", "lmstudio-community/", "mlx-server/")) or "-mlx" in low:
        return (2, "MLX")
    if low.startswith(("llamacpp/", "llamacpp-live/", "ollama/", "ollama-live/")):
        return (3, "GGUF / Ollama")
    if low == "evr/auto":
        return (4, "EVR auto · router")
    if low.startswith("evr/"):
        return (5, "EVR native")
    if "engram" in low:
        return (6, "Engram agent")
    return (7, "provider")


def choose_universal_model(evr_url: Optional[str] = None) -> Optional[str]:
    """List models from the EVR Universal Server and let the user pick one interactively."""
    prev_url = config.OMLX_URL
    if evr_url:
        config.OMLX_URL = evr_url.rstrip("/")
    try:
        models = list_omlx_models()
    finally:
        config.OMLX_URL = prev_url

    if not models:
        print(f"No models found at EVR Universal Server ({(evr_url or prev_url).rstrip('/')}).")
        return None

    models.sort(key=lambda e: (_model_picker_rank_and_tag(e["id"])[0], e["id"].lower()))
    ids = [m["id"] for m in models]

    preferred = os.getenv("NOVA_MODEL") or config.DEFAULT_MODEL or ""
    if preferred and preferred in ids and (preferred == "evr-local" or not preferred.startswith("evr")):
        default_id = preferred
    else:
        default_id = ids[0]

    if not os.isatty(0) or len(models) == 1:
        return default_id

    print(f"\nEVR Universal Server models ({(evr_url or prev_url).rstrip('/')}):")
    for idx, entry in enumerate(models, 1):
        mid = entry["id"]
        _, tag = _model_picker_rank_and_tag(mid)
        mark = "*" if mid == default_id else " "
        print(f"  {mark} [{idx}] {mid}  ({tag})")

    try:
        choice = input(f"Select model [1-{len(models)} or id, Enter for {default_id}]: ").strip()
    except (EOFError, KeyboardInterrupt):
        print()
        return None

    if not choice:
        return default_id
    if choice.isdigit():
        idx = int(choice) - 1
        if 0 <= idx < len(models):
            return models[idx]["id"]
    if choice in ids:
        return choice
    print(f"Unknown model selection '{choice}', using {default_id}.")
    return default_id
