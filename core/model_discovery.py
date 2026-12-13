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
    for key in ("evr-auto", "evr-chat", "evr-code"):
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
