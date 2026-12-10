#!/usr/bin/env python3
"""
core/model_discovery.py — Inference server auto-discovery, hardware-based
"fastest accurate" recommendation/tuning, and official Google / Kaggle Gemma sourcing.
"""
from __future__ import annotations

import importlib.util
import json
import os
import platform
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional

import config
from core.harness import auto_tune_environment
from core.model_manager import discover_local_models, resolve_model_choice
from core.residency import ModelResidencyManager
from core.telemetry import get_system_metrics


GOOGLE_OFFICIAL_SOURCES: Dict[str, Dict[str, str]] = {
    "gemma4": {
        "hf_repo": "google/gemma-4-E4B-it",
        "mlx_repo": "mlx-community/gemma-4-E4B-it-4bit",
        "kaggle_handle": "google/gemma-4/transformers/gemma-4-e4b-it",
    },
    "gemma3": {
        "hf_repo": "google/gemma-3-27b-it",
        "mlx_repo": "mlx-community/gemma-3-27b-it-4bit",
        "kaggle_handle": "google/gemma-3/transformers/gemma-3-27b-it",
    },
    "gemma": {
        "hf_repo": "google/gemma-3-27b-it",
        "mlx_repo": "mlx-community/gemma-3-27b-it-4bit",
        "kaggle_handle": "google/gemma-3/transformers/gemma-3-27b-it",
    },
}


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
    """Probe all local inference backends (embedded, omlx, mlx, ollama) and list selectable models."""
    servers: List[Dict[str, Any]] = []

    has_mlx_vlm = importlib.util.find_spec("mlx_vlm") is not None
    local_models = discover_local_models()
    servers.append({
        "backend": "embedded",
        "available": has_mlx_vlm,
        "status": "available" if has_mlx_vlm else "missing_package",
        "endpoint": "in-process (mlx_vlm)",
        "models": [m["name"] for m in local_models],
    })

    mgr = ModelResidencyManager.__new__(ModelResidencyManager)
    mgr.model_name = config.DEFAULT_MODEL
    omlx_probe = mgr._probe_omlx_status()
    omlx_models: List[str] = []
    if omlx_probe.get("status") == "available" and omlx_probe.get("model"):
        omlx_models = [str(omlx_probe["model"])]
    servers.append({
        "backend": "omlx",
        "available": omlx_probe.get("status") == "available",
        "status": omlx_probe.get("status", "unavailable"),
        "endpoint": config.OMLX_URL,
        "detail": omlx_probe.get("detail", ""),
        "models": omlx_models,
    })

    has_mlx_lm = importlib.util.find_spec("mlx_lm") is not None
    servers.append({
        "backend": "mlx",
        "available": has_mlx_lm,
        "status": "available" if has_mlx_lm else "missing_package",
        "endpoint": "in-process (mlx_lm)",
        "models": [
            entry["repo_id"]
            for entry in config.MODEL_CATALOG.values()
            if entry.get("backend") == "mlx"
        ] if has_mlx_lm else [],
    })

    ollama_url = config.OLLAMA_URL
    ollama_models: List[str] = []
    ollama_status = "unavailable"
    try:
        req = urllib.request.Request(f"{ollama_url}/api/tags", method="GET")
        with urllib.request.urlopen(req, timeout=0.5) as resp:
            payload = json.loads(resp.read().decode("utf-8")) or {}
        ollama_models = [
            m.get("name") for m in payload.get("models", []) if isinstance(m, dict) and m.get("name")
        ]
        ollama_status = "available"
    except Exception:
        pass
    servers.append({
        "backend": "ollama",
        "available": ollama_status == "available",
        "status": ollama_status,
        "endpoint": ollama_url,
        "models": ollama_models,
    })
    return servers


def apply_fastest_accurate_tuning(repo_id: str, persist: bool = True) -> Dict[str, Any]:
    """Tune runtime environment and low-variance sampling for fastest-accurate inference."""
    tuned = auto_tune_environment(repo_id, persist=False)
    tuned["goal"] = "fastest_accurate"
    tuned["temperature"] = min(float(tuned.get("temperature", 0.2)), 0.20)
    tuned["top_p"] = min(float(tuned.get("top_p", 0.85)), 0.90)
    tuned["enable_thinking"] = False
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    if os.uname().sysname == "Darwin":
        os.environ["MLX_METAL_PREALLOCATE"] = "1"
    if persist:
        try:
            config.MODEL_STATE_PATH.write_text(json.dumps(tuned, indent=2), encoding="utf-8")
        except Exception:
            pass
    return tuned


def recommend_best_model(
    *,
    goal: str = "fastest_accurate",
    prefer_official_google: bool = False,
    metrics: Optional[Dict[str, Any]] = None,
    servers: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Recommend the best runnable base model & backend for this Mac's RAM/CPU/GPU and live servers."""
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

    priority = (
        ["gemma4", "gemma3", "qwen3.5", "qwen2.5", "gpt-oss", "deepseek"]
        if prefer_official_google
        else ["qwen3.5", "gemma4", "qwen2.5", "gemma3", "gpt-oss", "deepseek"]
    )

    chosen_key: Optional[str] = None
    chosen_backend: Optional[str] = None
    for key in priority:
        entry = config.MODEL_CATALOG.get(key)
        if not entry:
            continue
        backend = entry.get("backend", "embedded")
        if not srv_map.get(backend, {}).get("available"):
            continue
        needed = int(entry.get("required_memory_mb", 0)) + config.RESERVE_RAM_MB
        if avail_mb >= needed:
            chosen_key = key
            chosen_backend = backend
            break

    if chosen_key is None:
        if srv_map.get("omlx", {}).get("available") and srv_map["omlx"].get("models"):
            chosen_key = srv_map["omlx"]["models"][0]
            chosen_backend = "omlx"
        elif srv_map.get("ollama", {}).get("available") and srv_map["ollama"].get("models"):
            chosen_key = srv_map["ollama"]["models"][0]
            chosen_backend = "ollama"
        else:
            chosen_key = "gemma4" if prefer_official_google else "qwen3.5"
            chosen_backend = "embedded"

    resolved = resolve_model_choice(chosen_key)
    tuning = apply_fastest_accurate_tuning(resolved["repo_id"], persist=False)
    official_key = (
        "gemma4"
        if "gemma-4" in resolved["repo_id"].lower()
        else "gemma3"
        if "gemma" in resolved["repo_id"].lower()
        else None
    )
    return {
        "goal": goal,
        "recommended_key": chosen_key,
        "recommended_model": resolved["repo_id"],
        "recommended_backend": chosen_backend,
        "hardware": hardware,
        "tuning": tuning,
        "official_sources": GOOGLE_OFFICIAL_SOURCES.get(official_key) if official_key else None,
        "servers": srv_list,
    }


def download_official_google_model(
    choice: str = "gemma4",
    *,
    target_dir: Optional[Path] = None,
    revision: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Pull official Google weights directly from Hugging Face (`google/...`), falling back
    to Kaggle (`kagglehub.model_download`) if direct Google HF fails.
    """
    low = (choice or "gemma4").strip().lower()
    src = GOOGLE_OFFICIAL_SOURCES.get(low) or GOOGLE_OFFICIAL_SOURCES["gemma4"]
    hf_repo = src["hf_repo"]
    kaggle_handle = src["kaggle_handle"]
    dest_root = Path(target_dir or config.MODELS_DIR).expanduser()
    dest_root.mkdir(parents=True, exist_ok=True)
    dest_path = dest_root / hf_repo.replace("/", "--")

    hf_error = ""
    try:
        from huggingface_hub import snapshot_download

        kwargs: Dict[str, Any] = {"repo_id": hf_repo, "local_dir": str(dest_path)}
        if revision:
            kwargs["revision"] = revision
        local_dir = snapshot_download(**kwargs)
        tuned = apply_fastest_accurate_tuning(str(local_dir), persist=True)
        return {
            "status": "DOWNLOADED",
            "source": "huggingface:google",
            "repo_id": hf_repo,
            "local_path": str(local_dir),
            "tuning": tuned,
        }
    except Exception as exc:
        hf_error = str(exc)

    try:
        import kagglehub  # type: ignore

        local_dir = kagglehub.model_download(kaggle_handle)
        tuned = apply_fastest_accurate_tuning(str(local_dir), persist=True)
        return {
            "status": "DOWNLOADED",
            "source": "kaggle:google",
            "kaggle_handle": kaggle_handle,
            "local_path": str(local_dir),
            "hf_fallback_reason": hf_error,
            "tuning": tuned,
        }
    except Exception as exc:
        return {
            "status": "FAILED",
            "repo_id": hf_repo,
            "kaggle_handle": kaggle_handle,
            "error": f"Google HF failed ({hf_error}); Kaggle fallback failed ({exc})",
        }


def choose_universal_model(evr_url: str = "http://127.0.0.1:8080") -> Optional[str]:
    """Query EVR universal server (/v1/models) and prompt user to select a system-wide model."""
    prev_url = config.OMLX_URL
    config.OMLX_URL = evr_url.rstrip("/")
    try:
        entries = [
            e for e in list_omlx_models()
            if e["id"] not in ("nova-claw", "engram-threadline", "evr-local")
        ]
    finally:
        config.OMLX_URL = prev_url

    if not entries:
        print(f"No models found on EVR universal server ({evr_url}).")
        return None

    print(f"\n\033[1;36m=== EVR-UNIVERSE UNIVERSAL MODEL LOADER ({evr_url}) ===\033[0m")
    print("  Select a system-wide model to serve into Nova-Claw:\n")
    for idx, entry in enumerate(entries, 1):
        print(f"  [{idx:>2}] {entry['id']}")
    print()

    while True:
        try:
            raw = input(f"\033[1;33mSelect model [1-{len(entries)}] (or 'q' to quit): \033[0m").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return None
        if raw.lower() in ("q", "quit", "exit"):
            return None
        if raw.isdigit():
            idx = int(raw) - 1
            if 0 <= idx < len(entries):
                return entries[idx]["id"]
        elif any(e["id"] == raw for e in entries):
            return raw
        print(f"Invalid selection '{raw}'. Enter a number from 1 to {len(entries)}.")
