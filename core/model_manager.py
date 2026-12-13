#!/usr/bin/env python3
"""
Nova-Claw - Model Manager, Auto-Tuner & Downloader
Provides model discovery, selection, environment auto-tuning, and CLI downloading
for Gemma, Qwen, DeepSeek, and gpt-oss (get-oss).
"""

import json
import os
from pathlib import Path
from typing import Dict, Any, List, Optional
import config
from core.harness import auto_tune_environment, detect_model_family, get_harness_profile
from core.telemetry import get_system_metrics


def _normalize_model_choice(choice: str) -> str:
    clean = (choice or "").strip()
    if " -> " in clean:
        left, right = clean.split(" -> ", 1)
        right_path = Path(right.strip()).expanduser()
        if right_path.is_dir():
            return str(right_path)
        clean = left.strip()
    if clean.startswith("models--") and clean.count("--") >= 2:
        org, repo = clean[len("models--"):].split("--", 1)
        return f"{org}/{repo}"
    return clean


def resolve_model_choice(choice: str) -> Dict[str, Any]:
    """Resolve a catalog alias to its entry, or an arbitrary EVR server model ID.

    Exact catalog matches (including archived embedded/MLX entries) are returned as-is
    so `select_and_tune_model` can refuse them explicitly. Anything else is treated as
    a server model ID served by EVR Universe.
    """
    clean = _normalize_model_choice(choice)
    low = clean.lower()
    for key, entry in config.MODEL_CATALOG.items():
        repo_id = str(entry.get("repo_id", "")).lower()
        omlx_id = str(entry.get("omlx_id", "")).lower()
        aliases = [a.lower() for a in entry.get("aliases", [])]
        if (
            low == key
            or low in aliases
            or (repo_id and (low == repo_id or low.endswith("/" + repo_id.replace("/", "--"))))
            or (omlx_id and low == omlx_id)
        ):
            return dict(entry)
    family = detect_model_family(clean)
    base = dict(config.MODEL_CATALOG["evr-chat"])
    base["repo_id"] = clean
    base["omlx_id"] = clean
    base["family"] = family
    base["backend"] = "omlx"
    base["aliases"] = [clean]
    base["description"] = f"EVR Universe server model '{clean}'"
    base["required_memory_mb"] = 0
    return base


def check_model_requirements(choice: str, backend: Optional[str] = None) -> Dict[str, Any]:
    resolved = resolve_model_choice(choice)
    selected_backend = (backend or resolved.get("backend") or config.MODEL_BACKEND).lower()
    required = int(resolved.get("required_memory_mb", 0))
    metrics = get_system_metrics()
    available = float(metrics.get("avail_ram_mb", 0.0))
    backend_available = selected_backend in config.VALID_MODEL_BACKENDS
    needed_mb = required + config.RESERVE_RAM_MB if required else 0.0
    enough_memory = available >= needed_mb if required else True
    reasons = []
    if not backend_available:
        reasons.append(
            f"backend '{selected_backend}' requires the archived embedded/MLX runtime; "
            "only EVR Universe ('omlx') is supported"
        )
    if not enough_memory:
        reasons.append(
            f"insufficient available RAM ({available:.0f} MB free+inactive < {needed_mb:.0f} MB required for {resolved['repo_id']})"
        )
    return {
        "model_name": resolved["repo_id"],
        "family": resolved.get("family", "default"),
        "variant": resolved.get("variant", ""),
        "backend": selected_backend,
        "required_memory_mb": required,
        "available_memory_mb": round(available, 1),
        "backend_available": backend_available,
        "enough_memory": enough_memory,
        "ok": backend_available and enough_memory,
        "reason": "; ".join(reasons),
    }


def select_and_tune_model(choice: str, backend: Optional[str] = None, persist: bool = True) -> Dict[str, Any]:
    """Selects an EVR model, updates config, and auto-tunes the runtime environment."""
    resolved = resolve_model_choice(choice)
    repo_id = resolved["repo_id"]
    catalog_backend = str(resolved.get("backend") or "").lower()
    if catalog_backend and catalog_backend not in config.VALID_MODEL_BACKENDS:
        raise ValueError(
            f"Model '{repo_id}' requires the archived '{catalog_backend}' runtime and cannot be selected. "
            "Nova-Claw is EVR-native; choose evr/auto, evr/evr-model-a-chat, or evr/evr-model-b-code."
        )
    chosen_backend = config.normalize_backend(backend or catalog_backend or config.MODEL_BACKEND)

    config.MODEL_BACKEND = chosen_backend
    config.EMBEDDED_MODEL = repo_id
    config.DEFAULT_MODEL = repo_id
    config.MLX_MODEL_PATH = repo_id
    os.environ["NOVA_MODEL"] = repo_id
    os.environ["NOVA_MODEL_BACKEND"] = chosen_backend

    tuned = auto_tune_environment(repo_id, persist=persist)
    tuned["backend"] = chosen_backend
    tuned["catalog_entry"] = resolved
    tuned["requirements"] = check_model_requirements(choice, backend=chosen_backend)
    if persist:
        try:
            config.MODEL_STATE_PATH.write_text(json.dumps(tuned, indent=2), encoding="utf-8")
        except Exception:
            pass
    from core.residency import ModelResidencyManager
    ModelResidencyManager().switch_model(repo_id, chosen_backend)
    return tuned


def download_model_weights(
    choice: str,
    target_dir: Optional[Path] = None,
    additional_flags: Optional[List[str]] = None,
    revision: Optional[str] = None,
) -> Dict[str, Any]:
    """Model downloads are unsupported: EVR Universe serves weights to Nova-Claw."""
    repo_id = resolve_model_choice(choice)["repo_id"]
    return {
        "status": "UNSUPPORTED",
        "repo_id": repo_id,
        "error": (
            "Model downloads are not supported: Nova-Claw is EVR-native and EVR Universe serves the "
            "weights. Add or start the model in EVR Universe providers.json instead."
        ),
    }

