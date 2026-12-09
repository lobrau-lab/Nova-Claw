#!/usr/bin/env python3
"""
Nova-Claw - Model Manager, Auto-Tuner & Downloader
Provides model discovery, selection, environment auto-tuning, and CLI downloading
for Gemma, Qwen, DeepSeek, and gpt-oss (get-oss).
"""

import json
import os
import subprocess
import sys
import importlib.util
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
    """Resolves a shorthand family name ('gemma', 'qwen', 'deepseek', 'gpt-oss', 'get-oss') or repo ID."""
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
    if family in config.MODEL_CATALOG:
        base = dict(config.MODEL_CATALOG[family])
    else:
        base = dict(config.MODEL_CATALOG["qwen"])
        base["backend"] = config.MODEL_BACKEND
        base["required_memory_mb"] = 0
    base["repo_id"] = clean
    base["family"] = family
    return base


def resolve_local_model_path(choice: str) -> str:
    """Return a local model directory if weights exist in DeepClaw_Models or HF cache, otherwise the repo ID/choice."""
    raw = (choice or "").strip()
    if " -> " in raw:
        _, right = raw.split(" -> ", 1)
        right_path = Path(right.strip()).expanduser()
        if right_path.is_dir():
            raw = str(right_path)
    clean = _normalize_model_choice(raw)
    if not clean:
        return clean
    candidate = Path(raw).expanduser()
    if candidate.is_dir():
        snapshots = candidate / "snapshots"
        if snapshots.is_dir():
            try:
                snaps = sorted([p for p in snapshots.iterdir() if p.is_dir()])
                if snaps:
                    return str(snaps[-1])
            except OSError:
                pass
        return str(candidate)
    safe_folder = clean.replace("/", "--")
    local_dir = Path(config.MODELS_DIR).expanduser() / safe_folder
    if local_dir.is_dir():
        try:
            if any(local_dir.iterdir()):
                return str(local_dir)
        except OSError:
            pass
    return clean


def check_model_requirements(choice: str, backend: Optional[str] = None) -> Dict[str, Any]:
    resolved = resolve_model_choice(choice)
    selected_backend = (backend or resolved.get("backend") or config.MODEL_BACKEND).lower()
    required = int(resolved.get("required_memory_mb", 0))
    metrics = get_system_metrics()
    available = float(metrics.get("avail_ram_mb", 0.0))
    backend_module = "mlx_vlm" if selected_backend == "embedded" else "mlx_lm" if selected_backend == "mlx" else None
    backend_available = backend_module is None or importlib.util.find_spec(backend_module) is not None
    needed_mb = required + config.RESERVE_RAM_MB if required else 0.0
    enough_memory = available >= needed_mb if required else True
    reasons = []
    if not backend_available:
        reasons.append(f"backend package '{backend_module}' is not installed")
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


def discover_local_models() -> List[Dict[str, Any]]:
    """Scans local directories (~/Desktop, ~/Desktop/DeepClaw_Models, ~/.cache/huggingface) for downloaded models."""
    found: List[Dict[str, Any]] = []
    search_roots = [
        config.MODELS_DIR,
        config.DESKTOP_DIR,
        Path.home() / ".cache" / "huggingface" / "hub",
    ]
    seen = set()
    for root in search_roots:
        if not root.exists():
            continue
        try:
            for item in root.iterdir():
                if not item.is_dir() or item.name.startswith("."):
                    continue
                low = item.name.lower()
                if any(k in low for k in ("qwen", "gemma", "deepseek", "gpt-oss", "get-oss", "llama", "mlx")):
                    resolved = str(item.resolve())
                    if resolved not in seen:
                        seen.add(resolved)
                        found.append({
                            "name": item.name,
                            "path": resolved,
                            "family": detect_model_family(item.name),
                        })
        except Exception:
            continue
    return found


def select_and_tune_model(choice: str, backend: Optional[str] = None, persist: bool = True) -> Dict[str, Any]:
    """Selects the requested model, updates config, and auto-tunes the runtime environment."""
    resolved = resolve_model_choice(choice)
    repo_id = resolved["repo_id"]
    chosen_backend = (backend or resolved.get("backend") or config.MODEL_BACKEND).lower()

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
    """
    Downloads a chosen model (Gemma, Qwen, DeepSeek, gpt-oss / get-oss, or HF repo ID)
    into ~/Desktop/DeepClaw_Models/<model_name> and auto-tunes the environment.
    """
    resolved = resolve_model_choice(choice)
    repo_id = resolved["repo_id"]
    revision = revision or os.getenv("NOVA_MODEL_REVISION")
    if not revision:
        return {
            "status": "FAILED",
            "repo_id": repo_id,
            "error": "Model downloads require an immutable revision (pass --model-revision or set NOVA_MODEL_REVISION).",
        }
    safe_folder = repo_id.replace("/", "--")
    dest_root = Path(target_dir or config.MODELS_DIR).expanduser()
    dest_root.mkdir(parents=True, exist_ok=True)
    dest_path = dest_root / safe_folder

    # Allow online download explicitly when user runs the download command
    os.environ.pop("HF_HUB_OFFLINE", None)

    try:
        from huggingface_hub import snapshot_download
        local_dir = snapshot_download(
            repo_id=repo_id,
            local_dir=str(dest_path),
            revision=revision,
        )
        tuned = select_and_tune_model(str(local_dir), persist=True)
        return {
            "status": "DOWNLOADED",
            "repo_id": repo_id,
                "local_path": str(local_dir),
                "revision": revision,
            "auto_tuned": tuned,
        }
    except ImportError:
        # Fallback to huggingface-cli or ollama pull if huggingface_hub is not imported
        cmd = [sys.executable, "-m", "huggingface_hub.commands.huggingface_cli", "download", repo_id, "--revision", revision, "--local-dir", str(dest_path)]
        if additional_flags:
            cmd.extend(additional_flags)
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=1800)
            if proc.returncode == 0:
                tuned = select_and_tune_model(str(dest_path), persist=True)
                return {
                    "status": "DOWNLOADED",
                    "repo_id": repo_id,
                    "local_path": str(dest_path),
                    "revision": revision,
                    "auto_tuned": tuned,
                }
            return {
                "status": "FAILED",
                "repo_id": repo_id,
                "error": (proc.stderr or proc.stdout).strip(),
            }
        except Exception as exc:
            return {"status": "FAILED", "repo_id": repo_id, "error": str(exc)}
    except Exception as exc:
        return {"status": "FAILED", "repo_id": repo_id, "error": str(exc)}
