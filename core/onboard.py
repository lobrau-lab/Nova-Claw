#!/usr/bin/env python3
"""
core/onboard.py — Interactive & scriptable `claw onboard` setup wizard.

Configures:
- EVR Universe inference server (the only supported backend)
- Recommended EVR model that the live server actually advertises
- Global tool privileges (web_search, file_read, file_write, file_edit, shell_exec)
- Assigned workspaces & per-workspace permissions vs. global permissions
- Obsidian vault paths & initial 2nd-brain FTS5 sync
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import config
from core.model_discovery import (
    apply_fastest_accurate_tuning,
    discover_inference_servers,
    recommend_best_model,
)
from core.model_manager import select_and_tune_model
from core.permissions import DEFAULT_GLOBAL_PERMISSIONS, DEFAULT_WORKSPACE_PERMISSIONS, PermissionStore
from skills.obsidian_brain import discover_obsidian_vaults, sync_obsidian_vault


def load_onboard_config(path: Optional[Path] = None) -> Dict[str, Any]:
    cfg_path = Path(path or config.ONBOARD_CONFIG_PATH).expanduser()
    if not cfg_path.exists():
        return {}
    try:
        raw = json.loads(cfg_path.read_text(encoding="utf-8"))
        return raw if isinstance(raw, dict) else {}
    except Exception:
        return {}


def save_onboard_config(data: Dict[str, Any], path: Optional[Path] = None) -> Path:
    cfg_path = Path(path or config.ONBOARD_CONFIG_PATH).expanduser()
    cfg_path.parent.mkdir(parents=True, exist_ok=True)
    cfg_path.write_text(json.dumps(data, indent=2), encoding="utf-8")
    return cfg_path


def apply_onboard_defaults(
    *,
    onboard_path: Optional[Path] = None,
    permissions_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Apply saved onboarding defaults & workspace permissions at CLI startup."""
    import os

    data = load_onboard_config(onboard_path)
    if os.getenv("NOVA_IGNORE_MODEL_STATE") != "1":
        stored_backend = data.get("backend")
        backend_ok = True
        if stored_backend:
            try:
                config.normalize_backend(stored_backend)
            except ValueError:
                backend_ok = False
        if backend_ok:
            if stored_backend and not os.getenv("NOVA_MODEL_BACKEND"):
                config.MODEL_BACKEND = config.normalize_backend(stored_backend)
            explicit_model = os.getenv("NOVA_OMLX_MODEL") or os.getenv("NOVA_MODEL")
            stored_model = str(data.get("model") or "").strip()
            if stored_model and not explicit_model and config.is_evr_model_id(stored_model):
                config.DEFAULT_MODEL = stored_model
                config.EMBEDDED_MODEL = stored_model
                config.MLX_MODEL_PATH = stored_model
                config.OMLX_MODEL = stored_model
    if isinstance(data.get("obsidian_vaults"), list):
        resolved_vaults = [Path(v).expanduser().resolve() for v in data["obsidian_vaults"] if str(v).strip()]
        config.OBSIDIAN_VAULTS = resolved_vaults
    PermissionStore(permissions_path).apply_to_config()
    return data


def _ask_bool(prompt: str, default: bool, input_fn: Callable[[str], str], output_fn: Callable[[str], Any]) -> bool:
    suffix = "Y/n" if default else "y/N"
    ans = (input_fn(f"{prompt} [{suffix}]: ") or "").strip().lower()
    if not ans:
        return default
    if ans in ("y", "yes", "1", "true"):
        return True
    if ans in ("n", "no", "0", "false"):
        return False
    output_fn(f"  Using default ({'yes' if default else 'no'}).")
    return default


def run_onboard(
    *,
    interactive: bool = True,
    apply_defaults: bool = False,
    input_fn: Callable[[str], str] = input,
    output_fn: Callable[[str], Any] = print,
    onboard_path: Optional[Path] = None,
    permissions_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Run the `claw onboard` setup flow and persist defaults."""
    servers = discover_inference_servers()
    rec = recommend_best_model(goal="fastest_accurate", servers=servers)
    vaults = discover_obsidian_vaults()
    perms = PermissionStore(permissions_path)

    if interactive and not apply_defaults:
        output_fn("=== Nova-Claw Onboarding (`claw onboard`) ===")
        hw = rec["hardware"]
        output_fn(
            f"Hardware: {hw['os']} ({hw['arch']}) · {hw['avail_ram_mb']:.0f} MB free+inactive / {hw['total_ram_mb']:.0f} MB UMA"
        )
        output_fn("Detected inference servers:")
        for s in servers:
            models_preview = ", ".join(s["models"][:3]) if s["models"] else "none"
            output_fn(f"  - {s['backend']:<10} [{s['status']}] {s['endpoint']} (models: {models_preview})")

        backend_ans = (
            input_fn(f"Inference server/backend [{rec['recommended_backend']}]: ") or ""
        ).strip().lower()
        try:
            chosen_backend = config.normalize_backend(backend_ans or rec["recommended_backend"])
        except ValueError as exc:
            output_fn(f"  {exc}")
            chosen_backend = config.normalize_backend(rec["recommended_backend"])

        model_ans = (input_fn(f"Default model [{rec['recommended_model']}]: ") or "").strip()
        chosen_model = model_ans or str(rec["recommended_model"])

        output_fn("\nGlobal tool privileges (apply outside assigned workspaces):")
        for cap in ("web_search", "file_read", "file_write", "file_edit", "shell_exec", "obsidian_read", "obsidian_write"):
            cur_val = bool(perms.data["global"].get(cap, DEFAULT_GLOBAL_PERMISSIONS.get(cap, True)))
            perms.set_global(cap, _ask_bool(f"  Allow global {cap}?", cur_val, input_fn, output_fn), persist=False)

        ws_raw = (
            input_fn("\nAssign workspace directories (comma-separated, blank to keep current): ") or ""
        ).strip()
        for item in [p.strip() for p in ws_raw.split(",") if p.strip()]:
            ws_perms = dict(DEFAULT_WORKSPACE_PERMISSIONS)
            output_fn(f"  Permissions for workspace '{item}':")
            for cap in ("file_read", "file_write", "file_edit", "shell_exec", "web_search"):
                ws_perms[cap] = _ask_bool(f"    Allow {cap} in {item}?", ws_perms[cap], input_fn, output_fn)
            approved = perms.assign_workspace(item, ws_perms, persist=False)
            if approved is None:
                output_fn(f"    Skipped '{item}' (too broad or restricted system path).")

        default_vault_str = ", ".join(str(v) for v in vaults)
        vault_raw = (
            input_fn(f"\nObsidian vault paths (comma-separated) [{default_vault_str or 'none'}]: ") or ""
        ).strip()
        chosen_vaults = (
            [str(Path(v.strip()).expanduser().resolve()) for v in vault_raw.split(",") if v.strip()]
            if vault_raw
            else [str(v) for v in vaults]
        )
        sync_now = bool(chosen_vaults) and _ask_bool("Index Obsidian .md notes into 2nd-brain index now?", True, input_fn, output_fn)
    else:
        chosen_backend = str(rec["recommended_backend"])
        chosen_model = str(rec["recommended_model"])
        chosen_vaults = [str(v) for v in vaults]
        sync_now = bool(chosen_vaults)

    perms.save()
    perms.apply_to_config()

    tuned = select_and_tune_model(chosen_model, backend=chosen_backend, persist=True)
    fastest = apply_fastest_accurate_tuning(tuned["model_name"], persist=True)

    synced_vaults: List[Dict[str, Any]] = []
    if sync_now:
        for vp in chosen_vaults:
            try:
                synced_vaults.append(sync_obsidian_vault(vp))
            except Exception as exc:
                synced_vaults.append({"vault": vp, "error": str(exc)})

    onboard_payload = {
        "backend": chosen_backend,
        "model": tuned["model_name"],
        "goal": "fastest_accurate",
        "tuning": fastest,
        "obsidian_vaults": chosen_vaults,
        "global_permissions": perms.data["global"],
        "workspaces": perms.data["workspaces"],
    }
    saved_path = save_onboard_config(onboard_payload, onboard_path)
    config.OBSIDIAN_VAULTS = [Path(v) for v in chosen_vaults]
    return {
        "onboard_path": str(saved_path),
        "permissions_path": str(perms.path),
        "recommendation": rec,
        "config": onboard_payload,
        "obsidian_sync": synced_vaults,
    }


def save_last_run_defaults(
    *,
    last_input: str = "",
    last_output: str = "",
    onboard_path: Optional[Path] = None,
    last_run_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Capture current model/backend/tuning/permissions and last I/O into defaults."""
    fastest = apply_fastest_accurate_tuning(config.DEFAULT_MODEL, persist=True)
    perms = PermissionStore()
    payload = {
        "backend": config.MODEL_BACKEND,
        "model": config.DEFAULT_MODEL,
        "goal": "fastest_accurate",
        "tuning": fastest,
        "obsidian_vaults": [str(v) for v in getattr(config, "OBSIDIAN_VAULTS", [])],
        "global_permissions": perms.data["global"],
        "workspaces": perms.data["workspaces"],
        "last_input": last_input[:500],
        "last_output": last_output[:500],
    }
    save_onboard_config(payload, onboard_path)
    lr_path = Path(last_run_path or config.LAST_RUN_STATE_PATH).expanduser()
    lr_path.parent.mkdir(parents=True, exist_ok=True)
    lr_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def show_all_config() -> Dict[str, Any]:
    return {
        "onboard_config": load_onboard_config(),
        "permissions": PermissionStore().summary(),
        "active_model": config.DEFAULT_MODEL,
        "active_backend": config.MODEL_BACKEND,
        "servers": discover_inference_servers(),
        "obsidian_vaults": [str(v) for v in getattr(config, "OBSIDIAN_VAULTS", [])],
    }


def reset_all_config() -> Dict[str, Any]:
    """Reset all persisted config files (onboard, permissions, model_state) to recommended defaults."""
    for p in (config.ONBOARD_CONFIG_PATH, config.PERMISSIONS_PATH, config.MODEL_STATE_PATH):
        try:
            Path(p).expanduser().unlink(missing_ok=True)
        except Exception:
            pass
    return run_onboard(interactive=False, apply_defaults=True)
