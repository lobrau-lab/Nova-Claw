#!/usr/bin/env python3
"""
core/config_manager.py — Unified `claw-config` control plane.

Provides versioned configuration snapshots, SHA-256 effective hashing,
lock/unlock drift protection, pre-reset backups, secret redaction,
and Fast / Accurate / Safe-Mutation runtime profiles.
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import config
from core.onboard import load_onboard_config, reset_all_config, save_onboard_config
from core.permissions import PermissionStore


CONFIG_SCHEMA_VERSION = 1

RUNTIME_PROFILES: Dict[str, Dict[str, Any]] = {
    "fast": {
        "temperature": 0.15,
        "top_p": 0.85,
        "enable_thinking": False,
        "max_tokens": 1024,
        "fts_top_k": 4,
        "verify_second_pass": False,
        "require_arbiter": True,
    },
    "accurate": {
        "temperature": 0.20,
        "top_p": 0.90,
        "enable_thinking": True,
        "max_tokens": 2048,
        "fts_top_k": 8,
        "verify_second_pass": True,
        "require_arbiter": True,
    },
    "safe_mutation": {
        "temperature": 0.10,
        "top_p": 0.80,
        "enable_thinking": True,
        "max_tokens": 1536,
        "fts_top_k": 6,
        "verify_second_pass": True,
        "require_arbiter": True,
    },
}

_SECRET_MARKERS = ("KEY", "TOKEN", "SECRET", "PASSWORD", "CREDENTIAL")


class ConfigLockedError(RuntimeError):
    """Raised when mutating configuration while `claw-config lock` is active."""


def _redact_env_overrides() -> Dict[str, str]:
    overrides: Dict[str, str] = {}
    for k, v in sorted(os.environ.items()):
        if not (k.startswith("NOVA_") or k.startswith("OMLX_") or k.startswith("HF_")):
            continue
        if any(m in k.upper() for m in _SECRET_MARKERS):
            overrides[k] = "[REDACTED]" if v else ""
        else:
            overrides[k] = v
    return overrides


def _git_head_short() -> str:
    try:
        proc = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=str(config.APP_DIR),
            capture_output=True,
            text=True,
            timeout=2.0,
        )
        return proc.stdout.strip() if proc.returncode == 0 else "unknown"
    except Exception:
        return "unknown"


class ConfigSnapshotManager:
    """Manages versioned, hash-verified, lockable Nova-Claw configuration snapshots."""

    def __init__(self, snapshot_path: Optional[Path] = None) -> None:
        self.snapshot_path = Path(snapshot_path or (config.APP_DIR / "config_snapshot.json")).expanduser()

    def _load_snapshot(self) -> Dict[str, Any]:
        if not self.snapshot_path.exists():
            return {}
        try:
            raw = json.loads(self.snapshot_path.read_text(encoding="utf-8"))
            return raw if isinstance(raw, dict) else {}
        except Exception:
            return {}

    def _write_snapshot(self, payload: Dict[str, Any]) -> Path:
        self.snapshot_path.parent.mkdir(parents=True, exist_ok=True)
        self.snapshot_path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
        return self.snapshot_path

    def build_effective_view(self) -> Dict[str, Any]:
        """Read-only snapshot of current effective configuration, env overrides, and SHA-256 hash."""
        prev = self._load_snapshot()
        onboard = load_onboard_config()
        perms = PermissionStore().summary()
        profile = str(onboard.get("profile") or prev.get("profile") or "fast")
        core_cfg = {
            "schema_version": CONFIG_SCHEMA_VERSION,
            "profile": profile,
            "profile_settings": RUNTIME_PROFILES.get(profile, RUNTIME_PROFILES["fast"]),
            "backend": config.MODEL_BACKEND,
            "model": config.DEFAULT_MODEL,
            "workspaces": perms.get("workspaces", {}),
            "global_permissions": perms.get("global", {}),
            "obsidian_vaults": [str(v) for v in getattr(config, "OBSIDIAN_VAULTS", [])],
            "enabled_skills": onboard.get("enabled_skills", ["obsidian_brain", "system_discovery", "audio_studio"]),
        }
        canonical_bytes = json.dumps(core_cfg, sort_keys=True).encode("utf-8")
        effective_hash = hashlib.sha256(canonical_bytes).hexdigest()
        return {
            **core_cfg,
            "locked": bool(prev.get("locked", False)),
            "verified_at": prev.get("verified_at"),
            "git_commit": _git_head_short(),
            "effective_hash": effective_hash,
            "env_overrides": _redact_env_overrides(),
        }

    def status(self) -> Dict[str, Any]:
        """Read-only summary status."""
        view = self.build_effective_view()
        return {
            "schema_version": view["schema_version"],
            "locked": view["locked"],
            "profile": view["profile"],
            "backend": view["backend"],
            "model": view["model"],
            "effective_hash": view["effective_hash"],
            "verified_at": view["verified_at"],
            "git_commit": view["git_commit"],
            "env_overrides_count": len(view["env_overrides"]),
        }

    def show(self) -> Dict[str, Any]:
        """Read-only full redacted configuration view."""
        return self.build_effective_view()

    def verify(self) -> Dict[str, Any]:
        """Validate current configuration and persist a verified snapshot with timestamp & hash."""
        view = self.build_effective_view()
        try:
            config.normalize_backend(view["backend"])
            valid_backend = True
        except ValueError:
            valid_backend = False
        checks = {
            "has_model": bool(view["model"]),
            "valid_backend": valid_backend,
            "valid_profile": view["profile"] in RUNTIME_PROFILES,
            "permissions_loaded": isinstance(view["global_permissions"], dict),
        }
        ok = all(checks.values())
        if ok:
            view["verified_at"] = time.time()
            self._write_snapshot(view)
        return {"ok": ok, "checks": checks, "snapshot": view}

    def lock(self) -> Dict[str, Any]:
        snap = self._load_snapshot() or self.build_effective_view()
        snap["locked"] = True
        self._write_snapshot(snap)
        return {"locked": True, "effective_hash": snap.get("effective_hash", "")}

    def unlock(self) -> Dict[str, Any]:
        snap = self._load_snapshot() or self.build_effective_view()
        snap["locked"] = False
        self._write_snapshot(snap)
        return {"locked": False, "effective_hash": snap.get("effective_hash", "")}

    def apply_profile(self, profile_name: str) -> Dict[str, Any]:
        """Validate and apply `fast`, `accurate`, or `safe_mutation` profile."""
        snap = self._load_snapshot()
        if snap.get("locked"):
            raise ConfigLockedError("Configuration is locked (`claw-config unlock` first).")
        key = (profile_name or "").strip().lower()
        if key not in RUNTIME_PROFILES:
            raise ValueError(f"Unknown profile '{profile_name}'. Choose: {', '.join(RUNTIME_PROFILES)}")

        settings = dict(RUNTIME_PROFILES[key])
        onboard = load_onboard_config()
        onboard["profile"] = key
        onboard["tuning"] = {**(onboard.get("tuning") or {}), **settings}
        save_onboard_config(onboard)

        verified = self.verify()
        verified["applied_profile"] = key
        return verified

    def reset(self) -> Dict[str, Any]:
        """Create a timestamped backup of the current config before resetting to defaults."""
        snap = self._load_snapshot()
        if snap.get("locked"):
            raise ConfigLockedError("Configuration is locked (`claw-config unlock` first).")
        backup_dir = config.APP_DIR / "backups"
        backup_dir.mkdir(parents=True, exist_ok=True)
        backup_path = backup_dir / f"config_backup_{int(time.time())}.json"
        backup_path.write_text(json.dumps(self.build_effective_view(), indent=2), encoding="utf-8")

        reset_res = reset_all_config()
        verified = self.verify()
        return {"backup_path": str(backup_path), "reset": reset_res, "verified": verified}
