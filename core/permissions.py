#!/usr/bin/env python3
"""
core/permissions.py — Global vs. per-workspace tool & filesystem permissions.

Enforces separate permission policies for:
1. Per-workspace assignments (resolved directory -> read, write, edit, shell_exec, web_search)
2. Global defaults (when acting outside an assigned workspace or for global tools)
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import config
from core.workspace import register_launch_workspace


DEFAULT_GLOBAL_PERMISSIONS: Dict[str, Any] = {
    "web_search": True,
    "file_read": True,
    "file_write": True,
    "file_edit": True,
    "shell_exec": True,
    "obsidian_read": True,
    "obsidian_write": True,
}

DEFAULT_WORKSPACE_PERMISSIONS: Dict[str, bool] = {
    "file_read": True,
    "file_write": True,
    "file_edit": True,
    "shell_exec": True,
    "web_search": True,
}


class PermissionStore:
    """Persistent global + per-workspace permission policy manager."""

    def __init__(self, path: Optional[Path] = None) -> None:
        self.path = Path(path or config.PERMISSIONS_PATH).expanduser()
        self.data = self._load()

    def _default_data(self) -> Dict[str, Any]:
        return {
            "global": dict(DEFAULT_GLOBAL_PERMISSIONS),
            "workspaces": {},
        }

    def _load(self) -> Dict[str, Any]:
        if not self.path.exists():
            return self._default_data()
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
            if not isinstance(raw, dict):
                return self._default_data()
            g = dict(DEFAULT_GLOBAL_PERMISSIONS)
            g.update({k: bool(v) for k, v in (raw.get("global") or {}).items()})
            ws: Dict[str, Dict[str, bool]] = {}
            for k, v in (raw.get("workspaces") or {}).items():
                if isinstance(v, dict):
                    resolved = str(Path(k).expanduser().resolve())
                    merged = dict(DEFAULT_WORKSPACE_PERMISSIONS)
                    merged.update({pk: bool(pv) for pk, pv in v.items()})
                    ws[resolved] = merged
            return {"global": g, "workspaces": ws}
        except Exception:
            return self._default_data()

    def save(self) -> Path:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(self.data, indent=2), encoding="utf-8")
        return self.path

    def set_global(self, capability: str, allowed: bool, *, persist: bool = True) -> None:
        self.data["global"][capability] = bool(allowed)
        if persist:
            self.save()

    def assign_workspace(
        self,
        workspace_path: Union[str, Path],
        permissions: Optional[Dict[str, bool]] = None,
        *,
        persist: bool = True,
    ) -> Optional[Path]:
        approved = register_launch_workspace(workspace_path)
        if approved is None:
            return None
        merged = dict(DEFAULT_WORKSPACE_PERMISSIONS)
        if permissions:
            merged.update({k: bool(v) for k, v in permissions.items()})
        self.data["workspaces"][str(approved)] = merged
        if persist:
            self.save()
        return approved

    def remove_workspace(self, workspace_path: Union[str, Path], *, persist: bool = True) -> bool:
        resolved = str(Path(workspace_path).expanduser().resolve())
        existed = resolved in self.data["workspaces"]
        self.data["workspaces"].pop(resolved, None)
        if existed and persist:
            self.save()
        return existed

    def apply_to_config(self) -> List[Path]:
        approved: List[Path] = []
        for ws in list(self.data.get("workspaces", {}).keys()):
            res = register_launch_workspace(ws)
            if res is not None:
                approved.append(res)
        return approved

    def match_workspace(self, target_path: Optional[Union[str, Path]]) -> Optional[Tuple[str, Dict[str, bool]]]:
        if target_path is None:
            return None
        try:
            resolved = Path(target_path).expanduser().resolve()
        except Exception:
            return None
        # Longest-prefix match so nested workspaces override parent workspaces cleanly.
        best: Optional[Tuple[str, Dict[str, bool]]] = None
        best_len = -1
        for ws_str, perms in self.data.get("workspaces", {}).items():
            ws_path = Path(ws_str).resolve()
            if resolved == ws_path or ws_path in resolved.parents:
                if len(ws_str) > best_len:
                    best = (ws_str, perms)
                    best_len = len(ws_str)
        return best

    def check(self, capability: str, path: Optional[Union[str, Path]] = None) -> Tuple[bool, str]:
        """
        Check whether `capability` (web_search, file_read, file_write, file_edit,
        shell_exec, obsidian_read, obsidian_write) is permitted.
        Workspace-scoped rules override global rules when `path` is inside an assigned workspace.
        """
        matched = self.match_workspace(path)
        if matched is not None:
            ws_str, perms = matched
            if capability in perms:
                if perms[capability]:
                    return True, f"allowed by workspace '{ws_str}'"
                return False, f"Permission denied: '{capability}' is disabled for workspace '{ws_str}'."
        allowed = bool(self.data.get("global", {}).get(capability, True))
        if allowed:
            return True, "allowed by global policy"
        return False, f"Permission denied: '{capability}' is disabled in global permissions."

    def summary(self) -> Dict[str, Any]:
        return {
            "path": str(self.path),
            "global": dict(self.data.get("global", {})),
            "workspaces": dict(self.data.get("workspaces", {})),
        }
