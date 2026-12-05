#!/usr/bin/env python3
"""
skills/system_discovery.py — Discover installed CLIs (nmap, ffmpeg, sox, git, etc.)
and macOS apps, capture bounded `--help` summaries, and index them into `IndexStore`.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from core.index_store import IndexStore


COMMON_DEV_AND_STUDIO_TOOLS: tuple[str, ...] = (
    "nmap", "ffmpeg", "ffprobe", "sox", "afconvert", "afinfo",
    "git", "gh", "python3", "uv", "node", "npm", "go", "cargo", "rustc",
    "rg", "fd", "jq", "sqlite3", "curl", "docker", "ollama", "whisper",
)

SAFE_HELP_FLAGS: Dict[str, List[str]] = {
    "nmap": ["--help"],
    "ffmpeg": ["-h"],
    "ffprobe": ["-h"],
    "sox": ["--help"],
    "afconvert": ["--help"],
    "afinfo": ["-h"],
    "git": ["--help"],
}


def capture_cli_help(binary_name: str, *, timeout: float = 2.0) -> str:
    """Safely capture a bounded help snippet for an installed CLI binary."""
    resolved = shutil.which(binary_name)
    if not resolved:
        return ""
    flags = SAFE_HELP_FLAGS.get(binary_name, ["--help"])
    try:
        proc = subprocess.run(
            [resolved, *flags],
            capture_output=True,
            text=True,
            timeout=timeout,
            stdin=subprocess.DEVNULL,
        )
        raw = (proc.stdout or proc.stderr or "").strip()
        return raw[:1800]
    except Exception:
        return ""


def discover_installed_apps(app_dirs: Optional[Sequence[Path]] = None) -> List[Dict[str, str]]:
    """List installed macOS .app bundles across /Applications and ~/Applications."""
    dirs = list(app_dirs) if app_dirs is not None else [Path("/Applications"), Path.home() / "Applications"]
    apps: List[Dict[str, str]] = []
    seen = set()
    for root in dirs:
        if not root.is_dir():
            continue
        try:
            for item in sorted(root.iterdir()):
                if item.suffix.lower() == ".app" and item.name not in seen:
                    seen.add(item.name)
                    apps.append({"name": item.stem, "path": str(item)})
        except OSError:
            continue
    return apps


def discover_system_tools(
    candidates: Optional[Sequence[str]] = None,
    *,
    include_help: bool = True,
    index_store: Optional[IndexStore] = None,
) -> Dict[str, Any]:
    """Scan installed CLIs and macOS apps and index them into `IndexStore`."""
    names = list(candidates) if candidates is not None else list(COMMON_DEV_AND_STUDIO_TOOLS)
    store = index_store or IndexStore()
    found_clis: List[Dict[str, str]] = []
    for name in names:
        bin_path = shutil.which(name)
        if not bin_path:
            continue
        help_text = capture_cli_help(name) if include_help else ""
        found_clis.append({"name": name, "path": bin_path, "help_preview": help_text[:240]})
        store.index_tool(
            name=f"cli:{name}",
            description=help_text or f"Installed CLI binary at {bin_path}",
            parameters={"binary": bin_path, "kind": "cli"},
            provenance="system_discovery",
        )

    apps = discover_installed_apps()
    for app in apps:
        store.index_tool(
            name=f"app:{app['name']}",
            description=f"Installed macOS application at {app['path']}",
            parameters={"path": app["path"], "kind": "macos_app"},
            provenance="system_discovery",
        )

    return {
        "cli_count": len(found_clis),
        "app_count": len(apps),
        "clis": found_clis,
        "apps": apps,
    }


def search_system_tools(query: str, *, index_store: Optional[IndexStore] = None, limit: int = 10) -> List[Dict[str, Any]]:
    store = index_store or IndexStore()
    return store.search(query=query, index="tools", limit=limit)
