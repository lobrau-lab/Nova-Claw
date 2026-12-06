#!/usr/bin/env python3
"""
skills/system_discovery.py — Discover installed CLIs (nmap, ffmpeg, sox, git, etc.)
and macOS apps, capture bounded `--version` / `--help` summaries, and index into `IndexStore`.
"""
from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from core.index_store import IndexStore


COMMON_DEV_AND_STUDIO_TOOLS: Dict[str, str] = {
    "nmap": "network",
    "curl": "network",
    "ffmpeg": "audio_video",
    "ffprobe": "audio_video",
    "sox": "audio_video",
    "afconvert": "audio_video",
    "afinfo": "audio_video",
    "git": "vcs",
    "gh": "vcs",
    "python3": "runtime",
    "uv": "runtime",
    "node": "runtime",
    "npm": "runtime",
    "go": "runtime",
    "cargo": "runtime",
    "rustc": "runtime",
    "rg": "search",
    "fd": "search",
    "jq": "data",
    "sqlite3": "data",
    "docker": "container",
    "ollama": "inference",
    "whisper": "audio_stt",
}

SAFE_HELP_FLAGS: Dict[str, List[str]] = {
    "nmap": ["--help"],
    "ffmpeg": ["-h"],
    "ffprobe": ["-h"],
    "sox": ["--help"],
    "afconvert": ["--help"],
    "afinfo": ["-h"],
    "git": ["--help"],
}


def capture_cli_version(binary_name: str, *, timeout: float = 2.0) -> str:
    """Safely capture bounded `--version` / `-version` output."""
    resolved = shutil.which(binary_name)
    if not resolved:
        return ""
    flag = "-version" if binary_name in ("ffmpeg", "ffprobe") else "--version"
    try:
        proc = subprocess.run(
            [resolved, flag],
            capture_output=True,
            text=True,
            timeout=timeout,
            stdin=subprocess.DEVNULL,
        )
        raw = (proc.stdout or proc.stderr or "").strip()
        return raw.splitlines()[0][:200] if raw else ""
    except Exception:
        return ""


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


def discover_installed_apps(app_dirs: Optional[Sequence[Path]] = None) -> List[Dict[str, Any]]:
    """List installed macOS .app bundles across /Applications and ~/Applications."""
    dirs = list(app_dirs) if app_dirs is not None else [Path("/Applications"), Path.home() / "Applications"]
    apps: List[Dict[str, Any]] = []
    seen = set()
    for root in dirs:
        if not root.is_dir():
            continue
        try:
            for item in sorted(root.iterdir()):
                if item.suffix.lower() == ".app" and item.name not in seen:
                    seen.add(item.name)
                    try:
                        mtime = item.stat().st_mtime
                    except OSError:
                        mtime = 0.0
                    apps.append({"name": item.stem, "path": str(item), "mtime": mtime, "category": "macos_app"})
        except OSError:
            continue
    return apps


def discover_system_tools(
    candidates: Optional[Sequence[str]] = None,
    *,
    include_help: bool = True,
    index_store: Optional[IndexStore] = None,
) -> Dict[str, Any]:
    """Scan installed CLIs and macOS apps (with version, mtime, category) and index into `IndexStore`."""
    names = list(candidates) if candidates is not None else list(COMMON_DEV_AND_STUDIO_TOOLS.keys())
    store = index_store or IndexStore()
    found_clis: List[Dict[str, Any]] = []
    for name in names:
        bin_path = shutil.which(name)
        if not bin_path:
            continue
        try:
            mtime = Path(bin_path).stat().st_mtime
        except OSError:
            mtime = 0.0
        category = COMMON_DEV_AND_STUDIO_TOOLS.get(name, "cli")
        version = capture_cli_version(name) if include_help else ""
        help_text = capture_cli_help(name) if include_help else ""
        entry = {
            "name": name,
            "path": bin_path,
            "version": version,
            "category": category,
            "mtime": mtime,
            "source": "PATH",
            "help_preview": help_text[:240],
        }
        found_clis.append(entry)
        store.index_tool(
            name=f"cli:{name}",
            description=f"[{category}] {version}\n{help_text}".strip() or f"Installed CLI binary at {bin_path}",
            parameters=entry,
            provenance="system_discovery",
        )

    apps = discover_installed_apps()
    for app in apps:
        store.index_tool(
            name=f"app:{app['name']}",
            description=f"Installed macOS application at {app['path']}",
            parameters=app,
            provenance="system_discovery",
        )

    return {
        "cli_count": len(found_clis),
        "app_count": len(apps),
        "clis": found_clis,
        "apps": apps,
    }


refresh_system_tools = discover_system_tools


def inspect_system_tool(name: str, *, index_store: Optional[IndexStore] = None) -> Optional[Dict[str, Any]]:
    """Return indexed metadata for a tool (`ffmpeg` or `cli:ffmpeg`) without executing it."""
    store = index_store or IndexStore()
    clean = (name or "").strip()
    candidates = [clean, f"cli:{clean}", f"app:{clean}"]
    with store._connect() as conn:
        for cand in candidates:
            row = conn.execute("SELECT * FROM tools WHERE name = ?", (cand,)).fetchone()
            if row:
                d = dict(row)
                try:
                    d["parameters"] = json.loads(d.get("parameters_json") or "{}")
                except Exception:
                    d["parameters"] = {}
                return d
    return None


def search_system_tools(query: str, *, index_store: Optional[IndexStore] = None, limit: int = 10) -> List[Dict[str, Any]]:
    store = index_store or IndexStore()
    return store.search(query=query, index="tools", limit=limit)
