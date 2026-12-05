#!/usr/bin/env python3
"""
skills/audio_studio.py — Local audio production & DAW/studio discovery for Nova-Claw.

Supports probing audio files (`ffprobe` / `afinfo`), legitimate filtering/EQ/normalization/
format conversion (`ffmpeg` / `sox`), and discovering local ACE Studio / ACE-Step / DAW
installations and project directories. Does not support audio watermark removal.
"""
from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from core.workspace import validate_workspace_path


STUDIO_KEYWORDS = ("ace studio", "ace-step", "acestep", "logic pro", "ableton", "garageband", "reaper", "audacity")


def discover_audio_studios(app_dirs: Optional[Sequence[Path]] = None) -> Dict[str, Any]:
    """Discover installed audio tools (ffmpeg, ffprobe, sox, afconvert) and studio apps."""
    tools = {name: shutil.which(name) for name in ("ffmpeg", "ffprobe", "sox", "afconvert", "afinfo")}
    dirs = list(app_dirs) if app_dirs is not None else [Path("/Applications"), Path.home() / "Applications"]
    apps: List[Dict[str, str]] = []
    for root in dirs:
        if not root.is_dir():
            continue
        try:
            for item in sorted(root.iterdir()):
                if item.suffix.lower() == ".app" and any(k in item.name.lower() for k in STUDIO_KEYWORDS):
                    apps.append({"name": item.stem, "path": str(item)})
        except OSError:
            continue
    return {"tools": {k: v for k, v in tools.items() if v}, "studio_apps": apps}


def probe_audio_file(audio_path: str) -> Dict[str, Any]:
    p = validate_workspace_path(Path(audio_path).expanduser(), operation="read")
    if not p.is_file():
        raise FileNotFoundError(f"Audio file not found: {p}")

    ffprobe = shutil.which("ffprobe")
    if ffprobe:
        proc = subprocess.run(
            [ffprobe, "-v", "quiet", "-print_format", "json", "-show_format", "-show_streams", str(p)],
            capture_output=True,
            text=True,
            timeout=15,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            return {"tool": "ffprobe", "path": str(p), "metadata": json.loads(proc.stdout)}

    afinfo = shutil.which("afinfo")
    if afinfo:
        proc = subprocess.run([afinfo, str(p)], capture_output=True, text=True, timeout=15)
        if proc.returncode == 0:
            return {"tool": "afinfo", "path": str(p), "raw": proc.stdout.strip()}

    return {"tool": "stat", "path": str(p), "size_bytes": p.stat().st_size}


def process_audio_file(
    input_path: str,
    output_path: str,
    *,
    audio_filter: str = "",
    normalize: bool = False,
    sample_rate: Optional[int] = None,
) -> Dict[str, Any]:
    """Apply legitimate audio filters, loudness normalization, or format conversion via ffmpeg."""
    src = validate_workspace_path(Path(input_path).expanduser(), operation="read")
    dst = validate_workspace_path(Path(output_path).expanduser(), operation="write")
    if not src.is_file():
        raise FileNotFoundError(f"Input audio file not found: {src}")
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("ffmpeg is not installed on PATH.")

    filters: List[str] = []
    if audio_filter.strip():
        filters.append(audio_filter.strip())
    if normalize:
        filters.append("loudnorm=I=-14:TP=-1.5:LRA=11")

    dst.parent.mkdir(parents=True, exist_ok=True)
    cmd = [ffmpeg, "-y", "-i", str(src)]
    if filters:
        cmd.extend(["-af", ",".join(filters)])
    if sample_rate:
        cmd.extend(["-ar", str(int(sample_rate))])
    cmd.append(str(dst))

    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
    if proc.returncode != 0:
        raise RuntimeError(f"ffmpeg failed ({proc.returncode}): {proc.stderr.strip()[:400]}")
    return {
        "status": "OK",
        "input": str(src),
        "output": str(dst),
        "filters": filters,
        "size_bytes": dst.stat().st_size if dst.exists() else 0,
    }
