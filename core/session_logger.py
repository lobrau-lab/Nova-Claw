#!/usr/bin/env python3
"""
Automatic Markdown Session Logger for Nova-Claw.

Saves every inference turn (LLM and zero-token cascade) to sequentially
numbered Markdown files (`nova-session-001.md`, `nova-session-002.md`, ...)
in a directory outside the Nova-Claw git repository (default:
`/Users/tk/projects/Nova-Claw_Sessions`).
"""

from __future__ import annotations

import re
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional

import config

_SESSION_FILE_RE = re.compile(r"^nova-session-(\d+)\.md$")


class MarkdownSessionLogger:
    """Thread-safe, lazily-initialized Markdown session transcript writer."""

    def __init__(
        self,
        session_dir: Optional[Path] = None,
        enabled: Optional[bool] = None,
    ) -> None:
        self.session_dir = Path(session_dir or config.SESSION_LOG_DIR).expanduser()
        self.enabled = config.SESSION_LOG_ENABLED if enabled is None else bool(enabled)
        self._lock = threading.Lock()
        self._session_path: Optional[Path] = None
        self._session_number: Optional[int] = None
        self._turn_count: int = 0

    @property
    def current_path(self) -> Optional[Path]:
        return self._session_path

    @property
    def turn_count(self) -> int:
        return self._turn_count

    def _next_session_number(self) -> int:
        max_num = 0
        if self.session_dir.is_dir():
            for entry in self.session_dir.iterdir():
                if not entry.is_file():
                    continue
                m = _SESSION_FILE_RE.match(entry.name)
                if m:
                    num = int(m.group(1))
                    if num > max_num:
                        max_num = num
        return max_num + 1

    def _ensure_session_file_locked(self, model_name: str = "") -> Path:
        if self._session_path is not None and self._session_path.exists():
            return self._session_path
        self.session_dir.mkdir(parents=True, exist_ok=True)
        num = self._next_session_number()
        filename = f"nova-session-{num:03d}.md"
        path = self.session_dir / filename
        started = datetime.now().astimezone().strftime("%Y-%m-%d %H:%M:%S %Z")
        header_lines = [
            f"# Nova-Claw Session {num:03d}",
            "",
            f"- **Started:** {started}",
            f"- **Model:** `{model_name or 'unknown'}`",
            "",
        ]
        path.write_text("\n".join(header_lines), encoding="utf-8")
        self._session_number = num
        self._session_path = path
        self._turn_count = 0
        return path

    def start_new_session(self) -> None:
        """Closes the current logical session so the next logged turn creates a new file."""
        with self._lock:
            self._session_path = None
            self._session_number = None
            self._turn_count = 0

    def log_turn(
        self,
        user_text: str,
        assistant_text: str,
        *,
        model_name: str = "",
        stats: Optional[Dict[str, Any]] = None,
        duration_ms: Optional[float] = None,
        resume_task_id: Optional[str] = None,
    ) -> Optional[Path]:
        """Append a single user/assistant inference turn to the active session Markdown file."""
        if not self.enabled:
            return None
        prompt = (user_text or "").strip()
        reply = (assistant_text or "").strip()
        if not prompt and not resume_task_id:
            return None
        if not reply:
            return None

        stats = stats or {}
        source = str(stats.get("source") or "llm")
        ts = datetime.now().astimezone().strftime("%Y-%m-%d %H:%M:%S %Z")
        meta_parts = [f"model=`{model_name or 'unknown'}`", f"source=`{source}`"]
        if duration_ms is not None:
            meta_parts.append(f"latency=`{duration_ms:.1f}ms`")
        elif stats.get("latency_ms") is not None:
            meta_parts.append(f"latency=`{float(stats['latency_ms']):.1f}ms`")
        if stats.get("tokens_per_sec"):
            meta_parts.append(f"speed=`{float(stats['tokens_per_sec']):.1f} tok/s`")
        if stats.get("eval_count"):
            meta_parts.append(f"tokens=`{int(stats['eval_count'])}`")
        if stats.get("tokens_saved"):
            meta_parts.append(f"tokens_saved=`{int(stats['tokens_saved'])}`")
        if resume_task_id:
            meta_parts.append(f"resumed=`{resume_task_id}`")

        user_display = prompt if prompt else f"(resumed task `{resume_task_id}`)"

        with self._lock:
            path = self._ensure_session_file_locked(model_name=model_name)
            self._turn_count += 1
            block = (
                f"## Turn {self._turn_count} — {ts}\n\n"
                f"_{' | '.join(meta_parts)}_\n\n"
                f"### User\n\n{user_display}\n\n"
                f"### Nova\n\n{reply}\n\n"
            )
            with path.open("a", encoding="utf-8") as fh:
                fh.write(block)
            return path
