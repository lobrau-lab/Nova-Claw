"""Nova-Claw integration for EVR Background Context-Hygiene Worker (v0.1)."""
from __future__ import annotations

import os
from pathlib import Path
import sys
import threading
from typing import Any, Dict, List, Optional

_EVR_UNIVERSE_ROOT = Path(
    os.environ.get("EVR_UNIVERSE_ROOT", "/Users/tk/projects/evr-universe")
)
if _EVR_UNIVERSE_ROOT.is_dir() and str(_EVR_UNIVERSE_ROOT) not in sys.path:
    sys.path.insert(0, str(_EVR_UNIVERSE_ROOT))

try:
    from evr.bg_worker import (
        BackgroundHygieneScheduler,
        BackgroundHygieneWorker,
        BackgroundWorkerConfig,
        validate_envelope,
    )
    _BG_WORKER_AVAILABLE = True
except Exception:  # pragma: no cover
    BackgroundHygieneScheduler = None  # type: ignore[assignment]
    BackgroundHygieneWorker = None  # type: ignore[assignment]
    BackgroundWorkerConfig = None  # type: ignore[assignment]
    validate_envelope = None  # type: ignore[assignment]
    _BG_WORKER_AVAILABLE = False


def _env_enabled() -> bool:
    raw = os.environ.get("NOVA_BG_HYGIENE", "0").strip().lower()
    return raw in ("1", "true", "yes", "on")


class NovaBackgroundHygiene:
    """Async post-turn hook scheduling `extract_memory` and `compress_context`."""

    def __init__(
        self,
        memory_store: Any = None,
        *,
        enabled: Optional[bool] = None,
        history_threshold: int = 8,
        scheduler: Any = None,
    ) -> None:
        self.memory_store = memory_store
        self.history_threshold = max(4, int(history_threshold))
        self._lock = threading.Lock()
        self._latest_summary: Optional[Dict[str, Any]] = None
        self._applied_facts: int = 0
        self._applied_summaries: int = 0

        want_enabled = _env_enabled() if enabled is None else bool(enabled)
        if scheduler is not None:
            self.enabled = want_enabled
            self.scheduler = scheduler if self.enabled else None
        elif want_enabled and _BG_WORKER_AVAILABLE:
            cfg = BackgroundWorkerConfig(
                model=os.environ.get("EVR_BG_MODEL", "evr/evr-v3-200m-code"),
                base_url=os.environ.get("EVR_BASE_URL", "http://127.0.0.1:8080"),
            )
            self.scheduler = BackgroundHygieneScheduler(BackgroundHygieneWorker(cfg))
            self.enabled = True
        else:
            self.scheduler = None
            self.enabled = False

    @property
    def latest_context_summary(self) -> Optional[Dict[str, Any]]:
        with self._lock:
            return dict(self._latest_summary) if self._latest_summary is not None else None

    @property
    def stats(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "enabled": self.enabled,
                "applied_facts": self._applied_facts,
                "applied_summaries": self._applied_summaries,
                "superseded": getattr(self.scheduler, "superseded_count", 0) if self.scheduler else 0,
                "completed": getattr(self.scheduler, "completed_count", 0) if self.scheduler else 0,
            }

    def _on_extract_memory(self, envelope: Dict[str, Any]) -> None:
        if validate_envelope is not None and not validate_envelope(envelope):
            return
        if envelope.get("status") != "ok":
            return
        payload = envelope.get("payload") or {}
        facts = [str(f).strip() for f in (payload.get("facts") or []) if str(f).strip()]
        open_tasks = [str(t).strip() for t in (payload.get("open_tasks") or []) if str(t).strip()]
        if self.memory_store is not None and hasattr(self.memory_store, "add_memory"):
            for fact in facts[:6]:
                try:
                    self.memory_store.add_memory(fact, category="bg_fact")
                    with self._lock:
                        self._applied_facts += 1
                except Exception:
                    pass
            for task in open_tasks[:4]:
                try:
                    self.memory_store.add_memory(f"Open task: {task}", category="bg_open_task")
                except Exception:
                    pass

    def _on_compress_context(self, envelope: Dict[str, Any]) -> None:
        if validate_envelope is not None and not validate_envelope(envelope):
            return
        if envelope.get("status") != "ok":
            return
        payload = envelope.get("payload") or {}
        summary = str(payload.get("summary") or "").strip()
        if not summary:
            return
        decisions = [str(d).strip() for d in (payload.get("preserved_decisions") or []) if str(d).strip()]
        with self._lock:
            self._latest_summary = {
                "summary": summary,
                "preserved_decisions": decisions,
                "trace_id": envelope.get("trace_id"),
            }
            self._applied_summaries += 1

    def schedule_post_turn(
        self,
        *,
        user_text: str,
        assistant_text: str,
        history: List[Dict[str, Any]],
        session_id: str,
        trace_id: Optional[str] = None,
    ) -> None:
        if not self.enabled or self.scheduler is None:
            return
        turn_blob = f"User: {user_text}\nAssistant: {assistant_text}"
        self.scheduler.submit(
            "extract_memory",
            turn_blob,
            session_id=session_id,
            trace_id=trace_id,
            on_result=self._on_extract_memory,
        )
        if len(history) >= self.history_threshold:
            older = history[:-4]
            if older:
                prose_blob = "\n".join(
                    f"{str(m.get('role', 'user')).capitalize()}: {str(m.get('content') or '')}"
                    for m in older
                )
                self.scheduler.submit(
                    "compress_context",
                    prose_blob,
                    session_id=session_id,
                    trace_id=trace_id,
                    on_result=self._on_compress_context,
                )

    def reset_session(self) -> None:
        with self._lock:
            self._latest_summary = None

    def close(self) -> None:
        if self.scheduler is not None:
            self.scheduler.close()
