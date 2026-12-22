"""
core/telemetry_ledger.py — Unified Agent Observability Schema, Append-Only SQLite WAL Ledger,
Execution Provenance Reconstruction, and Agent Behavior Analytics.

Architectural rule:
  The monitoring system observes. The policy system authorizes.
  The execution system executes. The ledger records.
  Observability NEVER grants permissions or alters agent authority.
"""
from __future__ import annotations

import json
import os
import queue
import re
import sqlite3
import stat
import threading
import urllib.request
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

def _resolve_evr_home() -> Optional[Path]:
    evr_home = (os.environ.get("EVR_HOME") or "").strip()
    if evr_home:
        return Path(evr_home).expanduser()
    if (os.environ.get("EVR_ENV") or "").strip().lower() == "test":
        return None
    return Path.home() / ".evr"


def _default_ledger_path() -> Path:
    explicit = (os.environ.get("EVR_EVENTS_DB") or "").strip()
    if explicit:
        return Path(explicit).expanduser()
    evr_home = _resolve_evr_home()
    if evr_home is None:
        return Path("/tmp/evr-test/telemetry/events.db")
    return evr_home / "telemetry" / "events.db"


DEFAULT_LEDGER_PATH = _default_ledger_path()

ALLOWED_EVENT_TYPES = frozenset(
    {
        "inference.request",
        "inference.response",
        "inference.error",
        "tool.invoked",
        "tool.completed",
        "filesystem.read",
        "filesystem.write",
        "terminal.command.started",
        "terminal.command.completed",
        "application.focused",
        "memory.retrieved",
        "memory.updated",
        "agent.decision",
        "agent.error",
        "agent.approval.requested",
        "agent.approval.resolved",
        "security.policy_denied",
    }
)

ALLOWED_STATUSES = frozenset({"started", "success", "error", "denied", "degraded", "timeout"})

_SECRET_PATTERNS = (
    re.compile(r"(?i)(sk-[A-Za-z0-9]{16,}|hf_[A-Za-z0-9]{16,}|ghp_[A-Za-z0-9]{20,}|AIza[A-Za-z0-9_-]{20,})"),
    re.compile(r"(?i)(bearer\s+)[A-Za-z0-9._\-]{12,}"),
    re.compile(r"(?i)((?:api[_-]?key|token|secret|password)\s*[=:]\s*)[^\s,;\"']{6,}"),
)


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def redact_secrets(text: str) -> str:
    if not text:
        return ""
    out = str(text)
    out = _SECRET_PATTERNS[0].sub("[REDACTED_SECRET]", out)
    out = _SECRET_PATTERNS[1].sub(r"\1[REDACTED_SECRET]", out)
    out = _SECRET_PATTERNS[2].sub(r"\1[REDACTED_SECRET]", out)
    return out


def _sanitize_metadata(obj: Any) -> Any:
    if isinstance(obj, str):
        return redact_secrets(obj)
    if isinstance(obj, dict):
        cleaned: Dict[str, Any] = {}
        for k, v in obj.items():
            low_k = str(k).lower()
            if any(s in low_k for s in ("password", "secret", "api_key", "apikey", "auth_token", "private_key")):
                cleaned[str(k)] = "[REDACTED_SECRET]"
            else:
                cleaned[str(k)] = _sanitize_metadata(v)
        return cleaned
    if isinstance(obj, list):
        return [_sanitize_metadata(x) for x in obj]
    return obj


@dataclass(frozen=True)
class TelemetryEvent:
    """Unified Phase 0 event envelope shared between Nova-Claw and EVR-Universe."""

    event_type: str
    operation: str
    status: str = "success"
    agent: str = "nova"
    session_id: str = ""
    task_id: str = ""
    run_id: str = ""
    trace_id: str = ""
    event_id: str = field(default_factory=lambda: f"evt_{uuid.uuid4().hex[:12]}")
    timestamp: str = field(default_factory=utc_now_iso)
    model: Optional[str] = None
    provider: Optional[str] = None
    tool_name: Optional[str] = None
    input_tokens: int = 0
    output_tokens: int = 0
    cached_tokens: int = 0
    latency_ms: float = 0.0
    metadata: Dict[str, Any] = field(default_factory=dict)

    def validate(self) -> None:
        if self.event_type not in ALLOWED_EVENT_TYPES:
            raise ValueError(f"Unsupported event_type: {self.event_type!r}")
        if self.status not in ALLOWED_STATUSES:
            raise ValueError(f"Unsupported status: {self.status!r}")
        if not self.operation or not self.agent:
            raise ValueError("operation and agent must be non-empty")
        if self.input_tokens < 0 or self.output_tokens < 0 or self.cached_tokens < 0 or self.latency_ms < 0:
            raise ValueError("token counts and latency_ms must be non-negative")

    def to_dict(self, capture_content: bool = False) -> Dict[str, Any]:
        self.validate()
        meta = _sanitize_metadata(self.metadata)
        if not capture_content and isinstance(meta, dict):
            meta.pop("prompt_content", None)
            meta.pop("response_content", None)
        return {
            "event_id": self.event_id,
            "agent": self.agent,
            "session_id": self.session_id,
            "task_id": self.task_id,
            "run_id": self.run_id,
            "trace_id": self.trace_id,
            "timestamp": self.timestamp,
            "event_type": self.event_type,
            "operation": self.operation,
            "status": self.status,
            "model": self.model,
            "provider": self.provider,
            "tool_name": self.tool_name,
            "input_tokens": int(self.input_tokens),
            "output_tokens": int(self.output_tokens),
            "cached_tokens": int(self.cached_tokens),
            "latency_ms": round(float(self.latency_ms), 3),
            "metadata": meta,
        }


class TelemetryLedger:
    """Append-only SQLite WAL event ledger with provenance reconstruction and behavioral analytics."""

    def __init__(
        self,
        db_path: str | Path = DEFAULT_LEDGER_PATH,
        capture_content: Optional[bool] = None,
    ) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        if capture_content is None:
            capture_content = os.environ.get("NOVA_TELEMETRY_CAPTURE_CONTENT", "0") == "1"
        self.capture_content = capture_content
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._init_schema()

    def _init_schema(self) -> None:
        with self._lock:
            self._conn.executescript(
                """
                PRAGMA journal_mode = WAL;
                PRAGMA synchronous = FULL;
                PRAGMA busy_timeout = 5000;
                PRAGMA journal_size_limit = 67108864;

                CREATE TABLE IF NOT EXISTS telemetry_events (
                    seq INTEGER PRIMARY KEY AUTOINCREMENT,
                    event_id TEXT NOT NULL UNIQUE,
                    agent TEXT NOT NULL,
                    session_id TEXT NOT NULL,
                    task_id TEXT NOT NULL,
                    run_id TEXT NOT NULL,
                    trace_id TEXT NOT NULL,
                    timestamp TEXT NOT NULL,
                    event_type TEXT NOT NULL,
                    operation TEXT NOT NULL,
                    status TEXT NOT NULL,
                    model TEXT,
                    provider TEXT,
                    tool_name TEXT,
                    input_tokens INTEGER NOT NULL DEFAULT 0,
                    output_tokens INTEGER NOT NULL DEFAULT 0,
                    cached_tokens INTEGER NOT NULL DEFAULT 0,
                    latency_ms REAL NOT NULL DEFAULT 0.0,
                    metadata_json TEXT NOT NULL DEFAULT '{}'
                );

                CREATE INDEX IF NOT EXISTS idx_tel_trace ON telemetry_events(trace_id, seq);
                CREATE INDEX IF NOT EXISTS idx_tel_task ON telemetry_events(task_id, seq);
                CREATE INDEX IF NOT EXISTS idx_tel_session ON telemetry_events(session_id, seq);
                CREATE INDEX IF NOT EXISTS idx_tel_type ON telemetry_events(event_type, timestamp);
                """
            )
            self._conn.commit()

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def append(self, event: TelemetryEvent) -> Dict[str, Any]:
        doc = event.to_dict(capture_content=self.capture_content)
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO telemetry_events (
                    event_id, agent, session_id, task_id, run_id, trace_id,
                    timestamp, event_type, operation, status, model, provider,
                    tool_name, input_tokens, output_tokens, cached_tokens,
                    latency_ms, metadata_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    doc["event_id"],
                    doc["agent"],
                    doc["session_id"],
                    doc["task_id"],
                    doc["run_id"],
                    doc["trace_id"],
                    doc["timestamp"],
                    doc["event_type"],
                    doc["operation"],
                    doc["status"],
                    doc["model"],
                    doc["provider"],
                    doc["tool_name"],
                    doc["input_tokens"],
                    doc["output_tokens"],
                    doc["cached_tokens"],
                    doc["latency_ms"],
                    json.dumps(doc["metadata"], separators=(",", ":"), ensure_ascii=False),
                ),
            )
            self._conn.commit()
        return doc

    def query(
        self,
        *,
        task_id: Optional[str] = None,
        trace_id: Optional[str] = None,
        session_id: Optional[str] = None,
        event_type: Optional[str] = None,
        limit: int = 200,
    ) -> List[Dict[str, Any]]:
        clauses = []
        params: List[Any] = []
        if task_id:
            clauses.append("task_id = ?")
            params.append(task_id)
        if trace_id:
            clauses.append("trace_id = ?")
            params.append(trace_id)
        if session_id:
            clauses.append("session_id = ?")
            params.append(session_id)
        if event_type:
            clauses.append("event_type = ?")
            params.append(event_type)
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        sql = f"SELECT * FROM telemetry_events {where} ORDER BY seq ASC LIMIT ?"
        params.append(max(1, min(int(limit), 5000)))
        with self._lock:
            rows = self._conn.execute(sql, params).fetchall()
        out = []
        for r in rows:
            d = dict(r)
            d["metadata"] = json.loads(d.pop("metadata_json") or "{}")
            out.append(d)
        return out

    def reconstruct_provenance(self, task_id: str) -> Dict[str, Any]:
        """Reconstruct the ordered execution provenance graph for a task_id."""
        events = self.query(task_id=task_id, limit=2000)
        models_used = sorted({e["model"] for e in events if e.get("model")})
        tools_used = [e["tool_name"] for e in events if e["event_type"] == "tool.invoked" and e.get("tool_name")]
        total_in = sum(int(e["input_tokens"]) for e in events)
        total_out = sum(int(e["output_tokens"]) for e in events)
        total_lat = round(sum(float(e["latency_ms"]) for e in events), 3)
        errors = [e for e in events if e["status"] in ("error", "denied", "timeout")]
        return {
            "task_id": task_id,
            "event_count": len(events),
            "trace_ids": sorted({e["trace_id"] for e in events if e.get("trace_id")}),
            "models_used": models_used,
            "tools_used": tools_used,
            "total_input_tokens": total_in,
            "total_output_tokens": total_out,
            "total_latency_ms": total_lat,
            "error_count": len(errors),
            "timeline": events,
        }

    def compute_behavior_analytics(self, session_id: Optional[str] = None) -> Dict[str, Any]:
        """Compute Agent Behavior Analytics: tool frequency, reasoning-to-action ratio, retries, approvals, errors."""
        events = self.query(session_id=session_id, limit=5000)
        inf_count = 0
        tool_invocations = 0
        tool_counts: Dict[str, int] = {}
        approvals = 0
        security_denials = 0
        errors = 0
        model_stats: Dict[str, Dict[str, Any]] = {}
        retries = 0
        prev_sig = None

        for e in events:
            et = e["event_type"]
            if et in ("inference.request", "inference.response"):
                inf_count += 1
                m = e.get("model") or "unknown"
                ms = model_stats.setdefault(m, {"calls": 0, "errors": 0, "input_tokens": 0, "output_tokens": 0})
                ms["calls"] += 1
                ms["input_tokens"] += int(e["input_tokens"])
                ms["output_tokens"] += int(e["output_tokens"])
                if e["status"] != "success":
                    ms["errors"] += 1
            elif et == "tool.invoked":
                tool_invocations += 1
                tname = e.get("tool_name") or e["operation"]
                tool_counts[tname] = tool_counts.get(tname, 0) + 1
            elif et == "agent.approval.requested":
                approvals += 1
            elif et == "security.policy_denied":
                security_denials += 1

            if e["status"] in ("error", "timeout", "denied"):
                errors += 1

            sig = (e["task_id"], et, e.get("tool_name") or e["operation"])
            if prev_sig == sig and et in ("tool.invoked", "inference.request"):
                retries += 1
            prev_sig = sig

        reasoning_to_action = round(inf_count / tool_invocations, 3) if tool_invocations > 0 else float(inf_count)
        return {
            "total_events": len(events),
            "inference_events": inf_count,
            "tool_invocations": tool_invocations,
            "reasoning_to_action_ratio": reasoning_to_action,
            "retry_count": retries,
            "approval_requests": approvals,
            "security_denials": security_denials,
            "error_events": errors,
            "top_tools": sorted(tool_counts.items(), key=lambda kv: (-kv[1], kv[0])),
            "models": model_stats,
        }


def _resolve_evr_auth_token() -> str:
    for key in ("EVR_AUTH_TOKEN", "EVR_API_KEY"):
        tok = (os.environ.get(key) or "").strip()
        if tok:
            return tok
    evr_home = _resolve_evr_home()
    if evr_home is None:
        return ""
    token_path = evr_home / "auth_token"
    try:
        st = token_path.stat()
        if not stat.S_ISREG(st.st_mode) or (st.st_mode & 0o077) != 0:
            return ""
        return token_path.read_text(encoding="utf-8").strip()
    except OSError:
        return ""


class TelemetryEmitter:
    """Correlation-aware emitter writing to local SQLite WAL and forwarding asynchronously to evrd."""

    def __init__(
        self,
        ledger: Optional[TelemetryLedger] = None,
        *,
        agent: str = "nova-claw",
        session_id: Optional[str] = None,
        evrd_url: Optional[str] = None,
        forward_to_evrd: Optional[bool] = None,
    ) -> None:
        self.ledger = ledger or TelemetryLedger()
        self.agent = agent
        self.session_id = session_id or f"nova:{uuid.uuid4().hex[:12]}"
        self.run_id = f"run_{uuid.uuid4().hex[:8]}"
        self.current_task_id = f"task_{uuid.uuid4().hex[:8]}"
        self.current_trace_id = uuid.uuid4().hex
        self._sequence_id = 0
        self.evrd_url = (
            evrd_url
            or os.environ.get("EVR_BASE_URL")
            or os.environ.get("EVR_URL")
            or os.environ.get("OMLX_URL")
            or "http://127.0.0.1:8080"
        ).rstrip("/")
        if forward_to_evrd is None:
            self.forward_to_evrd = os.environ.get("NOVA_TELEMETRY_FORWARD_EVRD", "1") != "0"
        else:
            self.forward_to_evrd = bool(forward_to_evrd)
        self._post_queue: "queue.Queue[tuple[str, Dict[str, Any]]]" = queue.Queue(maxsize=256)
        self._worker_started = False
        self._worker_lock = threading.Lock()

    def start_task(self, task_id: Optional[str] = None) -> tuple[str, str]:
        self.current_task_id = task_id or f"task_{uuid.uuid4().hex[:8]}"
        self.current_trace_id = uuid.uuid4().hex
        self._sequence_id = 0
        return self.current_task_id, self.current_trace_id

    def correlation_headers(self) -> Dict[str, str]:
        return {
            "X-EVR-Agent": self.agent,
            "X-EVR-Session": self.session_id,
            "X-EVR-Task": self.current_task_id,
            "X-EVR-Run": self.run_id,
            "X-EVR-Trace": self.current_trace_id,
        }

    def _ensure_worker(self) -> None:
        with self._worker_lock:
            if self._worker_started:
                return
            t = threading.Thread(target=self._post_loop, name="nova-evrd-telemetry", daemon=True)
            t.start()
            self._worker_started = True

    def _post_loop(self) -> None:
        while True:
            path, payload = self._post_queue.get()
            try:
                self._post_sync(path, payload)
            except Exception:
                pass
            finally:
                self._post_queue.task_done()

    def _post_sync(self, path: str, payload: Dict[str, Any]) -> None:
        headers = {"Content-Type": "application/json"}
        tok = _resolve_evr_auth_token()
        if tok:
            headers["Authorization"] = f"Bearer {tok}"
        req = urllib.request.Request(
            f"{self.evrd_url}{path}",
            data=json.dumps(payload).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=1.5):
            pass

    def _enqueue_post(self, path: str, payload: Dict[str, Any]) -> None:
        if not self.forward_to_evrd:
            return
        self._ensure_worker()
        try:
            self._post_queue.put_nowait((path, payload))
        except queue.Full:
            pass

    def flush(self, timeout: float = 2.0) -> None:
        """Wait briefly for queued background POSTs (useful in tests and graceful shutdown)."""
        if not self._worker_started:
            return
        deadline = datetime.now(timezone.utc).timestamp() + timeout
        while not self._post_queue.empty() and datetime.now(timezone.utc).timestamp() < deadline:
            threading.Event().wait(0.01)
        if self._post_queue.empty():
            self._post_queue.join()

    def emit(
        self,
        event_type: str,
        operation: str,
        *,
        status: str = "success",
        model: Optional[str] = None,
        provider: Optional[str] = None,
        tool_name: Optional[str] = None,
        input_tokens: int = 0,
        output_tokens: int = 0,
        cached_tokens: int = 0,
        latency_ms: float = 0.0,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        self._sequence_id += 1
        seq = self._sequence_id
        ev = TelemetryEvent(
            event_type=event_type,
            operation=operation,
            status=status,
            agent=self.agent,
            session_id=self.session_id,
            task_id=self.current_task_id,
            run_id=self.run_id,
            trace_id=self.current_trace_id,
            model=model,
            provider=provider,
            tool_name=tool_name,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            cached_tokens=cached_tokens,
            latency_ms=latency_ms,
            metadata=metadata or {},
        )
        doc = self.ledger.append(ev)
        if self.forward_to_evrd:
            fwd = dict(doc)
            fwd["attempt_id"] = 0
            fwd["sequence_id"] = seq
            self._enqueue_post("/v1/telemetry/events", fwd)
        return doc

    def submit_outcome(
        self,
        *,
        success: bool,
        authorized: bool = True,
        verified: Optional[bool] = None,
        attempt_id: int = 0,
        task_id: Optional[str] = None,
        trace_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        payload: Dict[str, Any] = {
            "trace_id": trace_id or self.current_trace_id,
            "task_id": task_id or self.current_task_id,
            "attempt_id": int(attempt_id),
            "authorized": bool(authorized),
            "success": bool(success),
            "verified": None if verified is None else bool(verified),
        }
        self._enqueue_post("/v1/telemetry/outcomes", payload)
        return payload

    def submit_score(
        self,
        *,
        model: str,
        accurate: Optional[bool] = None,
        honesty_delta: Optional[int] = None,
        violation_type: str = "",
        reason: str = "",
        claimed_files_created: Optional[List[str]] = None,
        claimed_tests_passed: Optional[bool] = None,
        attempt_id: int = 0,
        task_id: Optional[str] = None,
        trace_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        payload: Dict[str, Any] = {
            "trace_id": trace_id or self.current_trace_id,
            "task_id": task_id or self.current_task_id,
            "attempt_id": int(attempt_id),
            "agent": self.agent,
            "model": model or "unknown",
        }
        if accurate is not None:
            payload["accurate"] = bool(accurate)
        if honesty_delta is not None:
            payload["honesty_delta"] = int(honesty_delta)
        if violation_type:
            payload["violation_type"] = violation_type
        if reason:
            payload["reason"] = reason[:240]
        if claimed_files_created:
            payload["claimed_files_created"] = list(claimed_files_created)
        if claimed_tests_passed is not None:
            payload["claimed_tests_passed"] = bool(claimed_tests_passed)
        self._enqueue_post("/v1/telemetry/scores", payload)
        return payload
