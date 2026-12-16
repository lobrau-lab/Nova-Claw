"""Continuous improvement telemetry & multi-source analyzer for Nova-Claw + evrd.

Records per-turn model performance, tool outcomes, raw tool-call leaks, latency,
and explicit user `/good` / `/bad` feedback to `~/.deepclaw/improvement_telemetry.jsonl`,
and synthesizes actionable improvement reports across:
  - `~/.evr/telemetry/interactions.jsonl` (evrd server telemetry)
  - `~/.deepclaw/improvement_telemetry.jsonl` (Nova-Claw per-turn + user feedback)
  - `~/.deepclaw/experience_ledger.jsonl` (cognitive reflection ledger)
  - `~/.deepclaw/trajectory.db` (CognitiveCascade interactions)
"""
from __future__ import annotations

import collections
import hashlib
import json
import re
import sqlite3
import statistics
import time
from contextlib import closing
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

DEFAULT_TELEMETRY_PATH = Path.home() / ".deepclaw" / "improvement_telemetry.jsonl"
DEFAULT_EVR_INTERACTIONS = Path.home() / ".evr" / "telemetry" / "interactions.jsonl"
DEFAULT_EXPERIENCE_LEDGER = Path.home() / ".deepclaw" / "experience_ledger.jsonl"
DEFAULT_TRAJECTORY_DB = Path.home() / ".deepclaw" / "trajectory.db"

_SECRET_RE = re.compile(
    r"(?i)(?:sk-[A-Za-z0-9_-]{16,}|hf_[A-Za-z0-9]{16,}|ghp_[A-Za-z0-9]{20,}|bearer\s+[A-Za-z0-9._-]{16,})"
)
_RAW_TOOL_LEAK_RE = re.compile(r'(\{\s*"tool_calls"\s*:|<tool_call>\s*<function=|<\|tool_call\|>)')


def _scrub(text: str, max_len: int = 240) -> str:
    cleaned = _SECRET_RE.sub("[REDACTED]", text or "")
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned[:max_len]


def detect_raw_tool_leak(response_text: str) -> bool:
    return bool(_RAW_TOOL_LEAK_RE.search(response_text or ""))


class ImprovementTelemetry:
    """Append-only structured JSONL collector for continuous Nova-Claw + EVR improvement."""

    def __init__(self, path: Optional[Path] = None):
        self.path = Path(path) if path is not None else DEFAULT_TELEMETRY_PATH
        self.last_turn_meta: Optional[Dict[str, Any]] = None

    def _append(self, record: Dict[str, Any]) -> None:
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(record, ensure_ascii=False) + "\n")
        except OSError:
            pass

    def record_turn(
        self,
        *,
        model: str,
        user_text: str,
        response_text: str,
        source: str = "llm",
        intent: str = "unknown",
        latency_ms: float = 0.0,
        tokens_per_sec: float = 0.0,
        tools_used: Sequence[str] = (),
        tool_calls_count: int = 0,
        tool_errors_count: int = 0,
        task_completed: bool = True,
    ) -> Dict[str, Any]:
        norm_q = " ".join((user_text or "").strip().lower().split())
        q_hash = hashlib.sha256(norm_q.encode("utf-8")).hexdigest()[:16]
        rec = {
            "type": "turn",
            "ts": round(time.time(), 3),
            "model": str(model or "unknown"),
            "source": str(source or "llm"),
            "intent": str(intent or "unknown"),
            "query_hash": q_hash,
            "prompt_preview": _scrub(user_text, 140),
            "prompt_chars": len(user_text or ""),
            "response_chars": len(response_text or ""),
            "latency_ms": round(float(latency_ms), 1),
            "tokens_per_sec": round(float(tokens_per_sec), 1),
            "tools_used": list(tools_used),
            "tool_calls_count": int(tool_calls_count),
            "tool_errors_count": int(tool_errors_count),
            "task_completed": bool(task_completed),
            "raw_tool_leak": detect_raw_tool_leak(response_text),
        }
        self._append(rec)
        self.last_turn_meta = rec
        return rec

    def record_feedback(self, rating: int, note: str = "") -> Optional[Dict[str, Any]]:
        """Attach explicit user rating (+1 good, -1 bad) to the most recent turn."""
        if self.last_turn_meta is None:
            return None
        rec = {
            "type": "feedback",
            "ts": round(time.time(), 3),
            "rating": 1 if rating > 0 else -1,
            "note": _scrub(note, 240),
            "model": self.last_turn_meta.get("model", "unknown"),
            "source": self.last_turn_meta.get("source", "llm"),
            "query_hash": self.last_turn_meta.get("query_hash", ""),
            "prompt_preview": self.last_turn_meta.get("prompt_preview", ""),
            "latency_ms": self.last_turn_meta.get("latency_ms", 0.0),
        }
        self._append(rec)
        return rec


def _percentile(vals: List[float], pct: float) -> float:
    if not vals:
        return 0.0
    ordered = sorted(vals)
    idx = min(len(ordered) - 1, max(0, int(round((pct / 100.0) * (len(ordered) - 1)))))
    return round(ordered[idx], 1)


def analyze_all_telemetry(
    *,
    evr_interactions_path: Path = DEFAULT_EVR_INTERACTIONS,
    nova_telemetry_path: Path = DEFAULT_TELEMETRY_PATH,
    experience_ledger_path: Path = DEFAULT_EXPERIENCE_LEDGER,
    trajectory_db_path: Path = DEFAULT_TRAJECTORY_DB,
) -> Dict[str, Any]:
    """Aggregate live evrd + Nova-Claw telemetry into an actionable improvement report."""
    model_stats: Dict[str, Dict[str, Any]] = {}

    def _bucket(model: str) -> Dict[str, Any]:
        return model_stats.setdefault(
            model,
            {
                "turns": 0,
                "latencies_ms": [],
                "tps_samples": [],
                "response_chars": [],
                "tool_call_turns": 0,
                "tool_errors": 0,
                "raw_tool_leaks": 0,
                "empty_or_short": 0,
                "slow_over_30s": 0,
                "thumbs_up": 0,
                "thumbs_down": 0,
            },
        )

    # 1. evrd server telemetry (~/.evr/telemetry/interactions.jsonl)
    evr_count = 0
    if evr_interactions_path.is_file():
        for line in evr_interactions_path.read_text(encoding="utf-8", errors="ignore").splitlines():
            if not line.strip():
                continue
            try:
                r = json.loads(line)
            except Exception:
                continue
            evr_count += 1
            m = str(r.get("model") or "unknown")
            b = _bucket(m)
            b["turns"] += 1
            dur = float(r.get("duration_ms") or 0.0)
            if dur >= 0:
                b["latencies_ms"].append(dur)
                if dur > 30000:
                    b["slow_over_30s"] += 1
            resp = str(r.get("response") or "")
            b["response_chars"].append(len(resp))
            if len(resp.strip()) < 8:
                b["empty_or_short"] += 1
            if r.get("finish_reason") == "tool_calls":
                b["tool_call_turns"] += 1
            if detect_raw_tool_leak(resp):
                b["raw_tool_leaks"] += 1

    # 2. Nova-Claw structured improvement telemetry + user feedback
    nova_turns = 0
    feedback_notes: List[Dict[str, Any]] = []
    repeated_prompts: collections.Counter = collections.Counter()
    if nova_telemetry_path.is_file():
        for line in nova_telemetry_path.read_text(encoding="utf-8", errors="ignore").splitlines():
            if not line.strip():
                continue
            try:
                r = json.loads(line)
            except Exception:
                continue
            rtype = r.get("type")
            m = str(r.get("model") or "unknown")
            b = _bucket(m)
            if rtype == "turn":
                nova_turns += 1
                if r.get("tokens_per_sec", 0) > 0:
                    b["tps_samples"].append(float(r["tokens_per_sec"]))
                b["tool_errors"] += int(r.get("tool_errors_count") or 0)
                if r.get("raw_tool_leak"):
                    b["raw_tool_leaks"] += 1
                if r.get("prompt_preview"):
                    repeated_prompts[r["prompt_preview"]] += 1
            elif rtype == "feedback":
                if int(r.get("rating", 0)) > 0:
                    b["thumbs_up"] += 1
                else:
                    b["thumbs_down"] += 1
                feedback_notes.append(r)

    # 3. Cognitive experience ledger
    ledger_total = 0
    ledger_fails = 0
    if experience_ledger_path.is_file():
        for line in experience_ledger_path.read_text(encoding="utf-8", errors="ignore").splitlines():
            if not line.strip():
                continue
            try:
                r = json.loads(line)
            except Exception:
                continue
            ledger_total += 1
            if not r.get("success", True):
                ledger_fails += 1

    # 4. Trajectory DB cached interactions
    traj_count = 0
    if trajectory_db_path.is_file():
        try:
            with closing(sqlite3.connect(str(trajectory_db_path), timeout=3.0)) as conn:
                traj_count = int(conn.execute("SELECT COUNT(*) FROM interactions").fetchone()[0])
        except Exception:
            pass

    # Build summary table + prioritized recommendations
    models_summary: List[Dict[str, Any]] = []
    recommendations: List[str] = []
    for m, b in sorted(model_stats.items(), key=lambda kv: kv[1]["turns"], reverse=True):
        turns = max(1, b["turns"])
        p50 = _percentile(b["latencies_ms"], 50)
        p95 = _percentile(b["latencies_ms"], 95)
        avg_chars = round(statistics.mean(b["response_chars"]), 0) if b["response_chars"] else 0
        avg_tps = round(statistics.mean(b["tps_samples"]), 1) if b["tps_samples"] else 0.0
        models_summary.append({
            "model": m,
            "turns": b["turns"],
            "p50_ms": p50,
            "p95_ms": p95,
            "avg_chars": int(avg_chars),
            "avg_tps": avg_tps,
            "tool_call_turns": b["tool_call_turns"],
            "raw_tool_leaks": b["raw_tool_leaks"],
            "slow_over_30s": b["slow_over_30s"],
            "thumbs_up": b["thumbs_up"],
            "thumbs_down": b["thumbs_down"],
        })
        if b["raw_tool_leaks"] > 0:
            recommendations.append(
                f"`{m}` leaked raw tool-call JSON on {b['raw_tool_leaks']}/{b['turns']} turns — verify `evrd` is restarted with the new `mlx_provider.py` `tool_calls` fallback parser (`58a119b`)."
            )
        if b["slow_over_30s"] >= 3:
            recommendations.append(
                f"`{m}` had {b['slow_over_30s']}/{b['turns']} turns over 30s (p95={p95:.0f}ms) — lower `max_tokens` or route fast coding turns to `evr-qwen:3-coder` (p50=6.7s) / `evr/logic-oracle` (11ms)."
            )

    if ledger_fails > 0:
        recommendations.append(
            f"`experience_ledger.jsonl` logged {ledger_fails}/{ledger_total} low-score reflection turns — inspect goal scoring in `core/cognitive.py` so simple chat turns aren't scored as incomplete multi-step goals."
        )
    if nova_turns == 0:
        recommendations.append(
            "Structured per-turn Nova-Claw telemetry (`~/.deepclaw/improvement_telemetry.jsonl`) is newly enabled — use `/good` and `/bad <reason>` after real turns to build a ranked preference dataset for EVR fine-tuning."
        )

    return {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "sources": {
            "evrd_interactions": evr_count,
            "nova_telemetry_turns": nova_turns,
            "experience_ledger_rows": ledger_total,
            "trajectory_db_rows": traj_count,
        },
        "models": models_summary,
        "top_repeated_prompts": repeated_prompts.most_common(5),
        "recent_feedback": feedback_notes[-5:],
        "recommendations": recommendations,
    }


def format_insights_markdown(report: Dict[str, Any]) -> str:
    src = report["sources"]
    lines = [
        f"### Nova-Claw & EVR Telemetry Insights ({report['generated_at']})",
        f"- **Data gathered:** `{src['evrd_interactions']}` evrd interactions | `{src['nova_telemetry_turns']}` Nova-Claw turns | `{src['experience_ledger_rows']}` reflection entries | `{src['trajectory_db_rows']}` trajectory rows",
        "",
        "| Model | Turns | p50 Latency | p95 Latency | Avg Chars | Tool Turns | Raw Leaks | >30s | 👍/👎 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in report["models"][:12]:
        lines.append(
            f"| `{row['model']}` | {row['turns']} | {row['p50_ms']:.0f} ms | {row['p95_ms']:.0f} ms | "
            f"{row['avg_chars']} | {row['tool_call_turns']} | {row['raw_tool_leaks']} | "
            f"{row['slow_over_30s']} | {row['thumbs_up']}/{row['thumbs_down']} |"
        )
    if report["recommendations"]:
        lines.append("\n### Prioritized Improvement Opportunities")
        for i, rec in enumerate(report["recommendations"], 1):
            lines.append(f"{i}. {rec}")
    return "\n".join(lines)
