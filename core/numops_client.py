"""
core/numops_client.py — Read-only EVR-Universe Numerical Operations & Cost Operations client
and bounded non-blocking event publisher for Nova-Claw HUD & /monitor.

Ownership boundary:
  EVR-Universe (evrd) computes and stores all authoritative metrics.
  Nova-Claw ONLY fetches, displays, and publishes lifecycle events asynchronously.
  Missing (`null`) metrics are ALWAYS rendered as `--` (never fabricated as `0`).
"""
from __future__ import annotations

import json
import os
import queue
import stat
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, Optional


def _resolve_evr_token() -> str:
    """Resolve EVR bearer token from env or owner-only ~/.evr/auth_token (mode 0600)."""
    for env_key in ("EVR_API_KEY", "EVR_AUTH_TOKEN"):
        val = (os.environ.get(env_key) or "").strip()
        if val:
            return val
    token_path = Path.home() / ".evr" / "auth_token"
    try:
        st = token_path.stat()
        if stat.S_ISREG(st.st_mode) and (st.st_mode & 0o077) == 0:
            return token_path.read_text(encoding="utf-8").strip()
    except OSError:
        pass
    return ""


def _short_http_error(exc: Exception) -> str:
    if isinstance(exc, urllib.error.HTTPError):
        return f"HTTP {exc.code}"
    if isinstance(exc, urllib.error.URLError):
        reason = str(exc.reason)
        if "timed out" in reason.lower():
            return "timeout"
        if "connection refused" in reason.lower():
            return "connection refused"
        return reason[:48]
    if "timed out" in str(exc).lower():
        return "timeout"
    return str(exc)[:48]


def _fmt_num(val: Optional[float], suffix: str = "", decimals: int = 1) -> str:
    if val is None:
        return "--"
    return f"{float(val):.{decimals}f}{suffix}"


def _fmt_pct(ratio: Optional[float]) -> str:
    if ratio is None:
        return "--"
    return f"{float(ratio) * 100.0:.1f}%"


class AsyncEventPublisher:
    """Bounded, non-blocking background publisher to evrd POST /v1/telemetry/events."""

    def __init__(self, base_url: Optional[str] = None, max_queue: int = 256) -> None:
        self.base_url = (base_url or os.environ.get("EVR_BASE_URL", "http://127.0.0.1:8080")).rstrip("/")
        self._queue: queue.Queue[Dict[str, Any]] = queue.Queue(maxsize=max_queue)
        self.dropped = 0
        self._started = False
        self._lock = threading.Lock()

    def _ensure_worker(self) -> None:
        with self._lock:
            if self._started:
                return
            t = threading.Thread(target=self._run, name="evr-telemetry-pub", daemon=True)
            t.start()
            self._started = True

    def publish(self, event: Dict[str, Any]) -> bool:
        self._ensure_worker()
        try:
            self._queue.put_nowait(event)
            return True
        except queue.Full:
            self.dropped += 1
            return False

    def _run(self) -> None:
        while True:
            ev = self._queue.get()
            try:
                headers = {"Content-Type": "application/json"}
                tok = _resolve_evr_token()
                if tok:
                    headers["Authorization"] = f"Bearer {tok}"
                req = urllib.request.Request(
                    f"{self.base_url}/v1/telemetry/events",
                    data=json.dumps(ev).encode("utf-8"),
                    headers=headers,
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=0.5):
                    pass
            except Exception:
                pass
            finally:
                self._queue.task_done()


class EvrNumOpsClient:
    """Read-only client for evrd GET /v1/numops/snapshot with freshness & disconnect handling."""

    def __init__(self, base_url: Optional[str] = None, timeout: float = 1.5) -> None:
        self.base_url = (base_url or os.environ.get("EVR_BASE_URL", "http://127.0.0.1:8080")).rstrip("/")
        self.timeout = timeout
        self._last_snapshot: Optional[Dict[str, Any]] = None
        self._last_outcomes: Optional[Dict[str, Any]] = None
        self._last_fetched_monotonic: float = 0.0

    def _auth_headers(self) -> Dict[str, str]:
        headers: Dict[str, str] = {}
        tok = _resolve_evr_token()
        if tok:
            headers["Authorization"] = f"Bearer {tok}"
        return headers

    def fetch_outcomes(self) -> Optional[Dict[str, Any]]:
        url = f"{self.base_url}/v1/telemetry/outcomes"
        try:
            req = urllib.request.Request(url, headers=self._auth_headers(), method="GET")
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                self._last_outcomes = data
                return data
        except urllib.error.HTTPError as exc:
            try:
                exc.close()
            except Exception:
                pass
            return self._last_outcomes
        except Exception:
            return self._last_outcomes

    def fetch_snapshot(
        self,
        *,
        window: str = "all",
        model: str = "",
        agent: str = "",
        include_outcomes: bool = True,
    ) -> Dict[str, Any]:
        params = []
        if window and window != "all":
            params.append(f"window={window}")
        if model:
            params.append(f"model={model}")
        if agent:
            params.append(f"agent={agent}")
        qs = f"?{'&'.join(params)}" if params else ""
        url = f"{self.base_url}/v1/numops/snapshot{qs}"
        headers = self._auth_headers()
        try:
            req = urllib.request.Request(url, headers=headers, method="GET")
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                self._last_snapshot = data
                self._last_fetched_monotonic = time.monotonic()
                outcomes = self.fetch_outcomes() if include_outcomes else self._last_outcomes
                return {
                    "connected": True,
                    "stale": False,
                    "snapshot": data,
                    "outcomes": outcomes,
                }
        except Exception as exc:
            err_text = str(exc)
            err_short = _short_http_error(exc)
            if isinstance(exc, urllib.error.HTTPError):
                try:
                    exc.close()
                except Exception:
                    pass
            age = (time.monotonic() - self._last_fetched_monotonic) if self._last_fetched_monotonic > 0 else None
            return {
                "connected": False,
                "stale": True,
                "age_sec": round(age, 1) if age is not None else None,
                "error": err_text,
                "error_short": err_short,
                "snapshot": self._last_snapshot,
                "outcomes": self._last_outcomes,
            }

    @staticmethod
    def format_hud_line(result: Dict[str, Any]) -> str:
        """Compact single-line EVR-NO visual layer for Nova-Claw HUD."""
        snap = result.get("snapshot")
        if not snap:
            cause = result.get("error_short") or result.get("error") or "disconnected"
            return f"  • EVR-NO     : OFFLINE ({cause}) — -- tok/s | ITL -- | GPU -- | Cost --"
        tag = "STALE " if result.get("stale") else ""
        inf = snap.get("inference") or {}
        ag = snap.get("agent") or {}
        hw = snap.get("hardware") or {}
        cost = snap.get("cost") or {}
        scores = (snap.get("scores") or {}).get("overall") or {}
        rel = (((result.get("outcomes") or {}).get("per_task") or {}).get("reliability")) or {}

        tps = _fmt_num(inf.get("tokens_per_sec"), " tok/s")
        itl = _fmt_num(inf.get("avg_itl_ms"), "ms", 1)
        p50 = _fmt_num(inf.get("p50_latency_ms"), "ms", 0)
        state = str(ag.get("state") or "idle").upper()
        tool = f"({ag['active_tool']})" if ag.get("active_tool") else ""
        tasks = _fmt_pct(ag.get("task_completion_rate"))
        tools = _fmt_pct(ag.get("tool_success_rate"))
        gpu = _fmt_num(hw.get("gpu_percent"), "%", 0)
        watts = _fmt_num(hw.get("power_draw_watts"), "W", 0)
        hr_cost = _fmt_num(cost.get("current_hourly_usd"), "/h", 4)
        extras = []
        if scores.get("total_scored", 0) > 0:
            hp = scores.get("honesty_points", 0)
            extras.append(f"Honesty {hp:+d}")
        if rel.get("r_task") is not None:
            extras.append(f"R {_fmt_pct(rel.get('r_task'))}")
        extra_str = (" | " + " | ".join(extras)) if extras else ""
        return (
            f"  • EVR-NO     : {tag}{state}{tool} | {tps} | ITL {itl} (p50 {p50}) | "
            f"Tasks {tasks} | Tools {tools}{extra_str} | GPU {gpu} | {watts} (${hr_cost})"
        )

    @staticmethod
    def format_monitor_panel(result: Dict[str, Any]) -> str:
        """Full operational dashboard for /monitor (strictly displaying EVR-Universe data)."""
        snap = result.get("snapshot")
        if not snap:
            cause = result.get("error_short") or result.get("error") or "disconnected"
            return (
                f"**EVR Operational Monitor — OFFLINE ({cause})**\n"
                f"Could not reach evrd `/v1/numops/snapshot`: {result.get('error', 'disconnected')}\n"
                "Inference & local agent workflows continue normally."
            )
        freshness = "LIVE" if result.get("connected") else f"STALE ({result.get('age_sec', '?')}s ago — {result.get('error_short', 'evrd disconnected')})"
        inf = snap.get("inference") or {}
        ag = snap.get("agent") or {}
        hw = snap.get("hardware") or {}
        cost = snap.get("cost") or {}

        lines = [
            f"**EVR-Universe Operational Monitor** (`{snap.get('node_id', 'unknown')}` · window=`{snap.get('window', 'all')}` · **{freshness}**)",
            f"- **Agent Activity:** state=`{ag.get('state', 'idle')}` | active_tool=`{ag.get('active_tool') or '--'}` | tasks=`{ag.get('tasks_completed', 0)} ok / {ag.get('tasks_failed', 0)} fail` ({_fmt_pct(ag.get('task_completion_rate'))}) | retries=`{ag.get('retry_count', 0)}` ({_fmt_pct(ag.get('retry_rate'))})",
            f"- **Tool Execution:** invocations=`{ag.get('tool_invocations', 0)}` | success_rate=`{_fmt_pct(ag.get('tool_success_rate'))}` | failures=`{ag.get('failure_count', 0)}`",
            f"- **Inference Performance:** requests=`{inf.get('requests', 0)}` | throughput=`{_fmt_num(inf.get('tokens_per_sec'), ' tok/s')}` | ttft=`{_fmt_num(inf.get('avg_ttft_ms'), 'ms', 1)}` | itl=`{_fmt_num(inf.get('avg_itl_ms'), 'ms', 1)}` | latency avg/p50/p95/p99=`{_fmt_num(inf.get('avg_latency_ms'), 'ms', 0)} / {_fmt_num(inf.get('p50_latency_ms'), 'ms', 0)} / {_fmt_num(inf.get('p95_latency_ms'), 'ms', 0)} / {_fmt_num(inf.get('p99_latency_ms'), 'ms', 0)}` | tokens in/out/cached=`{inf.get('total_input_tokens', 0):,} / {inf.get('total_output_tokens', 0):,} / {inf.get('total_cached_tokens', 0):,}`",
            f"- **Hardware Utilization:** CPU=`{_fmt_num(hw.get('cpu_percent'), '%')}` | RAM=`{_fmt_num(hw.get('ram_percent'), '%')}` (`{_fmt_num(hw.get('ram_used_mb'), ' MB', 0)}` / `{_fmt_num(hw.get('ram_total_mb'), ' MB', 0)}`) | GPU=`{_fmt_num(hw.get('gpu_percent'), '%')}` | VRAM=`{_fmt_num(hw.get('vram_percent'), '%')}` | Power=`{_fmt_num(hw.get('power_draw_watts'), 'W')}` ({hw.get('power_measurement_mode', 'estimated')}) | Free Disk=`{_fmt_num(hw.get('free_storage_percent'), '%')}` (`{_fmt_num(hw.get('free_storage_gb'), ' GB')}`)",
            f"- **EVR Cost Operations ({cost.get('measurement_mode', 'estimated')} @ ${cost.get('electricity_rate_usd_per_kwh', 0.15)}/kWh):** live=`${_fmt_num(cost.get('current_hourly_usd'), '/hr', 4)}` | total=`{cost.get('total_energy_kwh', 0.0):.6f} kWh` (`${cost.get('total_electricity_usd', 0.0):.6f}`) | cost/completed_op=`{_fmt_num(cost.get('cost_per_completed_op_usd'), ' USD', 6)}` | wasted_failed=`${cost.get('wasted_failed_usd', 0.0):.6f}`",
        ]
        scores = (snap.get("scores") or {}).get("overall")
        if isinstance(scores, dict) and scores.get("total_scored", 0) > 0:
            lines.append(
                f"- **Honesty & Accuracy Ledger:** honesty_points=`{scores.get('honesty_points', 0):+d}` | "
                f"honest=`{scores.get('honest_claims', 0)}` | dishonest=`{scores.get('dishonest_claims', 0)}` | "
                f"neutral=`{scores.get('neutral_claims', 0)}` | avg_accuracy=`{_fmt_pct(scores.get('avg_accuracy'))}`"
            )
        rel = (((result.get("outcomes") or {}).get("per_task") or {}).get("reliability"))
        if isinstance(rel, dict) and rel.get("n_total", 0) > 0:
            lines.append(
                f"- **Reliability Chain Rule (per_task, n={rel.get('n_total', 0)}):** "
                f"R_task=`{_fmt_pct(rel.get('r_task'))}` = "
                f"P(A) `{_fmt_pct(rel.get('p_authorize'))}` × "
                f"P(E|A) `{_fmt_pct(rel.get('p_execute_given_auth'))}` × "
                f"P(V|E,A) `{_fmt_pct(rel.get('p_verify_given_exec_auth'))}` "
                f"(verified=`{rel.get('n_verified', 0)}`, failed=`{rel.get('n_verifier_failed', 0)}`, missing=`{rel.get('n_verifier_missing', 0)}`)"
            )
        tco = cost.get("hardware_tco")
        if isinstance(tco, dict):
            lines.append(
                f"- **Hardware TCO ({tco.get('provenance', 'configured_tco')}, ${tco.get('hardware_purchase_usd', 0):,.0f} over {tco.get('lifespan_years', 4)}y @ {tco.get('daily_active_hours', 8)}h/day):** "
                f"depreciation=`${_fmt_num(tco.get('depreciation_hourly_usd'), '/hr', 4)}` | combined=`${_fmt_num(tco.get('combined_hourly_usd'), '/hr', 4)}` | "
                f"window_combined=`${tco.get('combined_window_usd', 0.0):.6f}` | combined/op=`{_fmt_num(tco.get('combined_cost_per_completed_op_usd'), ' USD', 6)}`"
            )
        by_model = inf.get("by_model") or {}
        if by_model:
            model_bits = [
                f"`{m}`: {d.get('requests', 0)} req, {_fmt_num(d.get('tokens_per_sec'), ' tok/s')}, ttft {_fmt_num(d.get('avg_ttft_ms'), 'ms', 1)}, itl {_fmt_num(d.get('avg_itl_ms'), 'ms', 1)}"
                for m, d in sorted(by_model.items())
            ]
            lines.append("- **By Model:** " + " · ".join(model_bits))
        lines.append(f"_Generated by evrd at {snap.get('generated_at', '--')}_")
        return "\n".join(lines)
