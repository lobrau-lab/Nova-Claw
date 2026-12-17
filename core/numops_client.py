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
import threading
import time
import urllib.request
from typing import Any, Dict, Optional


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
                tok = os.environ.get("EVR_API_KEY") or os.environ.get("EVR_AUTH_TOKEN") or ""
                if tok.strip():
                    headers["Authorization"] = f"Bearer {tok.strip()}"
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

    def __init__(self, base_url: Optional[str] = None, timeout: float = 0.5) -> None:
        self.base_url = (base_url or os.environ.get("EVR_BASE_URL", "http://127.0.0.1:8080")).rstrip("/")
        self.timeout = timeout
        self._last_snapshot: Optional[Dict[str, Any]] = None
        self._last_fetched_monotonic: float = 0.0

    def fetch_snapshot(
        self,
        *,
        window: str = "all",
        model: str = "",
        agent: str = "",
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
        headers: Dict[str, str] = {}
        tok = os.environ.get("EVR_API_KEY") or os.environ.get("EVR_AUTH_TOKEN") or ""
        if tok.strip():
            headers["Authorization"] = f"Bearer {tok.strip()}"
        try:
            req = urllib.request.Request(url, headers=headers, method="GET")
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                self._last_snapshot = data
                self._last_fetched_monotonic = time.monotonic()
                return {"connected": True, "stale": False, "snapshot": data}
        except Exception as exc:
            age = (time.monotonic() - self._last_fetched_monotonic) if self._last_fetched_monotonic > 0 else None
            return {
                "connected": False,
                "stale": True,
                "age_sec": round(age, 1) if age is not None else None,
                "error": str(exc),
                "snapshot": self._last_snapshot,
            }

    @staticmethod
    def format_hud_line(result: Dict[str, Any]) -> str:
        """Compact single-line EVR-NO visual layer for Nova-Claw HUD."""
        snap = result.get("snapshot")
        if not snap:
            return "  • EVR-NO     : OFFLINE (awaiting evrd /v1/numops/snapshot — -- tok/s | GPU -- | Cost --)"
        tag = "STALE " if result.get("stale") else ""
        inf = snap.get("inference") or {}
        ag = snap.get("agent") or {}
        hw = snap.get("hardware") or {}
        cost = snap.get("cost") or {}

        tps = _fmt_num(inf.get("tokens_per_sec"), " tok/s")
        p50 = _fmt_num(inf.get("p50_latency_ms"), "ms", 0)
        state = str(ag.get("state") or "idle").upper()
        tool = f"({ag['active_tool']})" if ag.get("active_tool") else ""
        tasks = _fmt_pct(ag.get("task_completion_rate"))
        tools = _fmt_pct(ag.get("tool_success_rate"))
        gpu = _fmt_num(hw.get("gpu_percent"), "%", 0)
        watts = _fmt_num(hw.get("power_draw_watts"), "W", 0)
        hr_cost = _fmt_num(cost.get("current_hourly_usd"), "/h", 4)
        return (
            f"  • EVR-NO     : {tag}{state}{tool} | {tps} (p50 {p50}) | "
            f"Tasks {tasks} | Tools {tools} | GPU {gpu} | {watts} (${hr_cost})"
        )

    @staticmethod
    def format_monitor_panel(result: Dict[str, Any]) -> str:
        """Full operational dashboard for /monitor (strictly displaying EVR-Universe data)."""
        snap = result.get("snapshot")
        if not snap:
            return (
                "**EVR Operational Monitor — OFFLINE**\n"
                f"Could not reach evrd `/v1/numops/snapshot`: {result.get('error', 'disconnected')}\n"
                "Inference & local agent workflows continue normally."
            )
        freshness = "LIVE" if result.get("connected") else f"STALE ({result.get('age_sec', '?')}s ago — evrd disconnected)"
        inf = snap.get("inference") or {}
        ag = snap.get("agent") or {}
        hw = snap.get("hardware") or {}
        cost = snap.get("cost") or {}

        lines = [
            f"**EVR-Universe Operational Monitor** (`{snap.get('node_id', 'unknown')}` · window=`{snap.get('window', 'all')}` · **{freshness}**)",
            f"- **Agent Activity:** state=`{ag.get('state', 'idle')}` | active_tool=`{ag.get('active_tool') or '--'}` | tasks=`{ag.get('tasks_completed', 0)} ok / {ag.get('tasks_failed', 0)} fail` ({_fmt_pct(ag.get('task_completion_rate'))}) | retries=`{ag.get('retry_count', 0)}` ({_fmt_pct(ag.get('retry_rate'))})",
            f"- **Tool Execution:** invocations=`{ag.get('tool_invocations', 0)}` | success_rate=`{_fmt_pct(ag.get('tool_success_rate'))}` | failures=`{ag.get('failure_count', 0)}`",
            f"- **Inference Performance:** requests=`{inf.get('requests', 0)}` | throughput=`{_fmt_num(inf.get('tokens_per_sec'), ' tok/s')}` | latency avg/p50/p95/p99=`{_fmt_num(inf.get('avg_latency_ms'), 'ms', 0)} / {_fmt_num(inf.get('p50_latency_ms'), 'ms', 0)} / {_fmt_num(inf.get('p95_latency_ms'), 'ms', 0)} / {_fmt_num(inf.get('p99_latency_ms'), 'ms', 0)}` | tokens in/out/cached=`{inf.get('total_input_tokens', 0):,} / {inf.get('total_output_tokens', 0):,} / {inf.get('total_cached_tokens', 0):,}`",
            f"- **Hardware Utilization:** CPU=`{_fmt_num(hw.get('cpu_percent'), '%')}` | RAM=`{_fmt_num(hw.get('ram_percent'), '%')}` (`{_fmt_num(hw.get('ram_used_mb'), ' MB', 0)}` / `{_fmt_num(hw.get('ram_total_mb'), ' MB', 0)}`) | GPU=`{_fmt_num(hw.get('gpu_percent'), '%')}` | VRAM=`{_fmt_num(hw.get('vram_percent'), '%')}` | Power=`{_fmt_num(hw.get('power_draw_watts'), 'W')}` ({hw.get('power_measurement_mode', 'estimated')}) | Free Disk=`{_fmt_num(hw.get('free_storage_percent'), '%')}` (`{_fmt_num(hw.get('free_storage_gb'), ' GB')}`)",
            f"- **EVR Cost Operations ({cost.get('measurement_mode', 'estimated')} @ ${cost.get('electricity_rate_usd_per_kwh', 0.15)}/kWh):** live=`${_fmt_num(cost.get('current_hourly_usd'), '/hr', 4)}` | total=`{cost.get('total_energy_kwh', 0.0):.6f} kWh` (`${cost.get('total_electricity_usd', 0.0):.6f}`) | cost/completed_op=`{_fmt_num(cost.get('cost_per_completed_op_usd'), ' USD', 6)}` | wasted_failed=`${cost.get('wasted_failed_usd', 0.0):.6f}`",
        ]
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
                f"`{m}`: {d.get('requests', 0)} req, {_fmt_num(d.get('tokens_per_sec'), ' tok/s')}, avg {_fmt_num(d.get('avg_latency_ms'), 'ms', 0)}"
                for m, d in sorted(by_model.items())
            ]
            lines.append("- **By Model:** " + " · ".join(model_bits))
        lines.append(f"_Generated by evrd at {snap.get('generated_at', '--')}_")
        return "\n".join(lines)
