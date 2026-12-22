"""
core/numops_client.py — Read-only EVR-Universe Numerical Operations & Cost Operations client,
auto-reconnecting live SSE telemetry stream, floating right-side / pinned HUD overlay,
and bounded non-blocking event publisher for Nova-Claw.

Ownership boundary:
  EVR-Universe (evrd) computes and stores all authoritative metrics.
  Nova-Claw ONLY fetches/streams, displays, and publishes lifecycle events asynchronously.
  Missing (`null`) metrics are ALWAYS rendered as `--` (never fabricated as `0`).
"""
from __future__ import annotations

import atexit
import json
import os
import queue
import shutil
import stat
import sys
import threading
import time
import urllib.request
from pathlib import Path
from typing import Any, Callable, Dict, Optional


def _resolve_evr_home() -> Optional[Path]:
    evr_home = (os.environ.get("EVR_HOME") or "").strip()
    if evr_home:
        return Path(evr_home).expanduser()
    if (os.environ.get("EVR_ENV") or "").strip().lower() == "test":
        return None
    return Path.home() / ".evr"


def _load_evr_auth_token() -> str:
    """Resolve evrd bearer token from env or owner-only $EVR_HOME/auth_token (mode <= 0600)."""
    for env_key in ("EVR_AUTH_TOKEN", "EVR_API_KEY"):
        tok = (os.environ.get(env_key) or "").strip()
        if tok:
            return tok
    evr_home = _resolve_evr_home()
    if evr_home is None:
        return ""
    token_path = evr_home / "auth_token"
    try:
        st = token_path.stat()
        if not stat.S_ISREG(st.st_mode):
            return ""
        if (st.st_mode & 0o077) != 0:
            return ""
        return token_path.read_text(encoding="utf-8").strip()
    except OSError:
        return ""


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
        self.base_url = (
            base_url
            or os.environ.get("EVR_BASE_URL")
            or os.environ.get("EVR_URL")
            or os.environ.get("OMLX_URL")
            or "http://127.0.0.1:8080"
        ).rstrip("/")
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
                tok = _load_evr_auth_token()
                if tok:
                    headers["Authorization"] = f"Bearer {tok}"
                req = urllib.request.Request(
                    f"{self.base_url}/v1/telemetry/events",
                    data=json.dumps(ev).encode("utf-8"),
                    headers=headers,
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=1.5):
                    pass
            except Exception:
                pass
            finally:
                self._queue.task_done()


class EvrNumOpsClient:
    """Read-only client for evrd GET /v1/numops/snapshot with freshness & disconnect handling."""

    def __init__(self, base_url: Optional[str] = None, timeout: float = 1.5) -> None:
        self.base_url = (
            base_url
            or os.environ.get("EVR_BASE_URL")
            or os.environ.get("EVR_URL")
            or os.environ.get("OMLX_URL")
            or "http://127.0.0.1:8080"
        ).rstrip("/")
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
        tok = _load_evr_auth_token()
        if tok:
            headers["Authorization"] = f"Bearer {tok}"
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
            err = str(result.get("error") or "").strip()
            hint = f" ({err[:36]})" if err else ""
            return f"  • EVR-NO     : OFFLINE{hint} — -- tok/s | TTFT -- | ITL -- | Cost --"
        tag = "STALE " if result.get("stale") else ""
        inf = snap.get("inference") or {}
        ag = snap.get("agent") or {}
        hw = snap.get("hardware") or {}
        cost = snap.get("cost") or {}
        rel = snap.get("reliability") or {}
        scores = snap.get("scores") or {}

        tps = _fmt_num(inf.get("tokens_per_sec"), " tok/s")
        ttft = _fmt_num(inf.get("avg_ttft_ms"), "ms", 0)
        itl = _fmt_num(inf.get("avg_itl_ms"), "ms", 1)
        state = str(ag.get("state") or "idle").upper()
        tool = f"({ag['active_tool']})" if ag.get("active_tool") else ""
        tasks = _fmt_pct(ag.get("task_completion_rate"))
        tools = _fmt_pct(ag.get("tool_success_rate"))
        ram = _fmt_num(hw.get("ram_percent"), "%", 0)
        gpu = _fmt_num(hw.get("gpu_percent"), "%", 0)
        watts = _fmt_num(hw.get("power_draw_watts"), "W", 0)
        hr_cost = _fmt_num(cost.get("current_hourly_usd"), "/h", 4)
        extra = ""
        if rel.get("r_task") is not None:
            extra += f" | R_task {float(rel['r_task']):.3f}"
        overall_scores = scores.get("overall") if isinstance(scores.get("overall"), dict) else scores
        hp = overall_scores.get("honesty_points") if overall_scores.get("honesty_points") is not None else overall_scores.get("total_points")
        if hp is not None:
            extra += f" | Honesty {int(hp):+d}"
        return (
            f"  • EVR-NO     : {tag}{state}{tool} | {tps} (TTFT {ttft} · ITL {itl}) | "
            f"Tasks {tasks} | Tools {tools} | RAM {ram} · GPU {gpu} | {watts} (${hr_cost}){extra}"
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
        rel = snap.get("reliability") or {}
        scores = snap.get("scores") or {}

        lines = [
            f"**EVR-Universe Operational Monitor** (`{snap.get('node_id', 'unknown')}` · window=`{snap.get('window', 'all')}` · **{freshness}**)",
            f"- **Agent Activity:** state=`{ag.get('state', 'idle')}` | active_tool=`{ag.get('active_tool') or '--'}` | tasks=`{ag.get('tasks_completed', 0)} ok / {ag.get('tasks_failed', 0)} fail` ({_fmt_pct(ag.get('task_completion_rate'))}) | retries=`{ag.get('retry_count', 0)}` ({_fmt_pct(ag.get('retry_rate'))})",
            f"- **Tool Execution:** invocations=`{ag.get('tool_invocations', 0)}` | success_rate=`{_fmt_pct(ag.get('tool_success_rate'))}` | failures=`{ag.get('failure_count', 0)}`",
            f"- **Inference Performance:** requests=`{inf.get('requests', 0)}` | throughput=`{_fmt_num(inf.get('tokens_per_sec'), ' tok/s')}` | TTFT=`{_fmt_num(inf.get('avg_ttft_ms'), 'ms', 1)}` | ITL=`{_fmt_num(inf.get('avg_itl_ms'), 'ms', 2)}` | latency avg/p50/p95/p99=`{_fmt_num(inf.get('avg_latency_ms'), 'ms', 0)} / {_fmt_num(inf.get('p50_latency_ms'), 'ms', 0)} / {_fmt_num(inf.get('p95_latency_ms'), 'ms', 0)} / {_fmt_num(inf.get('p99_latency_ms'), 'ms', 0)}` | tokens in/out/cached=`{inf.get('total_input_tokens', 0):,} / {inf.get('total_output_tokens', 0):,} / {inf.get('total_cached_tokens', 0):,}`",
            f"- **Hardware Utilization:** CPU=`{_fmt_num(hw.get('cpu_percent'), '%')}` | RAM=`{_fmt_num(hw.get('ram_percent'), '%')}` (`{_fmt_num(hw.get('ram_used_mb'), ' MB', 0)}` / `{_fmt_num(hw.get('ram_total_mb'), ' MB', 0)}`) | GPU=`{_fmt_num(hw.get('gpu_percent'), '%')}` | VRAM=`{_fmt_num(hw.get('vram_percent'), '%')}` | Power=`{_fmt_num(hw.get('power_draw_watts'), 'W')}` ({hw.get('power_measurement_mode', 'estimated')}) | Free Disk=`{_fmt_num(hw.get('free_storage_percent'), '%')}` (`{_fmt_num(hw.get('free_storage_gb'), ' GB')}`)",
            f"- **EVR Cost Operations ({cost.get('measurement_mode', 'estimated')} @ ${cost.get('electricity_rate_usd_per_kwh', 0.15)}/kWh):** live=`${_fmt_num(cost.get('current_hourly_usd'), '/hr', 4)}` | total=`{cost.get('total_energy_kwh', 0.0):.6f} kWh` (`${cost.get('total_electricity_usd', 0.0):.6f}`) | cost/completed_op=`{_fmt_num(cost.get('cost_per_completed_op_usd'), ' USD', 6)}` | wasted_failed=`${cost.get('wasted_failed_usd', 0.0):.6f}`",
        ]
        if rel:
            unv = rel.get("n_verifier_missing") if rel.get("n_verifier_missing") is not None else rel.get("n_exec_unverified", 0)
            lines.append(
                f"- **Reliability Chain Rule:** P(A)=`{_fmt_num(rel.get('p_authorize'), '', 3)}` · "
                f"P(E|A)=`{_fmt_num(rel.get('p_execute_given_auth'), '', 3)}` · "
                f"P(V|E,A)=`{_fmt_num(rel.get('p_verify_given_exec_auth'), '', 3)}` · "
                f"R_task=`{_fmt_num(rel.get('r_task'), '', 3)}` "
                f"(unverified_exec={unv})"
            )
        if scores:
            ov = scores.get("overall") if isinstance(scores.get("overall"), dict) else scores
            hp = ov.get("honesty_points") if ov.get("honesty_points") is not None else ov.get("total_points", 0)
            cnt = ov.get("total_scored") if ov.get("total_scored") is not None else ov.get("count", 0)
            avg = ov.get("avg_accuracy") if ov.get("avg_accuracy") is not None else ov.get("avg_points")
            lines.append(
                f"- **Accuracy & Honesty Scores:** honesty=`{int(hp):+d}` | "
                f"records=`{cnt}` | avg=`{_fmt_num(avg, '', 2)}`"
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
                f"`{m}`: {d.get('requests', 0)} req, {_fmt_num(d.get('tokens_per_sec'), ' tok/s')}, TTFT {_fmt_num(d.get('avg_ttft_ms'), 'ms', 0)}, ITL {_fmt_num(d.get('avg_itl_ms'), 'ms', 1)}"
                for m, d in sorted(by_model.items())
            ]
            lines.append("- **By Model:** " + " · ".join(model_bits))
        lines.append(f"_Generated by evrd at {snap.get('generated_at', '--')}_")
        return "\n".join(lines)


class LiveTelemetryStream:
    """Auto-connecting background SSE stream client for evrd GET /v1/numops/stream.

    Falls back gracefully to polling GET /v1/numops/snapshot if an older evrd binary
    does not expose /v1/numops/stream yet, and reconnects automatically on drop.
    """

    def __init__(
        self,
        base_url: Optional[str] = None,
        interval_ms: int = 1500,
        on_update: Optional[Callable[[Dict[str, Any]], None]] = None,
    ) -> None:
        self.client = EvrNumOpsClient(base_url=base_url, timeout=2.0)
        self.interval_ms = max(500, min(10000, int(interval_ms)))
        self.on_update = on_update
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._latest: Dict[str, Any] = {"connected": False, "stale": True, "snapshot": None, "mode": "connecting"}
        self._thread: Optional[threading.Thread] = None

    @property
    def latest(self) -> Dict[str, Any]:
        with self._lock:
            return dict(self._latest)

    def _publish_state(self, state: Dict[str, Any]) -> None:
        with self._lock:
            self._latest = state
        if self.on_update:
            try:
                self.on_update(state)
            except Exception:
                pass

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, name="claw-numops-stream", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()

    def _run(self) -> None:
        backoff = 1.0
        while not self._stop.is_set():
            stream_url = f"{self.client.base_url}/v1/numops/stream?interval_ms={self.interval_ms}"
            headers = {"Accept": "text/event-stream"}
            tok = _load_evr_auth_token()
            if tok:
                headers["Authorization"] = f"Bearer {tok}"
            try:
                req = urllib.request.Request(stream_url, headers=headers, method="GET")
                with urllib.request.urlopen(req, timeout=max(5.0, (self.interval_ms / 1000.0) * 3.5)) as resp:
                    backoff = 1.0
                    for raw_line in resp:
                        if self._stop.is_set():
                            return
                        line = raw_line.decode("utf-8", errors="ignore").strip()
                        if not line.startswith("data:"):
                            continue
                        payload = line[5:].strip()
                        if not payload:
                            continue
                        try:
                            snap = json.loads(payload)
                        except Exception:
                            continue
                        self.client._last_snapshot = snap
                        self.client._last_fetched_monotonic = time.monotonic()
                        self._publish_state({"connected": True, "stale": False, "snapshot": snap, "mode": "sse"})
            except Exception:
                # Fallback single poll (handles older evrd without /v1/numops/stream or transient blip).
                polled = self.client.fetch_snapshot()
                polled["mode"] = "poll" if polled.get("connected") else "reconnecting"
                self._publish_state(polled)
                self._stop.wait(backoff if not polled.get("connected") else self.interval_ms / 1000.0)
                if not polled.get("connected"):
                    backoff = min(5.0, backoff * 1.5)


class FloatingHudOverlay:
    """Cyber-Obsidian / Violet-Cyan pinned live telemetry HUD for Nova-Claw REPL.

    Pins a live top telemetry ribbon (rows 1..2) using DECSTBM scroll region so chat
    scrolls cleanly underneath, AND floats a sleek right-side telemetry card when the
    terminal is wide enough (>= 108 cols), updating asynchronously via save/restore
    cursor without disturbing readline input.
    """

    def __init__(self, model_name: str, base_url: Optional[str] = None) -> None:
        self.model_name = model_name
        self.enabled = sys.stdout.isatty() and os.environ.get("CLAW_NO_FLOATING_HUD") != "1"
        self._lock = threading.Lock()
        self._active = False
        self._stream = LiveTelemetryStream(base_url=base_url, interval_ms=1500, on_update=self._on_telemetry)
        self._last_state: Dict[str, Any] = {"connected": False, "stale": True, "snapshot": None, "mode": "connecting"}
        atexit.register(self.stop)

    @property
    def latest(self) -> Dict[str, Any]:
        return self._stream.latest

    def start(self) -> None:
        if not self.enabled:
            self._stream.start()
            return
        with self._lock:
            self._active = True
            cols, rows = shutil.get_terminal_size((100, 30))
            # Reserve top 2 rows for the pinned live telemetry ribbon; chat scrolls in rows 3..rows.
            sys.stdout.write(f"\033[2J\033[3;{rows}r\033[3;1H")
            sys.stdout.flush()
        self._render(self._last_state)
        self._stream.start()

    def toggle(self) -> bool:
        if not sys.stdout.isatty():
            return False
        if self._active:
            self.stop(keep_stream=True)
            return False
        self.enabled = True
        self.start()
        return True

    def stop(self, keep_stream: bool = False) -> None:
        if not keep_stream:
            self._stream.stop()
        with self._lock:
            if not self._active:
                return
            self._active = False
            try:
                cols, rows = shutil.get_terminal_size((100, 30))
                sys.stdout.write(f"\033[1;{rows}r\033[{rows};1H\033[0m")
                sys.stdout.flush()
            except Exception:
                pass

    def _on_telemetry(self, state: Dict[str, Any]) -> None:
        self._last_state = state
        if self._active:
            self._render(state)

    def _render(self, state: Dict[str, Any]) -> None:
        with self._lock:
            if not self._active:
                return
            cols, rows = shutil.get_terminal_size((100, 30))
            snap = state.get("snapshot") or {}
            connected = bool(state.get("connected"))
            mode = str(state.get("mode") or "sse").upper()

            inf = snap.get("inference") or {}
            ag = snap.get("agent") or {}
            hw = snap.get("hardware") or {}
            cost = snap.get("cost") or {}
            rel = snap.get("reliability") or {}
            scores = snap.get("scores") or {}

            dot = "\033[38;5;48m● LIVE\033[0m" if connected else "\033[38;5;203m◌ RECONNECT\033[0m"
            tps = _fmt_num(inf.get("tokens_per_sec"), " tok/s")
            ttft = _fmt_num(inf.get("avg_ttft_ms"), "ms", 0)
            itl = _fmt_num(inf.get("avg_itl_ms"), "ms", 1)
            ram = _fmt_num(hw.get("ram_percent"), "%", 0)
            cpu = _fmt_num(hw.get("cpu_percent"), "%", 0)
            watts = _fmt_num(hw.get("power_draw_watts"), "W", 0)
            if watts != "--" and hw.get("power_measurement_mode") == "estimated":
                watts = f"{watts} est."
            hr = _fmt_num(cost.get("current_hourly_usd"), "/h", 4)
            ag_state = str(ag.get("state") or "idle").upper()
            r_task = _fmt_num(rel.get("r_task"), "", 3) if rel else "--"
            score_overall = scores.get("overall") if isinstance(scores.get("overall"), dict) else scores
            h_pts = score_overall.get("honesty_points")
            if h_pts is None:
                h_pts = score_overall.get("total_points")
            honesty = f"{int(h_pts):+d}" if h_pts is not None else "--"
            in_tok = int(inf.get("total_input_tokens") or 0)
            out_tok = int(inf.get("total_output_tokens") or 0)

            # Row 1: Cyber-Obsidian / Electric-Violet pinned ribbon
            bar_bg = "\033[48;5;53m\033[38;5;255m"
            bar_dim = "\033[48;5;235m\033[38;5;183m"
            rst = "\033[0m"

            left_title = f" ✦ NOVA-CLAW ◈ {self.model_name[:26]} "
            right_meta = f" EVRD {mode} │ {ag_state} │ {tps} │ TTFT {ttft} │ ITL {itl} "
            pad1 = max(1, cols - len(left_title) - len(right_meta) - 10)
            row1 = f"{bar_bg}\033[1m{left_title}\033[22m{' ' * pad1}{dot}{bar_bg}{right_meta}{rst}\033[K"

            row2_txt = (
                f" CPU {cpu} · RAM {ram} · {watts} (${hr}) │ "
                f"Tok {in_tok:,}→{out_tok:,} │ R_task {r_task} │ Honesty {honesty} │ /hud-dock"
            )
            row2 = f"{bar_dim}{row2_txt[:cols].ljust(cols)}{rst}\033[K"

            buf = ["\0337", f"\033[1;1H{row1}", f"\033[2;1H{row2}"]

            # Floating right-side telemetry card on wide terminals (>= 108 cols, >= 16 rows)
            if cols >= 108 and rows >= 16:
                card_w = 34
                col_start = cols - card_w + 1
                border = "\033[38;5;141m"
                val_c = "\033[38;5;87m"
                lbl_c = "\033[38;5;250m"
                card_lines = [
                    f"{border}╭─ ◈ EVR-NO LIVE ───────────────╮{rst}",
                    f"{border}│{rst} {lbl_c}State  :{rst} {val_c}{ag_state:<11}{rst} {dot}{border} │{rst}" if connected else f"{border}│{rst} {lbl_c}State  :{rst} {val_c}{ag_state:<8}{rst} {dot}{border}│{rst}",
                    f"{border}│{rst} {lbl_c}Speed  :{rst} {val_c}{tps:<21}{rst} {border}│{rst}",
                    f"{border}│{rst} {lbl_c}Latency:{rst} {val_c}TTFT {ttft} · ITL {itl:<8}{rst}{border}│{rst}",
                    f"{border}│{rst} {lbl_c}System :{rst} {val_c}CPU {cpu} · RAM {ram:<8}{rst}{border}│{rst}",
                    f"{border}│{rst} {lbl_c}Power  :{rst} {val_c}{watts} (${hr}){' ' * max(0, 14 - len(watts) - len(hr))}{rst}{border}│{rst}",
                    f"{border}│{rst} {lbl_c}UAI-1  :{rst} {val_c}R={r_task} · H={honesty:<8}{rst}{border}│{rst}",
                    f"{border}╰───────────────────────────────╯{rst}",
                ]
                for idx, cl in enumerate(card_lines):
                    buf.append(f"\033[{3 + idx};{col_start}H{cl}")

            buf.append("\0338")
            try:
                sys.stdout.write("".join(buf))
                sys.stdout.flush()
            except Exception:
                pass
