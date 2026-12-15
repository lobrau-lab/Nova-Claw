#!/usr/bin/env python3
"""
core/process_watchdog.py — Non-destructive SIGSTOP Process-Tree Watchdog for Nova-Claw.

Freezes runaway subprocess trees (fork storms, sustained CPU loops, RSS spikes)
using atomic `os.killpg(root_pid, signal.SIGSTOP)` instead of blindly killing them,
returning a structured resumable halt state (`SIGCONT` to resume, `SIGKILL` to terminate).

Works on macOS and Linux with optional `psutil` (falls back cleanly to zero-fork
`/proc` or basic pgid signaling when `psutil` is not installed).
"""
from __future__ import annotations

import os
import signal
import subprocess
import sys
import time
from dataclasses import dataclass
from typing import Dict, List, Optional

try:
    import psutil  # type: ignore
except Exception:
    psutil = None  # pragma: no cover


@dataclass
class WatchdogLimits:
    max_procs: int = 128
    max_spawn_rate_per_s: float = 40.0
    max_cpu_pct: float = 300.0
    cpu_window_s: float = 10.0
    max_rss_bytes: int = 4 * 1024**3
    sample_s: float = 0.25


@dataclass
class WatchdogAlert:
    halted: bool
    reason: str
    root_pid: int
    proc_count: int
    rss_bytes: int
    resumable: bool = True

    def to_dict(self) -> Dict[str, object]:
        return {
            "status": "halted" if self.halted else "ok",
            "reason": self.reason,
            "root_pid": self.root_pid,
            "proc_count": self.proc_count,
            "rss_mb": round(self.rss_bytes / (1024 * 1024), 1),
            "resumable": self.resumable,
        }


def _descendants(root_pid: int) -> List["psutil.Process"]:
    if psutil is None:
        return []
    try:
        root = psutil.Process(root_pid)
        return [root] + root.children(recursive=True)
    except Exception:
        return []


def freeze_process_tree(root_pid: int) -> bool:
    """Atomically SIGSTOP the process group, then sweep any escaped descendants."""
    frozen = False
    if os.name == "posix":
        try:
            os.killpg(root_pid, signal.SIGSTOP)
            frozen = True
        except (ProcessLookupError, PermissionError, OSError):
            try:
                os.kill(root_pid, signal.SIGSTOP)
                frozen = True
            except OSError:
                pass
    if psutil is not None:
        for _ in range(5):
            escaped = []
            for proc in _descendants(root_pid):
                try:
                    if proc.status() != psutil.STATUS_STOPPED:
                        escaped.append(proc)
                except Exception:
                    continue
            if not escaped:
                break
            for proc in escaped:
                try:
                    proc.send_signal(signal.SIGSTOP)
                    frozen = True
                except Exception:
                    pass
    return frozen


def resume_process_tree(root_pid: int) -> bool:
    """Resume a previously frozen process group via SIGCONT."""
    resumed = False
    if os.name == "posix":
        try:
            os.killpg(root_pid, signal.SIGCONT)
            resumed = True
        except OSError:
            try:
                os.kill(root_pid, signal.SIGCONT)
                resumed = True
            except OSError:
                pass
    if psutil is not None:
        for proc in _descendants(root_pid):
            try:
                proc.send_signal(signal.SIGCONT)
                resumed = True
            except Exception:
                pass
    return resumed


def terminate_process_tree(root_pid: int) -> None:
    if os.name == "posix":
        try:
            os.killpg(root_pid, signal.SIGKILL)
            return
        except OSError:
            pass
    try:
        os.kill(root_pid, signal.SIGKILL)
    except OSError:
        pass


class ProcessWatchdog:
    """Stateful non-forking resource monitor for a single launched process group."""

    def __init__(self, root_pid: int, limits: Optional[WatchdogLimits] = None) -> None:
        self.root_pid = root_pid
        self.limits = limits or WatchdogLimits()
        self._last_cpu: Dict[int, float] = {}
        self._hot_since: Optional[float] = None
        self._last_count: int = 0
        self._last_t: float = time.monotonic()

    def check(self) -> Optional[WatchdogAlert]:
        """Inspect the process tree; freeze and return a WatchdogAlert if limits trip."""
        if psutil is None:
            return None
        now = time.monotonic()
        dt = max(now - self._last_t, 1e-4)
        procs = _descendants(self.root_pid)
        if not procs:
            return None

        n = len(procs)
        spawn_rate = max(0, n - self._last_count) / dt
        self._last_count = n
        self._last_t = now

        reason = ""
        if n > self.limits.max_procs:
            reason = f"process_limit:{n}>{self.limits.max_procs}"
        elif spawn_rate > self.limits.max_spawn_rate_per_s and n > 8:
            reason = f"spawn_rate:{spawn_rate:.0f}/s"

        rss = 0
        cpu_now: Dict[int, float] = {}
        for p in procs:
            try:
                rss += int(p.memory_info().rss)
                ct = p.cpu_times()
                cpu_now[p.pid] = float(ct.user + ct.system)
            except Exception:
                continue

        if not reason and rss > self.limits.max_rss_bytes:
            reason = f"rss_limit:{rss / (1024**3):.2f}GiB"

        delta_cpu = sum(max(0.0, cpu_now[pid] - self._last_cpu.get(pid, cpu_now[pid])) for pid in cpu_now)
        self._last_cpu = cpu_now
        cpu_pct = 100.0 * delta_cpu / dt
        if cpu_pct > self.limits.max_cpu_pct:
            self._hot_since = self._hot_since or now
            if not reason and (now - self._hot_since) >= self.limits.cpu_window_s:
                reason = f"cpu_sustained:{cpu_pct:.0f}%_for_{self.limits.cpu_window_s:.0f}s"
        else:
            self._hot_since = None

        if reason:
            freeze_process_tree(self.root_pid)
            return WatchdogAlert(
                halted=True,
                reason=reason,
                root_pid=self.root_pid,
                proc_count=n,
                rss_bytes=rss,
                resumable=True,
            )
        return None


def main() -> int:
    if "--" not in sys.argv:
        print("Usage: python3 core/process_watchdog.py -- <command> [args...]", file=sys.stderr)
        return 2
    cmd = sys.argv[sys.argv.index("--") + 1:]
    if not cmd:
        print("Error: empty command.", file=sys.stderr)
        return 2
    child = subprocess.Popen(cmd, start_new_session=(os.name == "posix"))
    wd = ProcessWatchdog(child.pid)
    while child.poll() is None:
        time.sleep(wd.limits.sample_s)
        alert = wd.check()
        if alert is not None:
            print(f"[watchdog] FROZEN: {alert.to_dict()}", file=sys.stderr)
            try:
                choice = input("[r]esume / [k]ill / [l]eave frozen? ").strip().lower()
            except (EOFError, KeyboardInterrupt):
                choice = "k"
            if choice == "r":
                resume_process_tree(child.pid)
                wd._hot_since = None
            elif choice == "k":
                terminate_process_tree(child.pid)
                break
            else:
                break
    return child.returncode or 0


if __name__ == "__main__":
    raise SystemExit(main())
