#!/usr/bin/env python3
"""Zero-GPU AB/BA coordinator for G4 bench runs.

Verifies lease prerequisites before spawning any child. Supports --dry-run.
"""
from __future__ import annotations

import argparse
import json
import os
import stat
import subprocess
import sys
import time
from pathlib import Path
from typing import List

DEFAULT_SOCK = Path(os.getenv("NOVA_SUPERVISOR_SOCKET", str(Path.home() / ".deepclaw/supervisor.sock"))).expanduser()


def _socket_ok(path: Path) -> tuple[bool, str]:
    if not path.exists():
        return True, "no_socket"
    try:
        st = os.lstat(path)
    except Exception as exc:
        return False, f"stat_error:{exc}"
    if stat.S_ISLNK(st.st_mode):
        return False, "symlink"
    if not stat.S_ISSOCK(st.st_mode):
        return False, "not_socket"
    mode = stat.S_IMODE(st.st_mode)
    if mode & (stat.S_IWGRP | stat.S_IWOTH):
        return False, f"writable_mode:{oct(mode)}"
    if hasattr(os, "getuid") and st.st_uid not in (os.getuid(), 0):
        return False, f"bad_uid:{st.st_uid}"
    return True, "socket_present_ok"


def build_schedule(pairs: int) -> List[str]:
    # AB/BA alternating pairs
    sched: List[str] = []
    for i in range(pairs):
        if i % 2 == 0:
            sched.extend(["A", "B"])
        else:
            sched.extend(["B", "A"])
    return sched


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tag-a", default="A")
    ap.add_argument("--tag-b", default="B")
    ap.add_argument("--pairs", type=int, default=3)
    ap.add_argument("--cooldown-s", type=float, default=30.0)
    ap.add_argument("--python", default=sys.executable)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--supervisor-sock", default=str(DEFAULT_SOCK))
    args = ap.parse_args()

    if args.pairs < 3:
        raise SystemExit("--pairs must be >= 3")
    if args.cooldown_s < 30.0:
        raise SystemExit("--cooldown-s must be >= 30")

    sock = Path(args.supervisor_sock).expanduser()
    ok, reason = _socket_ok(sock)
    if not ok:
        raise SystemExit(f"lease prerequisite failed: {reason}: {sock}")

    schedule = build_schedule(args.pairs)
    bench = str(Path(__file__).with_name("bench_g4_gemma_vlm.py"))
    plan = []
    for idx, arm in enumerate(schedule):
        tag = args.tag_a if arm == "A" else args.tag_b
        cmd = [args.python, bench, "--model", args.model, "--tag", tag, "--out", args.out]
        plan.append({"index": idx, "arm": arm, "tag": tag, "cmd": cmd})

    if args.dry_run:
        print(json.dumps({
            "dry_run": True,
            "pairs": args.pairs,
            "cooldown_s": args.cooldown_s,
            "schedule": schedule,
            "socket_check": {"path": str(sock), "ok": ok, "reason": reason},
            "plan": plan,
        }, ensure_ascii=False))
        return 0

    # Live mode only orchestrates subprocesses; no GPU imports here.
    for i, item in enumerate(plan):
        print(json.dumps({"event": "spawn", "index": i, "arm": item["arm"], "tag": item["tag"]}, ensure_ascii=False), flush=True)
        r = subprocess.run(item["cmd"])
        if r.returncode != 0:
            return r.returncode
        if i != len(plan) - 1:
            time.sleep(args.cooldown_s)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
