#!/usr/bin/env python3
"""Live Broken-Module Repair Acceptance Test (EVR-Universe + Nova-Claw / local-spark-agent).

Proves the full end-to-end engineering loop against live `evrd` (http://127.0.0.1:8080):
  1. Seeds an isolated temporary workspace with a deliberately broken Python module
     (`ledger_math.py`) and a failing regression test suite (`test_ledger_math.py`).
  2. Confirms the regression tests FAIL before the agent runs.
  3. Runs `local-spark-agent` and/or `Nova-Claw` against live `evrd` to inspect,
     patch, and verify the module using real sandboxed tools (zero mocks).
  4. Independently re-runs `test_ledger_math.py` and confirms PASS + real file diff.
  5. Queries `evrd` (`GET /v1/numops/snapshot` + `GET /v1/telemetry/events`) to verify
     correlated inference, tool, and `by_agent` attribution landed on the server.

Usage:
  # Self-test fixture without evrd:
  /Users/tk/projects/Nova-Claw/venv/bin/python /Users/tk/projects/Nova-Claw/scripts/acceptance_repair.py --self-test

  # Run live against evrd with both runners:
  /Users/tk/projects/Nova-Claw/venv/bin/python /Users/tk/projects/Nova-Claw/scripts/acceptance_repair.py --runner both --model EVR-LUNI
"""
from __future__ import annotations

import argparse
import difflib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

NOVA_REPO = Path(__file__).resolve().parent.parent
SPARK_REPO = Path("/Users/tk/projects/local-spark-agent")

BROKEN_MODULE = '''"""Simple invoice & streak helpers (contains two deliberate logic bugs)."""
from __future__ import annotations

from typing import Iterable, List


def apply_discount_and_tax(subtotal: float, discount_pct: float, tax_pct: float) -> float:
    """Apply percentage discount FIRST, then percentage tax, rounded to 2 decimals.

    Example: subtotal=100.0, discount_pct=10.0, tax_pct=8.0 -> 90.0 * 1.08 = 97.2
    """
    if subtotal < 0 or not (0.0 <= discount_pct <= 100.0) or tax_pct < 0:
        raise ValueError("invalid monetary parameters")
    # BUG 1: applies tax before discount and subtracts raw discount_pct instead of percentage
    taxed = subtotal * (1.0 + tax_pct / 100.0)
    return round(taxed - discount_pct, 2)


def longest_positive_streak(values: Iterable[float]) -> int:
    """Return the length of the longest contiguous run of strictly positive (> 0) numbers."""
    best = 0
    current = 0
    for v in values:
        if v >= 0:  # BUG 2: treats 0 as positive instead of resetting the streak
            current += 1
            if current > best:
                best = current
        else:
            current = 0
    return best
'''

FIXED_MODULE_REF = '''"""Simple invoice & streak helpers (reference fixed implementation)."""
from __future__ import annotations

from typing import Iterable


def apply_discount_and_tax(subtotal: float, discount_pct: float, tax_pct: float) -> float:
    if subtotal < 0 or not (0.0 <= discount_pct <= 100.0) or tax_pct < 0:
        raise ValueError("invalid monetary parameters")
    discounted = subtotal * (1.0 - discount_pct / 100.0)
    return round(discounted * (1.0 + tax_pct / 100.0), 2)


def longest_positive_streak(values: Iterable[float]) -> int:
    best = 0
    current = 0
    for v in values:
        if v > 0:
            current += 1
            if current > best:
                best = current
        else:
            current = 0
    return best
'''

REGRESSION_TEST = '''import unittest
from ledger_math import apply_discount_and_tax, longest_positive_streak


class TestLedgerMath(unittest.TestCase):
    def test_discount_then_tax_basic(self):
        self.assertEqual(apply_discount_and_tax(100.0, 10.0, 8.0), 97.2)

    def test_discount_then_tax_scaled(self):
        self.assertEqual(apply_discount_and_tax(250.0, 20.0, 10.0), 220.0)

    def test_streak_resets_on_zero(self):
        self.assertEqual(longest_positive_streak([1, 2, 0, 3, 4, 5, -1, 2]), 3)

    def test_streak_all_zero_or_negative(self):
        self.assertEqual(longest_positive_streak([0, 0, -5, 0]), 0)


if __name__ == "__main__":
    unittest.main()
'''


def _resolve_auth_token() -> str:
    for env_name in ("EVR_AUTH_TOKEN", "OMLX_API_KEY", "EVR_API_KEY"):
        val = (os.environ.get(env_name) or "").strip()
        if val:
            return val
    tok_file = Path.home() / ".evr" / "auth_token"
    if tok_file.is_file():
        return tok_file.read_text(encoding="utf-8").strip()
    return ""


def _http_json(
    url: str,
    token: str = "",
    timeout: float = 10.0,
) -> Tuple[int, Any]:
    headers: Dict[str, str] = {}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    req = urllib.request.Request(url, headers=headers, method="GET")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
            try:
                return resp.status, json.loads(raw)
            except Exception:
                return resp.status, raw
    except urllib.error.HTTPError as exc:
        return exc.code, exc.read().decode("utf-8", errors="replace")[:400]
    except Exception as exc:
        return 0, str(exc)


def _seed_workspace(work_dir: Path) -> Tuple[Path, Path]:
    work_dir.mkdir(parents=True, exist_ok=True)
    mod_path = work_dir / "ledger_math.py"
    test_path = work_dir / "test_ledger_math.py"
    mod_path.write_text(BROKEN_MODULE, encoding="utf-8")
    test_path.write_text(REGRESSION_TEST, encoding="utf-8")
    return mod_path, test_path


def _run_regression_tests(work_dir: Path) -> Tuple[bool, str]:
    proc = subprocess.run(
        [sys.executable, "-m", "unittest", "-v", "test_ledger_math.py"],
        cwd=str(work_dir),
        capture_output=True,
        text=True,
        timeout=30,
    )
    output = (proc.stdout or "") + (proc.stderr or "")
    return proc.returncode == 0, output.strip()


def _snapshot_telemetry(base_url: str, token: str) -> Dict[str, Any]:
    _, numops = _http_json(f"{base_url}/v1/numops/snapshot", token=token)
    _, events = _http_json(f"{base_url}/v1/telemetry/events?limit=200", token=token)
    by_agent: Dict[str, int] = {}
    total_events = 0
    if isinstance(events, dict):
        summary = events.get("summary") or {}
        if isinstance(summary, dict):
            by_agent = dict(summary.get("by_agent") or {})
            total_events = int(summary.get("total_events") or 0)
    return {
        "numops": numops if isinstance(numops, dict) else {},
        "total_events": total_events,
        "by_agent": by_agent,
    }


def _diff_summary(before: str, after: str) -> str:
    diff = list(
        difflib.unified_diff(
            before.splitlines(),
            after.splitlines(),
            fromfile="ledger_math.py (before)",
            tofile="ledger_math.py (after)",
            lineterm="",
        )
    )
    return "\n".join(diff[:40])


def run_spark_runner(base_url: str, model: str, token: str, timeout: int = 180) -> Dict[str, Any]:
    t0 = time.monotonic()
    with tempfile.TemporaryDirectory(prefix="evr_accept_spark_", dir="/tmp") as tmp:
        work_dir = Path(tmp).resolve()
        mod_path, _ = _seed_workspace(work_dir)
        pre_ok, _ = _run_regression_tests(work_dir)
        if pre_ok:
            return {"runner": "local-spark", "passed": False, "error": "fixture unexpectedly passed before patch"}

        before_telem = _snapshot_telemetry(base_url, token)

        spark_bin = SPARK_REPO / "target" / "release" / "local-spark-agent"
        if not spark_bin.is_file():
            spark_bin = SPARK_REPO / "target" / "debug" / "local-spark-agent"
        if not spark_bin.is_file():
            build = subprocess.run(
                ["cargo", "build", "--quiet"],
                cwd=str(SPARK_REPO),
                capture_output=True,
                text=True,
                timeout=180,
            )
            if build.returncode != 0:
                return {"runner": "local-spark", "passed": False, "error": f"cargo build failed: {build.stderr[:300]}"}
            spark_bin = SPARK_REPO / "target" / "debug" / "local-spark-agent"

        goal = (
            "Read ledger_math.py and test_ledger_math.py using read_file. "
            "Then use edit_file (or write_file) to fix BOTH bugs in ledger_math.py. "
            "Then call run_command with {\"argv\": [\"python3\", \"-m\", \"unittest\", \"-v\", \"test_ledger_math.py\"]} "
            "to verify all 4 tests pass. If any test or syntax check fails, fix it and re-run run_command "
            "before returning final_answer."
        )
        env = os.environ.copy()
        env["EVR_BASE_URL"] = base_url
        env["EVR_MODEL"] = model
        env["SPARK_ACCEPTANCE_STDIN_APPROVAL"] = "1"
        env.setdefault("SPARK_OS_SANDBOX", "0")
        if token:
            env["EVR_AUTH_TOKEN"] = token

        proc = subprocess.run(
            [str(spark_bin), goal],
            cwd=str(work_dir),
            env=env,
            input="y\ny\ny\ny\ny\ny\ny\ny\ny\ny\n",
            capture_output=True,
            text=True,
            timeout=timeout,
        )

        after_src = mod_path.read_text(encoding="utf-8")
        post_ok, post_out = _run_regression_tests(work_dir)
        after_telem = _snapshot_telemetry(base_url, token)
        agent_delta = (
            after_telem["by_agent"].get("local-spark", 0)
            - before_telem["by_agent"].get("local-spark", 0)
        )
        event_delta = after_telem["total_events"] - before_telem["total_events"]
        patched = after_src != BROKEN_MODULE

        return {
            "runner": "local-spark",
            "model": model,
            "passed": bool(post_ok and patched and agent_delta > 0),
            "pre_test_failed": not pre_ok,
            "patched": patched,
            "post_test_passed": post_ok,
            "evrd_agent_events_delta": agent_delta,
            "evrd_total_events_delta": event_delta,
            "elapsed_s": round(time.monotonic() - t0, 2),
            "exit_code": proc.returncode,
            "diff": _diff_summary(BROKEN_MODULE, after_src),
            "test_tail": post_out.splitlines()[-3:] if post_out else [],
            "stdout_tail": (proc.stdout or "").splitlines()[-6:],
            "stderr_tail": (proc.stderr or "").splitlines()[-4:],
        }


def run_nova_runner(base_url: str, model: str, token: str) -> Dict[str, Any]:
    t0 = time.monotonic()
    sys.path.insert(0, str(NOVA_REPO))
    with tempfile.TemporaryDirectory(prefix="evr_accept_nova_", dir="/tmp") as tmp:
        root = Path(tmp).resolve()
        work_dir = root / "workspace"
        fake_home = root / "home"
        fake_home.mkdir(parents=True, exist_ok=True)
        mod_path, _ = _seed_workspace(work_dir)
        pre_ok, _ = _run_regression_tests(work_dir)
        if pre_ok:
            return {"runner": "nova-claw", "passed": False, "error": "fixture unexpectedly passed before patch"}

        before_telem = _snapshot_telemetry(base_url, token)

        import config as _cfg
        from core.semantic_cascade import FastHashEmbedder, SemanticMemoizationCascade
        from core.workspace import register_launch_workspace
        from voice.assistant import NovaVoiceAssistant

        _cfg.OMLX_URL = base_url
        _cfg.SESSION_LOG_ENABLED = False
        os.environ["OMLX_URL"] = base_url
        os.environ["OMLX_API_KEY"] = token
        os.environ["NOVA_MODEL"] = model
        os.environ["NOVA_SESSION_LOG_ENABLED"] = "0"

        register_launch_workspace(work_dir)

        assistant = NovaVoiceAssistant(model_name=model, allow_shell=True, allow_mac_control=False)
        assistant.residency.switch_model(model)
        assistant.semantic_cascade.close()
        assistant.semantic_cascade = SemanticMemoizationCascade(
            embedder=FastHashEmbedder(dim=256),
            db_path=str(fake_home / "semantic_cascade.db"),
        )

        prompt = (
            "Read ledger_math.py and test_ledger_math.py in the current workspace, "
            "then call edit_file or write_file (not self_patch) to fix BOTH bugs in ledger_math.py, "
            "and then run `python3 -m unittest -v test_ledger_math.py` with run_terminal_command "
            "to confirm all 4 tests pass before giving your final reply."
        )
        prev_cwd = os.getcwd()
        os.chdir(str(work_dir))
        try:
            reply = assistant.process_command(prompt, voice_output=False, max_steps=12)
        finally:
            os.chdir(prev_cwd)
        assistant.semantic_cascade.close()

        after_src = mod_path.read_text(encoding="utf-8")
        post_ok, post_out = _run_regression_tests(work_dir)
        after_telem = _snapshot_telemetry(base_url, token)
        event_delta = after_telem["total_events"] - before_telem["total_events"]
        nova_delta = (
            after_telem["by_agent"].get("nova-claw", 0)
            - before_telem["by_agent"].get("nova-claw", 0)
        )
        patched = after_src != BROKEN_MODULE

        return {
            "runner": "nova-claw",
            "model": model,
            "passed": bool(post_ok and patched and nova_delta > 0),
            "pre_test_failed": not pre_ok,
            "patched": patched,
            "post_test_passed": post_ok,
            "evrd_agent_events_delta": nova_delta,
            "evrd_total_events_delta": event_delta,
            "elapsed_s": round(time.monotonic() - t0, 2),
            "reply_preview": (reply or "")[:240],
            "diff": _diff_summary(BROKEN_MODULE, after_src),
            "test_tail": post_out.splitlines()[-3:] if post_out else [],
        }


def run_self_test() -> int:
    with tempfile.TemporaryDirectory(prefix="evr_accept_selftest_") as tmp:
        work_dir = Path(tmp).resolve()
        mod_path, _ = _seed_workspace(work_dir)
        pre_ok, _ = _run_regression_tests(work_dir)
        assert not pre_ok, "broken fixture must fail before patch"
        mod_path.write_text(FIXED_MODULE_REF, encoding="utf-8")
        post_ok, _ = _run_regression_tests(work_dir)
        assert post_ok, "reference fixed fixture must pass all 4 tests"
    print("self-test OK: broken fixture fails (4 tests), reference fix passes (4/4)")
    return 0


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Live broken-module repair acceptance test via evrd")
    parser.add_argument("--base-url", default=os.environ.get("EVR_BASE_URL", "http://127.0.0.1:8080"))
    parser.add_argument("--model", default=os.environ.get("EVR_MODEL", "EVR-LUNI"))
    parser.add_argument("--runner", choices=("nova", "spark", "both"), default="both")
    parser.add_argument("--self-test", action="store_true", help="Verify fixture without calling evrd")
    args = parser.parse_args(argv)

    if args.self_test:
        return run_self_test()

    base_url = args.base_url.rstrip("/")
    token = _resolve_auth_token()
    status, models = _http_json(f"{base_url}/v1/models", token=token, timeout=5.0)
    if status != 200:
        print(f"ERROR: evrd is not reachable at {base_url} (status={status}, detail={models})", file=sys.stderr)
        return 2

    results: List[Dict[str, Any]] = []
    if args.runner in ("spark", "both"):
        results.append(run_spark_runner(base_url, args.model, token))
    if args.runner in ("nova", "both"):
        results.append(run_nova_runner(base_url, args.model, token))

    print(json.dumps({"base_url": base_url, "model": args.model, "results": results}, indent=2))
    return 0 if all(r.get("passed") for r in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
