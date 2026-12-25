#!/usr/bin/env python3
"""CPU-only offline tests for EVR metal harness. No mlx/mlx_vlm imports."""
from __future__ import annotations

import argparse
import json
import os
import socket
import stat
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import lease_guard  # noqa: E402
import os_telemetry  # noqa: E402
import run_g4_alternating  # noqa: E402
import bench_g4_gemma_vlm  # noqa: E402
import gate_g6_evr_verify  # noqa: E402


class LeaseGuardOfflineTests(unittest.TestCase):
    def test_validate_supervisor_socket_rejects_symlink_and_world_writable(self):
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            real = td_path / "real.sock"
            # create a real unix socket
            srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            try:
                srv.bind(str(real))
                srv.listen(1)
                # symlink
                link = td_path / "link.sock"
                os.symlink(real, link)
                with self.assertRaises(lease_guard.LeaseUnavailableError):
                    lease_guard._validate_supervisor_socket(link)
                # world writable
                bad = td_path / "bad.sock"
                srv2 = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
                try:
                    srv2.bind(str(bad))
                    srv2.listen(1)
                    os.chmod(bad, 0o777)
                    with self.assertRaises(lease_guard.LeaseUnavailableError):
                        lease_guard._validate_supervisor_socket(bad)
                finally:
                    srv2.close()
            finally:
                srv.close()

    def test_hold_metal_lease_fails_closed_when_existing_socket_unreachable_and_no_fallback(self):
        with tempfile.TemporaryDirectory() as td:
            sock = Path(td) / "supervisor.sock"
            srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            srv.bind(str(sock))
            srv.listen(1)
            srv.close()  # stale/unconnectable socket path exists
            os.chmod(sock, 0o600)
            lock_dir = Path(td) / "locks"
            lock_dir.mkdir()
            # Patch lease defaults
            old_default = lease_guard.DEFAULT_SOCKET_PATH
            old_lock_dir = lease_guard.ResourceLease.__init__.__globals__.get("DEFAULT_LOCK_DIR", None)
            try:
                # make ResourceLease use temp dir
                import core.lease as core_lease
                old = core_lease.DEFAULT_LOCK_DIR
                core_lease.DEFAULT_LOCK_DIR = lock_dir
                with self.assertRaises(lease_guard.LeaseUnavailableError):
                    with lease_guard.hold_metal_lease(owner="test", op_name="test", deadline_s=120, wait_timeout=0.1, supervisor_sock=str(sock)):
                        pass
                # file lock must not remain acquired (and should not have been used as fallback past socket)
                # ensure no stale flock by acquiring now
                rl = core_lease.ResourceLease(resource_name="metal_compute", owner="check", timeout=0.1)
                self.assertTrue(rl.acquire(blocking=False))
                rl.release()
            finally:
                core_lease.DEFAULT_LOCK_DIR = old
                lease_guard.DEFAULT_SOCKET_PATH = old_default

    def test_fixed_acquire_and_reverse_release_order_and_exception_preserved(self):
        events = []
        class FakeSession:
            def __init__(self, *a, **k): events.append("session_init")
            def acquire(self, **k): events.append("session_acquire")
            def heartbeat(self): events.append("session_heartbeat"); return {"ok": True}
            def release(self, settled=True): events.append(f"session_release:{settled}"); return {"ok": True}
            def close(self): events.append("session_close")
        class FakeFileLease:
            def __init__(self, *a, **k): events.append("file_init")
            def acquire(self, blocking=True): events.append("file_acquire"); self._acquired=True; return True
            def release(self): events.append("file_release")
        old_session = lease_guard.LeaseSession
        old_file = lease_guard.ResourceLease
        old_validate = lease_guard._validate_supervisor_socket
        old_exists = Path.exists
        try:
            lease_guard.LeaseSession = FakeSession
            lease_guard.ResourceLease = FakeFileLease
            lease_guard._validate_supervisor_socket = lambda p: None
            # force sock_exists true by pointing to a real socket path
            with tempfile.TemporaryDirectory() as td:
                sock = Path(td) / "s.sock"
                srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
                try:
                    srv.bind(str(sock))
                    srv.listen(1)
                    try:
                        with lease_guard.hold_metal_lease(owner="t", op_name="op", supervisor_sock=str(sock), deadline_s=120, wait_timeout=0):
                            events.append("body")
                            raise ValueError("boom")
                    except ValueError as e:
                        self.assertEqual(str(e), "boom")
                finally:
                    srv.close()
            # order: session acquire then file acquire, body, file release then session release/close
            self.assertIn("session_acquire", events)
            self.assertIn("file_acquire", events)
            self.assertLess(events.index("session_acquire"), events.index("file_acquire"))
            self.assertLess(events.index("body"), events.index("file_release"))
            self.assertLess(events.index("file_release"), events.index("session_release:True"))
            self.assertLess(events.index("session_release:True"), events.index("session_close"))
        finally:
            lease_guard.LeaseSession = old_session
            lease_guard.ResourceLease = old_file
            lease_guard._validate_supervisor_socket = old_validate

    def test_heartbeat_if_due_mutex_guarded(self):
        calls = []
        lock = threading.Lock()
        class FakeSession:
            def heartbeat(self):
                with lock:
                    calls.append(time.time())
                time.sleep(0.05)
                return {"ok": True}
            def release(self, settled=True): return {"ok": True}
            def close(self): return None
        guard = lease_guard.MetalLeaseGuard(session=FakeSession(), file_lease=None, heartbeat_interval_s=0.0)
        threads = [threading.Thread(target=lambda: guard.heartbeat_if_due(force=True)) for _ in range(4)]
        for t in threads: t.start()
        for t in threads: t.join(timeout=2)
        self.assertEqual(len(calls), 4)


class OsTelemetryTests(unittest.TestCase):
    def test_phys_footprint_positive_on_darwin(self):
        if sys.platform != "darwin":
            self.skipTest("darwin only")
        v = os_telemetry.get_phys_footprint_bytes(os.getpid())
        self.assertIsInstance(v, int)
        self.assertGreater(v, 0)

    def test_error_metrics_normal_and_nan_inf(self):
        m = os_telemetry.error_metrics([1.0, 2.0], [1.0, 2.5])
        self.assertAlmostEqual(m["max_abs_err"], 0.5)
        self.assertEqual(m["nan_count"], 0)
        self.assertEqual(m["inf_count"], 0)
        m2 = os_telemetry.error_metrics([float('nan'), float('inf')], [0.0, 1.0])
        self.assertGreaterEqual(m2["nan_count"], 1)
        self.assertGreaterEqual(m2["inf_count"], 1)


class AlternatingTests(unittest.TestCase):
    def test_schedule_abba_pairs(self):
        self.assertEqual(run_g4_alternating.build_schedule(3), ["A","B","B","A","A","B"])
    def test_dry_run_cli(self):
        cmd = [sys.executable, str(HERE / "run_g4_alternating.py"), "--model", "/tmp/model", "--out", "/tmp/out.jsonl", "--pairs", "3", "--cooldown-s", "30", "--dry-run"]
        p = subprocess.run(cmd, capture_output=True, text=True)
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        obj = json.loads(p.stdout.strip().splitlines()[-1])
        self.assertTrue(obj["dry_run"])
        self.assertEqual(obj["schedule"], ["A","B","B","A","A","B"])


class BenchDryRunTests(unittest.TestCase):
    def test_dry_run_on_gemma_symlink_model_dir(self):
        model = "/Users/tk/projects/models/lmstudio-community--gemma-4-E4B-it-MLX-4bit"
        if not Path(model).exists():
            self.skipTest("model path missing")
        out = "/tmp/evr_g4_dry_test.jsonl"
        cmd = [sys.executable, str(HERE / "bench_g4_gemma_vlm.py"), "--model", model, "--tag", "gemma4_dry", "--out", out, "--dry-run"]
        p = subprocess.run(cmd, capture_output=True, text=True)
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        obj = json.loads(p.stdout.strip().splitlines()[-1])
        self.assertTrue(obj["dry_run"])
        self.assertEqual(obj["config_summary"]["text_config"]["model_type"], "gemma4_text")
        self.assertTrue(obj["model_artifact_manifest_sha256"])
        # resolved shard paths should exist
        for art in obj["artifacts"]:
            self.assertTrue(Path(art["resolved_path"]).exists())


class GateTests(unittest.TestCase):
    def _row(self, ok=True, decode=10.0, ttft=100.0, power="ac", pid=1000):
        return {
            "pid": pid,
            "turn2_decode_tok_s": decode,
            "turn2_ttft_ms": ttft,
            "power_source": power,
            "iogpu_wired_limit_mb": 16384,
            "thermal": {"thermal_state": 0, "cpu_speed_limit": 100, "pmset_no_warning": True},
            "pressure_level": 1,
            "aborted": False,
            "memory_monitor": {"abort_reason": None, "peak_phys_footprint_bytes": 1024*1024*1024, "swap_delta_mb": 0.0, "pressure_level": 1, "wired_limit_mb": 16384},
            "swap_used_mb_start": 100.0,
            "swap_used_mb_end": 100.0,
        }
    def _parity(self, ok=True):
        return {
            "ok": ok,
            "metrics_vs_fp32_cast_ref": {"max_abs_err": 0.0, "norm_max_abs_err": 0.0, "masked_max_rel_err": 0.0, "nan_count": 0, "inf_count": 0},
            "metrics_vs_stock_mlx_op": {"max_abs_err": 0.0, "norm_max_abs_err": 0.0, "masked_max_rel_err": 0.0, "nan_count": 0, "inf_count": 0},
        }
    def test_promote(self):
        rows_a = [self._row(decode=10.0, ttft=100.0, pid=1), self._row(decode=10.1, ttft=101.0, pid=2), self._row(decode=9.9, ttft=99.0, pid=3)]
        rows_b = [self._row(decode=11.0, ttft=100.0, pid=4), self._row(decode=11.1, ttft=101.0, pid=5), self._row(decode=10.9, ttft=99.0, pid=6)]
        out = gate_g6_evr_verify.evaluate(rows_a, rows_b, self._parity(True), argparse.Namespace(min_rounds=3,min_gain_pct=5.0,max_secondary_regress_pct=2.0,max_ttft_regress_pct=5.0,max_rel_mad=0.05,max_mem_frac=0.85,max_swap_delta_mb=64.0,max_norm_err=1e-2))
        self.assertEqual(out["decision"], "PROMOTE", out)
    def test_hold_missing_b(self):
        rows_a = [self._row(pid=1), self._row(pid=2), self._row(pid=3)]
        out = gate_g6_evr_verify.evaluate(rows_a, None, self._parity(True), argparse.Namespace(min_rounds=3,min_gain_pct=5.0,max_secondary_regress_pct=2.0,max_ttft_regress_pct=5.0,max_rel_mad=0.05,max_mem_frac=0.85,max_swap_delta_mb=64.0,max_norm_err=1e-2))
        self.assertEqual(out["decision"], "HOLD", out)
    def test_reject_on_abort_or_parity(self):
        rows_a = [self._row(pid=1), self._row(pid=2), self._row(pid=3)]
        rows_b = [self._row(pid=4), self._row(pid=5), self._row(pid=6)]
        bad = self._parity(False)
        out = gate_g6_evr_verify.evaluate(rows_a, rows_b, bad, argparse.Namespace(min_rounds=3,min_gain_pct=5.0,max_secondary_regress_pct=2.0,max_ttft_regress_pct=5.0,max_rel_mad=0.05,max_mem_frac=0.85,max_swap_delta_mb=64.0,max_norm_err=1e-2))
        self.assertEqual(out["decision"], "REJECT", out)
        rows_b2 = [self._row(pid=4), self._row(pid=5), self._row(pid=6)]
        rows_b2[0]["aborted"] = True
        rows_b2[0]["memory_monitor"]["abort_reason"] = "swap"
        out2 = gate_g6_evr_verify.evaluate(rows_a, rows_b2, self._parity(True), argparse.Namespace(min_rounds=3,min_gain_pct=5.0,max_secondary_regress_pct=2.0,max_ttft_regress_pct=5.0,max_rel_mad=0.05,max_mem_frac=0.85,max_swap_delta_mb=64.0,max_norm_err=1e-2))
        self.assertEqual(out2["decision"], "REJECT", out2)


if __name__ == "__main__":
    unittest.main()
