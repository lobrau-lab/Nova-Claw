"""Phase 4-5 tests for Nova-Claw read-only EVR-NO client, HUD overlay, and missing-data rules."""
from __future__ import annotations

import unittest
from unittest import mock

from core.hud import _iter_keys, apply_paste_aware_keys, render_hud_snapshot
from core.numops_client import EvrNumOpsClient


class TestEvrNumOpsClient(unittest.TestCase):
    def test_missing_telemetry_renders_as_dashes_never_zero(self) -> None:
        snap = {
            "schema_version": "1.0.0",
            "generated_at": "2026-12-17T02:05:00Z",
            "node_id": "darwin_arm64",
            "window": "all",
            "inference": {
                "requests": 2,
                "tokens_per_sec": 42.5,
                "p50_latency_ms": 1100.0,
                "p95_latency_ms": 1400.0,
                "p99_latency_ms": 1400.0,
                "avg_latency_ms": 1200.0,
                "total_input_tokens": 800,
                "total_output_tokens": 250,
                "total_cached_tokens": 100,
                "by_model": {"EVR-LUNI": {"requests": 2, "tokens_per_sec": 42.5, "avg_latency_ms": 1200.0}},
            },
            "agent": {
                "state": "working",
                "active_tool": "read_file",
                "tasks_completed": 3,
                "tasks_failed": 0,
                "task_completion_rate": 1.0,
                "tool_invocations": 4,
                "tool_success_rate": 1.0,
                "retry_count": 0,
                "retry_rate": 0.0,
                "failure_count": 0,
            },
            "hardware": {
                "cpu_percent": 18.4,
                "ram_percent": 61.2,
                "ram_used_mb": 20000.0,
                "ram_total_mb": 32768.0,
                "gpu_percent": None,
                "vram_percent": None,
                "power_draw_watts": 28.0,
                "power_measurement_mode": "estimated",
                "free_storage_percent": 65.0,
                "free_storage_gb": 1200.0,
            },
            "cost": {
                "electricity_rate_usd_per_kwh": 0.15,
                "measurement_mode": "estimated",
                "current_hourly_usd": 0.0042,
                "total_energy_kwh": 0.00002,
                "total_electricity_usd": 0.000003,
                "cost_per_completed_op_usd": 0.000001,
                "wasted_failed_usd": 0.0,
            },
        }
        line = EvrNumOpsClient.format_hud_line({"connected": True, "stale": False, "snapshot": snap})
        self.assertIn("WORKING(read_file)", line)
        self.assertIn("42.5 tok/s", line)
        self.assertIn("GPU --", line)

        panel = EvrNumOpsClient.format_monitor_panel({"connected": True, "stale": False, "snapshot": snap})
        self.assertIn("GPU=`--`", panel)
        self.assertIn("VRAM=`--`", panel)
        self.assertIn("EVR-LUNI", panel)

    def test_disconnected_evrd_degrades_gracefully_and_marks_stale(self) -> None:
        client = EvrNumOpsClient(base_url="http://127.0.0.1:19999", timeout=0.05)
        res = client.fetch_snapshot()
        self.assertFalse(res["connected"])
        self.assertTrue(res["stale"])
        self.assertIn("OFFLINE", EvrNumOpsClient.format_hud_line(res))
        self.assertIn("OFFLINE", EvrNumOpsClient.format_monitor_panel(res))

    def test_hud_renders_evr_numops_overlay_row_cleanly(self) -> None:
        from core.harness import get_harness_profile

        telemetry = {
            "metrics": {"used_ram_mb": 12000.0, "total_ram_mb": 32768.0},
            "health": {"disk_free_gb": 1200.0},
            "profile": get_harness_profile("EVR-LUNI"),
            "active_jobs": 0,
            "supervisor": None,
            "evr_numops": {"connected": False, "stale": True, "snapshot": None},
        }
        frame = render_hud_snapshot(telemetry=telemetry)
        self.assertIn("EVR-NO", frame)
        self.assertIn("OFFLINE", frame)
        self.assertIn("NOVA-CLAW // MISSION CONTROL HUD", frame)

    def test_hud_bracketed_paste_and_raw_burst_never_prematurely_submit(self) -> None:
        # 1. Bracketed paste with CRLF and LF inside
        raw = b"\x1b[200~first line\r\nsecond line\nthird line\x1b[201~"
        buf, cur, actions, in_paste = apply_paste_aware_keys([], 0, list(_iter_keys(raw)), in_paste=False)
        self.assertEqual(actions, [])
        self.assertFalse(in_paste)
        self.assertEqual("".join(buf), "first line\nsecond line\nthird line")

        # 2. Manual Enter afterwards submits the ENTIRE prompt as one turn
        buf, cur, actions2, _ = apply_paste_aware_keys(buf, cur, ["\r"], in_paste=False)
        self.assertEqual(actions2, ["submit"])
        self.assertEqual("".join(buf), "first line\nsecond line\nthird line")

        # 3. Raw burst paste without bracketed markers also buffers without premature submit
        raw_burst = b"alpha line\nbeta line\ngamma line"
        buf3, cur3, actions3, _ = apply_paste_aware_keys([], 0, list(_iter_keys(raw_burst)), in_paste=False)
        self.assertEqual(actions3, [])
        self.assertEqual("".join(buf3), "alpha line\nbeta line\ngamma line")


if __name__ == "__main__":
    unittest.main()
