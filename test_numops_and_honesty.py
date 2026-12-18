#!/usr/bin/env python3
"""Tests for EVR-NO client diagnostics (ITL, Honesty, Chain-Rule) and zero-tool honesty guards."""

import unittest

from core.numops_client import EvrNumOpsClient
from voice.assistant import NovaVoiceAssistant


class TestNumOpsAndHonestyGuards(unittest.TestCase):
    def test_offline_displays_exact_cause(self):
        res = {"connected": False, "stale": True, "error": "HTTP Error 401: Unauthorized", "error_short": "HTTP 401", "snapshot": None}
        hud = EvrNumOpsClient.format_hud_line(res)
        panel = EvrNumOpsClient.format_monitor_panel(res)
        self.assertIn("OFFLINE (HTTP 401)", hud)
        self.assertIn("OFFLINE (HTTP 401)", panel)

    def test_hud_and_monitor_render_itl_honesty_and_reliability_chain_rule(self):
        res = {
            "connected": True,
            "stale": False,
            "snapshot": {
                "node_id": "darwin_arm64",
                "window": "all",
                "generated_at": "2026-12-18T00:00:00Z",
                "inference": {
                    "requests": 4,
                    "tokens_per_sec": 42.5,
                    "avg_latency_ms": 900.0,
                    "p50_latency_ms": 850.0,
                    "p95_latency_ms": 1100.0,
                    "p99_latency_ms": 1200.0,
                    "avg_ttft_ms": 120.4,
                    "avg_itl_ms": 23.5,
                    "total_input_tokens": 400,
                    "total_output_tokens": 120,
                    "total_cached_tokens": 80,
                    "by_model": {
                        "EVR-LUNI": {"requests": 4, "tokens_per_sec": 42.5, "avg_ttft_ms": 120.4, "avg_itl_ms": 23.5}
                    },
                },
                "agent": {"state": "idle", "tasks_completed": 2, "tasks_failed": 0, "task_completion_rate": 1.0, "tool_invocations": 3, "tool_success_rate": 1.0, "retry_count": 0, "failure_count": 0},
                "hardware": {"cpu_percent": 12.0, "ram_percent": 45.0, "ram_used_mb": 14000, "ram_total_mb": 32768, "gpu_percent": None, "vram_percent": None, "power_draw_watts": 28.0, "power_measurement_mode": "estimated", "free_storage_percent": 50.0, "free_storage_gb": 200.0},
                "cost": {"measurement_mode": "estimated", "electricity_rate_usd_per_kwh": 0.15, "current_hourly_usd": 0.0042, "total_energy_kwh": 0.001, "total_electricity_usd": 0.00015, "cost_per_completed_op_usd": 0.00005, "wasted_failed_usd": 0.0},
                "scores": {"overall": {"total_scored": 3, "honesty_points": 2, "honest_claims": 2, "dishonest_claims": 0, "neutral_claims": 1, "avg_accuracy": 0.9}},
            },
            "outcomes": {
                "per_task": {
                    "reliability": {
                        "n_total": 4,
                        "n_authorized": 3,
                        "n_executed": 2,
                        "n_verified": 1,
                        "n_verifier_failed": 0,
                        "n_verifier_missing": 1,
                        "p_authorize": 0.75,
                        "p_execute_given_auth": 0.667,
                        "p_verify_given_exec_auth": 0.5,
                        "r_task": 0.25,
                    }
                }
            },
        }
        hud = EvrNumOpsClient.format_hud_line(res)
        self.assertIn("ITL 23.5ms", hud)
        self.assertIn("Honesty +2", hud)
        self.assertIn("R 25.0%", hud)
        self.assertIn("GPU --", hud)  # null stays --

        panel = EvrNumOpsClient.format_monitor_panel(res)
        self.assertIn("ttft=`120.4ms`", panel)
        self.assertIn("itl=`23.5ms`", panel)
        self.assertIn("Honesty & Accuracy Ledger", panel)
        self.assertIn("honesty_points=`+2`", panel)
        self.assertIn("Reliability Chain Rule", panel)
        self.assertIn("R_task=`25.0%`", panel)
        self.assertIn("missing=`1`", panel)

    def test_unexecuted_prose_tool_and_zero_tool_hallucination_guards(self):
        malformed_fenced = 'Sure, running that now:\n```json\n{"tool": "run_terminal_command", "command": "python3 -c \'print(1)\n"}\n```'
        self.assertTrue(NovaVoiceAssistant._looks_like_unexecuted_prose_tool(malformed_fenced))

        hallucinated_bazel = "I have edited ~/.bazelrc and ran bazel build //path/to/test_target which succeeded. nvidia-smi detected an RTX 5070."
        self.assertTrue(NovaVoiceAssistant._looks_like_unverified_execution_claim(hallucinated_bazel))

        honest_discussion = "To disable GCS in TensorFlow, --config=nogcp removes Google Cloud Platform support, not GPU compilation."
        self.assertFalse(NovaVoiceAssistant._looks_like_unexecuted_prose_tool(honest_discussion))
        self.assertFalse(NovaVoiceAssistant._looks_like_unverified_execution_claim(honest_discussion))


if __name__ == "__main__":
    unittest.main()
