#!/usr/bin/env python3
"""Regression tests for the EVR-native migration: auth, backends, budgets, diagnostics, launcher."""
from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import config
from core.harness import AGENT_CONTRACT, build_initial_instruction, get_harness_profile
from core.model_discovery import discover_inference_servers
from core.model_manager import resolve_model_choice, select_and_tune_model
from core.residency import _looks_canned
from core.self_improve import self_inspect


class EvrMigrationTests(unittest.TestCase):
    def test_normalize_backend_accepts_only_evr_runtime(self):
        self.assertEqual(config.normalize_backend("OMLX"), "omlx")
        with self.assertRaises(ValueError) as ctx:
            config.normalize_backend("embedded")
        self.assertIn("archive/embedded-backends", str(ctx.exception))

    def test_persisted_state_with_archived_backend_cannot_override_evr(self):
        with tempfile.TemporaryDirectory(dir="/tmp") as tmp:
            state = Path(tmp) / "model_state.json"
            state.write_text('{"model_name": "mlx-community/Qwen3.5-35B-A3B-4bit", "backend": "embedded"}')
            with patch.object(config, "MODEL_STATE_PATH", state), \
                 patch.dict(os.environ, {}, clear=True):
                self.assertEqual(config._resolve_default_model(), "evr/auto")

            state.write_text('{"model_name": "evr/evr-model-b-code", "backend": "omlx"}')
            with patch.object(config, "MODEL_STATE_PATH", state), \
                 patch.dict(os.environ, {}, clear=True):
                self.assertEqual(config._resolve_default_model(), "evr/evr-model-b-code")

            with patch.object(config, "MODEL_STATE_PATH", state), \
                 patch.dict(os.environ, {"NOVA_IGNORE_MODEL_STATE": "1"}, clear=True):
                self.assertEqual(config._resolve_default_model(), "evr/auto")

            state.write_text('{"model_name": "spacexsi/grok-4.7", "backend": "omlx"}')
            with patch.object(config, "MODEL_STATE_PATH", state), \
                 patch.dict(os.environ, {}, clear=True):
                self.assertEqual(config._resolve_default_model(), "spacexsi/grok-4.7")

            state.write_text(
                '{"model_name": "mlx-community/gpt-oss-20b-MXFP4-Q8", "backend": "omlx"}'
            )
            with patch.object(config, "MODEL_STATE_PATH", state), \
                 patch.dict(os.environ, {}, clear=True):
                self.assertEqual(
                    config._resolve_default_model(),
                    "mlx-community/gpt-oss-20b-MXFP4-Q8",
                )

    def test_per_model_token_budgets(self):
        self.assertEqual(config.MODEL_CATALOG["evr-auto"]["max_tokens"], 512)
        self.assertEqual(config.MODEL_CATALOG["evr-chat"]["max_tokens"], 512)
        self.assertEqual(config.MODEL_CATALOG["evr-code"]["max_tokens"], 2048)
        self.assertEqual(get_harness_profile("evr/evr-model-b-code").max_tokens, 2048)
        # Unknown EVR model falls back to the EVR family budget, never the global 32.
        self.assertEqual(get_harness_profile("evr/some-new-model").max_tokens, 512)
        self.assertEqual(get_harness_profile("spacexsi/grok-4.7").max_tokens, 128000)
        self.assertEqual(get_harness_profile("spacexsi/grok-4.7").max_context_tokens, 500000)
        self.assertTrue(config.is_evr_model_id("spacexsi/grok-4.7"))
        self.assertEqual(config.DEFAULT_EVR_MODEL, "evr/auto")

    def test_select_and_tune_rejects_archived_catalog_runtime(self):
        self.assertTrue(config.MODEL_CATALOG["evr-auto"].get("router_only"))
        with patch.dict(config.MODEL_CATALOG, {"legacy-embedded": {"repo_id": "legacy/x", "backend": "embedded"}}):
            with self.assertRaises(ValueError) as ctx:
                select_and_tune_model("legacy-embedded", persist=False)
        self.assertIn("archived", str(ctx.exception))
        self.assertEqual(resolve_model_choice("acme/some-chat-model")["backend"], "omlx")

    def test_full_safety_contract_is_preserved_for_evr(self):
        text, profile = build_initial_instruction("TASK " * 200, "evr/evr-model-b-code")
        self.assertIn(AGENT_CONTRACT, text)
        self.assertIn("TASK " * 200, text)
        self.assertEqual(profile.family, "evr")

    def test_canned_placeholder_detection(self):
        self.assertTrue(_looks_canned('{"action":"send_osc","event":"start_x"}'))
        self.assertTrue(_looks_canned(' {"action": "send_osc", "event": "start_note"}'))
        self.assertFalse(_looks_canned("pong"))

    def test_discovery_reports_only_evr_universe(self):
        probe = {"status": "available", "model": "evr/auto", "models": ["evr/auto"], "detail": ""}
        with patch("core.model_discovery.ModelResidencyManager._probe_omlx_status", return_value=probe), \
             patch("core.model_discovery.list_omlx_models", return_value=[{"id": "evr/auto", "owned_by": "evr"}]):
            servers = discover_inference_servers()
        self.assertEqual([s["backend"] for s in servers], ["omlx"])
        self.assertEqual(servers[0]["models"], ["evr/auto"])

    def test_self_inspect_uses_repository_root(self):
        with patch.dict(os.environ, {"NOVA_SKIP_EVR_DIAGNOSTIC": "1"}):
            info = self_inspect()
        self.assertEqual(Path(info["app_dir"]), Path(__file__).resolve().parent)
        self.assertGreater(info["python_modules"], 10)
        self.assertIsNone(info["evr"])

    def test_launcher_starts_evr_for_memory_and_continue(self):
        script = (Path(__file__).resolve().parent / "scripts" / "claw").read_text(encoding="utf-8")
        memory_block = script.split("  memory)", 1)[1].split(";;", 1)[0]
        continue_block = script.split("  continue)", 1)[1].split(";;", 1)[0]
        self.assertIn("start_evr_universal", memory_block)
        self.assertIn("start_evr_universal", continue_block)
        ask_block = script.split("\n  ask)\n", 1)[1].split("\n  status|", 1)[0]
        self.assertIn("resolve_claw_model", ask_block)
        self.assertNotIn("evr-local", ask_block)


if __name__ == "__main__":
    unittest.main()
