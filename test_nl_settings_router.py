"""Unit tests for core/nl_settings_router.py (Nova-Claw + evrd zero-LLM settings cascade)."""
from __future__ import annotations

import unittest
from unittest import mock

import config
from core.nl_settings_router import NaturalLanguageSettingsRouter


class TestNaturalLanguageSettingsRouter(unittest.TestCase):
    def setUp(self) -> None:
        self._orig_temp = getattr(config, "DEFAULT_TEMPERATURE", 0.2)
        self._orig_max = getattr(config, "MAX_TOKENS", 2048)
        self._orig_ctx = getattr(config, "CONTEXT_WINDOW", 16384)
        self._orig_think = getattr(config, "ENABLE_THINKING", False)
        self._orig_auto = getattr(config, "AUTO_TUNE", True)
        self._orig_sess = getattr(config, "SESSION_LOG_ENABLED", True)
        self.router = NaturalLanguageSettingsRouter(evrd_base_url="http://127.0.0.1:8080")

    def tearDown(self) -> None:
        config.DEFAULT_TEMPERATURE = self._orig_temp
        config.MAX_TOKENS = self._orig_max
        config.CONTEXT_WINDOW = self._orig_ctx
        config.ENABLE_THINKING = self._orig_think
        config.AUTO_TUNE = self._orig_auto
        config.SESSION_LOG_ENABLED = self._orig_sess

    def test_local_nova_claw_settings_mutations_and_show(self) -> None:
        r1 = self.router.evaluate("set temperature to 0.35")
        self.assertIsNotNone(r1)
        self.assertEqual(config.DEFAULT_TEMPERATURE, 0.35)

        r2 = self.router.evaluate("set max tokens to 4096")
        self.assertIsNotNone(r2)
        self.assertEqual(config.MAX_TOKENS, 4096)

        r3 = self.router.evaluate("set context to 32k")
        self.assertIsNotNone(r3)
        self.assertEqual(config.CONTEXT_WINDOW, 32768)

        r4 = self.router.evaluate("enable thinking")
        self.assertIsNotNone(r4)
        self.assertTrue(config.ENABLE_THINKING)

        r5 = self.router.evaluate("disable session logging")
        self.assertIsNotNone(r5)
        self.assertFalse(config.SESSION_LOG_ENABLED)

        shown = self.router.evaluate("show my settings")
        self.assertIsNotNone(shown)
        self.assertIn("0.35", shown["reply"])
        self.assertIn("4096", shown["reply"])

    def test_evrd_server_settings_mutations(self) -> None:
        fake_resp = {
            "residency_budget_mb": 20480,
            "cache_enabled": True,
            "cache_ttl_seconds": 1800,
            "cache_promote_hits": 2,
            "fastpath_enabled": True,
            "promoted_rules": 4,
        }
        with mock.patch.object(self.router, "_call_evrd_settings", return_value=fake_resp) as call_mock:
            r1 = self.router.evaluate("set server residency budget to 20 gb")
            self.assertIsNotNone(r1)
            call_mock.assert_called_with({"residency_budget_mb": 20480})

            r2 = self.router.evaluate("set cache ttl to 30 minutes")
            self.assertIsNotNone(r2)
            call_mock.assert_called_with({"cache_ttl_seconds": 1800})

            r3 = self.router.evaluate("set server promote threshold to 2")
            self.assertIsNotNone(r3)
            call_mock.assert_called_with({"cache_promote_hits": 2})

            r4 = self.router.evaluate("disable server cache")
            self.assertIsNotNone(r4)
            call_mock.assert_called_with({"cache_enabled": False})

            r5 = self.router.evaluate("show server settings")
            self.assertIsNotNone(r5)
            self.assertIn("20480 MB", r5["reply"])
            self.assertIn("4", r5["reply"])

    def test_guards_never_hijack_questions_or_coding_prompts(self) -> None:
        for prompt in (
            "how does temperature affect softmax sampling?",
            "explain cache ttl in redis",
            "write a python function to set max tokens",
            "why is my residency budget 24 GB?",
        ):
            self.assertIsNone(self.router.evaluate(prompt), f"Should not hijack: {prompt}")


if __name__ == "__main__":
    unittest.main()
