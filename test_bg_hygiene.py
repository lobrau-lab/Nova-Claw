#!/usr/bin/env python3
"""Unit tests for Nova-Claw's Background Context-Hygiene integration."""
from __future__ import annotations

import json
import sys
import threading
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, "/Users/tk/projects/evr-universe")

from core.bg_hygiene import NovaBackgroundHygiene  # noqa: E402
from evr.bg_worker import (  # noqa: E402
    BackgroundHygieneScheduler,
    BackgroundHygieneWorker,
    BackgroundWorkerConfig,
)


class _DummyMemory:
    def __init__(self):
        self.items = []

    def add_memory(self, text: str, category: str = "general"):
        self.items.append((category, text))


class NovaBackgroundHygieneTests(unittest.TestCase):
    def test_post_turn_extracts_memory_and_compresses_prose_history(self):
        mem = _DummyMemory()

        def fake_opener(req, timeout):
            body = json.loads(req.data.decode("utf-8"))
            sys_prompt = body["messages"][0]["content"]
            if "durable user facts" in sys_prompt:
                out = {
                    "facts": ["Project uses Apache 2.0"],
                    "open_tasks": ["Run 20-turn benchmark"],
                    "entities": ["evrd", "Nova-Claw"],
                }
            else:
                out = {
                    "summary": "User and assistant aligned on background context hygiene.",
                    "preserved_decisions": ["Never evict foreground models"],
                }
            return 200, json.dumps({
                "choices": [{"message": {"content": json.dumps(out)}}],
                "usage": {"prompt_tokens": 50, "completion_tokens": 20},
            }).encode("utf-8")

        sched = BackgroundHygieneScheduler(
            BackgroundHygieneWorker(
                BackgroundWorkerConfig(emit_telemetry=False),
                http_opener=fake_opener,
            )
        )
        hygiene = NovaBackgroundHygiene(memory_store=mem, enabled=True, history_threshold=6, scheduler=sched)
        try:
            history = [
                {"role": "user", "content": "We want faster multi-turn chats."},
                {"role": "assistant", "content": "A background helper can handle context hygiene."},
                {"role": "user", "content": "Make sure foreground models are never evicted."},
                {"role": "assistant", "content": "Agreed, background jobs yield on UMA pressure."},
                {"role": "user", "content": "We also switched the license to Apache 2.0."},
                {"role": "assistant", "content": "Noted, and we should run the 20-turn benchmark next."},
            ]
            hygiene.schedule_post_turn(
                user_text=history[-2]["content"],
                assistant_text=history[-1]["content"],
                history=history,
                session_id="nova:test1234",
            )
            self.assertTrue(sched.wait_idle(timeout=3.0))
            for _ in range(40):
                if hygiene.stats["completed"] >= 2:
                    break
                threading.Event().wait(0.02)

            self.assertIn(("bg_fact", "Project uses Apache 2.0"), mem.items)
            self.assertIn(("bg_open_task", "Open task: Run 20-turn benchmark"), mem.items)
            summary = hygiene.latest_context_summary
            self.assertIsNotNone(summary)
            self.assertIn("context hygiene", summary["summary"])

            hygiene.reset_session()
            self.assertIsNone(hygiene.latest_context_summary)
        finally:
            hygiene.close()

    def test_default_disabled_when_env_unset_and_opt_in_via_env(self):
        import os
        prev = os.environ.pop("NOVA_BG_HYGIENE", None)
        try:
            hygiene_default = NovaBackgroundHygiene(memory_store=_DummyMemory())
            self.assertFalse(hygiene_default.enabled)
            self.assertIsNone(hygiene_default.scheduler)

            os.environ["NOVA_BG_HYGIENE"] = "1"
            sched = BackgroundHygieneScheduler(
                BackgroundHygieneWorker(BackgroundWorkerConfig(emit_telemetry=False))
            )
            hygiene_optin = NovaBackgroundHygiene(memory_store=_DummyMemory(), scheduler=sched)
            try:
                self.assertTrue(hygiene_optin.enabled)
                self.assertIsNotNone(hygiene_optin.scheduler)
            finally:
                hygiene_optin.close()
        finally:
            if prev is None:
                os.environ.pop("NOVA_BG_HYGIENE", None)
            else:
                os.environ["NOVA_BG_HYGIENE"] = prev

    def test_disabled_mode_is_noop(self):
        mem = _DummyMemory()
        hygiene = NovaBackgroundHygiene(memory_store=mem, enabled=False)
        self.assertFalse(hygiene.enabled)
        hygiene.schedule_post_turn(
            user_text="hello",
            assistant_text="world",
            history=[],
            session_id="nova:off",
        )
        self.assertEqual(mem.items, [])
        self.assertEqual(hygiene.stats["completed"], 0)

    def test_fail_closed_when_worker_returns_garbage(self):
        mem = _DummyMemory()

        def bad_opener(req, timeout):
            return 200, json.dumps({
                "choices": [{"message": {"content": "totally not json"}}]
            }).encode("utf-8")

        sched = BackgroundHygieneScheduler(
            BackgroundHygieneWorker(
                BackgroundWorkerConfig(emit_telemetry=False),
                http_opener=bad_opener,
            )
        )
        hygiene = NovaBackgroundHygiene(memory_store=mem, enabled=True, history_threshold=8, scheduler=sched)
        try:
            hygiene.schedule_post_turn(
                user_text="Remember my favorite color is cobalt.",
                assistant_text="Got it.",
                history=[],
                session_id="nova:failclosed",
            )
            self.assertTrue(sched.wait_idle(timeout=3.0))
            for _ in range(40):
                if hygiene.stats["completed"] >= 1:
                    break
                threading.Event().wait(0.02)
            self.assertEqual(mem.items, [])
            self.assertIsNone(hygiene.latest_context_summary)
        finally:
            hygiene.close()


if __name__ == "__main__":
    unittest.main()
