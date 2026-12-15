#!/usr/bin/env python3
"""Unit tests for core/intent_orchestrator.py and residency SSE streaming accumulator."""
from __future__ import annotations

import json
import unittest
from pathlib import Path

from core.intent_orchestrator import (
    CodebaseAssessor,
    IntentType,
    TodoManager,
    _wm,
    contradiction_scan,
    risk_scan,
    route_specialist,
)
from core.residency import ModelResidencyManager


class IntentOrchestratorTests(unittest.TestCase):
    def test_word_boundary_prevents_substring_false_positives(self) -> None:
        self.assertFalse(_wm("authentication flow", "cat"))
        self.assertTrue(_wm("the cat sat", "cat"))
        self.assertTrue(_wm("creative writing prompt", "creative writing"))

    def test_zero_token_specialist_routing(self) -> None:
        r_apple = route_specialist("Write a VRChat UdonSharp script in C# and Swift for macOS")
        self.assertEqual(r_apple.specialist, "evr/evr-v3-200m-code-apple-vr")
        self.assertEqual(r_apple.intent, IntentType.IMPLEMENTATION)

        r_sys = route_specialist("Fix the Python sqlite3 query and Zsh script")
        self.assertEqual(r_sys.specialist, "evr/evr-v3-200m-code-sys")

        r_music = route_specialist("Write a chorus melody in Dorian mode with vivid lyrics")
        self.assertEqual(r_music.specialist, "evr/evr-v3-200m-creative-music")

        r_culture = route_specialist("Explain internet culture slang and geopolitics")
        self.assertEqual(r_culture.specialist, "evr/evr-v3-200m-chat-culture")

    def test_contradiction_and_advisory_risk_scan(self) -> None:
        self.assertEqual(contradiction_scan("Always enable caching and never enable caching"), ["always/never"])
        self.assertEqual(risk_scan("Please edit the auth middleware to refresh tokens"), [])
        self.assertIn("destructive", risk_scan("Run rm -rf on the folder"))

    def test_todo_manager_and_codebase_assessor(self) -> None:
        todos = TodoManager()
        item = todos.add("Wire SSE streaming", priority="high")
        self.assertEqual(item["id"], 0)
        todos.update(0, "in_progress")
        self.assertEqual(todos.stats()["in_progress"], 1)
        todos.update(0, "completed")
        self.assertEqual(todos.stats()["completed"], 1)

        report = CodebaseAssessor().assess(str(Path(__file__).resolve().parent))
        self.assertTrue(report["signals"]["has_git"])
        self.assertTrue(report["signals"]["has_tests"])

    def test_sse_stream_emits_tokens_and_assembles_tool_calls(self) -> None:
        sse_lines = [
            b'data: {"choices":[{"delta":{"role":"assistant","content":"Hello "}}]}\n',
            b'data: {"choices":[{"delta":{"content":"world!"}}]}\n',
            b'data: {"choices":[{"delta":{"tool_calls":[{"index":0,"id":"call_1","function":{"name":"read_file","arguments":"{\\"path\\":"}}]}}]}\n',
            b'data: {"choices":[{"delta":{"tool_calls":[{"index":0,"function":{"arguments":"\\"config.py\\"}"}}]}}]}\n',
            b'data: {"choices":[],"usage":{"prompt_tokens":12,"completion_tokens":8}}\n',
            b"data: [DONE]\n",
        ]
        streamed: list[str] = []
        assembled = ModelResidencyManager._consume_sse_stream(sse_lines, on_token=streamed.append)
        self.assertEqual("".join(streamed), "Hello world!")
        msg = assembled["choices"][0]["message"]
        self.assertEqual(msg["content"], "Hello world!")
        self.assertEqual(len(msg["tool_calls"]), 1)
        self.assertEqual(msg["tool_calls"][0]["function"]["name"], "read_file")
        self.assertEqual(json.loads(msg["tool_calls"][0]["function"]["arguments"]), {"path": "config.py"})
        self.assertEqual(assembled["usage"]["completion_tokens"], 8)


if __name__ == "__main__":
    unittest.main()
