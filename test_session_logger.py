#!/usr/bin/env python3
"""Unit tests for automatic Markdown session logging (`nova-session-###.md`)."""

import tempfile
import unittest
from pathlib import Path

import config
from core.session_logger import MarkdownSessionLogger
from voice.assistant import NovaVoiceAssistant


class TestMarkdownSessionLogger(unittest.TestCase):
    def test_default_session_dir_is_outside_nova_claw_repo(self) -> None:
        repo_root = Path(__file__).resolve().parent
        session_dir = config.SESSION_LOG_DIR.resolve()
        self.assertNotIn(repo_root, session_dir.parents)
        self.assertNotEqual(repo_root, session_dir)
        self.assertEqual(session_dir.parent, Path.home() / "projects")

    def test_lazy_creation_sequential_numbering_and_rollover(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            logger = MarkdownSessionLogger(session_dir=root, enabled=True)
            # Lazy: no file created before first turn
            self.assertEqual(list(root.glob("*.md")), [])

            p1 = logger.log_turn(
                "Hello Nova",
                "Hello! I'm ready to help.",
                model_name="EVR-LUNI",
                stats={"source": "casual", "tokens_saved": 64},
                duration_ms=1.2,
            )
            self.assertEqual(p1, root / "nova-session-001.md")
            self.assertTrue(p1.is_file())

            p1_turn2 = logger.log_turn(
                "Explain delta nets",
                "Gated DeltaNet uses linear recurrence with gating.",
                model_name="EVR-LUNI",
                stats={"source": "llm", "tokens_per_sec": 42.5, "eval_count": 120},
                duration_ms=280.4,
            )
            self.assertEqual(p1_turn2, p1)
            text1 = p1.read_text(encoding="utf-8")
            self.assertIn("# Nova-Claw Session 001", text1)
            self.assertIn("## Turn 1 —", text1)
            self.assertIn("## Turn 2 —", text1)
            self.assertIn("Hello Nova", text1)
            self.assertIn("42.5 tok/s", text1)

            # Starting a new session increments to nova-session-002.md
            logger.start_new_session()
            p2 = logger.log_turn("Second session prompt", "Second session reply", model_name="EVR-LUNI")
            self.assertEqual(p2, root / "nova-session-002.md")
            self.assertIn("# Nova-Claw Session 002", p2.read_text(encoding="utf-8"))

    def test_respects_existing_higher_session_numbers(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "nova-session-007.md").write_text("# existing\n", encoding="utf-8")
            (root / "unrelated.md").write_text("# ignore\n", encoding="utf-8")
            logger = MarkdownSessionLogger(session_dir=root, enabled=True)
            p = logger.log_turn("Next prompt", "Next reply", model_name="evr-qwen:3.5")
            self.assertEqual(p, root / "nova-session-008.md")

    def test_disabled_logger_writes_nothing(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            logger = MarkdownSessionLogger(session_dir=root, enabled=False)
            p = logger.log_turn("Hi", "Hello", model_name="EVR-LUNI")
            self.assertIsNone(p)
            self.assertEqual(list(root.glob("*.md")), [])

    def test_assistant_process_command_auto_logs_turns(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            assistant = NovaVoiceAssistant.__new__(NovaVoiceAssistant)
            assistant.history = []
            assistant.last_stats = {}
            assistant._last_turn_tools = []
            assistant.session_logger = MarkdownSessionLogger(session_dir=root, enabled=True)
            assistant.residency = type("DummyRes", (), {"model_name": "EVR-LUNI"})()
            assistant.memory_manager = type(
                "DummyMM",
                (),
                {"rollover_if_needed": lambda self, h, **kw: h, "save_short_term_pool": lambda self, x: None},
            )()

            reply = assistant.process_command("hello", voice_output=False)
            self.assertIn("Hello", reply)
            session_file = root / "nova-session-001.md"
            self.assertTrue(session_file.is_file())
            content = session_file.read_text(encoding="utf-8")
            self.assertIn("### User\n\nhello", content)
            self.assertIn("### Nova\n\n" + reply, content)

            # reset_history rolls to nova-session-002.md
            assistant.reset_history()
            assistant.process_command("thanks", voice_output=False)
            self.assertTrue((root / "nova-session-002.md").is_file())


if __name__ == "__main__":
    unittest.main()
