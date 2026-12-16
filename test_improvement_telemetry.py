import tempfile
import unittest
from pathlib import Path

from core.improvement_telemetry import (
    ImprovementTelemetry,
    analyze_all_telemetry,
    detect_raw_tool_leak,
    format_insights_markdown,
)
from voice.assistant import NovaVoiceAssistant


class ImprovementTelemetryTests(unittest.TestCase):
    def test_record_turn_feedback_and_analyze(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            tel_path = root / "imp.jsonl"
            tel = ImprovementTelemetry(path=tel_path)
            rec = tel.record_turn(
                model="llamacpp/gemma-3-12b-it-qat-Q4_0",
                user_text="Explain WAL mode",
                response_text="WAL appends writes sequentially.",
                latency_ms=4200.0,
                tokens_per_sec=14.2,
                tools_used=["read_file"],
                tool_calls_count=1,
            )
            self.assertFalse(rec["raw_tool_leak"])
            self.assertTrue(detect_raw_tool_leak('{"tool_calls": [{"function": {"name": "read_file"}}]}'))

            fb = tel.record_feedback(1, note="clean and fast")
            self.assertIsNotNone(fb)
            self.assertEqual(fb["rating"], 1)

            rep = analyze_all_telemetry(
                evr_interactions_path=root / "none.jsonl",
                nova_telemetry_path=tel_path,
                experience_ledger_path=root / "none_led.jsonl",
                trajectory_db_path=root / "none.db",
            )
            self.assertEqual(rep["sources"]["nova_telemetry_turns"], 1)
            self.assertEqual(rep["models"][0]["thumbs_up"], 1)
            md = format_insights_markdown(rep)
            self.assertIn("llamacpp/gemma-3-12b-it-qat-Q4_0", md)

    def test_assistant_feedback_commands(self):
        with tempfile.TemporaryDirectory() as td:
            tel = ImprovementTelemetry(path=Path(td) / "imp.jsonl")
            tel.record_turn(model="evr-qwen:3-coder", user_text="hi", response_text="hello", latency_ms=120.0)
            assistant = NovaVoiceAssistant.__new__(NovaVoiceAssistant)
            assistant.history = []
            assistant.last_stats = {}
            assistant.improvement_telemetry = tel

            out = assistant.process_command("/good super crisp", voice_output=False)
            self.assertIn("GOOD", out)
            self.assertIn("evr-qwen:3-coder", out)


if __name__ == "__main__":
    unittest.main()
