import tempfile
import unittest
from pathlib import Path

from core.cognitive_cascade import CognitiveCascade


class CognitiveCascadeTests(unittest.TestCase):
    def test_records_interactions_and_synthesizes_procedural_nodes(self):
        with tempfile.TemporaryDirectory() as tmp:
            cascade = CognitiveCascade(
                trajectory_db=Path(tmp) / "trajectory.db",
                lexicon_db=Path(tmp) / "missing_lexicon.db",
            )
            for idx in range(3):
                res = cascade.record_interaction(
                    f"metalforge ple ablation step {idx}",
                    f"Completed step {idx}",
                    model_name="evr-qwen",
                    intent="exploratory",
                    tools_used=[],
                    success=True,
                )
                self.assertTrue(res["recorded"])

            st = cascade.stats()
            self.assertEqual(st["interactions_stored"], 3)
            self.assertGreaterEqual(st["learned_procedural_nodes"], 1)

    def test_exact_recall_hits_settled_qa_and_skips_stateful_or_tool_turns(self):
        with tempfile.TemporaryDirectory() as tmp:
            cascade = CognitiveCascade(
                trajectory_db=Path(tmp) / "trajectory.db",
                lexicon_db=Path(tmp) / "missing_lexicon.db",
            )
            cascade.record_interaction(
                "What color is the sun?",
                "The sun emits white light that appears yellowish through Earth's atmosphere.",
                model_name="evr-qwen",
                intent="explicit",
                tools_used=[],
                success=True,
            )
            hit = cascade.recall_exact("what color is the sun")
            self.assertIsNotNone(hit)
            self.assertEqual(hit["source"], "cognitive_cascade")
            self.assertEqual(hit["hit_count"], 2)

            # Tool-using turns and temporal queries must NOT be served from cache.
            cascade.record_interaction(
                "check git status right now",
                "On branch main",
                model_name="evr-qwen",
                intent="investigation",
                tools_used=["run_terminal_command"],
                success=True,
            )
            self.assertIsNone(cascade.recall_exact("check git status right now"))

    def test_on_demand_translate_uses_domain_overrides_without_raincoat_noise(self):
        with tempfile.TemporaryDirectory() as tmp:
            cascade = CognitiveCascade(
                trajectory_db=Path(tmp) / "trajectory.db",
                lexicon_db=Path(tmp) / "missing_lexicon.db",
            )
            out = cascade.translate("Local inference on my Mac skill", mode="cognitive_gloss")
            self.assertIn("Apple Silicon macOS", out["cognitive_gloss_prompt"])
            self.assertNotIn("raincoat", out["cognitive_gloss_prompt"])


if __name__ == "__main__":
    unittest.main()
