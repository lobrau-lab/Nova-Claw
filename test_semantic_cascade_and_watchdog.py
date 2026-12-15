#!/usr/bin/env python3
"""Acceptance tests for SemanticMemoizationCascade, ProcessWatchdog, /webster, and Obsidian idea synthesis."""
from __future__ import annotations

import json
import os
import random
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

from core.process_watchdog import freeze_process_tree, resume_process_tree, terminate_process_tree
from core.semantic_cascade import (
    FastHashEmbedder,
    SemanticMemoizationCascade,
    normalize_text,
)
from skills.obsidian_brain import synthesize_obsidian_ideas
from voice.assistant import NovaVoiceAssistant


class SemanticCascadeAndWatchdogTests(unittest.TestCase):
    def _make_cascade(self, db_path: Path, **kwargs):
        calls = {"n": 0}
        answer_fn = kwargs.pop("answer_fn", lambda q: f"[LLM] {q}")

        def llm(q: str) -> str:
            calls["n"] += 1
            return answer_fn(q)

        casc = SemanticMemoizationCascade(
            embedder=FastHashEmbedder(dim=256),
            llm_fn=llm,
            db_path=db_path,
            **kwargs,
        )
        return casc, calls

    def test_exact_duplicate_tier0_under_5ms_zero_extra_llm(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            casc, calls = self._make_cascade(Path(td) / "c.db")
            q = "What is the capital of France?"
            r1 = casc.answer(q)
            self.assertEqual(r1["tier_hit"], 3)
            self.assertEqual(calls["n"], 1)

            t0 = time.perf_counter()
            r2 = casc.answer(q)
            dt_ms = (time.perf_counter() - t0) * 1000.0
            self.assertEqual(r2["tier_hit"], 0)
            self.assertEqual(calls["n"], 1)
            self.assertLess(dt_ms, 5.0)
            casc.close()

    def test_paraphrase_tier1_and_polarity_conflict_abstains(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            casc, calls = self._make_cascade(Path(td) / "c.db", tau=0.85)
            casc.teach("How do I enable the corporate VPN on macOS?", "Open Settings -> VPN -> Toggle On.")

            # Close paraphrase -> Tier 1 hit >= tau
            r_para = casc.answer("How do I enable corporate VPN on macOS?")
            self.assertEqual(r_para["tier_hit"], 1)
            self.assertGreaterEqual(r_para["confidence"], 0.85)
            self.assertEqual(calls["n"], 0)

            # Polarity-inverted intent conflict -> MUST abstain from Tier 1 and fall through to Tier 3
            r_conflict = casc.answer("How do I disable the corporate VPN on macOS?")
            self.assertEqual(r_conflict["tier_hit"], 3)
            self.assertEqual(calls["n"], 1)
            self.assertGreaterEqual(casc.stats()["conflicts_blocked"], 1)
            casc.close()

    def test_bounded_growth_and_cnn_compression_preserves_distinct_answers(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            casc, _ = self._make_cascade(Path(td) / "c.db", max_cases_k=12)
            for i in range(60):
                casc.answer(f"Unique architecture question number {i} on subsystem {i}")
            self.assertLessEqual(len(casc.cases), 12)
            casc.close()

            casc2, _ = self._make_cascade(Path(td) / "c2.db", max_cases_k=500)
            for v in (
                "reset my password",
                "how to reset my password",
                "reset my password please",
                "how do i reset my password",
            ):
                casc2.teach(v, "Use the forgot-password link.")
            casc2.teach("reset my username", "Contact support to change your username.")
            before = len(casc2.cases)
            after = casc2.compress(radius=0.82)
            self.assertLess(after, before)
            answers = {c.answer for c in casc2.cases.values()}
            self.assertIn("Use the forgot-password link.", answers)
            self.assertIn("Contact support to change your username.", answers)
            casc2.close()

    def test_sqlite_persistence_and_embedder_version_invalidation(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            db = Path(td) / "persist.db"
            casc, _ = self._make_cascade(db)
            casc.answer("Explain the Krebs cycle in one sentence.")
            casc.close()

            casc2, calls2 = self._make_cascade(db)
            self.assertEqual(len(casc2.cases), 1)
            r = casc2.answer("Explain the Krebs cycle in one sentence.")
            self.assertEqual(r["tier_hit"], 0)
            self.assertEqual(calls2["n"], 0)
            casc2.close()

            class V2Embedder(FastHashEmbedder):
                version = "fast-hash-v2"

            casc3 = SemanticMemoizationCascade(embedder=V2Embedder(dim=256), db_path=db)
            self.assertEqual(len(casc3.cases), 0)
            casc3.close()

    def test_500_query_replay_exceeds_60pct_llm_reduction_with_high_precision(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            n_base = 80
            base_answers = {}
            queries = []
            for i in range(n_base):
                base = f"Question number {i}: what is component {i}?"
                base_answers[normalize_text(base)] = f"Answer {i}"
                queries.extend([
                    base,
                    base,
                    base.replace("what is", "what exactly is"),
                    base + " please",
                    base.replace("what is", "what is really"),
                    base.replace("component", "component") + " now",
                ])
            queries = queries[:500]
            random.Random(7).shuffle(queries)

            def canonical(q: str) -> str:
                n = normalize_text(q)
                for filler in ("exactly", "please", "really", "now"):
                    n = n.replace(f" {filler} ", " ").replace(f" {filler}", "")
                return " ".join(n.split())

            def llm_fn(q: str) -> str:
                return base_answers.get(canonical(q), f"[LLM] {q}")

            def verifier(q: str, ans: str) -> bool:
                return base_answers.get(canonical(q)) == ans

            casc, calls = self._make_cascade(
                Path(td) / "replay.db",
                max_cases_k=500,
                tau=0.85,
                answer_fn=llm_fn,
                verifier=verifier,
            )
            for q in queries:
                casc.answer(q)

            st = casc.stats()
            reduction = 1.0 - (calls["n"] / st["total_queries"])
            self.assertGreaterEqual(reduction, 0.60)
            self.assertIsNotNone(st["hit_precision"])
            self.assertGreaterEqual(st["hit_precision"], 0.95)
            for sim in casc.stats_data["tier1_sims"]:
                self.assertGreaterEqual(sim, casc.tau)
            casc.close()

    def test_watchdog_sigstop_freeze_and_sigcont_resume(self) -> None:
        proc = subprocess.Popen(
            [sys.executable, "-c", "import time; time.sleep(5)"],
            start_new_session=(os.name == "posix"),
        )
        try:
            self.assertTrue(freeze_process_tree(proc.pid))
            self.assertIsNone(proc.poll())
            self.assertTrue(resume_process_tree(proc.pid))
            self.assertIsNone(proc.poll())
        finally:
            terminate_process_tree(proc.pid)
            proc.wait(timeout=3)

    def test_webster_cascade_commands_and_obsidian_spawn_ideas(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tpath = Path(td)
            assistant = NovaVoiceAssistant(allow_shell=False, allow_mac_control=False)
            assistant.semantic_cascade.close()
            assistant.semantic_cascade = SemanticMemoizationCascade(db_path=tpath / "sem.db")

            r_teach = assistant.process_command("/cascade teach What is MLX = Apple Silicon array framework", voice_output=False)
            self.assertIn("Taught case", r_teach)
            r_hit = assistant.process_command("What is MLX?", voice_output=False)
            self.assertEqual(r_hit, "Apple Silicon array framework")
            self.assertTrue(assistant.last_stats["source"].startswith("semantic_cascade_tier"))

            r_gloss = assistant.process_command("/webster gloss Local inference runs fast", voice_output=False)
            self.assertIn("LEXICAL SEMANTIC GLOSS", r_gloss)

            # Obsidian vault synthesis + mocked web research + note writing
            vault = tpath / "TestVault"
            (vault / ".obsidian").mkdir(parents=True)
            (vault / "Music_DSP.md").write_text(
                "# Music DSP\nAudio synthesis using harmonic resonance, rhythm tempo, and real-time shader pipelines.\n",
                encoding="utf-8",
            )
            (vault / "Story_Lore.md").write_text(
                "# Story Lore\nA sci-fi novel chapter about harmonic resonance towers and real-time shader synthesis.\n",
                encoding="utf-8",
            )
            res = synthesize_obsidian_ideas(
                vault,
                min_similarity=0.10,
                max_ideas=3,
                run_web_search=True,
                write_notes=True,
                search_fn=lambda q: f"[MockSearch] Results for {q}",
            )
            self.assertGreaterEqual(res["ideas_count"], 1)
            self.assertEqual(len(res["created_notes"]), res["ideas_count"])
            note_path = Path(res["created_notes"][0]["path"])
            self.assertTrue(note_path.is_file())
            content = note_path.read_text(encoding="utf-8")
            self.assertIn("[[Music_DSP|Music DSP]]", content)
            self.assertIn("[MockSearch]", content)
            assistant.semantic_cascade.close()


if __name__ == "__main__":
    unittest.main()
