"""Tests for core/lexical_cascade_router.py zero-LLM abstract-array router."""
from __future__ import annotations

import sqlite3
import tempfile
import unittest
from pathlib import Path

from core.lexical_cascade_router import LexicalCascadeRouter


class TestLexicalCascadeRouter(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.db_path = Path(self.tmp.name) / "cascade.db"
        self.router = LexicalCascadeRouter(
            db_path=self.db_path,
            allow_online_fallback=False,
            static_rules={"ping": "pong (0-token)"},
        )
        # Seed deterministic local entries so tests stay fast and offline
        self.router._store.put_lex("ephemeral", "Lasting for a very short time.", ["fleeting", "brief", "transient"], "seed")
        self.router._store.put_lex("deterministic", "Producing the same output for the same input.", ["predictable", "repeatable"], "seed")
        self.router._store.put_lex("cascade", "A succession of stages or operations.", ["chain", "sequence", "waterfall"], "seed")
        self.router._store.put_wiki(
            "mach kernel",
            "Mach (kernel)",
            "Microkernel developed at Carnegie Mellon University",
            "Mach is a kernel developed at Carnegie Mellon University to support operating system research.",
            "https://en.wikipedia.org/wiki/Mach_(kernel)",
        )

    def tearDown(self) -> None:
        self.router.close()
        self.tmp.cleanup()

    def test_static_exact_match_bypasses_llm(self) -> None:
        hit = self.router.evaluate("ping")
        self.assertTrue(hit["matched"])
        self.assertFalse(hit["llm_invoked"])
        self.assertEqual(hit["rule_id"], "static_exact_match")
        self.assertEqual(LexicalCascadeRouter.format_response(hit), "pong (0-token)")

    def test_slash_define_thesaurus_map_and_dictcom(self) -> None:
        d = self.router.evaluate("/define ephemeral")
        self.assertTrue(d["matched"])
        self.assertEqual(d["rule_id"], "slash_define")
        self.assertIn("short time", d["response"]["definition"])

        t = self.router.evaluate("/syn ephemeral")
        self.assertTrue(t["matched"])
        self.assertEqual(t["response"]["alternatives"], ["fleeting", "brief", "transient"])

        m = self.router.evaluate("/map the ephemeral deterministic cascade")
        self.assertTrue(m["matched"])
        words = [e["word"] for e in m["response"]["entries"]]
        self.assertEqual(words, ["ephemeral", "deterministic", "cascade"])  # 'the' filtered

        dc = self.router.evaluate("/dictcom ephemeral")
        self.assertEqual(dc["response"]["dictionary_com"], "https://www.dictionary.com/browse/ephemeral")
        self.assertEqual(dc["response"]["thesaurus_com"], "https://www.thesaurus.com/browse/ephemeral")
        self.assertEqual(dc["response"]["macos_dict"], "dict://ephemeral")

    def test_smack_uniqueness_rotation_never_repeats_verbatim_on_second_call(self) -> None:
        first = self.router.evaluate("/smack Ephemeral cascade")
        second = self.router.evaluate("/smack Ephemeral cascade")
        self.assertEqual(first["response"]["rotation_index"], 0)
        self.assertEqual(second["response"]["rotation_index"], 1)
        self.assertNotEqual(first["response"]["rewritten"], second["response"]["rewritten"])

    def test_wiki_cache_hit_and_markdown_formatting(self) -> None:
        w = self.router.evaluate("/wiki Mach kernel")
        self.assertTrue(w["matched"])
        self.assertEqual(w["response"]["status"], "hit")
        card = LexicalCascadeRouter.format_response(w)
        self.assertIn("Mach (kernel)", card)
        self.assertIn("Carnegie Mellon", card)

    def test_code_and_weather_escalation_guards_never_hijack_llm(self) -> None:
        for prompt in (
            "what is a Python borrow checker?",
            "define a Rust struct with lifetimes",
            "what is the weather in Fargo right now?",
            "what is the difference between MLX and CUDA?",
            "define ```python def foo(): pass```",
        ):
            res = self.router.evaluate(prompt)
            self.assertFalse(res["matched"], f"Should escalate to LLM: {prompt}")
            self.assertTrue(res["llm_invoked"], f"Should invoke LLM: {prompt}")

    def test_reads_existing_sqlite_dictionary_table_read_only(self) -> None:
        legacy_db = Path(self.tmp.name) / "legacy.db"
        conn = sqlite3.connect(str(legacy_db))
        conn.execute("CREATE TABLE dictionary (word TEXT, definition TEXT)")
        conn.execute("INSERT INTO dictionary VALUES ('quasar', 'A luminous active galactic nucleus.')")
        conn.commit()
        conn.close()

        r = LexicalCascadeRouter(db_path=legacy_db, allow_online_fallback=False)
        try:
            hit = r.evaluate("/define quasar")
            self.assertEqual(hit["response"]["definition"], "A luminous active galactic nucleus.")
            self.assertIn("existing_sqlite_dictionary", hit["response"]["sources"])
        finally:
            r.close()


if __name__ == "__main__":
    unittest.main()
