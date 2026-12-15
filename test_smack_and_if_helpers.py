import json
import tempfile
import unittest
from pathlib import Path

from core.if_helpers import ConversationalIfEngine
from core.smack_thesaurus import SmackThesaurus


class SmackAndIfHelpersTests(unittest.TestCase):
    def test_smack_synonym_rewrite_preserves_case_and_punctuation(self):
        with tempfile.TemporaryDirectory() as tmp:
            smack = SmackThesaurus(
                data_dir=Path(tmp) / "smack",
                lexicon_db=Path(tmp) / "missing.db",
                allow_web_fallback=False,
            )
            out = smack.rewrite("The Big happy dog ran fast!", mode="synonym", seed=42)
            self.assertNotEqual(out, "The Big happy dog ran fast!")
            self.assertTrue(out.startswith("The "))
            self.assertTrue(out.endswith("!"))
            # Second word "Big" was title-cased, so replacement must stay title-cased.
            self.assertTrue(out.split()[1][0].isupper())

    def test_smack_teach_and_definition_mode_persists_across_instances(self):
        with tempfile.TemporaryDirectory() as tmp:
            smack_dir = Path(tmp) / "smack"
            smack1 = SmackThesaurus(
                data_dir=smack_dir,
                lexicon_db=Path(tmp) / "missing.db",
                allow_web_fallback=False,
            )
            msg = smack1.handle_command("teach glorp = cosmic neon jelly | ooze, plasma")
            self.assertIn("Learned 'glorp'", msg)

            # Fresh instance in same dir should recall both definition and synonyms.
            smack2 = SmackThesaurus(
                data_dir=smack_dir,
                lexicon_db=Path(tmp) / "missing.db",
                allow_web_fallback=False,
            )
            defn = smack2.rewrite("Glorp!", mode="definition")
            self.assertEqual(defn, "Cosmic neon jelly!")
            syn = smack2.rewrite("glorp", mode="synonym", seed=1)
            self.assertIn(syn, ("ooze", "plasma"))

    def test_if_helper_word_boundary_and_drop_in_json_pack(self):
        with tempfile.TemporaryDirectory() as tmp:
            pack_dir = Path(tmp) / "if_packs"
            pack_dir.mkdir()
            (pack_dir / "scifi.json").write_text(
                json.dumps({
                    "pack_name": "scifi_pack",
                    "category": "scifi",
                    "rules": [
                        {
                            "triggers": ["warp drive", "hyperdrive"],
                            "responses": ["Engaging warp drive — 0 tokens consumed."],
                            "priority": 90,
                        }
                    ],
                }),
                encoding="utf-8",
            )
            eng = ConversationalIfEngine(pack_dirs=[pack_dir])
            self.assertIn("scifi_pack", eng.loaded_packs)

            r_pack = eng.evaluate("engage the warp drive")
            self.assertTrue(r_pack.matched)
            self.assertEqual(r_pack.category, "scifi")
            self.assertIn("Engaging warp drive", r_pack.response)

            # Word-boundary guard: 'authentication' must not match unrelated short words.
            r_auth = eng.evaluate("authentication token", allow_fallback=False)
            self.assertFalse(r_auth.matched)

            # Contradiction + risk detection from conditional_llm.py
            r_conflict = eng.evaluate("always allow and never forbid this")
            self.assertTrue(len(r_conflict.analysis.contradictions) >= 1)


if __name__ == "__main__":
    unittest.main()
