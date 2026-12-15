import tempfile
import unittest
from pathlib import Path

from core.urban_lookup import UrbanDictionaryLookup, _clean_ud_text, _extract_brackets
from voice.assistant import NovaVoiceAssistant


class UrbanLookupTests(unittest.TestCase):
    def test_bracket_cleaning_and_extraction(self):
        raw = 'Means [truth] or [no lie], [truth] indeed.'
        self.assertEqual(_clean_ud_text(raw), "Means truth or no lie, truth indeed.")
        self.assertEqual(_extract_brackets(raw), ["truth", "no lie"])

    def test_teach_cache_replace_and_passive_bigram(self):
        with tempfile.TemporaryDirectory() as td:
            db = Path(td) / "urban.db"
            client = UrbanDictionaryLookup(db_path=db, enable_network=False)
            client.teach("no cap", "for real, no lie, speaking truthfully", "that synth bass slaps no cap")
            client.teach("slaps", "sounds exceptionally good or hits hard")

            hit = client.define("no cap", allow_network=False)
            self.assertIsNotNone(hit)
            self.assertEqual(hit["source"], "human")
            self.assertIn("speaking truthfully", hit["definition"])

            replaced = client.replace("That bass slaps hard.", allow_network=False)
            self.assertIn("slaps [sounds exceptionally good or hits hard]", replaced)

            gloss = client.build_passive_gloss("That track slaps no cap")
            self.assertIn("Passive Urban Dictionary Slang Reference", gloss)
            self.assertIn("no cap", gloss)

            res = client.lookup("no cap", allow_network=False)
            prompt = client.build_llm_enrichment_prompt("no cap", res)
            self.assertIn("street-slang & pop-culture reference", prompt)

    def test_assistant_urban_commands_zero_tokens(self):
        with tempfile.TemporaryDirectory() as td:
            db = Path(td) / "urban.db"
            assistant = NovaVoiceAssistant.__new__(NovaVoiceAssistant)
            assistant.history = []
            assistant.last_stats = {}
            assistant.urban_lookup = UrbanDictionaryLookup(db_path=db, enable_network=False)

            help_out = assistant.process_command("/urban help", voice_output=False)
            self.assertIn("/urban <text>", help_out)

            teach_out = assistant.process_command("/urban teach lowkey = subtly or quietly", voice_output=False)
            self.assertIn("lowkey", teach_out)

            raw_out = assistant.process_command("/urban raw lowkey", voice_output=False)
            self.assertIn("subtly or quietly", raw_out)
            self.assertEqual(assistant.last_stats.get("source"), "urban_lookup_raw")

            rep_out = assistant.process_command("/urban replace I lowkey love this beat", voice_output=False)
            self.assertIn("lowkey [subtly or quietly]", rep_out)

            on_out = assistant.process_command("/urban passive on", voice_output=False)
            self.assertIn("ON", on_out)
            self.assertTrue(assistant.urban_lookup.passive_enabled)

            stats_out = assistant.process_command("/urban stats", voice_output=False)
            self.assertIn('"cached_terms": 1', stats_out)


if __name__ == "__main__":
    unittest.main()
