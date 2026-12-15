import tempfile
import time
import unittest
import urllib.request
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

    def test_lookup_finds_cached_bigram_in_longer_phrase(self):
        with tempfile.TemporaryDirectory() as td:
            client = UrbanDictionaryLookup(db_path=Path(td) / "urban.db", enable_network=False)
            client.teach("no cap", "for real")
            client.teach("cap", "a lie")
            res = client.lookup("no cap at all", allow_network=False)
            self.assertIn("no cap", [e["term"] for e in res["entries"]])
            # Passive gloss must not double-gloss "cap" when "no cap" already matched
            gloss = client.build_passive_gloss("that is no cap friend")
            self.assertIn("- no cap:", gloss)
            self.assertNotIn("\n- cap:", gloss)

    def test_replace_is_cache_only_by_default_and_bounds_network(self):
        with tempfile.TemporaryDirectory() as td:
            client = UrbanDictionaryLookup(db_path=Path(td) / "urban.db", enable_network=True)
            client.teach("lowkey", "subtly")
            calls = {"n": 0}
            real_urlopen = urllib.request.urlopen

            def fake_urlopen(req, timeout=None):
                calls["n"] += 1
                raise OSError("blocked in test")

            urllib.request.urlopen = fake_urlopen
            try:
                out = client.replace("I lowkey love 300 beats")  # default: cache-only
                self.assertEqual(calls["n"], 0)
                self.assertIn("lowkey [subtly]", out)
                self.assertIn("300", out)
                self.assertNotIn("300 [", out)  # digits never looked up

                client.replace("brand new ghostword here", allow_network=True)
                first = calls["n"]
                self.assertLessEqual(first, 3)  # per-call budget
                client.replace("brand new ghostword here", allow_network=True)
                self.assertLessEqual(calls["n"] - first, 3)
            finally:
                urllib.request.urlopen = real_urlopen

    def test_api_no_entry_is_negative_cached(self):
        with tempfile.TemporaryDirectory() as td:
            client = UrbanDictionaryLookup(db_path=Path(td) / "urban.db", enable_network=True)
            calls = {"n": 0}
            real_urlopen = urllib.request.urlopen

            class EmptyResp:
                def read(self):
                    return b'{"list": []}'

                def __enter__(self):
                    return self

                def __exit__(self, *a):
                    return False

            def fake_urlopen(req, timeout=None):
                calls["n"] += 1
                return EmptyResp()

            urllib.request.urlopen = fake_urlopen
            try:
                self.assertIsNone(client.define("ghostword"))
                self.assertIsNone(client.define("ghostword"))
                self.assertEqual(calls["n"], 1)  # miss cached, no refetch
            finally:
                urllib.request.urlopen = real_urlopen

    def test_passive_gloss_flat_cost_on_long_prompt(self):
        with tempfile.TemporaryDirectory() as td:
            client = UrbanDictionaryLookup(db_path=Path(td) / "urban.db", enable_network=False)
            client.teach("no cap", "for real")
            long_prompt = " ".join(f"token{i}" for i in range(150)) + " no cap"
            client.build_passive_gloss(long_prompt)  # warm
            t0 = time.perf_counter()
            gloss = client.build_passive_gloss(long_prompt)
            dt = time.perf_counter() - t0
            self.assertIn("no cap", gloss)
            self.assertLess(dt, 0.25)  # single connection + one IN query; was ~135ms/239 connections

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
