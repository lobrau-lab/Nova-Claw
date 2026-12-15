import sys
import unittest

from core.macos_lookup import MacOSDictionaryLookup
from voice.assistant import NovaVoiceAssistant


class MacOSLookupTests(unittest.TestCase):
    def test_macos_dictionary_and_thesaurus_offline(self):
        client = MacOSDictionaryLookup(enable_wiki=False)
        if sys.platform == "darwin":
            self.assertTrue(client._ready)
            defn = client.define("serendipity")
            self.assertIsNotNone(defn)
            self.assertIn("serendipity", defn.lower())

            thes = client.thesaurus("fast")
            self.assertIsNotNone(thes)
            self.assertTrue(len(thes) > 10)

            gloss = client.build_passive_gloss("The ephemeral serendipity of acoustic resonance")
            self.assertIn("Passive macOS Dictionary Reference", gloss)
            self.assertNotIn("thesaurus=", gloss)  # passive rows are definition-only (bloat trim)

    def test_extract_key_terms_handles_unicode_words(self):
        client = MacOSDictionaryLookup(enable_wiki=False)
        if sys.platform == "darwin":
            terms = client.extract_key_terms("A naïve café orchestration")
            self.assertIn("naïve", terms)
            self.assertIn("orchestration", terms)

    def test_lookup_card_and_enrichment_prompt(self):
        client = MacOSDictionaryLookup(enable_wiki=False)
        res = client.lookup("serendipity", include_wiki=False)
        card = client.format_card(res)
        self.assertIn("serendipity", card.lower())
        prompt = client.build_llm_enrichment_prompt("serendipity", res)
        self.assertIn("User input: serendipity", prompt)
        self.assertIn("upgraded, higher-precision rewrite", prompt)

    def test_assistant_lookup_commands_zero_tokens(self):
        assistant = NovaVoiceAssistant.__new__(NovaVoiceAssistant)
        assistant.history = []
        assistant.last_stats = {}
        assistant.macos_lookup = MacOSDictionaryLookup(enable_wiki=False)

        help_out = assistant.process_command("/lookup help", voice_output=False)
        self.assertIn("/lookup <text>", help_out)

        on_out = assistant.process_command("/lookup passive on", voice_output=False)
        self.assertIn("ON", on_out)
        self.assertTrue(assistant.macos_lookup.passive_enabled)

        off_out = assistant.process_command("/lookup passive off", voice_output=False)
        self.assertIn("OFF", off_out)
        self.assertFalse(assistant.macos_lookup.passive_enabled)

        raw_out = assistant.process_command("/lookup raw fast", voice_output=False)
        self.assertIn("macOS Dictionary / Thesaurus / Wikipedia Lookup", raw_out)
        self.assertEqual(assistant.last_stats.get("source"), "macos_lookup_raw")


if __name__ == "__main__":
    unittest.main()
