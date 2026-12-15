import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import config
from core.static_router import StaticDecisionRouter, save_note_to_desktop


class StaticRouterTests(unittest.TestCase):
    def test_word_matching_does_not_match_substrings(self):
        router = StaticDecisionRouter(Path(tempfile.mkdtemp()) / "rules.json")
        router.add_decision_rule("word.rule", "test", ["cat"], "yes", "matched")
        self.assertFalse(router.evaluate("concatenate").get("matched"))
        self.assertTrue(router.evaluate("the cat is here").get("matched"))

    def test_conflicting_equal_priority_rules_escalate(self):
        router = StaticDecisionRouter(Path(tempfile.mkdtemp()) / "rules.json")
        router.add_decision_rule("a.rule", "test", ["same"], "a", "A")
        router.add_decision_rule("b.rule", "test", ["same"], "b", "B")
        result = router.evaluate("same", category="test")
        self.assertEqual(result["conflict"], ["a.rule", "b.rule"])

    def test_calculator_rejects_names_and_large_exponents(self):
        router = StaticDecisionRouter(Path(tempfile.mkdtemp()) / "rules.json")
        self.assertTrue(router.evaluate("calc: 2 + 3")["matched"])
        self.assertFalse(router.evaluate("calc: 2 ** 1000")["matched"])
        self.assertFalse(router.evaluate("calc: __import__(x)")["matched"])

    def test_note_does_not_overwrite_by_default(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with patch.object(config, "DESKTOP_STORAGE_DIR", root):
                first = save_note_to_desktop("same", "one")
                with self.assertRaises(FileExistsError):
                    save_note_to_desktop("same", "two")
                self.assertEqual(first.read_text(), "one")

    def test_note_overwrite_is_explicit(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with patch.object(config, "DESKTOP_STORAGE_DIR", root):
                first = save_note_to_desktop("same", "one")
                second = save_note_to_desktop("same", "two", overwrite=True)
                self.assertEqual(first, second)
                self.assertEqual(second.read_text(), "two")

    def test_note_subfolder_cannot_escape_storage(self):
        with tempfile.TemporaryDirectory() as tmp:
            with patch.object(config, "DESKTOP_STORAGE_DIR", Path(tmp)):
                with self.assertRaises(ValueError):
                    save_note_to_desktop("unsafe", "text", subfolder="../outside")


if __name__ == "__main__":
    unittest.main()
