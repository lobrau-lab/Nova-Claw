import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from skills.research_storage import create_research_category, list_research_categories, save_research_report


class ResearchStorageTests(unittest.TestCase):
    def test_category_report_and_summary_are_created(self):
        with tempfile.TemporaryDirectory() as directory, patch("config.RESEARCH_STORAGE_DIR", Path(directory)), patch("config.INDEX_DB_PATH", Path(directory) / "index.db"):
            create_research_category("AI Safety", "Source-backed AI safety research.")
            result = save_research_report(
                "AI Safety", "Test report", "Abstract", "Finding [1].",
                [{"title": "Example", "url": "https://example.com", "accessed": "2026-11-12"}],
            )
            self.assertIn("Saved research report", result)
            category = Path(directory) / "ai-safety"
            self.assertTrue((category / "SUMMARY.md").is_file())
            self.assertIn("Test report", (category / "SUMMARY.md").read_text())
            self.assertIn("ai-safety", list_research_categories())

    def test_reports_require_cited_urls(self):
        with tempfile.TemporaryDirectory() as directory, patch("config.RESEARCH_STORAGE_DIR", Path(directory)), patch("config.INDEX_DB_PATH", Path(directory) / "index.db"):
            result = save_research_report("misc", "No source", "A", "B", [])
        self.assertIn("source", result.lower())

    def test_reports_require_inline_citations(self):
        with tempfile.TemporaryDirectory() as directory, patch("config.RESEARCH_STORAGE_DIR", Path(directory)), patch("config.INDEX_DB_PATH", Path(directory) / "index.db"):
            result = save_research_report("misc", "No inline citation", "A", "Unsourced finding", [{"url": "https://example.com"}])
        self.assertIn("inline citations", result.lower())


if __name__ == "__main__":
    unittest.main()
