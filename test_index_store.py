import json
import tempfile
import unittest
from pathlib import Path

from core.index_store import IndexStore


class IndexStoreTests(unittest.TestCase):
    def test_indexes_and_filters_knowledge_by_category(self):
        with tempfile.TemporaryDirectory() as directory:
            store = IndexStore(Path(directory) / "index.db")
            store.index_knowledge("guide.md", "Python Guide", "coding", "Python testing uses unittest.")
            store.index_knowledge("music.md", "Music Guide", "audio", "Audio mixing and LUFS.")
            results = store.search("unittest", index="knowledge", category="coding")
            self.assertEqual(len(results), 1)
            self.assertEqual(results[0]["source"], "guide.md")

    def test_indexes_tools_memory_and_policy_with_provenance(self):
        with tempfile.TemporaryDirectory() as directory:
            store = IndexStore(Path(directory) / "index.db")
            store.index_tool("save_note", "Stores a note", {"type": "object"}, "notes")
            store.index_memory("session-1", "User prefers concise reports", "conversation")
            store.index_policy("policy-1", "Never expose secrets", "security")
            self.assertEqual(store.search("note", index="tools")[0]["provenance"], "notes")
            self.assertEqual(store.search("concise", index="memory")[0]["source"], "session-1")
            self.assertEqual(store.search("secrets", index="policy")[0]["source"], "policy-1")

    def test_reindexing_a_source_replaces_it(self):
        with tempfile.TemporaryDirectory() as directory:
            store = IndexStore(Path(directory) / "index.db")
            store.index_knowledge("guide.md", "Guide", "coding", "old text")
            store.index_knowledge("guide.md", "Guide", "coding", "new text")
            self.assertEqual(store.search("old", index="knowledge"), [])
            self.assertEqual(len(store.search("new", index="knowledge")), 1)

    def test_empty_query_returns_nothing(self):
        with tempfile.TemporaryDirectory() as directory:
            store = IndexStore(Path(directory) / "index.db")
            store.index_knowledge("guide.md", "Guide", "coding", "text")
            self.assertEqual(store.search("   ", index="knowledge"), [])

    def test_context_budget_is_bounded(self):
        with tempfile.TemporaryDirectory() as directory:
            store = IndexStore(Path(directory) / "index.db")
            store.index_knowledge("long.md", "Long", "docs", "word " * 5000)
            context = store.assemble_context("word", indexes=("knowledge",), max_chars=500)
            self.assertLessEqual(len(context), 500)


if __name__ == "__main__":
    unittest.main()
