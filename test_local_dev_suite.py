import json
import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from skills.local_dev_suite import benchmark_models, diagnose_ci, inspect_sqlite_database, scaffold_project


class LocalDevSuiteTests(unittest.TestCase):
    def test_database_inspection_is_read_only(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "test.db"
            with sqlite3.connect(path) as conn:
                conn.execute("CREATE TABLE items (id INTEGER)")
            with patch("skills.local_dev_suite.validate_workspace_path", side_effect=lambda value, operation: Path(value).resolve()):
                result = json.loads(inspect_sqlite_database(str(path)))
                invalid = inspect_sqlite_database(str(path), "DROP TABLE items")
            self.assertEqual(result[0]["name"], "items")
            self.assertIn("read-only", invalid.lower())

    def test_scaffold_and_ci_diagnostics(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "project"
            with patch("skills.local_dev_suite.validate_workspace_path", side_effect=lambda value, operation: Path(value).resolve()):
                self.assertIn("Created", scaffold_project(str(root)))
                report = json.loads(diagnose_ci(str(root)))
            self.assertTrue((root / "tests").is_dir())

    def test_model_benchmark_prefers_qwen35(self):
        report = json.loads(benchmark_models())
        self.assertEqual(report["preferred"], "qwen3.5")


if __name__ == "__main__":
    unittest.main()
