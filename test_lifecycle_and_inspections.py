import tempfile
import time
import unittest
from pathlib import Path

from core.lifecycle import ManagedService
from core.shadow_router import compare_routes
from core.tool_contracts import ToolContext
from integrations.inspections import VrchatLogAdapter


class LifecycleAndInspectionTests(unittest.TestCase):
    def test_service_stops(self):
        service = ManagedService("test", lambda stop: stop.wait(2))
        service.start()
        self.assertTrue(service.status().running)
        self.assertTrue(service.stop(timeout=1))
        self.assertFalse(service.status().running)

    def test_log_adapter_is_root_confined(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            log = root / "output_log.txt"
            log.write_text("[Error] broken\nok\n", encoding="utf-8")
            adapter = VrchatLogAdapter()
            result = adapter.execute({"path": str(log)}, ToolContext("darwin", metadata={"allowed_roots": [str(root)]}))
            self.assertTrue(result.ok)
            self.assertEqual(result.value["matches"][0]["line"], 1)
            with self.assertRaises(PermissionError):
                adapter.execute({"path": str(log)}, ToolContext("darwin", metadata={"allowed_roots": []}))

    def test_shadow_router_redacts_prompt_and_reports_disagreement(self):
        result = compare_routes(
            "secret prompt",
            lambda _: {"matched": False, "response": ""},
            lambda _: {"matched": True, "rule_id": "candidate", "response": "ok"},
        )
        self.assertFalse(result["agreement"])
        self.assertNotIn("secret prompt", str(result))
        self.assertEqual(len(result["request_hash"]), 16)


if __name__ == "__main__":
    unittest.main()
