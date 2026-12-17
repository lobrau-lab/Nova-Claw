"""Phase 6 unit tests for Nova-Claw /umecp operator console client."""
from __future__ import annotations

import unittest
from unittest import mock

from core.umecp_client import UmecpClient


class TestUmecpClient(unittest.TestCase):
    def test_status_nodes_reconcile_and_offline_handling(self) -> None:
        client = UmecpClient(base_url="http://127.0.0.1:8080")
        sample_status = {
            "models": [{"model_id": "EVR-LUNI", "state": "RELEASED"}],
            "nodes": [{"node_id": "macos_m5_air", "health": "online", "role": "mlx_metal_ane_primary", "reserved_mb": 4096, "safe_ceiling_mb": 26752, "supported_formats": ["mlx", "mlmodelc"]}],
            "drift": [],
            "audit_log": [{"timestamp": "2026-12-17T03:40:00Z", "actor": "tanner", "action": "promote", "target": "EVR-LUNI", "outcome": "ok", "detail": "v1.0.0"}],
        }
        with mock.patch.object(client, "_request", return_value=sample_status):
            out = client.handle_command("")
            self.assertIn("UMECP — Model Engineering Control Plane", out)
            self.assertIn("EVR-LUNI", out)
            self.assertIn("0` drift", out)

            nodes_out = client.handle_command("nodes")
            self.assertIn("macos_m5_air", nodes_out)
            self.assertIn("mlmodelc", nodes_out)

            audit_out = client.handle_command("audit")
            self.assertIn("promote", audit_out)

        offline = UmecpClient(base_url="http://127.0.0.1:19999", timeout=0.05)
        self.assertIn("UMECP Offline", offline.handle_command(""))


if __name__ == "__main__":
    unittest.main()
