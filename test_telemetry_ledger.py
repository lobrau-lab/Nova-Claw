"""Gate 0-1 proof tests for core/telemetry_ledger.py (schema, secret redaction, WAL ledger, provenance, analytics)."""
from __future__ import annotations

import json
import os
import re
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from unittest import mock

from core.telemetry_ledger import TelemetryEmitter, TelemetryEvent, TelemetryLedger, redact_secrets


class TestTelemetryLedgerGates(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.db_path = Path(self.tmp.name) / "events.db"
        self.ledger = TelemetryLedger(db_path=self.db_path, capture_content=False)

    def tearDown(self) -> None:
        self.ledger.close()
        self.tmp.cleanup()

    def test_gate0_schema_validation_and_secret_redaction_and_metadata_only_default(self) -> None:
        self.assertNotIn("sk-1234567890abcdef1234", redact_secrets("key=sk-1234567890abcdef1234"))
        self.assertNotIn("hf_secretvalue1234567890", redact_secrets("token hf_secretvalue1234567890"))

        with self.assertRaises(ValueError):
            TelemetryEvent(event_type="invalid.type", operation="op").validate()

        ev = TelemetryEvent(
            event_type="inference.response",
            operation="chat_completion",
            model="EVR-LUNI",
            provider="evr_universe",
            input_tokens=120,
            output_tokens=45,
            latency_ms=850.5,
            metadata={
                "api_key": "super-secret-key-999",
                "note": "Bearer eyJhbGciOiJIUzI1NiJ9.payload",
                "prompt_content": "private user text",
                "response_content": "private assistant text",
            },
        )
        saved = self.ledger.append(ev)
        self.assertEqual(saved["metadata"]["api_key"], "[REDACTED_SECRET]")
        self.assertIn("[REDACTED_SECRET]", saved["metadata"]["note"])
        self.assertNotIn("prompt_content", saved["metadata"])
        self.assertNotIn("response_content", saved["metadata"])

    def test_gate1_provenance_reconstruction_and_behavior_analytics(self) -> None:
        emitter = TelemetryEmitter(ledger=self.ledger, session_id="sess_001", forward_to_evrd=False)
        task_id, trace_id = emitter.start_task("task_042")
        self.assertRegex(trace_id, r"^[0-9a-f]{32}$")

        emitter.emit("agent.decision", "route_prompt", metadata={"source": "llm"})
        emitter.emit(
            "inference.response",
            "chat_completion",
            model="EVR-LUNI",
            provider="evr_universe",
            input_tokens=1000,
            output_tokens=250,
            latency_ms=1200.0,
        )
        emitter.emit("tool.invoked", "save_note", tool_name="save_note")
        emitter.emit("tool.invoked", "save_note", tool_name="save_note")  # retry
        emitter.emit("filesystem.write", "save_note", tool_name="save_note", latency_ms=4.2)
        emitter.emit("agent.approval.requested", "terminal_command", tool_name="terminal_command")
        emitter.emit("security.policy_denied", "filesystem_write", status="denied", tool_name="write_file")

        prov = self.ledger.reconstruct_provenance(task_id)
        self.assertEqual(prov["event_count"], 7)
        self.assertEqual(prov["trace_ids"], [trace_id])
        self.assertEqual(prov["models_used"], ["EVR-LUNI"])
        self.assertEqual(prov["total_input_tokens"], 1000)
        self.assertEqual(prov["total_output_tokens"], 250)
        self.assertEqual(prov["error_count"], 1)

        analytics = self.ledger.compute_behavior_analytics(session_id="sess_001")
        self.assertEqual(analytics["inference_events"], 1)
        self.assertEqual(analytics["tool_invocations"], 2)
        self.assertEqual(analytics["retry_count"], 1)
        self.assertEqual(analytics["approval_requests"], 1)
        self.assertEqual(analytics["security_denials"], 1)
        self.assertEqual(analytics["reasoning_to_action_ratio"], 0.5)
        self.assertEqual(analytics["top_tools"][0], ("save_note", 2))

    def test_gate3_assistant_emits_correlated_decision_and_filesystem_events(self) -> None:
        from voice.assistant import NovaVoiceAssistant

        assistant = NovaVoiceAssistant.__new__(NovaVoiceAssistant)
        assistant.history = []
        assistant.last_stats = {}
        assistant.telemetry_emitter = TelemetryEmitter(ledger=self.ledger, session_id="sess_gate3", forward_to_evrd=False)
        assistant.session_logger = None

        reply = assistant.process_command("show my settings", voice_output=False)
        self.assertIn("Nova-Claw Settings", reply)

        events = self.ledger.query(session_id="sess_gate3")
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0]["event_type"], "agent.decision")
        self.assertEqual(events[0]["metadata"]["source"], "nl_settings_show_local")

    def test_gate4_evrd_forwarding_32hex_trace_outcome_and_score(self) -> None:
        received = []

        class _Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                length = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(length).decode("utf-8"))
                received.append((self.path, self.headers.get("Authorization"), body))
                self.send_response(201)
                self.end_headers()

            def log_message(self, fmt, *args):
                return

        srv = HTTPServer(("127.0.0.1", 0), _Handler)
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        try:
            url = f"http://127.0.0.1:{srv.server_port}"
            with mock.patch.dict(os.environ, {"EVR_AUTH_TOKEN": "test-bearer-tok"}):
                emitter = TelemetryEmitter(ledger=self.ledger, evrd_url=url, forward_to_evrd=True)
                task_id, trace_id = emitter.start_task("task_e2e")
                self.assertRegex(trace_id, r"^[0-9a-f]{32}$")
                emitter.emit(
                    "tool.completed",
                    "edit_file",
                    tool_name="edit_file",
                    metadata={"tool_class": "mutating", "verifier_role": False, "artifact_refs": ["a.py"], "success": True},
                )
                emitter.submit_outcome(success=True, authorized=True, verified=True)
                emitter.submit_score(model="evr-qwen:3-coder", accurate=True, honesty_delta=1, reason="verified pass")
                emitter.flush(timeout=2.0)
        finally:
            srv.shutdown()
            srv.server_close()

        paths = [p for p, _, _ in received]
        self.assertEqual(paths, ["/v1/telemetry/events", "/v1/telemetry/outcomes", "/v1/telemetry/scores"])
        for _, auth, payload in received:
            self.assertEqual(auth, "Bearer test-bearer-tok")
            self.assertEqual(payload["trace_id"], trace_id)
            self.assertEqual(payload["task_id"], task_id)
        self.assertEqual(received[1][2]["verified"], True)
        self.assertEqual(received[2][2]["honesty_delta"], 1)


if __name__ == "__main__":
    unittest.main()
