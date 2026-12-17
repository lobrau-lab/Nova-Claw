"""Regression tests for default approved workdir, BLOCKED telemetry status, and compactor fence stripping."""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest import mock

import config
from core.runner import ExecutionResult
from core.telemetry_ledger import TelemetryEmitter, TelemetryLedger
from memory.manager import MemoryManager
from voice.assistant import NovaVoiceAssistant


class TestBackendBugfixes(unittest.TestCase):
    def test_memory_compactor_strips_nested_markdown_fences_and_duplicate_headers(self) -> None:
        nested = (
            "```markdown\n"
            "# Nova-Claw Long-Term Memory\n\n"
            "_Compacted 2026-12-17 02:11:00; source retained in SQLite traces._\n\n"
            "```markdown\n"
            "# Nova-Claw Long-Term Memory\n\n"
            "_Compacted 2026-12-16 22:34:00; source retained in SQLite traces._\n\n"
            "- Tanner runs Apple M5 32GB Air.\n"
            "- Prefer EVR-LUNI and M5 ANE offload.\n"
            "```\n"
            "```"
        )
        cleaned = MemoryManager._clean_compacted_markdown(nested)
        self.assertNotIn("```", cleaned)
        self.assertNotIn("# Nova-Claw Long-Term Memory", cleaned)
        self.assertNotIn("_Compacted ", cleaned)
        self.assertIn("Tanner runs Apple M5 32GB Air.", cleaned)
        self.assertIn("Prefer EVR-LUNI and M5 ANE offload.", cleaned)

    def test_terminal_command_defaults_to_approved_workspace_when_cwd_is_home(self) -> None:
        assistant = NovaVoiceAssistant.__new__(NovaVoiceAssistant)
        assistant._check_perm = lambda *_a, **_kw: None
        assistant._run_with_arbiter_gate = lambda _name, _cap, _args, fn, **_kw: fn()

        with tempfile.TemporaryDirectory() as tmp:
            ledger = TelemetryLedger(db_path=Path(tmp) / "events.db")
            try:
                assistant.telemetry_emitter = TelemetryEmitter(ledger=ledger, session_id="sess_fix")
                captured = {}

                def fake_run(cmd, working_directory=None, timeout=None, cancel_event=None):
                    captured["workdir"] = working_directory
                    return ExecutionResult(
                        job_id="job-1",
                        status="BLOCKED",
                        exit_code=1,
                        stdout="",
                        stderr="blocked",
                        failure_class="WORKSPACE_VIOLATION",
                        duration=0.01,
                    )

                assistant.governor = mock.Mock(run=fake_run)
                with mock.patch("voice.assistant.Path.cwd", return_value=Path.home()):
                    out = assistant._handle_terminal_command("pwd")
                self.assertEqual(captured["workdir"], str(config.WORKSPACE_ROOTS[0]))
                self.assertIn("Status: BLOCKED", out)

                evs = ledger.query(session_id="sess_fix", event_type="terminal.command.completed")
                self.assertEqual(len(evs), 1)
                self.assertEqual(evs[0]["status"], "denied")
                self.assertEqual(evs[0]["metadata"]["job_status"], "BLOCKED")
            finally:
                ledger.close()


if __name__ == "__main__":
    unittest.main()
