#!/usr/bin/env python3
"""Unit tests for backend hardening fixes:
1. _handle_terminal_command picks first existing approved workspace root.
2. BLOCKED / FAILED / TIMEOUT / CANCELED tool outputs record success=False & is_error=True.
3. _summarize_memory strips single and nested ```markdown``` fences.
"""

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import config
from core.cognitive import ObservationProcessor
from skills.registry import Skill, SkillRegistry, is_tool_result_success
from voice.assistant import NovaVoiceAssistant


class TestBackendHardening(unittest.TestCase):
    def test_terminal_command_skips_missing_workspace_root(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            missing_root = Path(tmpdir) / "does_not_exist"
            existing_root = Path(tmpdir) / "real_workspace"
            existing_root.mkdir()

            captured = {}

            class _FakeRes:
                status = "COMPLETE"
                exit_code = 0
                stdout = "ok"
                stderr = ""
                failure_class = None

                def success(self):
                    return True

            class _FakeGovernor:
                def run(self, command, working_directory=None, timeout=None, cancel_event=None):
                    captured["working_directory"] = working_directory
                    return _FakeRes()

            assistant = NovaVoiceAssistant.__new__(NovaVoiceAssistant)
            assistant.governor = _FakeGovernor()
            assistant._check_perm = lambda cap, path=None: None
            assistant._emit_telemetry = lambda *a, **kw: None
            assistant._run_with_arbiter_gate = lambda name, etype, payload, fn, **kw: fn()

            with patch.object(config, "WORKSPACE_ROOTS", [missing_root, existing_root]), \
                 patch("voice.assistant.is_path_in_approved_workspace", return_value=False):
                out = assistant._handle_terminal_command("echo ok")

            self.assertEqual(out, "ok")
            self.assertEqual(captured["working_directory"], str(existing_root))

    def test_tool_result_success_and_observation_error_detection(self):
        failures = [
            "Error: Tool 'shell' not found.",
            "[Status: BLOCKED, Exit: 1]\nWORKSPACE_VIOLATION: outside approved roots",
            "[Status: FAILED, Exit: 2]\nsyntax error",
            "[Status: TIMEOUT, Exit: 124]\ntimed out",
            "[Status: CANCELED, Exit: 130]\ncanceled",
        ]
        for text in failures:
            self.assertFalse(is_tool_result_success(text), msg=f"Expected failure for {text!r}")
            obs = ObservationProcessor().process(text, source="tool:run_terminal_command")
            self.assertTrue(obs.is_error, msg=f"Expected Observation.is_error=True for {text!r}")

        for ok_text in ("ok", "[Command completed with no output]", '{"status": "ok"}'):
            self.assertTrue(is_tool_result_success(ok_text))
            obs = ObservationProcessor().process(ok_text, source="tool:run_terminal_command")
            self.assertFalse(obs.is_error)

    def test_skill_registry_observer_marks_blocked_as_unsuccessful(self):
        reg = SkillRegistry.__new__(SkillRegistry)
        reg._skills = {}
        reg.register(
            Skill(
                name="fake_cmd",
                description="test",
                parameters={"type": "object", "properties": {}},
                handler=lambda: "[Status: BLOCKED, Exit: 1]\nWORKSPACE_VIOLATION",
            )
        )
        events = []
        reg.execute("fake_cmd", {}, observer=events.append)
        self.assertEqual(len(events), 1)
        self.assertTrue(events[0]["valid"])
        self.assertFalse(events[0]["success"])

    def test_summarize_memory_strips_single_and_nested_markdown_fences(self):
        nested = (
            "```markdown\n"
            "```markdown\n"
            "# Nova-Claw Long-Term Memory\n\n"
            "- Keep EVR default on `evr-qwen:3.5`\n"
            "```\n"
            "```"
        )
        self.assertEqual(
            NovaVoiceAssistant._strip_markdown_fences(nested),
            "# Nova-Claw Long-Term Memory\n\n- Keep EVR default on `evr-qwen:3.5`",
        )

        # Preserves genuine inner code block inside a wrapped markdown doc
        with_inner = (
            "```markdown\n"
            "# Notes\n\n"
            "```python\n"
            "print('hello')\n"
            "```\n"
            "```"
        )
        self.assertEqual(
            NovaVoiceAssistant._strip_markdown_fences(with_inner),
            "# Notes\n\n```python\nprint('hello')\n```",
        )

        # End-to-end _summarize_memory strips fence and instructs model not to wrap
        seen_messages = []

        class _FakeResidency:
            def chat(self, messages, tools, max_tokens, temperature):
                seen_messages.extend(messages)
                return {"message": {"content": nested}}

        assistant = NovaVoiceAssistant.__new__(NovaVoiceAssistant)
        assistant.residency = _FakeResidency()
        result = assistant._summarize_memory("raw memory")
        self.assertEqual(result, "# Nova-Claw Long-Term Memory\n\n- Keep EVR default on `evr-qwen:3.5`")
        self.assertIn("do NOT wrap", seen_messages[0]["content"])


if __name__ == "__main__":
    unittest.main()
