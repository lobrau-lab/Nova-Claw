import io
import os
import unittest
from types import SimpleNamespace
from contextlib import redirect_stdout
from unittest.mock import Mock, patch

import nova
from core.harness import auto_tune_environment, get_harness_profile
from core.a2a_protocol import build_agent_card, format_user_to_agent_message, format_agent_to_user_response
from core.hud import (
    _iter_keys,
    apply_key,
    collect_telemetry,
    display_width,
    handle_hud_command,
    render_hud_snapshot,
    repaint_sequence,
)


class NovaCliTests(unittest.TestCase):
    def test_continue_command_resumes_task_without_voice(self):
        assistant = SimpleNamespace(resume_task=Mock(return_value="resumed job-test"))
        with patch("nova.NovaVoiceAssistant", return_value=assistant), \
                patch("sys.argv", ["nova", "continue", "job-test", "--no-voice"]), \
                redirect_stdout(io.StringIO()):
            nova.main()

        assistant.resume_task.assert_called_once_with("job-test", voice_output=False)

    def test_discard_task_command_removes_paused_task(self):
        store = SimpleNamespace(delete_agent_task=Mock(return_value=True))
        with patch("nova.JobStore", return_value=store), \
                patch("sys.argv", ["nova", "discard-task", "job-test"]), \
                redirect_stdout(io.StringIO()):
            nova.main()

        store.delete_agent_task.assert_called_once_with("job-test")

    def test_auto_tune_supports_gemma_qwen_deepseek_and_gpt_oss(self):
        for name, expected in [
            ("gemma-4-31b", "gemma"),
            ("Qwen3.5-35B-A3B-4bit", "qwen"),
            ("DeepSeek-R1-Distill-Qwen-32B", "deepseek"),
            ("get-oss-20b", "gpt-oss"),
            ("mlx-community/gpt-oss-20b-4bit", "gpt-oss"),
        ]:
            prof = get_harness_profile(name)
            self.assertEqual(prof.family, expected)
            tuned = auto_tune_environment(name, persist=False)
            self.assertEqual(tuned["family"], expected)

    def test_model_catalog_preconfigures_architecture_variants(self):
        from core.model_manager import resolve_model_choice

        for choice, expected in (("qwen2.5", ("qwen", "qwen2.5")), ("qwen3.5", ("qwen", "qwen3.5")),
                                 ("gemma3", ("gemma", "gemma3")), ("gemma4", ("gemma", "gemma4")),
                                 ("gpt-oss:20b", "gpt-oss")):
            resolved = resolve_model_choice(choice)
            if isinstance(expected, tuple):
                self.assertEqual((resolved["family"], resolved["variant"]), expected)
            else:
                self.assertEqual(resolved["family"], expected)
            self.assertTrue(resolved["repo_id"])

    def test_hud_snapshot_preserves_input_buffer(self):
        frame = render_hud_snapshot(input_buffer="claw typing test", last_response="Active")
        self.assertIn("claw typing test", frame)
        self.assertIn("NOVA-CLAW", frame)

    def test_hud_frame_columns_align_at_any_width(self):
        for columns in ("60", "100", "160"):
            with patch.dict(os.environ, {"COLUMNS": columns, "LINES": "40"}):
                frame = render_hud_snapshot(input_buffer="typing", last_response="one\ntwo")
            widths = {display_width(line) for line in frame.splitlines()}
            self.assertEqual(len(widths), 1, f"ragged frame at COLUMNS={columns}: {widths}")

    def test_hud_frame_fits_short_terminal(self):
        with patch.dict(os.environ, {"COLUMNS": "100", "LINES": "24"}):
            frame = render_hud_snapshot(last_response="\n".join(f"line {i}" for i in range(40)))
        self.assertLessEqual(len(frame.splitlines()), 24)

    def test_hud_wide_glyph_counts_as_two_cells(self):
        self.assertEqual(display_width("🐺x"), 3)

    def test_hud_caret_is_rendered_at_cursor(self):
        frame = render_hud_snapshot(input_buffer="abc", cursor=1)
        self.assertIn("\033[7mb\033[0m", frame)

    def test_hud_line_editor_keys(self):
        buffer, cursor = [], 0
        for key in "helo":
            buffer, cursor, _ = apply_key(buffer, cursor, key)
        buffer, cursor, _ = apply_key(buffer, cursor, "\x1b[D")
        buffer, cursor, _ = apply_key(buffer, cursor, "l")
        self.assertEqual(("".join(buffer), cursor), ("hello", 4))

        buffer, cursor, _ = apply_key(buffer, cursor, "\x1b[H")
        self.assertEqual(cursor, 0)
        buffer, cursor, _ = apply_key(buffer, cursor, "\x1b[3~")
        self.assertEqual(("".join(buffer), cursor), ("ello", 0))

        buffer, cursor, _ = apply_key(buffer, cursor, "\x1b[F")
        buffer, cursor, _ = apply_key(buffer, cursor, "\x7f")
        self.assertEqual(("".join(buffer), cursor), ("ell", 3))

        buffer, cursor, _ = apply_key(list("two words "), 10, "\x17")
        self.assertEqual(("".join(buffer), cursor), ("two ", 4))
        buffer, cursor, _ = apply_key(list("abc"), 3, "\x15")
        self.assertEqual(("".join(buffer), cursor), ("", 0))

        self.assertEqual(apply_key([], 0, "\r")[2], "submit")
        self.assertEqual(apply_key([], 0, "\x03")[2], "exit")
        self.assertEqual(apply_key([], 0, "\x0c")[2], "repaint")

    def test_hud_key_splitter_keeps_escape_sequences_whole(self):
        self.assertEqual(list(_iter_keys(b"ab\x1b[Dc")), ["a", "b", "\x1b[D", "c"])
        self.assertEqual(list(_iter_keys("é".encode() + b"\x1b[3~")), ["é", "\x1b[3~"])

    def test_hud_typing_repaints_only_the_prompt_row(self):
        size = (100, 40)
        telemetry = collect_telemetry(1)
        first = render_hud_snapshot("", "Active", cursor=0, telemetry=telemetry)
        second = render_hud_snapshot("ab", "Active", cursor=2, telemetry=telemetry)

        full = repaint_sequence(first, [], size, None)
        self.assertTrue(full.startswith("\033[H"))

        prompt_row = len(first.splitlines()) - 1
        partial = repaint_sequence(second, first.splitlines(), size, size)
        self.assertTrue(partial.startswith(f"\033[{prompt_row};1H\033[2K"))
        self.assertNotIn("\033[H", partial)
        self.assertIn("ab", partial)

        self.assertIsNone(repaint_sequence(second, second.splitlines(), size, size))

        changed = render_hud_snapshot("ab", "Different response", cursor=2, telemetry=telemetry)
        self.assertTrue(repaint_sequence(changed, second.splitlines(), size, size).startswith("\033[H"))

        resized = repaint_sequence(second, first.splitlines(), (90, 30), size)
        self.assertTrue(resized.startswith("\033[H"))

    def test_hud_uses_supplied_telemetry_without_probing(self):
        telemetry = {
            "metrics": {"used_ram_mb": 10.0, "total_ram_mb": 100.0},
            "health": {"disk_free_gb": 7.0},
            "profile": SimpleNamespace(family="qwen", temperature=0.2),
            "active_jobs": 42,
            "supervisor": {"state": "AVAILABLE", "mode": "GPU"},
        }
        with patch.dict(os.environ, {"COLUMNS": "110", "LINES": "40"}), \
                patch("core.hud.get_system_metrics", side_effect=AssertionError("probed per keystroke")):
            frame = render_hud_snapshot("typed", telemetry=telemetry)
        self.assertIn("42 active job(s)", frame)
        self.assertIn("AVAILABLE/GPU", frame)
        self.assertIn("7.0 GB", frame)

    def test_hud_history_keys_and_slash_commands(self):
        self.assertEqual(apply_key([], 0, "\x1b[A")[2], "history_prev")
        self.assertEqual(apply_key([], 0, "\x1b[B")[2], "history_next")

        fake_store = SimpleNamespace(
            get_active_jobs=Mock(return_value=[]),
            list_jobs=Mock(return_value=[{"job_id": "job-1", "status": "COMPLETE", "resource_class": "general", "command": "echo ok"}]),
        )
        fake_agent = SimpleNamespace(
            reset_history=Mock(),
            residency=SimpleNamespace(model_name="qwen3.5", backend="embedded"),
            governor=SimpleNamespace(store=fake_store),
            static_router=SimpleNamespace(tokens_saved_total=120),
        )
        telemetry = {
            "metrics": {"used_ram_mb": 100.0, "total_ram_mb": 32768.0, "swap_used_mb": 0.0},
            "health": {"disk_free_gb": 500.0},
            "profile": SimpleNamespace(family="qwen", temperature=0.2),
            "active_jobs": 0,
            "supervisor": {"state": "AVAILABLE", "mode": "GPU"},
        }

        self.assertEqual(handle_hud_command(fake_agent, "/exit")[0], True)
        self.assertIn("HUD commands:", handle_hud_command(fake_agent, "/help")[1])
        self.assertIn("cleared", handle_hud_command(fake_agent, "/clear")[1].lower())
        fake_agent.reset_history.assert_called_once()
        self.assertIn("Lease=AVAILABLE", handle_hud_command(fake_agent, "/status", telemetry=telemetry)[1])
        self.assertIn("job-1", handle_hud_command(fake_agent, "/jobs")[1])
        self.assertIn("qwen3.5", handle_hud_command(fake_agent, "/model list")[1])
        self.assertEqual(handle_hud_command(fake_agent, "/note")[1], "Usage: /note <text>")
        with patch("core.static_router.save_note_to_desktop", return_value="/tmp/note.md") as save_mock:
            done, msg = handle_hud_command(fake_agent, "/note hello hud")
            self.assertFalse(done)
            self.assertIn("/tmp/note.md", msg)
            save_mock.assert_called_once()
        self.assertEqual(handle_hud_command(fake_agent, "normal prompt"), (False, None))

    def test_a2a_protocol_envelopes_follow_spec(self):
        card = build_agent_card([{"function": {"name": "save_note", "description": "Save note"}}])
        self.assertEqual(card["protocolVersion"], "0.2.5")
        u2a = format_user_to_agent_message("Check status", context_memories=["mem1"])
        self.assertEqual(u2a["role"], "user")
        self.assertEqual(u2a["parts"][0]["type"], "text")
        a2u = format_agent_to_user_response("job-1", "Done", job_status="COMPLETE")
        self.assertEqual(a2u["status"]["state"], "completed")


if __name__ == "__main__":
    unittest.main()
