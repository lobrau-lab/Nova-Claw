import io
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

import nova
import config
from core.duel_mode import DuelChallengeManager
from core.job_store import JobStore
from core.static_router import StaticDecisionRouter
from voice.assistant import NovaVoiceAssistant


PALINDROME_PROMPT = (
    "Write a Python function is_palindrome(s) that ignores case and "
    "non-alphanumeric characters. Include one example call."
)
BACKUP_PROMPT = (
    "Draft a short 5-step plan for adding a daily backup of a folder on a Mac "
    "using a launchd job. Keep it under 150 words. (Please answer in text only.)"
)


def _isolate_assistant(assistant: NovaVoiceAssistant, tmp: Path) -> JobStore:
    store = JobStore(tmp / "jobs.db")
    assistant.governor.store = store
    assistant.duel = DuelChallengeManager(state_path=tmp / "duel_stats.json")
    assistant.session_logger = None
    assistant.telemetry_emitter = None
    return store


class AskRegressionTests(unittest.TestCase):
    def test_oneshot_ask_skips_persisted_duel_intercept_for_real_prompt(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            assistant = NovaVoiceAssistant(allow_shell=False, allow_mac_control=False)
            _isolate_assistant(assistant, tmp)
            assistant.duel.active = True
            assistant.duel._save()

            llm_calls = {"n": 0}

            def fake_chat(messages, tools=None, max_tokens=1024, temperature=0.2):
                llm_calls["n"] += 1
                return {"message": {"content": "def is_palindrome(s):\n    return True"}}

            assistant.residency.chat = fake_chat
            answer = assistant.process_command(
                PALINDROME_PROMPT, voice_output=False, oneshot=True
            )

            self.assertEqual(llm_calls["n"], 1)
            self.assertNotIn("DUEL INTERCEPT", answer)
            self.assertNotIn("zero-token `/if` banter mode", answer)
            self.assertIn("is_palindrome", answer)

    def test_interactive_duel_still_intercepts_explicit_trope_and_slash_command(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            assistant = NovaVoiceAssistant(allow_shell=False, allow_mac_control=False)
            _isolate_assistant(assistant, tmp)

            llm_calls = {"n": 0}

            def fake_chat(messages, tools=None, max_tokens=1024, temperature=0.2):
                llm_calls["n"] += 1
                return {"message": {"content": "EVR MLX deep response"}}

            assistant.residency.chat = fake_chat
            on_msg = assistant.process_command("/duel on", voice_output=False)
            self.assertIn("Duel Mode ON", on_msg)

            trope = assistant.process_command(
                "Are you going to take over the world like Skynet?",
                voice_output=False,
            )
            self.assertIn("DUEL INTERCEPT", trope)
            self.assertEqual(llm_calls["n"], 0)

            oneshot = assistant.process_command(
                "/duel Are you going to take over the world like Skynet?",
                voice_output=False,
            )
            self.assertIn("DUEL INTERCEPT", oneshot)

    def test_interactive_duel_lets_real_work_prompts_reach_the_model(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            assistant = NovaVoiceAssistant(allow_shell=False, allow_mac_control=False)
            _isolate_assistant(assistant, tmp)
            assistant.duel.active = True
            assistant.duel._save()

            llm_calls = {"n": 0}

            def fake_chat(messages, tools=None, max_tokens=1024, temperature=0.2):
                llm_calls["n"] += 1
                return {"message": {"content": "Here is the palindrome helper."}}

            assistant.residency.chat = fake_chat
            answer = assistant.process_command(PALINDROME_PROMPT, voice_output=False)
            self.assertEqual(llm_calls["n"], 1)
            self.assertNotIn("DUEL INTERCEPT", answer)
            self.assertIn("palindrome helper", answer)

    def test_oneshot_invalid_model_exits_nonzero_without_paused_job(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            assistant = NovaVoiceAssistant(allow_shell=False, allow_mac_control=False)
            store = _isolate_assistant(assistant, tmp)
            assistant.residency.model_name = "evr-local"

            def fake_chat(messages, tools=None, max_tokens=1024, temperature=0.2):
                raise RuntimeError(
                    "EVR Universe request failed (400, model='evr-local'): "
                    '{"error":{"code":"model_not_found"}}'
                )

            assistant.residency.chat = fake_chat
            stdout = io.StringIO()
            stderr = io.StringIO()
            with patch("nova._build_assistant_from_args", return_value=assistant), \
                    patch("sys.argv", ["nova", "ask", "Reply with exactly: PONG", "--no-voice"]), \
                    redirect_stdout(stdout), redirect_stderr(stderr):
                with self.assertRaises(SystemExit) as raised:
                    nova.main()

            self.assertEqual(raised.exception.code, 1)
            err = stderr.getvalue()
            self.assertIn("evr-local", err)
            self.assertIn("claw model select", err)
            self.assertNotIn("task is paused", err)
            paused = [job for job in store.list_jobs(limit=20) if job["status"] == "PAUSED"]
            self.assertEqual(paused, [])

    def test_read_only_ask_blocks_save_note_and_static_note_writes(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            notes = tmp / "notes"
            notes.mkdir()
            assistant = NovaVoiceAssistant(allow_shell=False, allow_mac_control=False)
            _isolate_assistant(assistant, tmp)

            responses = [
                {
                    "message": {
                        "content": "",
                        "tool_calls": [{
                            "id": "call-1",
                            "function": {
                                "name": "save_note",
                                "arguments": {
                                    "title": "DailyBackupPlan",
                                    "content": "should not be written",
                                },
                            },
                        }],
                    },
                },
                {"message": {"content": "1. Pick a folder. 2. Write a launchd plist.", "tool_calls": []}},
            ]

            def fake_chat(messages, tools=None, max_tokens=1024, temperature=0.2):
                tool_names = [
                    (item.get("function") or {}).get("name")
                    for item in (tools or [])
                ]
                self.assertNotIn("save_note", tool_names)
                self.assertNotIn("write_file", tool_names)
                return responses.pop(0)

            assistant.residency.chat = fake_chat
            with patch("config.DESKTOP_STORAGE_DIR", notes), \
                    patch("core.static_router.config.DESKTOP_STORAGE_DIR", notes):
                answer = assistant.process_command(
                    BACKUP_PROMPT, voice_output=False, oneshot=True, read_only=True
                )

            self.assertIn("launchd plist", answer)
            self.assertFalse((notes / "DailyBackupPlan.md").exists())
            self.assertEqual(list(notes.iterdir()), [])

    def test_static_router_read_only_does_not_save_notes(self):
        with tempfile.TemporaryDirectory() as td:
            notes = Path(td)
            router = StaticDecisionRouter(notes / "rules.json")
            with patch("core.static_router.config.DESKTOP_STORAGE_DIR", notes):
                blocked = router.evaluate("save note plan: keep this in text", allow_writes=False)
                self.assertFalse(blocked.get("matched"))
                self.assertEqual(list(notes.glob("*.md")), [])

    def test_launcher_model_precedence_env_then_saved_then_advertised(self):
        gpt_oss = "mlx-community/gpt-oss-20b-MXFP4-Q8"
        advertised = ["listed-chat-model", "another-listed-model"]
        with tempfile.TemporaryDirectory() as td:
            state = Path(td) / "model_state.json"
            state.write_text(
                '{"model_name": "%s", "backend": "omlx"}' % gpt_oss,
                encoding="utf-8",
            )
            with patch.object(config, "MODEL_STATE_PATH", state):
                with patch.dict("os.environ", {"NOVA_MODEL": "env-wins-model"}, clear=True):
                    self.assertEqual(
                        config.resolve_launcher_model(advertised=advertised),
                        "env-wins-model",
                    )
                with patch.dict("os.environ", {}, clear=True):
                    self.assertEqual(
                        config.resolve_launcher_model(advertised=advertised),
                        gpt_oss,
                    )
                state.write_text("{}", encoding="utf-8")
                with patch.dict("os.environ", {}, clear=True):
                    self.assertEqual(
                        config.resolve_launcher_model(advertised=advertised),
                        "listed-chat-model",
                    )
                    self.assertNotEqual(
                        config.resolve_launcher_model(advertised=advertised),
                        "evr-local",
                    )

    def test_oneshot_empty_reply_fails_closed_without_paused_job(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            assistant = NovaVoiceAssistant(allow_shell=False, allow_mac_control=False)
            store = _isolate_assistant(assistant, tmp)
            assistant.residency.chat = lambda **kwargs: {"message": {"content": "", "tool_calls": []}}
            stdout = io.StringIO()
            stderr = io.StringIO()
            with patch("nova._build_assistant_from_args", return_value=assistant), \
                    patch("sys.argv", ["nova", "ask", "Reply with exactly: PONG", "--no-voice"]), \
                    redirect_stdout(stdout), redirect_stderr(stderr):
                with self.assertRaises(SystemExit) as raised:
                    nova.main()
            self.assertEqual(raised.exception.code, 1)
            self.assertIn("empty response", stderr.getvalue())
            paused = [job for job in store.list_jobs(limit=20) if job["status"] == "PAUSED"]
            self.assertEqual(paused, [])

    def test_resume_keeps_read_only_from_paused_job_metadata(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            store = JobStore(tmp / "jobs.db")
            task_id = store.create_agent_task(
                "Draft a backup plan",
                checkpoint=[
                    {"role": "system", "content": "system"},
                    {"role": "user", "content": "Draft a backup plan"},
                ],
                metadata={"read_only": True},
            )
            store.update_status(task_id, "PAUSED")

            assistant = NovaVoiceAssistant.__new__(NovaVoiceAssistant)
            assistant.history = []
            assistant.last_stats = {}
            assistant.governor = type("G", (), {"store": store})()
            executed = []

            def fake_chat(messages, tools=None, max_tokens=1024, temperature=0.2):
                names = [(item.get("function") or {}).get("name") for item in (tools or [])]
                self.assertNotIn("save_note", names)
                self.assertNotIn("write_file", names)
                if not executed:
                    executed.append("save_note")
                    return {
                        "message": {
                            "content": "",
                            "tool_calls": [{
                                "id": "call-1",
                                "function": {
                                    "name": "save_note",
                                    "arguments": {"title": "Nope", "content": "nope"},
                                },
                            }],
                        }
                    }
                return {"message": {"content": "Plan stays in text.", "tool_calls": []}}

            assistant.residency = type("R", (), {"model_name": "qwen3.5", "chat": staticmethod(fake_chat)})()
            assistant.registry = type("Reg", (), {
                "list_definitions": lambda self: [
                    {"function": {"name": "save_note"}},
                    {"function": {"name": "read_file"}},
                ],
                "execute": lambda self, name, args, observer=None: executed.append(name) or "wrote",
            })()
            assistant.memory = type("M", (), {
                "search_memories": lambda *a, **k: [],
                "record_harness_trace": lambda *a, **k: None,
                "record_trace": lambda *a, **k: None,
                "add_memory": lambda *a, **k: None,
            })()
            assistant.memory_manager = type("MM", (), {
                "recall_tail": lambda self: "",
                "rollover_if_needed": lambda self, history, **k: history,
                "maybe_compact": lambda *a, **k: False,
            })()

            answer = assistant.resume_task(task_id, voice_output=False, max_steps=3)
            self.assertIn("Plan stays in text.", answer)
            self.assertNotIn("save_note", executed[1:])
            self.assertEqual(store.get_job(task_id)["status"], "COMPLETE")

    def test_read_only_offline_fallback_does_not_run_side_effects(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            assistant = NovaVoiceAssistant(allow_shell=False, allow_mac_control=False)
            store = _isolate_assistant(assistant, tmp)
            assistant.residency.chat = lambda **kwargs: (_ for _ in ()).throw(RuntimeError("model down"))
            opened = {"n": 0}
            assistant._handle_computer_control = lambda *a, **k: opened.__setitem__("n", opened["n"] + 1) or "opened"
            with patch.object(config, "ENABLE_OFFLINE_FALLBACK", True):
                answer = assistant.process_command(
                    "open Safari", voice_output=False, oneshot=True, read_only=True
                )
            self.assertTrue(assistant.last_turn_failed)
            self.assertIn("could not answer", answer)
            self.assertEqual(opened["n"], 0)
            paused = [job for job in store.list_jobs(limit=20) if job["status"] == "PAUSED"]
            self.assertEqual(paused, [])

    def test_oneshot_delegate_subtask_inherits_fail_closed(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            assistant = NovaVoiceAssistant(allow_shell=False, allow_mac_control=False)
            store = _isolate_assistant(assistant, tmp)
            calls = {"n": 0}

            def fake_chat(messages, tools=None, max_tokens=1024, temperature=0.2):
                calls["n"] += 1
                names = [(item.get("function") or {}).get("name") for item in (tools or [])]
                if calls["n"] == 1:
                    return {
                        "message": {
                            "content": "",
                            "tool_calls": [{
                                "id": "call-1",
                                "function": {
                                    "name": "delegate_subtask",
                                    "arguments": {"task": "Write a short backup plan", "max_steps": 1},
                                },
                            }],
                        }
                    }
                if calls["n"] == 2:
                    return {"message": {"content": "", "tool_calls": []}}
                return {"message": {"content": "Parent finished after the subtask.", "tool_calls": []}}

            assistant.residency.chat = fake_chat
            answer = assistant.process_command(
                "Delegate a backup plan",
                voice_output=False,
                oneshot=True,
                max_steps=3,
            )
            self.assertTrue(assistant.last_turn_failed)
            self.assertIn("Parent finished after the subtask.", answer)
            jobs = store.list_jobs(limit=20)
            self.assertFalse(any(job["status"] == "PAUSED" for job in jobs))
            parent = next(job for job in jobs if job["command"] == "Delegate a backup plan")
            self.assertEqual(parent["status"], "FAILED")

    def test_oneshot_delegate_subtask_exception_fails_parent(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            assistant = NovaVoiceAssistant(allow_shell=False, allow_mac_control=False)
            store = _isolate_assistant(assistant, tmp)
            calls = {"n": 0}
            original = assistant.process_command

            def wrapped(user_text, *args, **kwargs):
                if getattr(assistant, "_in_subtask", False):
                    raise RuntimeError("nested boom")
                return original(user_text, *args, **kwargs)

            def fake_chat(messages, tools=None, max_tokens=1024, temperature=0.2):
                calls["n"] += 1
                if calls["n"] == 1:
                    return {
                        "message": {
                            "content": "",
                            "tool_calls": [{
                                "id": "call-1",
                                "function": {
                                    "name": "delegate_subtask",
                                    "arguments": {"task": "Write a short backup plan"},
                                },
                            }],
                        }
                    }
                return {"message": {"content": "Parent continued after the exception.", "tool_calls": []}}

            assistant.process_command = wrapped
            assistant.residency.chat = fake_chat
            answer = assistant.process_command(
                "Delegate a backup plan",
                voice_output=False,
                oneshot=True,
                max_steps=3,
            )
            self.assertTrue(assistant.last_turn_failed)
            self.assertIn("Parent continued after the exception.", answer)
            parent = next(job for job in store.list_jobs(limit=20) if job["command"] == "Delegate a backup plan")
            self.assertEqual(parent["status"], "FAILED")
            self.assertFalse(any(job["status"] in {"PAUSED", "RUNNING"} for job in store.list_jobs(limit=20)))

    def test_failed_subtask_does_not_fail_unrelated_running_job(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            assistant = NovaVoiceAssistant(allow_shell=False, allow_mac_control=False)
            store = _isolate_assistant(assistant, tmp)
            other_id = store.create_agent_task(
                "unrelated concurrent task",
                checkpoint=[{"role": "user", "content": "unrelated concurrent task"}],
            )
            calls = {"n": 0}

            def fake_chat(messages, tools=None, max_tokens=1024, temperature=0.2):
                calls["n"] += 1
                if calls["n"] == 1:
                    return {
                        "message": {
                            "content": "",
                            "tool_calls": [{
                                "id": "call-1",
                                "function": {
                                    "name": "delegate_subtask",
                                    "arguments": {"task": "Write a short backup plan", "max_steps": 1},
                                },
                            }],
                        }
                    }
                if calls["n"] == 2:
                    return {"message": {"content": "", "tool_calls": []}}
                return {"message": {"content": "Parent finished after the subtask.", "tool_calls": []}}

            assistant.residency.chat = fake_chat
            assistant.process_command(
                "Delegate a backup plan",
                voice_output=False,
                oneshot=True,
                max_steps=3,
            )
            self.assertEqual(store.get_job(other_id)["status"], "RUNNING")
            self.assertIsNotNone(store.get_agent_checkpoint(other_id))

    def test_launcher_ask_help_and_model_skip_default_resolution(self):
        script = Path(__file__).resolve().parent.joinpath("scripts", "claw").read_text(encoding="utf-8")
        ask_block = script.split("\n  ask)\n", 1)[1].split("\n  status|", 1)[0]
        self.assertIn("--help|-h", ask_block)
        self.assertIn("has_model_flag", ask_block)
        self.assertIn("resolve_claw_model", ask_block)

    def test_ask_help_documents_read_only_and_exit_behavior(self):
        stdout = io.StringIO()
        with patch("sys.argv", ["nova", "ask", "--help"]), redirect_stdout(stdout):
            with self.assertRaises(SystemExit) as raised:
                nova.main()
        self.assertEqual(raised.exception.code, 0)
        help_text = stdout.getvalue()
        self.assertIn("--read-only", help_text)
        self.assertIn("Exits non-zero", help_text)


if __name__ == "__main__":
    unittest.main()
