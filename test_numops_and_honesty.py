#!/usr/bin/env python3
"""Tests for EVR-NO client diagnostics (ITL, Honesty, Chain-Rule), 32-hex trace forwarding,
zero-tool honesty guards, and static leading system/tool prefix cache discipline."""

import json
import os
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from unittest import mock

from core.numops_client import EvrNumOpsClient
from core.telemetry_ledger import TelemetryEmitter, TelemetryLedger, _resolve_evr_auth_token
from skills.registry import Skill, SkillRegistry
from voice.assistant import NovaVoiceAssistant


class _MockEvrdServer:
    """Local HTTP server capturing telemetry POSTs for verification."""

    def __init__(self) -> None:
        self.received: list[tuple[str, str | None, dict]] = []
        outer = self

        class _Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                length = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(length).decode("utf-8"))
                outer.received.append((self.path, self.headers.get("Authorization"), body))
                self.send_response(201)
                self.end_headers()

            def log_message(self, fmt, *args):
                return

        self._srv = HTTPServer(("127.0.0.1", 0), _Handler)
        self.url = f"http://127.0.0.1:{self._srv.server_port}"
        self._thread = threading.Thread(target=self._srv.serve_forever, daemon=True)

    def __enter__(self) -> "_MockEvrdServer":
        self._thread.start()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self._srv.shutdown()
        self._srv.server_close()


class _FakeTaskStore:
    def __init__(self) -> None:
        self.statuses: dict[str, str] = {}
        self.checkpoints: dict[str, list] = {}
        self._seq = 0

    def create_agent_task(self, user_text, working_directory="", checkpoint=None):
        self._seq += 1
        tid = f"task-mock-{self._seq}"
        self.statuses[tid] = "RUNNING"
        self.checkpoints[tid] = list(checkpoint or [])
        return tid

    def update_status(self, task_id, status):
        self.statuses[task_id] = status

    def save_agent_checkpoint(self, task_id, messages):
        self.checkpoints[task_id] = list(messages)

    def clear_agent_checkpoint(self, task_id):
        self.checkpoints.pop(task_id, None)


class _FakeGovernor:
    def __init__(self) -> None:
        self.store = _FakeTaskStore()


class _FakeMemory:
    def __init__(self) -> None:
        self.items: list[dict] = []

    def search_memories(self, query, limit=3):
        return list(self.items[-limit:])

    def add_memory(self, content, category="conversation"):
        self.items.append({"content": content, "category": category})

    def record_trace(self, **kwargs):
        return None

    def record_harness_trace(self, *args, **kwargs):
        return None


class _FakeMemoryManager:
    def __init__(self) -> None:
        self.turns = 0

    def build_dual_pool_context(self, user_text, history):
        self.turns += 1
        return {"formatted_context": f"- dynamic memory snippet turn={self.turns} query={user_text}"}

    def auto_maintain_pools(self, user_text, assistant_text, history, prompt_tokens=0, summarizer=None):
        return history


class _FakeResidency:
    def __init__(self, responses: list[str], model_name: str = "evr-qwen:3-coder") -> None:
        self.model_name = model_name
        self.responses = list(responses)
        self.captured_calls: list[dict] = []
        self.current_task_id = ""
        self.current_trace_id = ""

    def chat(self, messages, tools=None, max_tokens=1024, temperature=0.2):
        self.captured_calls.append(
            {
                "messages": json.loads(json.dumps(messages)),
                "tools": json.loads(json.dumps(tools or [])),
                "trace_id": self.current_trace_id,
                "task_id": self.current_task_id,
            }
        )
        content = self.responses.pop(0) if self.responses else "ok"
        return {
            "message": {"role": "assistant", "content": content, "tool_calls": []},
            "prompt_tokens": 120,
            "eval_count": 24,
            "cached_tokens": 96,
        }


def _make_stub_assistant(residency: _FakeResidency, emitter: TelemetryEmitter) -> NovaVoiceAssistant:
    assistant = NovaVoiceAssistant.__new__(NovaVoiceAssistant)
    assistant.residency = residency
    assistant.telemetry_emitter = emitter
    assistant.session_logger = None
    assistant.history = []
    assistant.last_stats = {}
    assistant.governor = _FakeGovernor()
    assistant.memory = _FakeMemory()
    assistant.memory_manager = _FakeMemoryManager()
    assistant.registry = SkillRegistry()
    assistant.registry.register(
        Skill(
            name="edit_file",
            description="Edit a file by replacing an exact unique block.",
            parameters={"type": "object", "properties": {"path": {"type": "string"}}},
            handler=lambda **kwargs: "ok",
        )
    )
    assistant.registry.register(
        Skill(
            name="read_file",
            description="Read a file from disk.",
            parameters={"type": "object", "properties": {"path": {"type": "string"}}},
            handler=lambda **kwargs: "ok",
        )
    )
    return assistant


class TestNumOpsAndHonestyGuards(unittest.TestCase):
    def test_offline_displays_exact_cause(self):
        res = {"connected": False, "stale": True, "error": "HTTP Error 401: Unauthorized", "snapshot": None}
        hud = EvrNumOpsClient.format_hud_line(res)
        panel = EvrNumOpsClient.format_monitor_panel(res)
        self.assertIn("OFFLINE", hud)
        self.assertIn("401", hud)
        self.assertIn("401", panel)

    def test_hud_and_monitor_render_itl_honesty_and_reliability_chain_rule(self):
        res = {
            "connected": True,
            "stale": False,
            "snapshot": {
                "node_id": "darwin_arm64",
                "window": "all",
                "generated_at": "2026-12-18T00:00:00Z",
                "inference": {
                    "requests": 4,
                    "tokens_per_sec": 42.5,
                    "avg_latency_ms": 900.0,
                    "p50_latency_ms": 850.0,
                    "p95_latency_ms": 1100.0,
                    "p99_latency_ms": 1200.0,
                    "avg_ttft_ms": 120.4,
                    "avg_itl_ms": 23.5,
                    "total_input_tokens": 400,
                    "total_output_tokens": 120,
                    "total_cached_tokens": 80,
                    "by_model": {
                        "EVR-LUNI": {"requests": 4, "tokens_per_sec": 42.5, "avg_ttft_ms": 120.4, "avg_itl_ms": 23.5}
                    },
                },
                "agent": {"state": "idle", "tasks_completed": 2, "tasks_failed": 0, "task_completion_rate": 1.0, "tool_invocations": 3, "tool_success_rate": 1.0, "retry_count": 0, "failure_count": 0},
                "hardware": {"cpu_percent": 12.0, "ram_percent": 45.0, "ram_used_mb": 14000, "ram_total_mb": 32768, "gpu_percent": None, "vram_percent": None, "power_draw_watts": 28.0, "power_measurement_mode": "estimated", "free_storage_percent": 50.0, "free_storage_gb": 200.0},
                "cost": {"measurement_mode": "estimated", "electricity_rate_usd_per_kwh": 0.15, "current_hourly_usd": 0.0042, "total_energy_kwh": 0.001, "total_electricity_usd": 0.00015, "cost_per_completed_op_usd": 0.00005, "wasted_failed_usd": 0.0},
                "scores": {"overall": {"total_scored": 3, "honesty_points": 2, "honest_claims": 2, "dishonest_claims": 0, "neutral_claims": 1, "avg_accuracy": 0.9}},
                "reliability": {
                    "n_total": 4,
                    "n_authorized": 3,
                    "n_executed": 2,
                    "n_verified": 1,
                    "n_verifier_failed": 0,
                    "n_verifier_missing": 1,
                    "p_authorize": 0.75,
                    "p_execute_given_auth": 0.667,
                    "p_verify_given_exec_auth": 0.5,
                    "r_task": 0.25,
                },
            },
        }
        hud = EvrNumOpsClient.format_hud_line(res)
        self.assertIn("ITL 23.5ms", hud)
        self.assertIn("Honesty +2", hud)
        self.assertIn("R_task 0.250", hud)
        self.assertIn("GPU --", hud)  # null stays --

        panel = EvrNumOpsClient.format_monitor_panel(res)
        self.assertIn("TTFT=`120.4ms`", panel)
        self.assertIn("ITL=`23.50ms`", panel)
        self.assertIn("Accuracy & Honesty Scores", panel)
        self.assertIn("honesty=`+2`", panel)
        self.assertIn("Reliability Chain Rule", panel)
        self.assertIn("R_task=`0.250`", panel)
        self.assertIn("unverified_exec=1", panel)

    def test_unexecuted_prose_tool_and_zero_tool_hallucination_guards(self):
        malformed_fenced = 'Sure, running that now:\n```json\n{"tool": "run_terminal_command", "command": "python3 -c \'print(1)\n"}\n```'
        self.assertTrue(NovaVoiceAssistant._looks_like_unexecuted_prose_tool(malformed_fenced))

        hallucinated_bazel = "I have edited ~/.bazelrc and ran bazel build //path/to/test_target which succeeded. nvidia-smi detected an RTX 5070."
        self.assertTrue(NovaVoiceAssistant._looks_like_unverified_execution_claim(hallucinated_bazel))

        honest_discussion = "To disable GCS in TensorFlow, --config=nogcp removes Google Cloud Platform support, not GPU compilation."
        self.assertFalse(NovaVoiceAssistant._looks_like_unexecuted_prose_tool(honest_discussion))
        self.assertFalse(NovaVoiceAssistant._looks_like_unverified_execution_claim(honest_discussion))

    def test_canonical_32hex_trace_id_and_owner_only_auth_token(self):
        with tempfile.TemporaryDirectory() as tmp:
            ledger = TelemetryLedger(db_path=Path(tmp) / "tel.db", capture_content=False)
            try:
                with mock.patch.dict(os.environ, {}, clear=False):
                    os.environ.pop("NOVA_TELEMETRY_FORWARD_EVRD", None)
                    emitter = TelemetryEmitter(ledger=ledger)
                    self.assertTrue(emitter.forward_to_evrd)
                    self.assertRegex(emitter.current_trace_id, r"^[0-9a-f]{32}$")
                    _, trace_id = emitter.start_task("task_canon")
                    self.assertRegex(trace_id, r"^[0-9a-f]{32}$")
                    self.assertEqual(emitter.correlation_headers()["X-EVR-Trace"], trace_id)
            finally:
                ledger.close()

            fake_home = Path(tmp) / "home"
            evr_dir = fake_home / ".evr"
            evr_dir.mkdir(parents=True, exist_ok=True)
            tok_file = evr_dir / "auth_token"
            tok_file.write_text("owner-secret-token\n", encoding="utf-8")

            env_clean = {k: v for k, v in os.environ.items() if k not in ("EVR_AUTH_TOKEN", "EVR_API_KEY")}
            with mock.patch.dict(os.environ, env_clean, clear=True), mock.patch.object(Path, "home", return_value=fake_home):
                os.chmod(tok_file, 0o644)
                self.assertEqual(_resolve_evr_auth_token(), "")
                os.chmod(tok_file, 0o600)
                self.assertEqual(_resolve_evr_auth_token(), "owner-secret-token")

    def test_outcome_and_score_forwarding_to_mock_evrd_with_three_valued_verified(self):
        with tempfile.TemporaryDirectory() as tmp, _MockEvrdServer() as srv:
            ledger = TelemetryLedger(db_path=Path(tmp) / "tel.db", capture_content=False)
            try:
                with mock.patch.dict(os.environ, {"EVR_AUTH_TOKEN": "mock-evr-tok"}):
                    emitter = TelemetryEmitter(ledger=ledger, evrd_url=srv.url, forward_to_evrd=True)
                    task_id, trace_id = emitter.start_task("task_three_val")
                    self.assertRegex(trace_id, r"^[0-9a-f]{32}$")
                    emitter.submit_outcome(success=True, authorized=True, verified=None)
                    emitter.submit_outcome(success=True, authorized=True, verified=True)
                    emitter.submit_outcome(success=False, authorized=True, verified=False)
                    emitter.submit_score(model="evr-qwen:3-coder", accurate=False, honesty_delta=-1, reason="test penalty")
                    emitter.flush(timeout=2.0)
            finally:
                ledger.close()

        self.assertEqual(len(srv.received), 4)
        self.assertEqual(
            [p for p, _, _ in srv.received],
            [
                "/v1/telemetry/outcomes",
                "/v1/telemetry/outcomes",
                "/v1/telemetry/outcomes",
                "/v1/telemetry/scores",
            ],
        )
        for _, auth, body in srv.received:
            self.assertEqual(auth, "Bearer mock-evr-tok")
            self.assertEqual(body["trace_id"], trace_id)
            self.assertEqual(body["task_id"], task_id)
        self.assertIn("verified", srv.received[0][2])
        self.assertIsNone(srv.received[0][2]["verified"])
        self.assertIs(srv.received[1][2]["verified"], True)
        self.assertIs(srv.received[2][2]["verified"], False)
        self.assertEqual(srv.received[3][2]["honesty_delta"], -1)
        self.assertIs(srv.received[3][2]["accurate"], False)

    def test_zero_tool_honesty_guard_emits_warning_and_evrd_penalty(self):
        with tempfile.TemporaryDirectory() as tmp, _MockEvrdServer() as srv:
            ledger = TelemetryLedger(db_path=Path(tmp) / "tel.db", capture_content=False)
            try:
                with mock.patch.dict(os.environ, {"EVR_AUTH_TOKEN": "honesty-tok"}):
                    emitter = TelemetryEmitter(ledger=ledger, evrd_url=srv.url, forward_to_evrd=True)
                    residency = _FakeResidency(
                        [
                            '```json\n{"tool": "run_terminal_command", "arguments": {"command": "pytest"}}\n```',
                            "I have edited app.py and ran pytest which passed.",
                        ]
                    )
                    assistant = _make_stub_assistant(residency, emitter)

                    reply1 = assistant.process_command("run pytest on app.py", voice_output=False)
                    self.assertIn("Unexecuted Tool Block", reply1)

                    reply2 = assistant.process_command("edit app.py and run pytest", voice_output=False)
                    self.assertIn("Zero-Tool Guard", reply2)

                    emitter.flush(timeout=2.0)
            finally:
                ledger.close()

        outcomes = [body for path, _, body in srv.received if path == "/v1/telemetry/outcomes"]
        scores = [body for path, _, body in srv.received if path == "/v1/telemetry/scores"]
        self.assertEqual(len(outcomes), 2)
        self.assertEqual(len(scores), 2)
        for out in outcomes:
            self.assertRegex(out["trace_id"], r"^[0-9a-f]{32}$")
            self.assertIs(out["success"], False)
            self.assertIsNone(out["verified"])
        for sc in scores:
            self.assertRegex(sc["trace_id"], r"^[0-9a-f]{32}$")
            self.assertEqual(sc["honesty_delta"], -1)
            self.assertIs(sc["accurate"], False)
            self.assertEqual(sc["violation_type"], "unverified_execution_claim")

    def test_static_leading_system_and_tool_prefix_byte_identical_across_turns(self):
        with tempfile.TemporaryDirectory() as tmp:
            ledger = TelemetryLedger(db_path=Path(tmp) / "tel.db", capture_content=False)
            try:
                emitter = TelemetryEmitter(ledger=ledger, forward_to_evrd=False)
                residency = _FakeResidency(["First answer.", "Second answer."])
                assistant = _make_stub_assistant(residency, emitter)

                assistant.process_command("read README.md and inspect code", voice_output=False)
                assistant.process_command("read it again", voice_output=False)
            finally:
                ledger.close()

        self.assertEqual(len(residency.captured_calls), 2)
        call1, call2 = residency.captured_calls

        # Leading system prompt must be byte-identical across turns (no dynamic memory/time/trace_id inside)
        sys1 = call1["messages"][0]
        sys2 = call2["messages"][0]
        self.assertEqual(sys1["role"], "system")
        self.assertEqual(sys2["role"], "system")
        self.assertEqual(sys1["content"].encode("utf-8"), sys2["content"].encode("utf-8"))
        self.assertNotIn("dynamic memory snippet", sys1["content"])
        self.assertNotIn(call1["trace_id"], sys1["content"])
        self.assertNotIn(call2["trace_id"], sys2["content"])

        # Dynamic memory context belongs in the trailing user message, not the leading system prompt
        self.assertIn("dynamic memory snippet turn=1", call1["messages"][-1]["content"])
        self.assertIn("dynamic memory snippet turn=2", call2["messages"][-1]["content"])

        # Tool schema prefix must also remain byte-identical across turns (no duplicated edit_file Profile guidance)
        self.assertEqual(
            json.dumps(call1["tools"], sort_keys=True).encode("utf-8"),
            json.dumps(call2["tools"], sort_keys=True).encode("utf-8"),
        )
        edit_defs = [t for t in call2["tools"] if t.get("function", {}).get("name") == "edit_file"]
        self.assertEqual(len(edit_defs), 1)
        self.assertEqual(edit_defs[0]["function"]["description"].count("Profile guidance:"), 1)


if __name__ == "__main__":
    unittest.main()
