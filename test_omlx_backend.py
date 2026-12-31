import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import config
from core.residency import ModelResidencyManager


class FakeResponse:
    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return False

    def read(self):
        return json.dumps({
            "choices": [{
                "message": {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [{
                        "id": "call-1",
                        "type": "function",
                        "function": {
                            "name": "read_file",
                            "arguments": '{"path":"/tmp/example.txt"}',
                        },
                    }],
                },
            }],
            "usage": {"prompt_tokens": 12, "completion_tokens": 3},
        }).encode()


class OmlxBackendTests(unittest.TestCase):
    def test_default_model_is_evr_auto_and_backend_is_omlx(self):
        import importlib

        with patch.dict(os.environ, {"NOVA_IGNORE_MODEL_STATE": "1"}):
            importlib.reload(config)
            try:
                self.assertEqual(config.DEFAULT_MODEL, "evr/auto")
                self.assertEqual(config.MODEL_BACKEND, "omlx")
                self.assertFalse(config.ENABLE_OFFLINE_FALLBACK)
            finally:
                os.environ.pop("NOVA_IGNORE_MODEL_STATE", None)
                importlib.reload(config)

    @patch("core.residency.urllib.request.urlopen", return_value=FakeResponse())
    def test_translates_openai_tool_calls(self, urlopen):
        manager = ModelResidencyManager.__new__(ModelResidencyManager)
        manager.backend = "omlx"
        manager.model_name = config.DEFAULT_MODEL

        result = manager._chat_omlx(
            [{"role": "user", "content": "read the file"}],
            [{"type": "function", "function": {"name": "read_file"}}],
            100,
            0.2,
        )

        call = result["message"]["tool_calls"][0]
        self.assertEqual(call["function"]["name"], "read_file")
        self.assertEqual(call["function"]["arguments"]["path"], "/tmp/example.txt")
        self.assertEqual(result["prompt_tokens"], 12)
        request = urlopen.call_args.args[0]
        self.assertEqual(request.full_url, f"{config.OMLX_URL}/v1/chat/completions")
        self.assertFalse(json.loads(request.data)["chat_template_kwargs"]["enable_thinking"])
        if config.OMLX_API_KEY:
            self.assertNotIn(config.OMLX_API_KEY, request.data.decode())

    @patch("core.residency.urllib.request.urlopen", return_value=FakeResponse())
    def test_grok_chat_uses_hour_timeout(self, urlopen):
        manager = ModelResidencyManager.__new__(ModelResidencyManager)
        manager.backend = "omlx"
        manager.model_name = "spacexsi/grok-4.7"
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("NOVA_OMLX_TIMEOUT", None)
            manager._chat_omlx([{"role": "user", "content": "hi"}], None, 128000, 0.2)
        self.assertEqual(urlopen.call_args.kwargs.get("timeout"), 3600)

    def test_probe_omlx_status_classifies_http_and_transport_states(self):
        import io
        import urllib.error

        manager = ModelResidencyManager.__new__(ModelResidencyManager)
        manager.model_name = "evr/auto"

        # 401 -> auth_error (not unavailable)
        err_401 = urllib.error.HTTPError(f"{config.OMLX_URL}/v1/models", 401, "Unauthorized", {}, io.BytesIO(b""))
        with patch("core.residency.urllib.request.urlopen", side_effect=err_401):
            st = manager._probe_omlx_status()
        self.assertEqual(st["status"], "auth_error")
        self.assertIn("401", st["detail"])

        # 404 -> endpoint_error
        err_404 = urllib.error.HTTPError(f"{config.OMLX_URL}/v1/models", 404, "Not Found", {}, io.BytesIO(b""))
        with patch("core.residency.urllib.request.urlopen", side_effect=err_404):
            st = manager._probe_omlx_status()
        self.assertEqual(st["status"], "endpoint_error")
        self.assertIn("404", st["detail"])

        # TimeoutError -> timeout
        with patch("core.residency.urllib.request.urlopen", side_effect=TimeoutError("timed out")):
            st = manager._probe_omlx_status()
        self.assertEqual(st["status"], "timeout")

        # URLError -> unavailable
        with patch("core.residency.urllib.request.urlopen", side_effect=urllib.error.URLError("Connection refused")):
            st = manager._probe_omlx_status()
        self.assertEqual(st["status"], "unavailable")

        # Invalid JSON -> protocol_error
        bad_resp = FakeResponse()
        bad_resp.read = lambda: b"{not json"
        with patch("core.residency.urllib.request.urlopen", return_value=bad_resp):
            st = manager._probe_omlx_status()
        self.assertEqual(st["status"], "protocol_error")

    def test_omlx_env_key_precedence_and_credential_redaction(self):
        import io
        import urllib.error

        manager = ModelResidencyManager.__new__(ModelResidencyManager)
        manager.backend = "omlx"
        manager.model_name = config.DEFAULT_MODEL

        secret = "super-secret-env-token-123"
        err_500 = urllib.error.HTTPError(
            f"{config.OMLX_URL}/v1/chat/completions",
            500,
            "Server Error",
            {},
            io.BytesIO(f"bad token Bearer {secret} and {secret}".encode()),
        )
        with patch.dict(os.environ, {"OMLX_API_KEY": secret}), \
             patch.object(config, "OMLX_API_KEY", "old-settings-key"), \
             patch("core.residency.urllib.request.urlopen", side_effect=err_500) as urlopen:
            with self.assertRaises(RuntimeError) as ctx:
                manager._chat_omlx([{"role": "user", "content": "hi"}], None, 32, 0.2)

        req = urlopen.call_args.args[0]
        self.assertEqual(req.get_header("Authorization"), f"Bearer {secret}")
        self.assertNotIn(secret, str(ctx.exception))
        self.assertIn("[REDACTED]", str(ctx.exception))
        self.assertIn(config.DEFAULT_MODEL, str(ctx.exception))

    def test_api_key_prefers_env_then_evr_token_and_never_uses_legacy_omlx_key(self):
        with tempfile.TemporaryDirectory(dir="/tmp") as tmp:
            evr_dir = Path(tmp) / ".evr"
            evr_dir.mkdir()
            (evr_dir / "auth_token").write_text("evr-token-64\n", encoding="utf-8")

            with patch.dict(os.environ, {"HOME": tmp, "OMLX_API_KEY": "env-key"}, clear=True), \
                 patch.object(config, "OMLX_URL", "http://127.0.0.1:8080"):
                self.assertEqual(ModelResidencyManager._resolve_omlx_api_key(), "env-key")

            with patch.dict(os.environ, {"HOME": tmp}, clear=True), \
                 patch.object(config, "OMLX_API_KEY", "legacy-settings-key"), \
                 patch.object(config, "OMLX_URL", "http://127.0.0.1:8080"):
                self.assertEqual(ModelResidencyManager._resolve_omlx_api_key(), "evr-token-64")

        with tempfile.TemporaryDirectory(dir="/tmp") as tmp:
            with patch.dict(os.environ, {"HOME": tmp}, clear=True), \
                 patch.object(config, "OMLX_API_KEY", "legacy-settings-key"), \
                 patch.object(config, "OMLX_URL", "http://127.0.0.1:8080"):
                self.assertEqual(ModelResidencyManager._resolve_omlx_api_key(), "")

    def test_probe_omlx_excludes_non_chat_models_and_prefers_configured_id(self):
        manager = ModelResidencyManager.__new__(ModelResidencyManager)
        manager.model_name = "evr/auto"

        embed_only = FakeResponse()
        embed_only.read = lambda: json.dumps({"data": [{"id": "bge-large-en-v1.5"}, {"id": "nomic-embed-text"}]}).encode()
        with patch("core.residency.urllib.request.urlopen", return_value=embed_only):
            st_embed = manager._probe_omlx_status()
        self.assertEqual(st_embed["status"], "protocol_error")
        self.assertIn("non-chat", st_embed["detail"])

        mixed = FakeResponse()
        evr_chat = config.MODEL_CATALOG["evr-chat"]["omlx_id"]
        mixed.read = lambda: json.dumps({"data": [{"id": "bge-large-en-v1.5"}, {"id": evr_chat}]}).encode()
        with patch("core.residency.urllib.request.urlopen", return_value=mixed):
            st_mixed = manager._probe_omlx_status()
        self.assertEqual(st_mixed["status"], "available")
        self.assertEqual(st_mixed["model"], evr_chat)

    def test_probe_omlx_skips_nova_claw_self_provider_on_evrd(self):
        manager = ModelResidencyManager.__new__(ModelResidencyManager)
        manager.model_name = "evr/auto"

        evrd_models = FakeResponse()
        evrd_models.read = lambda: json.dumps({
            "data": [{"id": "nova-claw"}, {"id": "evr-local"}]
        }).encode()
        with patch("core.residency.urllib.request.urlopen", return_value=evrd_models):
            st = manager._probe_omlx_status()
        self.assertEqual(st["status"], "available")
        self.assertEqual(st["model"], "evr-local")

    def test_invalid_tool_arguments_are_rejected(self):
        class BadArgsResponse(FakeResponse):
            def read(self):
                return json.dumps({
                    "choices": [{
                        "message": {
                            "role": "assistant",
                            "content": "",
                            "tool_calls": [{
                                "id": "call-1",
                                "type": "function",
                                "function": {
                                    "name": "read_file",
                                    "arguments": "{not-json",
                                },
                            }],
                        },
                    }],
                }).encode()

        manager = ModelResidencyManager.__new__(ModelResidencyManager)
        manager.backend = "omlx"
        manager.model_name = config.DEFAULT_MODEL
        with patch("core.residency.urllib.request.urlopen", return_value=BadArgsResponse()):
            with self.assertRaises(RuntimeError) as ctx:
                manager._chat_omlx(
                    [{"role": "user", "content": "read the file"}],
                    [{"type": "function", "function": {"name": "read_file"}}],
                    100,
                    0.2,
                )
        self.assertIn("invalid tool-call arguments", str(ctx.exception))

    def test_harmony_channels_are_stripped_from_chat_replies(self):
        from core.residency import _extract_harmony_tool_calls, _strip_harmony_channels

        raw = (
            "<|channel|>analysis<|message|>thinking...<|end|>"
            "<|start|>assistant<|channel|>final<|message|>Hello cleanly!<|return|>"
        )
        self.assertEqual(_strip_harmony_channels(raw), "Hello cleanly!")
        self.assertEqual(
            _strip_harmony_channels("Need to answer politely.assistantfinalHey! I’m all set."),
            "Hey! I’m all set.",
        )

        tool_raw = (
            "<|channel|>analysis<|message|>Let us list.<|end|>"
            "<|start|>assistant<|channel|>commentary to=functions.run_terminal_command "
            "<|constrain|>json<|message|>{\"command\":\"ls -la\"}"
        )
        calls = _extract_harmony_tool_calls(tool_raw)
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0]["function"]["name"], "run_terminal_command")
        self.assertEqual(calls[0]["function"]["arguments"], {"command": "ls -la"})

        class HarmonyResponse(FakeResponse):
            def read(self):
                return json.dumps({
                    "choices": [{
                        "message": {
                            "role": "assistant",
                            "content": raw,
                        },
                    }],
                }).encode()

        manager = ModelResidencyManager.__new__(ModelResidencyManager)
        manager.backend = "omlx"
        manager.model_name = config.DEFAULT_MODEL
        with patch("core.residency.urllib.request.urlopen", return_value=HarmonyResponse()):
            result = manager._chat_omlx([{"role": "user", "content": "hi"}], None, 100, 0.2)
        self.assertEqual(result["message"]["content"], "Hello cleanly!")
        self.assertNotIn("<|channel|>", result["message"]["content"])

    def test_harmony_nested_braces_and_bare_write_file_recovery(self):
        from core.residency import _extract_harmony_tool_calls

        py_code = 'SUPPORTED = {"good", "service"}\nprint(f"{len(SUPPORTED)}")\n'
        harmony_nested = (
            "<|channel|>commentary to=functions.write_file <|constrain|>json<|message|>"
            + json.dumps({"path": "/tmp/load_catalog.py", "content": py_code})
        )
        calls = _extract_harmony_tool_calls(harmony_nested)
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0]["function"]["name"], "write_file")
        self.assertEqual(calls[0]["function"]["arguments"]["content"], py_code)

        detokenized = (
            "commentary to=functions.write_file json"
            + json.dumps({"path": "/tmp/load_catalog.py", "content": py_code})
        )
        calls_detok = _extract_harmony_tool_calls(detokenized)
        self.assertEqual(len(calls_detok), 1)
        self.assertEqual(calls_detok[0]["function"]["name"], "write_file")

        tools = [
            {
                "type": "function",
                "function": {
                    "name": "write_file",
                    "parameters": {
                        "type": "object",
                        "properties": {"path": {"type": "string"}, "content": {"type": "string"}},
                        "required": ["path", "content"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "read_file",
                    "parameters": {
                        "type": "object",
                        "properties": {"path": {"type": "string"}},
                        "required": ["path"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "verify_file",
                    "parameters": {
                        "type": "object",
                        "properties": {"path": {"type": "string"}, "expected_text": {"type": "string"}},
                        "required": ["path"],
                    },
                },
            },
        ]

        class BareWriteResponse(FakeResponse):
            def read(self):
                return json.dumps({
                    "choices": [{
                        "message": {
                            "role": "assistant",
                            "content": json.dumps({"path": "/tmp/load_catalog.py", "content": py_code}),
                        },
                    }],
                }).encode()

        manager = ModelResidencyManager.__new__(ModelResidencyManager)
        manager.backend = "omlx"
        manager.model_name = "mlx-community/gpt-oss-20b-MXFP4-Q8"
        with patch("core.residency.urllib.request.urlopen", return_value=BareWriteResponse()):
            result = manager._chat_omlx([{"role": "user", "content": "write loader"}], tools, 512, 0.2)
        self.assertEqual(len(result["message"]["tool_calls"]), 1)
        self.assertEqual(result["message"]["tool_calls"][0]["function"]["name"], "write_file")
        self.assertEqual(result["message"]["tool_calls"][0]["function"]["arguments"]["content"], py_code)
        self.assertEqual(result["message"]["content"], "")

        # Ambiguous bare {"path": ...} matching both read_file and verify_file must NOT be guessed.
        class AmbiguousBareResponse(FakeResponse):
            def read(self):
                return json.dumps({
                    "choices": [{
                        "message": {
                            "role": "assistant",
                            "content": json.dumps({"path": "/tmp/load_catalog.py"}),
                        },
                    }],
                }).encode()

        with patch("core.residency.urllib.request.urlopen", return_value=AmbiguousBareResponse()):
            amb = manager._chat_omlx([{"role": "user", "content": "check"}], tools, 128, 0.2)
        self.assertEqual(amb["message"]["tool_calls"], [])

    def test_write_file_rejects_broken_python_and_json_syntax(self):
        from voice.assistant import NovaVoiceAssistant

        assistant = NovaVoiceAssistant.__new__(NovaVoiceAssistant)
        assistant._emit_telemetry = lambda *args, **kwargs: None
        assistant._check_perm = lambda *args, **kwargs: None

        with tempfile.TemporaryDirectory(dir="/tmp") as tmp:
            py_target = Path(tmp) / "load_catalog.py"
            py_target.write_text("x = 1\n", encoding="utf-8")
            bad_py = '""\\nimport json\nclass Catalog:\n    self.\n'
            res_bad_py = assistant._handle_write_file(str(py_target), bad_py)
            self.assertIn("Error: refused to write invalid Python syntax", res_bad_py)
            self.assertEqual(py_target.read_text(encoding="utf-8"), "x = 1\n")

            res_ok_py = assistant._handle_write_file(str(py_target), "x = 2\n")
            self.assertIn("Wrote", res_ok_py)
            self.assertEqual(py_target.read_text(encoding="utf-8"), "x = 2\n")

            json_target = Path(tmp) / "catalog.json"
            res_bad_json = assistant._handle_write_file(str(json_target), '{"items": [')
            self.assertIn("Error: refused to write invalid JSON", res_bad_json)
            self.assertFalse(json_target.exists())

            res_ok_json = assistant._handle_write_file(str(json_target), '{"items": []}\n')
            self.assertIn("Wrote", res_ok_json)
            self.assertTrue(json_target.exists())


if __name__ == "__main__":
    unittest.main()
