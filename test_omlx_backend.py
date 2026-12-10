import json
import unittest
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
    def test_default_model_is_the_embedded_qwen(self):
        import importlib
        import os

        with patch.dict(os.environ, {"NOVA_IGNORE_MODEL_STATE": "1"}):
            importlib.reload(config)
            try:
                self.assertEqual(
                    config.DEFAULT_MODEL,
                    "mlx-community/Qwen3.5-35B-A3B-4bit",
                )
                self.assertEqual(config.MODEL_BACKEND, "embedded")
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

    def test_probe_omlx_status_classifies_http_and_transport_states(self):
        import io
        import os
        import urllib.error

        manager = ModelResidencyManager.__new__(ModelResidencyManager)
        manager.model_name = "gemma-4-E4B"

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

    def test_embedded_surfaces_omlx_auth_error_instead_of_collapsing_to_unreachable(self):
        import io
        import urllib.error

        manager = ModelResidencyManager.__new__(ModelResidencyManager)
        manager.backend = "embedded"
        manager.model_name = "mlx-community/Qwen3.5-35B-A3B-4bit"
        manager._last_omlx_probe_error = None

        err_401 = urllib.error.HTTPError(f"{config.OMLX_URL}/v1/models", 401, "Unauthorized", {}, io.BytesIO(b""))
        with patch.object(manager, "_chat_embedded", side_effect=RuntimeError("insufficient available RAM")), \
             patch("core.residency.urllib.request.urlopen", side_effect=err_401):
            with self.assertRaises(RuntimeError) as ctx:
                manager.chat([{"role": "user", "content": "hi"}])

        self.assertIn("insufficient available RAM", str(ctx.exception))
        self.assertIn("oMLX authentication failed (HTTP 401)", str(ctx.exception))

    def test_omlx_env_key_precedence_and_credential_redaction(self):
        import io
        import os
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

    def test_probe_omlx_excludes_non_chat_models_and_prefers_configured_omlx_id(self):
        manager = ModelResidencyManager.__new__(ModelResidencyManager)
        manager.model_name = "mlx-community/Qwen3.5-35B-A3B-4bit"

        embed_only = FakeResponse()
        embed_only.read = lambda: json.dumps({"data": [{"id": "bge-large-en-v1.5"}, {"id": "nomic-embed-text"}]}).encode()
        with patch("core.residency.urllib.request.urlopen", return_value=embed_only):
            st_embed = manager._probe_omlx_status()
        self.assertEqual(st_embed["status"], "protocol_error")
        self.assertIn("non-chat", st_embed["detail"])

        mixed = FakeResponse()
        omlx_gemma = config.MODEL_CATALOG["gemma"]["omlx_id"]
        mixed.read = lambda: json.dumps({"data": [{"id": "bge-large-en-v1.5"}, {"id": omlx_gemma}]}).encode()
        with patch("core.residency.urllib.request.urlopen", return_value=mixed):
            st_mixed = manager._probe_omlx_status()
        self.assertEqual(st_mixed["status"], "available")
        self.assertEqual(st_mixed["model"], omlx_gemma)

    def test_embedded_fallback_skips_embedding_and_completes_chat_with_second_model(self):
        manager = ModelResidencyManager.__new__(ModelResidencyManager)
        manager.backend = "embedded"
        manager.model_name = "mlx-community/Qwen3.5-35B-A3B-4bit"
        manager._last_omlx_probe_error = None

        models_resp = FakeResponse()
        models_resp.read = lambda: json.dumps({
            "data": [{"id": "bge-large-en-v1.5"}, {"id": "custom-chat-mlx-4bit"}]
        }).encode()

        chat_resp = FakeResponse()
        chat_resp.read = lambda: json.dumps({
            "choices": [{"message": {"role": "assistant", "content": "ok from chat model", "tool_calls": []}}],
            "usage": {"prompt_tokens": 5, "completion_tokens": 4},
        }).encode()

        seen_chat_models = []

        def _fake_urlopen(req, timeout=0):
            if req.full_url.endswith("/v1/models"):
                return models_resp
            body = json.loads(req.data.decode("utf-8"))
            seen_chat_models.append(body["model"])
            return chat_resp

        with patch.object(manager, "_chat_embedded", side_effect=RuntimeError("insufficient available RAM")), \
             patch("core.residency.urllib.request.urlopen", side_effect=_fake_urlopen):
            res = manager.chat([{"role": "user", "content": "summarize status"}])

        self.assertEqual(seen_chat_models, ["custom-chat-mlx-4bit"])
        self.assertEqual(res["message"]["content"], "ok from chat model")
        self.assertEqual(manager.model_name, "mlx-community/Qwen3.5-35B-A3B-4bit")

    def test_probe_omlx_skips_nova_claw_self_provider_on_evrd(self):
        manager = ModelResidencyManager.__new__(ModelResidencyManager)
        manager.model_name = "mlx-community/Qwen3.5-35B-A3B-4bit"

        evrd_models = FakeResponse()
        evrd_models.read = lambda: json.dumps({
            "data": [{"id": "nova-claw"}, {"id": "evr-local"}]
        }).encode()
        with patch("core.residency.urllib.request.urlopen", return_value=evrd_models):
            st = manager._probe_omlx_status()
        self.assertEqual(st["status"], "available")
        self.assertEqual(st["model"], "evr-local")


if __name__ == "__main__":
    unittest.main()
