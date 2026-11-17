import sys
import types
import unittest
from unittest.mock import patch

from core.residency import ModelResidencyManager


class EmbeddedBackendTests(unittest.TestCase):
    def test_parses_qwen_xml_tool_calls(self):
        manager = ModelResidencyManager.__new__(ModelResidencyManager)
        calls = manager._extract_tool_calls(
            """<tool_call>
<function=read_file>
<parameter=path>/Users/tk/Desktop/example.py</parameter>
</function>
</tool_call>"""
        )
        self.assertEqual(calls[0]["function"]["name"], "read_file")
        self.assertEqual(calls[0]["function"]["arguments"]["path"], "/Users/tk/Desktop/example.py")

    def test_generates_in_process_without_http(self):
        class Result:
            text = "embedded answer"
            generation_tokens = 2
            prompt_tokens = 4
            cached_tokens = 0
            prompt_tps = 100.0
            generation_tps = 20.0
            peak_memory = 1.0

        fake_mlx_vlm = types.ModuleType("mlx_vlm")
        fake_mlx_vlm.stream_generate = lambda *args, **kwargs: iter([Result()])
        fake_prompt_utils = types.ModuleType("mlx_vlm.prompt_utils")
        fake_prompt_utils.apply_chat_template = lambda *args, **kwargs: "formatted prompt"

        manager = ModelResidencyManager.__new__(ModelResidencyManager)
        manager.backend = "embedded"
        manager.model_name = "native-qwen"
        manager._ensure_embedded_loaded = lambda: True
        ModelResidencyManager._model = types.SimpleNamespace(config={})
        ModelResidencyManager._processor = object()

        with patch.dict(sys.modules, {
            "mlx_vlm": fake_mlx_vlm,
            "mlx_vlm.prompt_utils": fake_prompt_utils,
        }), patch.object(manager, "_chat_omlx") as http_chat:
            result = manager._chat_embedded(
                [{"role": "user", "content": "hello"}],
                None,
                32,
                0.0,
            )

        self.assertEqual(result["message"]["content"], "embedded answer")
        http_chat.assert_not_called()

    def test_surfaces_exact_model_guard_reason_instead_of_generic_error(self):
        ModelResidencyManager._instance = None
        ModelResidencyManager.reset_residency()
        manager = ModelResidencyManager.__new__(ModelResidencyManager)
        manager.backend = "embedded"
        manager.model_name = "mlx-community/Qwen3.5-35B-A3B-4bit"
        manager._last_load_error = None

        with patch("core.model_manager.get_system_metrics", return_value={"avail_ram_mb": 14390.0}), \
             patch.object(manager, "_probe_omlx_model", return_value=None):
            with self.assertRaises(RuntimeError) as ctx:
                manager.chat([{"role": "user", "content": "hi"}])

        self.assertIn("insufficient available RAM", str(ctx.exception))
        self.assertIn("14390 MB", str(ctx.exception))

    def test_embedded_falls_back_to_live_omlx_when_embedded_fails(self):
        manager = ModelResidencyManager.__new__(ModelResidencyManager)
        manager.backend = "embedded"
        manager.model_name = "mlx-community/Qwen3.5-35B-A3B-4bit"
        manager._last_load_error = None

        with patch.object(manager, "_chat_embedded", side_effect=RuntimeError("insufficient available RAM")), \
             patch.object(manager, "_probe_omlx_model", return_value="gemma-4-E4B"), \
             patch.object(manager, "_chat_omlx", return_value={"message": {"role": "assistant", "content": "ok", "tool_calls": []}}) as omlx_chat:
            res = manager.chat([{"role": "user", "content": "hi"}])

        self.assertEqual(res["message"]["content"], "ok")
        omlx_chat.assert_called_once()
        self.assertEqual(manager.model_name, "mlx-community/Qwen3.5-35B-A3B-4bit")

    def test_resolve_local_model_path_prefers_models_dir(self):
        import tempfile
        from pathlib import Path
        import config
        from core.model_manager import resolve_local_model_path

        with tempfile.TemporaryDirectory() as tmp:
            models_dir = Path(tmp)
            local_repo = models_dir / "mlx-community--Qwen3.5-35B-A3B-4bit"
            local_repo.mkdir()
            (local_repo / "config.json").write_text("{}", encoding="utf-8")
            with patch.object(config, "MODELS_DIR", models_dir):
                resolved = resolve_local_model_path("mlx-community/Qwen3.5-35B-A3B-4bit")
            self.assertEqual(resolved, str(local_repo))


if __name__ == "__main__":
    unittest.main()
