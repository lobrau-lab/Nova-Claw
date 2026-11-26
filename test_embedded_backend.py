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
        ModelResidencyManager._instance = None
        ModelResidencyManager.reset_residency()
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

    def test_missing_mlx_lm_reports_dependency_specific_failure(self):
        ModelResidencyManager._instance = None
        ModelResidencyManager.reset_residency()
        manager = ModelResidencyManager.__new__(ModelResidencyManager)
        manager.backend = "mlx"
        manager.model_name = "mlx-community/DeepSeek-R1-Distill-Qwen-32B-4bit"
        manager._last_load_error = None

        with patch("core.model_manager.get_system_metrics", return_value={"avail_ram_mb": 30000.0}), \
             patch("core.model_manager.importlib.util.find_spec", return_value=None), \
             patch.object(manager, "_probe_omlx_model", return_value=None):
            with self.assertRaises(RuntimeError) as ctx:
                manager.chat([{"role": "user", "content": "hi"}])

        self.assertIn("backend package 'mlx_lm' is not installed", str(ctx.exception))

    def test_hf_offline_load_failure_is_reported(self):
        ModelResidencyManager._instance = None
        ModelResidencyManager.reset_residency()
        manager = ModelResidencyManager.__new__(ModelResidencyManager)
        manager.backend = "embedded"
        manager.model_name = "mlx-community/Qwen3.5-35B-A3B-4bit"
        manager._last_load_error = None

        fake_mlx_vlm = types.ModuleType("mlx_vlm")
        fake_mlx_vlm.__spec__ = types.SimpleNamespace(name="mlx_vlm")
        def _fail_load(_target):
            raise OSError("HF_HUB_OFFLINE=1 and snapshot not found")
        fake_mlx_vlm.load = _fail_load

        with patch("core.model_manager.get_system_metrics", return_value={"avail_ram_mb": 30000.0}), \
             patch.dict(sys.modules, {"mlx_vlm": fake_mlx_vlm}), \
             patch.object(manager, "_probe_omlx_model", return_value=None):
            with self.assertRaises(RuntimeError) as ctx:
                manager.chat([{"role": "user", "content": "hi"}])

        self.assertIn("could not load", str(ctx.exception))
        self.assertIn("HF_HUB_OFFLINE=1", str(ctx.exception))

    def test_auto_routing_skips_unsupported_mlx_catalog_entry(self):
        import tempfile
        from pathlib import Path
        import config
        from voice.assistant import NovaVoiceAssistant

        ModelResidencyManager._instance = None
        ModelResidencyManager.reset_residency()
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            with patch.object(config, "DB_PATH", tmp_path / "nova.db"), \
                 patch.object(config, "MODEL_ROUTING_MODE", "auto"), \
                 patch.object(config, "DEFAULT_MODEL", "mlx-community/Qwen3.5-35B-A3B-4bit"), \
                 patch.object(config, "EMBEDDED_MODEL", "mlx-community/Qwen3.5-35B-A3B-4bit"), \
                 patch.object(config, "MODEL_BACKEND", "embedded"), \
                 patch("voice.assistant.get_system_metrics", return_value={"avail_ram_mb": 25000.0}), \
                 patch("core.model_manager.get_system_metrics", return_value={"avail_ram_mb": 25000.0}), \
                 patch("core.model_manager.importlib.util.find_spec", side_effect=lambda name: object() if name == "mlx_vlm" else None):
                assistant = NovaVoiceAssistant(
                    model_name="mlx-community/Qwen3.5-35B-A3B-4bit",
                    voice_name="Samantha",
                )
                assistant.residency = types.SimpleNamespace(
                    model_name="mlx-community/Qwen3.5-35B-A3B-4bit",
                    backend="embedded",
                    chat=lambda **kwargs: {"message": {"role": "assistant", "content": "done", "tool_calls": []}},
                )

                out = assistant.process_command("debug the root cause of this architecture failure", voice_output=False)

        self.assertEqual(out, "done")
        self.assertEqual(assistant.residency.model_name, "mlx-community/Qwen3.5-35B-A3B-4bit")
        self.assertEqual(assistant.residency.backend, "embedded")

    def test_supported_cached_model_loads_from_local_models_dir_and_generates(self):
        import tempfile
        from pathlib import Path
        import config

        ModelResidencyManager._instance = None
        ModelResidencyManager.reset_residency()
        manager = ModelResidencyManager.__new__(ModelResidencyManager)
        manager.backend = "embedded"
        manager.model_name = "mlx-community/Qwen3.5-35B-A3B-4bit"
        manager._last_load_error = None

        class Result:
            text = "cached local answer"
            generation_tokens = 3
            prompt_tokens = 5
            cached_tokens = 0
            prompt_tps = 100.0
            generation_tps = 25.0
            peak_memory = 1.0

        loaded_targets = []
        fake_mlx_vlm = types.ModuleType("mlx_vlm")
        fake_mlx_vlm.__spec__ = types.SimpleNamespace(name="mlx_vlm")
        def _fake_load(target):
            loaded_targets.append(target)
            return types.SimpleNamespace(config={}), object()
        fake_mlx_vlm.load = _fake_load
        fake_mlx_vlm.stream_generate = lambda *args, **kwargs: iter([Result()])
        fake_prompt_utils = types.ModuleType("mlx_vlm.prompt_utils")
        fake_prompt_utils.apply_chat_template = lambda *args, **kwargs: "formatted prompt"

        with tempfile.TemporaryDirectory() as tmp:
            models_dir = Path(tmp)
            local_repo = models_dir / "mlx-community--Qwen3.5-35B-A3B-4bit"
            local_repo.mkdir()
            (local_repo / "config.json").write_text("{}", encoding="utf-8")
            with patch.object(config, "MODELS_DIR", models_dir), \
                 patch("core.model_manager.get_system_metrics", return_value={"avail_ram_mb": 25000.0}), \
                 patch.dict(sys.modules, {"mlx_vlm": fake_mlx_vlm, "mlx_vlm.prompt_utils": fake_prompt_utils}):
                res = manager.chat([{"role": "user", "content": "hello"}])

        self.assertEqual(loaded_targets, [str(local_repo)])
        self.assertEqual(res["message"]["content"], "cached local answer")
        ModelResidencyManager.reset_residency()

    def test_gemma4_repo_id_resolves_to_8gb_variant_not_gemma3_19gb(self):
        from core.model_manager import check_model_requirements

        with patch("core.model_manager.get_system_metrics", return_value={"avail_ram_mb": 14998.6}), \
             patch("core.model_manager.importlib.util.find_spec", return_value=object()):
            req = check_model_requirements("mlx-community/gemma-4-E4B-it-4bit", backend="embedded")

        self.assertEqual(req["variant"], "gemma4")
        self.assertEqual(req["required_memory_mb"], 8000)
        self.assertTrue(req["enough_memory"])
        self.assertTrue(req["ok"])

    def test_extracts_gemma4_native_tool_calls_with_custom_string_delimiters(self):
        manager = ModelResidencyManager.__new__(ModelResidencyManager)
        sample = (
            "I will begin by reading README.md.\n"
            '<|tool_call>call:glob_files{pattern:<|"|>*<|"|>,path:<|"|>/Users/tk/Desktop/Nova-Claw/<|"|>}<tool_call|>\n'
            '<|tool_call>call:read_file{path:<|"|>/Users/tk/Desktop/Nova-Claw/README.md<|"|>,offset:1,limit:50}<|tool_call|>'
        )
        calls = manager._extract_tool_calls(sample)
        self.assertEqual(len(calls), 2)
        self.assertEqual(calls[0]["function"]["name"], "glob_files")
        self.assertEqual(
            calls[0]["function"]["arguments"],
            {"pattern": "*", "path": "/Users/tk/Desktop/Nova-Claw/"},
        )
        self.assertEqual(calls[1]["function"]["name"], "read_file")
        self.assertEqual(
            calls[1]["function"]["arguments"],
            {"path": "/Users/tk/Desktop/Nova-Claw/README.md", "offset": 1, "limit": 50},
        )

    def test_resolve_model_choice_normalizes_hf_cache_dir_name_and_arrow_path(self):
        import tempfile
        from pathlib import Path
        from core.model_manager import resolve_local_model_path, resolve_model_choice

        qwen = resolve_model_choice("models--mlx-community--Qwen3.5-35B-A3B-4bit")
        self.assertEqual(qwen["repo_id"], "mlx-community/Qwen3.5-35B-A3B-4bit")
        self.assertEqual(qwen["variant"], "qwen3.5")

        with tempfile.TemporaryDirectory() as tmp:
            hub_dir = Path(tmp) / "models--zecanard--gemma-4-E4B-it-ultra-uncensored-heretic-MLX-4bit-mixed_4_6"
            snap = hub_dir / "snapshots" / "abc123"
            snap.mkdir(parents=True)
            pasted = f"{hub_dir.name} -> {hub_dir}"
            resolved_choice = resolve_model_choice(pasted)
            self.assertEqual(resolved_choice["repo_id"], str(hub_dir))
            self.assertEqual(resolve_local_model_path(pasted), str(snap))


if __name__ == "__main__":
    unittest.main()
