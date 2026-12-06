#!/usr/bin/env python3
"""Unit tests for claw-config, system CLI discovery, generic MCP client, audio studio, self_patch, and minutes keeper."""
from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import config
from core.arbiter import ArbiterStore
from core.index_store import IndexStore
from core.mcp_client import MCPRegistry, call_mcp_tool, list_mcp_tools
from core.onboard import reset_all_config, save_last_run_defaults, show_all_config
from core.self_improve import self_inspect, self_patch_with_gate
from core.supervisor import SqliteWriterActor
from skills.audio_studio import discover_audio_studios, probe_audio_file
from skills.system_discovery import discover_system_tools, search_system_tools
from voice.minutes import MinutesKeeper


class UpgradesTests(unittest.TestCase):
    def test_claw_config_save_last_show_and_reset(self):
        with tempfile.TemporaryDirectory(dir="/tmp") as tmp:
            tmp_path = Path(tmp)
            onb = tmp_path / "onboard_config.json"
            perm = tmp_path / "permissions.json"
            mstate = tmp_path / "model_state.json"
            lrun = tmp_path / "last_run_state.json"
            with patch.object(config, "ONBOARD_CONFIG_PATH", onb), \
                 patch.object(config, "PERMISSIONS_PATH", perm), \
                 patch.object(config, "MODEL_STATE_PATH", mstate), \
                 patch.object(config, "LAST_RUN_STATE_PATH", lrun), \
                 patch.object(config, "DEFAULT_MODEL", "mlx-community/gemma-4-E4B-it-4bit"), \
                 patch.object(config, "EMBEDDED_MODEL", "mlx-community/gemma-4-E4B-it-4bit"), \
                 patch.object(config, "MODEL_BACKEND", "embedded"), \
                 patch.object(config, "MLX_MODEL_PATH", "mlx-community/gemma-4-E4B-it-4bit"), \
                 patch("core.model_discovery.get_system_metrics", return_value={"avail_ram_mb": 16000.0, "total_ram_mb": 32768.0}), \
                 patch("core.model_discovery.discover_inference_servers", return_value=[
                     {"backend": "embedded", "available": True, "status": "available", "endpoint": "in-process", "models": []},
                     {"backend": "omlx", "available": False, "status": "unavailable", "endpoint": config.OMLX_URL, "models": []},
                     {"backend": "mlx", "available": False, "status": "missing_package", "endpoint": "in-process", "models": []},
                     {"backend": "ollama", "available": False, "status": "unavailable", "endpoint": config.OLLAMA_URL, "models": []},
                 ]):
                saved = save_last_run_defaults(last_input="check", last_output="ok", onboard_path=onb, last_run_path=lrun)
                self.assertEqual(saved["last_input"], "check")
                shown = show_all_config()
                self.assertEqual(shown["active_model"], "mlx-community/gemma-4-E4B-it-4bit")
                reset = reset_all_config(prefer_google=True)
                self.assertEqual(reset["config"]["model"], "mlx-community/gemma-4-E4B-it-4bit")

    def test_system_discovery_indexes_clis_and_apps(self):
        with tempfile.TemporaryDirectory(dir="/tmp") as tmp:
            tmp_path = Path(tmp)
            idx = IndexStore(db_path=tmp_path / "idx.db")
            res = discover_system_tools(candidates=("python3", "git"), include_help=False, index_store=idx)
            self.assertGreaterEqual(res["cli_count"], 1)
            hits = search_system_tools("python3", index_store=idx)
            self.assertTrue(any(h["name"] == "cli:python3" for h in hits))

    def test_generic_mcp_stdio_list_and_call(self):
        with tempfile.TemporaryDirectory(dir="/tmp") as tmp:
            tmp_path = Path(tmp)
            srv_script = tmp_path / "mock_mcp.py"
            srv_script.write_text(
                "import json, sys\n"
                "for line in sys.stdin:\n"
                "    req = json.loads(line)\n"
                "    m = req.get('method')\n"
                "    if m == 'initialize':\n"
                "        print(json.dumps({'jsonrpc': '2.0', 'id': req['id'], 'result': {'protocolVersion': '2024-11-05'}}))\n"
                "    elif m == 'tools/list':\n"
                "        print(json.dumps({'jsonrpc': '2.0', 'id': req['id'], 'result': {'tools': [{'name': 'ping', 'description': 'Ping'}]}}))\n"
                "    elif m == 'tools/call':\n"
                "        print(json.dumps({'jsonrpc': '2.0', 'id': req['id'], 'result': {'echo': req['params']['arguments']}}))\n",
                encoding="utf-8",
            )
            reg = MCPRegistry(path=tmp_path / "mcp_servers.json")
            reg.register("mock-studio", transport="stdio", command=[sys.executable, str(srv_script)])
            tools = list_mcp_tools("mock-studio", registry=reg)
            self.assertEqual(tools[0]["name"], "ping")
            out = call_mcp_tool("mock-studio", "ping", {"bpm": 128}, registry=reg)
            self.assertEqual(out["echo"], {"bpm": 128})

    def test_audio_studio_discovery_and_stat_probe(self):
        with tempfile.TemporaryDirectory(dir="/tmp") as tmp:
            tmp_path = Path(tmp)
            fake_app_dir = tmp_path / "Apps"
            fake_app_dir.mkdir()
            (fake_app_dir / "ACE Studio.app").mkdir()
            sample = tmp_path / "take1.wav"
            sample.write_bytes(b"RIFF0000WAVE")
            studios = discover_audio_studios(app_dirs=[fake_app_dir])
            self.assertEqual(studios["studio_apps"][0]["name"], "ACE Studio")
            with patch.object(config, "WORKSPACE_ROOTS", [tmp_path.resolve()]):
                probed = probe_audio_file(str(sample))
            self.assertEqual(probed["path"], str(sample.resolve()))

    def test_self_patch_with_gate_rolls_back_on_failing_test_and_promotes_on_pass(self):
        with tempfile.TemporaryDirectory(dir="/tmp") as tmp:
            tmp_path = Path(tmp)
            target = tmp_path / "mod.py"
            target.write_text("VALUE = 1\n", encoding="utf-8")
            test_file = tmp_path / "test_mod.py"
            test_file.write_text(
                "import unittest, mod\n"
                "class T(unittest.TestCase):\n"
                "    def test_val(self): self.assertEqual(mod.VALUE, 2)\n",
                encoding="utf-8",
            )
            writer = SqliteWriterActor(db_path=tmp_path / "arb.db")
            try:
                arb = ArbiterStore(writer)
                with patch.object(config, "APP_DIR", tmp_path):
                    info = self_inspect(arbiter=arb)
                    self.assertEqual(info["python_modules"], 2)

                    # Failing edit (VALUE = 99) -> rolls back file and Arbiter epoch
                    bad = self_patch_with_gate("mod.py", "VALUE = 1", "VALUE = 99", test_modules=("test_mod",), arbiter=arb)
                    self.assertEqual(bad["status"], "ROLLED_BACK")
                    self.assertTrue(bad["rolled_back"])
                    self.assertEqual(target.read_text(encoding="utf-8"), "VALUE = 1\n")
                    self.assertEqual(arb.get_metrics()["rollback_epochs"], 1)

                    # Passing edit (VALUE = 2) -> promoted
                    good = self_patch_with_gate("mod.py", "VALUE = 1", "VALUE = 2", test_modules=("test_mod",), arbiter=arb)
                    self.assertEqual(good["status"], "PROMOTED")
                    self.assertEqual(target.read_text(encoding="utf-8"), "VALUE = 2\n")
            finally:
                writer.close()

    def test_minutes_keeper_classifies_and_saves_to_obsidian_and_desktop(self):
        with tempfile.TemporaryDirectory(dir="/tmp") as tmp:
            tmp_path = Path(tmp)
            vault = tmp_path / "Vault"
            (vault / ".obsidian").mkdir(parents=True)
            mk = MinutesKeeper(title="Session_1")
            self.assertEqual(mk.add_utterance("We decided to use Gemma 4 E4B."), "decision")
            self.assertEqual(mk.add_utterance("TODO: wire MCP server for ACE Studio."), "action")
            self.assertEqual(mk.add_utterance("Should we run on oMLX?"), "question")
            self.assertEqual(mk.add_utterance("Latency stayed around 38 tok/s."), "note")

            idx = IndexStore(db_path=tmp_path / "idx.db")
            with patch.object(config, "DESKTOP_STORAGE_DIR", tmp_path / "DesktopNotes"):
                res = mk.finalize(obsidian_vault=vault, index_store=idx)
            self.assertEqual(res["counts"], {"decisions": 1, "actions": 1, "questions": 1, "notes": 1})
            self.assertTrue(Path(res["desktop_path"]).is_file())
            self.assertTrue(Path(res["obsidian"]["path"]).is_file())

    def test_config_snapshot_manager_verify_profiles_lock_backup_and_redaction(self):
        import os
        from core.config_manager import ConfigLockedError, ConfigSnapshotManager
        from skills.system_discovery import inspect_system_tool

        with tempfile.TemporaryDirectory(dir="/tmp") as tmp:
            tmp_path = Path(tmp)
            snap_file = tmp_path / "config_snapshot.json"
            onb_file = tmp_path / "onboard_config.json"
            perm_file = tmp_path / "permissions.json"
            mstate_file = tmp_path / "model_state.json"

            with patch.dict(os.environ, {"OMLX_API_KEY": "super-secret-999", "NOVA_MODEL_ROUTING": "auto"}), \
                 patch.object(config, "APP_DIR", tmp_path), \
                 patch.object(config, "ONBOARD_CONFIG_PATH", onb_file), \
                 patch.object(config, "PERMISSIONS_PATH", perm_file), \
                 patch.object(config, "MODEL_STATE_PATH", mstate_file), \
                 patch.object(config, "DEFAULT_MODEL", config.DEFAULT_MODEL), \
                 patch.object(config, "EMBEDDED_MODEL", config.EMBEDDED_MODEL), \
                 patch.object(config, "MODEL_BACKEND", config.MODEL_BACKEND), \
                 patch.object(config, "MLX_MODEL_PATH", config.MLX_MODEL_PATH), \
                 patch("core.model_discovery.get_system_metrics", return_value={"avail_ram_mb": 16000.0, "total_ram_mb": 32768.0}), \
                 patch("core.model_discovery.discover_inference_servers", return_value=[
                     {"backend": "embedded", "available": True, "status": "available", "endpoint": "in-process", "models": []},
                     {"backend": "omlx", "available": False, "status": "unavailable", "endpoint": config.OMLX_URL, "models": []},
                     {"backend": "mlx", "available": False, "status": "missing_package", "endpoint": "in-process", "models": []},
                     {"backend": "ollama", "available": False, "status": "unavailable", "endpoint": config.OLLAMA_URL, "models": []},
                 ]):
                mgr = ConfigSnapshotManager(snapshot_path=snap_file)
                ver = mgr.verify()
                self.assertTrue(ver["ok"])
                self.assertEqual(ver["snapshot"]["env_overrides"]["OMLX_API_KEY"], "[REDACTED]")
                self.assertEqual(ver["snapshot"]["env_overrides"]["NOVA_MODEL_ROUTING"], "auto")

                applied = mgr.apply_profile("accurate")
                self.assertEqual(applied["applied_profile"], "accurate")
                self.assertTrue(applied["snapshot"]["profile_settings"]["enable_thinking"])

                mgr.lock()
                with self.assertRaises(ConfigLockedError):
                    mgr.apply_profile("fast")
                mgr.unlock()

                reset_res = mgr.reset(prefer_google=True)
                self.assertTrue(Path(reset_res["backup_path"]).is_file())
                self.assertTrue(reset_res["verified"]["ok"])

            idx = IndexStore(db_path=tmp_path / "tools_idx.db")
            discover_system_tools(candidates=("python3",), include_help=True, index_store=idx)
            inspected = inspect_system_tool("python3", index_store=idx)
            self.assertIsNotNone(inspected)
            self.assertEqual(inspected["parameters"]["category"], "runtime")
            self.assertIn("python", inspected["parameters"]["version"].lower())


if __name__ == "__main__":
    unittest.main()
