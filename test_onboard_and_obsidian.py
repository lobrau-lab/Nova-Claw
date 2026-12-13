#!/usr/bin/env python3
"""Tests for server/model discovery, Google/Kaggle fallback, permissions, onboarding, and Obsidian 2nd brain."""
from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import config
from core.index_store import IndexStore
from core.model_discovery import (
    apply_fastest_accurate_tuning,
    recommend_best_model,
)
from core.onboard import apply_onboard_defaults, run_onboard
from core.permissions import PermissionStore
from skills.obsidian_brain import (
    discover_obsidian_vaults,
    parse_obsidian_note,
    read_obsidian_note,
    search_obsidian_notes,
    sync_obsidian_vault,
    write_obsidian_note,
)


class OnboardPermissionsAndObsidianTests(unittest.TestCase):
    def test_permissions_workspace_overrides_global(self):
        with tempfile.TemporaryDirectory(dir="/tmp") as tmp:
            tmp_path = Path(tmp)
            ws_dir = tmp_path / "Songs"
            ws_dir.mkdir()
            perm_file = tmp_path / "permissions.json"
            with patch.object(config, "WORKSPACE_ROOTS", [config.APP_DIR]):
                store = PermissionStore(perm_file)
                store.set_global("web_search", True)
                store.set_global("file_write", False)
                store.assign_workspace(ws_dir, {"file_write": True, "shell_exec": False})

                reloaded = PermissionStore(perm_file)
                # Outside workspace: uses global policy
                ok_global_ws, _ = reloaded.check("web_search")
                ok_global_write, _ = reloaded.check("file_write", path=tmp_path / "other.txt")
                self.assertTrue(ok_global_ws)
                self.assertFalse(ok_global_write)

                # Inside workspace: workspace overrides global
                ok_ws_write, _ = reloaded.check("file_write", path=ws_dir / "note.md")
                ok_ws_shell, _ = reloaded.check("shell_exec", path=ws_dir / "note.md")
                self.assertTrue(ok_ws_write)
                self.assertFalse(ok_ws_shell)

    def test_recommend_best_model_uses_only_advertised_evr_models_and_applies_tuning(self):
        servers = [
            {"backend": "omlx", "available": True, "status": "available", "models": ["evr/auto", "evr/evr-model-a-chat"]},
        ]
        rec = recommend_best_model(
            goal="fastest_accurate",
            metrics={"avail_ram_mb": 20000.0, "total_ram_mb": 32768.0, "swap_used_mb": 0.0},
            servers=servers,
        )
        self.assertEqual(rec["recommended_key"], "evr-auto")
        self.assertEqual(rec["recommended_model"], "evr/auto")
        self.assertEqual(rec["recommended_backend"], "omlx")
        self.assertTrue(rec["recommended_verified"])
        self.assertEqual(rec["tuning"]["goal"], "fastest_accurate")

    def test_recommend_best_model_never_invents_an_unadvertised_model(self):
        servers = [
            {"backend": "omlx", "available": True, "status": "available", "models": ["evr/evr-model-b-code"]},
        ]
        rec = recommend_best_model(
            metrics={"avail_ram_mb": 12000.0, "total_ram_mb": 32768.0, "swap_used_mb": 0.0},
            servers=servers,
        )
        self.assertEqual(rec["recommended_model"], "evr/evr-model-b-code")
        self.assertTrue(rec["recommended_verified"])

    def test_obsidian_vault_discover_crawl_incremental_sync_and_write(self):
        with tempfile.TemporaryDirectory(dir="/tmp") as tmp:
            tmp_path = Path(tmp)
            vault = tmp_path / "SecondBrain"
            (vault / ".obsidian").mkdir(parents=True)
            note = vault / "Research" / "Mobius.md"
            note.parent.mkdir(parents=True)
            note.write_text(
                "---\ntitle: Mobius Audio\ntags: [dsp, music]\n---\n# Mobius Architecture\nLinks to [[Static Router]] #grunge\n",
                encoding="utf-8",
            )

            vaults = discover_obsidian_vaults(search_roots=[tmp_path])
            self.assertIn(vault.resolve(), vaults)

            parsed = parse_obsidian_note(note, vault)
            self.assertEqual(parsed["title"], "Mobius Audio")
            self.assertIn("dsp", parsed["tags"])
            self.assertIn("grunge", parsed["tags"])
            self.assertEqual(parsed["wikilinks"], ["Static Router"])

            idx = IndexStore(db_path=tmp_path / "idx.db")
            sync1 = sync_obsidian_vault(vault, index_store=idx)
            self.assertEqual((sync1["total_notes"], sync1["indexed"], sync1["skipped_unchanged"]), (1, 1, 0))

            sync2 = sync_obsidian_vault(vault, index_store=idx)
            self.assertEqual((sync2["total_notes"], sync2["indexed"], sync2["skipped_unchanged"]), (1, 0, 1))

            hits = search_obsidian_notes("Mobius", index_store=idx)
            self.assertEqual(len(hits), 1)
            self.assertEqual(hits[0]["title"], "Mobius Audio")

            read_back = read_obsidian_note(vault, "Research/Mobius.md")
            self.assertEqual(read_back["title"], "Mobius Audio")

            written = write_obsidian_note(vault, "Inbox/NewIdea", "# New Idea\nTest note", index_store=idx)
            self.assertTrue(Path(written["path"]).is_file())
            self.assertEqual(len(search_obsidian_notes("NewIdea", index_store=idx) or search_obsidian_notes("Test note", index_store=idx)), 1)

    def test_run_onboard_persists_and_applies_defaults(self):
        with tempfile.TemporaryDirectory(dir="/tmp") as tmp:
            tmp_path = Path(tmp)
            ws_dir = tmp_path / "MyProject"
            ws_dir.mkdir()
            vault = tmp_path / "Vault"
            (vault / ".obsidian").mkdir(parents=True)
            (vault / "Idea.md").write_text("# Idea\nSecond brain seed", encoding="utf-8")

            onboard_file = tmp_path / "onboard_config.json"
            perm_file = tmp_path / "permissions.json"
            answers = iter([
                "omlx",              # backend
                "",                  # accept recommended model
                "n",                 # global web_search = False
                "y",                 # global file_read
                "y",                 # global file_write
                "y",                 # global file_edit
                "n",                 # global shell_exec = False
                "y",                 # global obsidian_read
                "y",                 # global obsidian_write
                str(ws_dir),         # assign workspace
                "y",                 # ws file_read
                "y",                 # ws file_write
                "y",                 # ws file_edit
                "y",                 # ws shell_exec = True (overrides global False!)
                "y",                 # ws web_search
                str(vault),          # obsidian vault
                "y",                 # sync now
            ])

            with patch.object(config, "WORKSPACE_ROOTS", [config.APP_DIR]), \
                 patch.object(config, "MODEL_STATE_PATH", tmp_path / "model_state.json"), \
                 patch.object(config, "INDEX_DB_PATH", tmp_path / "idx.db"), \
                 patch.object(config, "DEFAULT_MODEL", config.DEFAULT_MODEL), \
                 patch.object(config, "EMBEDDED_MODEL", config.EMBEDDED_MODEL), \
                 patch.object(config, "MODEL_BACKEND", config.MODEL_BACKEND), \
                 patch.object(config, "MLX_MODEL_PATH", config.MLX_MODEL_PATH), \
                 patch.object(config, "OBSIDIAN_VAULTS", list(config.OBSIDIAN_VAULTS)), \
                 patch("core.model_discovery.get_system_metrics", return_value={"avail_ram_mb": 20000.0, "total_ram_mb": 32768.0}), \
                 patch("core.model_discovery.discover_inference_servers", return_value=[
                     {"backend": "omlx", "available": True, "status": "available", "endpoint": config.OMLX_URL, "models": ["evr/auto", "evr/evr-model-a-chat"]},
                 ]):
                res = run_onboard(
                    interactive=True,
                    input_fn=lambda _prompt: next(answers),
                    output_fn=lambda _msg: None,
                    onboard_path=onboard_file,
                    permissions_path=perm_file,
                )
                applied = apply_onboard_defaults(onboard_path=onboard_file, permissions_path=perm_file)

            self.assertEqual(res["config"]["backend"], "omlx")
            self.assertEqual(res["config"]["model"], "evr/auto")
            self.assertEqual(applied["model"], "evr/auto")
            pstore = PermissionStore(perm_file)
            self.assertFalse(pstore.check("shell_exec")[0])
            self.assertTrue(pstore.check("shell_exec", path=ws_dir / "run.py")[0])


if __name__ == "__main__":
    unittest.main()
