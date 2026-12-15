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
    analyze_obsidian_vault,
    discover_obsidian_vaults,
    docx_to_markdown,
    import_docx_to_obsidian,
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

    def test_docx_import_and_vault_grouping_and_overlooked_links(self):
        import zipfile

        with tempfile.TemporaryDirectory(dir="/tmp") as tmp:
            tmp_path = Path(tmp)
            vault = tmp_path / "Vault"
            (vault / ".obsidian").mkdir(parents=True)
            docx_file = tmp_path / "ChordTheory.docx"
            doc_xml = (
                '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
                '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main" '
                'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">'
                "<w:body>"
                '<w:p><w:pPr><w:pStyle w:val="Heading1"/></w:pPr><w:r><w:t>Modal Harmony Guide</w:t></w:r></w:p>'
                '<w:p><w:r><w:rPr><w:b/></w:rPr><w:t>Dorian</w:t></w:r>'
                '<w:r><w:t> mode uses a raised sixth interval in minor chord progressions.\u00a0</w:t></w:r></w:p>'
                '<w:p><w:pPr><w:numPr><w:ilvl w:val="0"/></w:numPr></w:pPr>'
                '<w:r><w:t>Try Dm7 to G7 vamp for chorus melody</w:t></w:r></w:p>'
                '<w:p><w:hyperlink r:id="rId1"><w:r><w:t>Reference</w:t></w:r></w:hyperlink></w:p>'
                "</w:body></w:document>"
            )
            rels_xml = (
                '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
                '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
                '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/hyperlink" '
                'Target="https://example.com/harmony" TargetMode="External"/>'
                "</Relationships>"
            )
            with zipfile.ZipFile(docx_file, "w") as zf:
                zf.writestr("word/document.xml", doc_xml)
                zf.writestr("word/_rels/document.xml.rels", rels_xml)

            title, md = docx_to_markdown(docx_file)
            self.assertEqual(title, "Modal Harmony Guide")
            self.assertIn("# Modal Harmony Guide", md)
            self.assertIn("**Dorian** mode uses a raised sixth interval", md)
            self.assertIn("- Try Dm7 to G7 vamp for chorus melody", md)
            self.assertIn("[Reference](https://example.com/harmony)", md)
            self.assertNotIn("\u00a0", md)

            idx = IndexStore(db_path=tmp_path / "idx.db")
            imp = import_docx_to_obsidian(docx_file, vault, subfolder="Music", tags=["theory"], index_store=idx)
            self.assertEqual(imp["imported_count"], 1)
            self.assertEqual(imp["error_count"], 0)

            # Add two more notes: one related to Dorian/harmony/melody (unlinked!) and one coding note.
            write_obsidian_note(
                vault,
                "Songs/MidnightVamp.md",
                "# Midnight Vamp\nChorus melody built on Dorian mode raised sixth interval with Dm7 to G7 chord progression.\n",
                index_store=idx,
            )
            write_obsidian_note(
                vault,
                "Code/SwiftKernel.md",
                "# Swift Metal Kernel\nPython and Swift compiler pipeline for Apple Silicon Metal shaders.\n",
                index_store=idx,
            )

            report = analyze_obsidian_vault(vault, min_similarity=0.15, write_moc=True, apply_links=True, index_store=idx)
            self.assertEqual(report["total_notes"], 3)
            self.assertIn("Music & Audio", report["categories"])
            self.assertIn("Coding & Engineering", report["categories"])
            self.assertGreaterEqual(report["suggested_links_count"], 1)
            top = report["suggested_links"][0]
            self.assertEqual({top["title_a"], top["title_b"]}, {"Modal Harmony Guide", "Midnight Vamp"})
            self.assertTrue(Path(report["moc_path"]).is_file())
            self.assertIn("## Overlooked Connections", Path(report["moc_path"]).read_text(encoding="utf-8"))
            self.assertIn("[[MidnightVamp]]", (vault / "Music" / "ChordTheory.md").read_text(encoding="utf-8"))

            # Idempotency: running apply_links again must not duplicate links.
            report2 = analyze_obsidian_vault(vault, min_similarity=0.15, apply_links=True, index_store=idx)
            self.assertEqual(report2["suggested_links_count"], 0)
            self.assertEqual(report2["linked_notes_updated"], [])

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
