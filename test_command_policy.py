import os
import unittest
from unittest.mock import patch

from core.command_policy import inspect_command


class CommandPolicyTests(unittest.TestCase):
    def test_blocks_destructive_commands_without_approval(self):
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("NOVA_ALLOW_DESTRUCTIVE_COMMANDS", None)
            for cmd in (
                "rm -rf build",
                "rm single_file.txt",
                "rmdir old_dir",
                "find . -name '*.tmp' -delete",
                "git reset --hard HEAD",
                "python3 -c 'import os; os.remove(\"a.txt\")'",
            ):
                decision = inspect_command(cmd)
                self.assertFalse(decision.allowed, msg=f"expected block for: {cmd}")
                self.assertEqual(decision.category, "COMMAND_APPROVAL_REQUIRED")

    def test_blocks_external_commands_without_approval(self):
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("NOVA_ALLOW_EXTERNAL_COMMANDS", None)
            decision = inspect_command("git push origin main")
        self.assertFalse(decision.allowed)

    def test_allows_normal_workspace_commands(self):
        self.assertTrue(inspect_command("python3 -m unittest").allowed)

    def test_explicit_approval_allows_each_category(self):
        with patch.dict(os.environ, {
            "NOVA_ALLOW_DESTRUCTIVE_COMMANDS": "1",
            "NOVA_ALLOW_EXTERNAL_COMMANDS": "1",
        }):
            self.assertTrue(inspect_command("rm -rf build").allowed)
            self.assertTrue(inspect_command("git push origin main").allowed)

    def test_autonomous_skill_matching_without_slash_command(self):
        from skills.registry import Skill, SkillRegistry
        reg = SkillRegistry()
        reg.register(Skill("search_online", "Search live web for docs and facts.", {"type": "object", "properties": {"query": {"type": "string"}}}, lambda **_: "ok"))
        reg.register(Skill("process_audio_file", "Normalize loudness and EQ on audio wav files.", {"type": "object", "properties": {"input_path": {"type": "string"}}}, lambda **_: "ok"))
        matched = reg.match_skills("Please normalize loudness on my audio wav file", top_k=2)
        self.assertTrue(matched)
        self.assertEqual(matched[0].name, "process_audio_file")


if __name__ == "__main__":
    unittest.main()
