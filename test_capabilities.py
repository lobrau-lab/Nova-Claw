import unittest
import time
import json

from core.capabilities import CapabilityError, CapabilityRegistry, CapabilitySpec
from core.tool_contracts import HealthResult, ToolContext, ToolResult
from core.tool_loader import build_capability_registry
from skills.registry import SkillRegistry
from voice.assistant import NovaVoiceAssistant
from integrations.pure_generators import register_pure_generators


class CapabilitiesTests(unittest.TestCase):
    def test_pure_generators_are_registered_and_deterministic(self):
        registry = CapabilityRegistry()
        register_pure_generators(registry)
        first = registry.execute("creative.generate_sci_fi", {"seed": 7, "length": 2})
        second = registry.execute("creative.generate_sci_fi", {"seed": 7, "length": 2})
        self.assertTrue(first.ok)
        self.assertEqual(first.value, second.value)

    def test_unknown_capability_fails_closed(self):
        result = CapabilityRegistry().execute("missing", {})
        self.assertFalse(result.ok)
        self.assertIn("unknown capability", result.error)

    def test_write_requires_approval(self):
        class Adapter:
            def healthcheck(self):
                return HealthResult(True)

            def execute(self, args, context):
                return ToolResult(True, value="changed")

        registry = CapabilityRegistry()
        registry.register(
            CapabilitySpec("write.test", "test", {"type": "object"}, {"type": "string"}, "write"),
            Adapter(),
        )
        denied = registry.execute("write.test", {})
        self.assertFalse(denied.ok)
        self.assertEqual(denied.error, "approval required")
        allowed = registry.execute("write.test", {}, ToolContext("darwin", lambda *_: True))
        self.assertTrue(allowed.ok)

    def test_duplicate_and_invalid_specs_rejected(self):
        registry = CapabilityRegistry()
        spec = CapabilitySpec("x", "x", {}, {}, "read")
        class Adapter:
            def healthcheck(self): return HealthResult(True)
            def execute(self, args, context): return ToolResult(True)
        registry.register(spec, Adapter())
        with self.assertRaises(CapabilityError):
            registry.register(spec, Adapter())

    def test_adapter_timeout_is_reported(self):
        class SlowAdapter:
            def healthcheck(self):
                return HealthResult(True)

            def execute(self, args, context):
                time.sleep(0.1)
                return ToolResult(True)

        registry = CapabilityRegistry()
        registry.register(CapabilitySpec("slow", "slow", {"type": "object"}, {}, "read", timeout_seconds=0.01), SlowAdapter())
        result = registry.execute("slow", {})
        self.assertFalse(result.ok)
        self.assertIn("timed out", result.error)

    def test_reviewed_capability_is_bridged_to_live_skill_registry(self):
        assistant = NovaVoiceAssistant.__new__(NovaVoiceAssistant)
        assistant.capabilities = build_capability_registry()
        assistant.registry = SkillRegistry()
        assistant._register_capability_skills()
        result = assistant.registry.execute(
            "creative.generate_sci_fi",
            {"seed": 3, "length": 1},
        )
        self.assertFalse(result.startswith("Error:"))
        self.assertIsInstance(json.loads(result), str)


if __name__ == "__main__":
    unittest.main()
