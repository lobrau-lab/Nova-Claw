import unittest

from core.harness import get_harness_profile
from core.model_router import classify_task, route_model
from core.residency import ModelResidencyManager


class ModelRouterTests(unittest.TestCase):
    def test_routes_deep_reasoning(self):
        self.assertEqual(route_model("debug the root cause of this architecture failure")["model"], "deepseek")

    def test_routes_structured_tools(self):
        self.assertEqual(route_model("produce a JSON schema and tool call")["model"], "gpt-oss")

    def test_routes_general_work_to_qwen35(self):
        self.assertEqual(route_model("refactor this Python module")["model"], "qwen3.5")

    def test_routes_low_memory_to_qwen25(self):
        self.assertEqual(route_model("continue under low memory", {"avail_ram_mb": 1000})["model"], "qwen2.5")

    def test_variant_catalog_settings_reach_runtime_profiles(self):
        self.assertEqual(get_harness_profile("qwen2.5").kv_cache_slots, 8)
        self.assertEqual(get_harness_profile("qwen3.5").kv_cache_slots, 10)

    def test_switching_loaded_model_clears_residency(self):
        manager = ModelResidencyManager(model_name="old")
        ModelResidencyManager._model = object()
        ModelResidencyManager._processor = object()
        ModelResidencyManager._model_name = "old"
        manager.switch_model("new", "embedded")
        self.assertIsNone(ModelResidencyManager._model)
        self.assertEqual(manager.model_name, "new")
        ModelResidencyManager.reset_residency()


if __name__ == "__main__":
    unittest.main()
