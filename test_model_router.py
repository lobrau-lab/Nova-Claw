import unittest

from core.harness import get_harness_profile
from core.model_router import classify_task, hot_swap_select, prima_route, route_model
from core.residency import ModelResidencyManager


class ModelRouterTests(unittest.TestCase):
    def test_routes_deep_reasoning(self):
        self.assertEqual(route_model("debug the root cause of this architecture failure")["model"], "gemma4-26b")

    def test_routes_structured_tools(self):
        self.assertEqual(route_model("produce a JSON schema and tool call")["model"], "gpt-oss")

    def test_routes_general_work_to_gemma4(self):
        self.assertEqual(route_model("refactor this Python module")["model"], "gemma4")

    def test_routes_low_memory_to_evr_local(self):
        self.assertEqual(route_model("continue under low memory", {"avail_ram_mb": 1000})["model"], "evr-local")

    def test_prima_route_coding_vs_conversation(self):
        code_res = prima_route("fix the bug in core/model_router.py")
        self.assertEqual(code_res["target"], "CODING")
        self.assertGreaterEqual(code_res["confidence"], 0.85)
        chat_res = prima_route("Explain how sleep consolidates memory in simple terms.")
        self.assertEqual(chat_res["target"], "CONVERSATION")

    def test_prima_route_history_continuity(self):
        hist = [{"role": "user", "content": "refactor `foo.py`"}, {"role": "assistant", "content": "Updated foo.py"}]
        res = prima_route("try again", history=hist)
        self.assertEqual(res["target"], "CODING")
        self.assertEqual(res["route_reason"], "history_coding_continuity")

    def test_hot_swap_select_failover_on_health_and_ram(self):
        decision = prima_route("debug this python traceback")
        res = hot_swap_select(
            decision,
            available_models=["gemma4-26b", "gpt-oss", "gemma4", "evr-local"],
            health={"gemma4-26b": False, "gpt-oss": True, "gemma4": True, "evr-local": True},
            metrics={"avail_ram_mb": 28000},
        )
        self.assertEqual(res["model"], "gpt-oss")
        self.assertTrue(res["fallback_used"])

        conv_decision = prima_route("Tell me a short story about a lighthouse.")
        conv_res = hot_swap_select(conv_decision, metrics={"avail_ram_mb": 12000})
        self.assertEqual(conv_res["model"], "gemma4")

    def test_variant_catalog_settings_reach_runtime_profiles(self):
        self.assertEqual(get_harness_profile("gemma4").kv_cache_slots, 6)
        self.assertEqual(get_harness_profile("gemma4-26b").kv_cache_slots, 8)
        self.assertEqual(get_harness_profile("evr-local").kv_cache_slots, 8)

    def test_switching_loaded_model_clears_residency(self):
        manager = ModelResidencyManager(model_name="old")
        self.assertTrue(manager.is_model_loaded())
        manager.switch_model("new", "omlx")
        self.assertIsNone(ModelResidencyManager._model)
        self.assertEqual(manager.model_name, "new")
        ModelResidencyManager.reset_residency()


if __name__ == "__main__":
    unittest.main()
