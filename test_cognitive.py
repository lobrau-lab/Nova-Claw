#!/usr/bin/env python3
"""Unit tests for core/cognitive.py and its integration in NovaVoiceAssistant."""

import tempfile
import unittest
from pathlib import Path

import config
from core.cognitive import (
    AttentionSelector,
    GoalManager,
    ObservationProcessor,
    PerceptionLayer,
    Planner,
    ReflectionEngine,
    RewardEvaluator,
    WorkingMemory,
    WorldModel,
)
from voice.assistant import NovaVoiceAssistant


class TestCognitiveArchitecture(unittest.TestCase):
    def test_working_memory_bounded_eviction(self):
        wm = WorkingMemory(max_slots=2, max_observations=2)
        wm.set("low", "a", salience=0.1)
        wm.set("high", "b", salience=0.9)
        wm.set("mid", "c", salience=0.5)
        self.assertIsNone(wm.get("low"))
        self.assertEqual(wm.get("high"), "b")
        self.assertEqual(wm.get("mid"), "c")

    def test_perception_and_world_model_reconciliation(self):
        perc = PerceptionLayer(ObservationProcessor())
        wm = WorldModel()
        obs_in = perc.ingest_input("write /tmp/demo.txt", modality="text")
        self.assertFalse(obs_in.untrusted)
        self.assertIn("/tmp/demo.txt", obs_in.entities)

        pred = wm.predict_effect("write_file", {"path": "/tmp/demo.txt"})
        ok_obs = perc.process_tool_output("write_file", {"path": "/tmp/demo.txt"}, "Wrote 10 bytes to /tmp/demo.txt")
        self.assertTrue(wm.reconcile(pred, ok_obs))

        err_obs = perc.process_tool_output("write_file", {"path": "/tmp/demo.txt"}, "Error: permission denied")
        self.assertFalse(wm.reconcile(pred, err_obs))
        self.assertEqual(len(wm.prediction_errors), 1)

    def test_goal_manager_planner_attention_reward_reflection(self):
        gm = GoalManager()
        goal = gm.set_goal("build and test feature")
        self.assertEqual(gm.get_active().goal_id, goal.goal_id)

        plan = Planner().create_plan(goal.description)
        self.assertEqual(len(plan.steps), 3)
        plan.advance(success=True)
        self.assertEqual(plan.steps[0].status, "completed")
        self.assertEqual(plan.steps[1].status, "in_progress")

        attn = AttentionSelector()
        picked = attn.select(
            [
                {"content": "unrelated weather note", "importance": 5.0},
                {"content": "build and test feature checklist", "importance": 8.0},
            ],
            "build test feature",
            limit=1,
        )
        self.assertEqual(len(picked), 1)
        self.assertIn("feature", picked[0]["content"])

        ev = RewardEvaluator().evaluate_turn(completed=True, tool_calls=2, tool_errors=0, duration_sec=0.5)
        self.assertEqual(ev.score, 1.0)
        gm.complete_goal(goal.goal_id, success=True)
        self.assertEqual(gm.get_active().status, "completed")

        ref = ReflectionEngine()
        entry = ref.reflect(goal=goal, plan=plan, evaluation=ev, world_model=WorldModel())
        self.assertTrue(entry["completed"])
        self.assertIn("succeeded", entry["lesson"])

    def test_assistant_end_to_end_cognitive_loop(self):
        with tempfile.TemporaryDirectory() as tmp:
            orig_db = config.DB_PATH
            orig_app = config.APP_DIR
            try:
                config.APP_DIR = Path(tmp)
                config.DB_PATH = Path(tmp) / "mem.db"
                assistant = NovaVoiceAssistant(allow_shell=False, allow_mac_control=False)
                calls = {"n": 0}

                def fake_chat(messages, tools=None, max_tokens=256, temperature=0.2):
                    calls["n"] += 1
                    if calls["n"] == 1:
                        return {
                            "message": {
                                "content": "",
                                "tool_calls": [
                                    {
                                        "id": "call-1",
                                        "function": {
                                            "name": "memory_search",
                                            "arguments": {"query": "test"},
                                        },
                                    }
                                ],
                            }
                        }
                    return {"message": {"content": "Done checking memory."}}

                assistant.residency.chat = fake_chat
                out = assistant.process_command("check memory for test", voice_output=False)
                self.assertEqual(out, "Done checking memory.")
                self.assertEqual(assistant.last_evaluation["completed"], True)
                self.assertEqual(assistant.last_evaluation["tool_calls"], 1)
                self.assertEqual(assistant.last_evaluation["tool_errors"], 0)
                self.assertEqual(len(assistant.reflection.history), 1)
                self.assertEqual(assistant.goal_manager.get_active().status, "completed")
            finally:
                config.DB_PATH = orig_db
                config.APP_DIR = orig_app


if __name__ == "__main__":
    unittest.main()
