import unittest

from core.uniqueness_engine import RepeatEscalator
from voice.assistant import NovaVoiceAssistant


class RepeatEscalatorTests(unittest.TestCase):
    def test_repeat_detection_and_lens_rotation(self):
        esc = RepeatEscalator(enabled=True, force_llm_on_repeat=2)
        prompt = "Explain resonance in sound design"
        self.assertFalse(esc.should_force_llm(prompt))
        self.assertEqual(esc.build_escalation_directive(prompt), "")

        esc.record_answer(prompt, "Resonance amplifies frequencies near a natural mode.")
        # Attempt 2 sits in the 0-token fast-path reframe window (mutate_fastpath_response),
        # so it must NOT force the LLM yet; the directive still applies on LLM-bound turns.
        self.assertFalse(esc.should_force_llm(prompt))
        d2 = esc.build_escalation_directive(prompt)
        self.assertIn("Repeat Attempt #2", d2)
        self.assertIn("Contrarian / Edge-Case Lens", d2)
        self.assertIn("Resonance amplifies frequencies", d2)

        esc.record_answer(prompt, "Contrarian take: uncontrolled resonance muddies mixes.")
        self.assertTrue(esc.should_force_llm(prompt))
        d3 = esc.build_escalation_directive(prompt)
        self.assertIn("Repeat Attempt #3", d3)
        self.assertIn("Systems-Engineering Lens", d3)

    def test_punctuation_and_case_variants_count_as_repeats(self):
        esc = RepeatEscalator(enabled=True)
        esc.record_answer("what is the capital of france", "Paris.")
        # Same normalized prompt despite punctuation/case drift
        self.assertEqual(esc.peek_count("What is the capital of France?"), 1)
        self.assertFalse(esc.should_force_llm("What is the capital of France?"))
        esc.record_answer("WHAT IS THE CAPITAL OF FRANCE", "Paris is the capital.")
        self.assertTrue(esc.should_force_llm("what is the capital of france?!"))

    def test_fastpath_mutation_avoids_verbatim_self_plagiarism(self):
        esc = RepeatEscalator(enabled=True, force_llm_on_repeat=3)
        esc.record_answer("hi", "Hello! I'm ready to help.")
        mutated = esc.mutate_fastpath_response("hi", "Hello! I'm ready to help.")
        self.assertNotEqual(mutated, "Hello! I'm ready to help.")
        self.assertIn("Repeat #2 detected", mutated)

    def test_assistant_unique_command(self):
        assistant = NovaVoiceAssistant.__new__(NovaVoiceAssistant)
        assistant.history = []
        assistant.last_stats = {}
        assistant.repeat_escalator = RepeatEscalator(enabled=True)

        off_out = assistant.process_command("/unique off", voice_output=False)
        self.assertIn("OFF", off_out)
        self.assertFalse(assistant.repeat_escalator.enabled)

        on_out = assistant.process_command("/unique on", voice_output=False)
        self.assertIn("ON", on_out)
        self.assertTrue(assistant.repeat_escalator.enabled)

        stats_out = assistant.process_command("/unique status", voice_output=False)
        self.assertIn('"enabled": true', stats_out)


if __name__ == "__main__":
    unittest.main()
