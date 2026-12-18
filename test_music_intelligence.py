#!/usr/bin/env python3
"""Acceptance & regression suite for UAI-2 Stage 3 Musical Intent Compiler, Fusion Engine & UMR Editor."""

import unittest
from fractions import Fraction

from skills.math_composer import MusicalProject, Pitch, SCALES, UMRNote, bjorklund, is_in_scale
from skills.music_intelligence import (
    IntentConflictError,
    LyricVector,
    Region,
    TransformOp,
    UMREditor,
    analyze_lyrics,
    compile_musical_intent,
    fuse_harmony,
    fuse_motifs,
    fuse_rhythms,
)


class TestMusicIntelligenceStage3(unittest.TestCase):
    def _sample_project(self) -> MusicalProject:
        return MusicalProject(
            project_id="proj_stage3",
            tempo_bpm=140,
            meter=(4, 4),
            key_root="D",
            scale_name="natural_minor",
            owner_scope="local:tk:music",
            notes=[
                UMRNote("n_lead_1", Fraction(0, 1), Fraction(1, 2), Pitch(62), 90, "normal", "lead", "synth"),
                UMRNote("n_lead_2", Fraction(1, 2), Fraction(1, 2), Pitch(65), 92, "normal", "lead", "synth"),
                UMRNote("n_drum_1", Fraction(0, 1), Fraction(1, 4), Pitch(36), 100, "staccato", "drums", "kit"),
                UMRNote("n_bass_1", Fraction(0, 1), Fraction(1, 2), Pitch(38), 95, "normal", "bass", "sub"),
            ],
            provenance={"seed": 89123, "rng_algorithm": "splitmix64"},
        )

    def test_intent_compiler_parses_and_rejects_contradictions(self):
        plan = compile_musical_intent(
            "Preserve lead melody identity, introduce a half-time breakdown, and make drums and bass more aggressive",
            seed=777,
        )
        self.assertIn("lead_melody_identity", plan.preserve)
        op_types = {t.op_type for t in plan.transformations}
        self.assertIn("half_time", op_types)
        self.assertIn("velocity_scale", op_types)

        # Contradiction: preserve lead melody AND delete lead -> MUST reject
        with self.assertRaises(IntentConflictError):
            compile_musical_intent("Preserve lead melody identity and delete lead")

        # Ambiguous / empty intent -> MUST reject
        with self.assertRaises(IntentConflictError):
            compile_musical_intent("make it vibe better somehow")

    def test_motif_fusion_deterministic_in_scale_with_provenance(self):
        a = [
            UMRNote("a0", Fraction(0, 1), Fraction(1, 2), Pitch(62), 90, "normal", "lead", "synth"),
            UMRNote("a1", Fraction(1, 2), Fraction(1, 2), Pitch(65), 90, "normal", "lead", "synth"),
        ]
        b = [
            UMRNote("b0", Fraction(0, 1), Fraction(1, 4), Pitch(69), 100, "staccato", "lead", "synth"),
            UMRNote("b1", Fraction(1, 4), Fraction(3, 4), Pitch(67), 96, "normal", "lead", "synth"),
        ]
        r1 = fuse_motifs(a, b, root_pc=2, scale=SCALES["natural_minor"], blend=0.5, seed=42)
        r2 = fuse_motifs(a, b, root_pc=2, scale=SCALES["natural_minor"], blend=0.5, seed=42)
        self.assertEqual(r1.fusion_hash, r2.fusion_hash)
        self.assertEqual(len(r1.notes), 2)
        for n, pv in zip(r1.notes, r1.source_provenance):
            self.assertTrue(is_in_scale(n.pitch.midi, root_pc=2, scale=SCALES["natural_minor"]))
            self.assertEqual(len(pv["source_ids"]), 2)

    def test_harmonic_and_rhythmic_fusion_invariants(self):
        hf1 = fuse_harmony(["Dm", "Bb", "C", "Gm"], ["Dm", "F", "Gm", "A"], mode="interleave", seed=99)
        hf2 = fuse_harmony(["Dm", "Bb", "C", "Gm"], ["Dm", "F", "Gm", "A"], mode="interleave", seed=99)
        self.assertEqual(hf1.fusion_hash, hf2.fusion_hash)
        self.assertEqual(hf1.progression, ("Dm", "F", "C", "A"))
        self.assertLessEqual(hf1.max_root_leap_semitones, 7)

        rf = fuse_rhythms(bjorklund(3, 8, 0), bjorklund(5, 12, 0), mode="union")
        self.assertEqual(rf.period, 24)  # lcm(8, 12) = 24
        self.assertGreater(rf.density, 0.0)
        self.assertLessEqual(rf.density, 1.0)

    def test_non_destructive_editor_undo_and_deterministic_replay(self):
        orig = self._sample_project()
        orig_hash = orig.canonical_hash()
        ed = UMREditor(orig)

        plan = compile_musical_intent(
            "Preserve lead melody identity, half-time drums, make drums and bass more aggressive",
            seed=101,
        )
        updated, rec = ed.apply_plan(plan)

        # Original project must remain completely untouched
        self.assertEqual(orig.canonical_hash(), orig_hash)
        self.assertNotEqual(updated.canonical_hash(), orig_hash)
        self.assertEqual(rec.before_hash, orig_hash)
        self.assertEqual(rec.after_hash, updated.canonical_hash())
        self.assertIn("n_drum_1", rec.affected_event_ids)
        self.assertNotIn("n_lead_1", rec.affected_event_ids)

        # Undo restores exact original hash
        restored = ed.undo()
        self.assertEqual(restored.canonical_hash(), orig_hash)

        # Deterministic replay reproduces exact updated hash
        replayed = UMREditor.replay(orig, [plan])
        self.assertEqual(replayed.canonical_hash(), updated.canonical_hash())

    def test_lyric_vector_6d_no_composite_and_pareto(self):
        lines = [
            "Neon rain on rusted wire in the night",
            "Cold static echoes under silver light",
            "Shadows climb the iron bridge of stone",
            "Thunder breaks the silence all alone",
        ]
        v1 = analyze_lyrics(lines, theme_keywords=["neon", "rain", "iron", "thunder"])
        v2 = analyze_lyrics(lines, theme_keywords=["neon", "rain", "iron", "thunder"])
        self.assertEqual(v1, v2)
        self.assertEqual(len(v1.as_vector()), 6)
        self.assertGreater(v1.rhyme, 0.5)
        self.assertGreater(v1.imagery, 0.5)
        self.assertEqual(v1.concept, 0.75)  # 3 of 4 lines match explicit theme_keywords
        d = v1.to_dict()
        self.assertEqual(d["dimensions"], ["R", "F", "I", "N", "C", "O"])
        self.assertNotIn("score", d)
        self.assertNotIn("composite", d)

        # Pareto dominance vs. non-comparable vectors
        hi = LyricVector(0.9, 0.8, 0.7, 0.8, 0.9, 0.85)
        lo = LyricVector(0.8, 0.8, 0.7, 0.7, 0.8, 0.80)
        mixed = LyricVector(0.95, 0.5, 0.7, 0.8, 0.9, 0.85)
        self.assertTrue(hi.dominates(lo))
        self.assertFalse(lo.dominates(hi))
        self.assertFalse(hi.dominates(mixed))
        self.assertFalse(mixed.dominates(hi))
        self.assertEqual(hi.delta(lo)["rhyme"], 0.1)

        # Bounds enforcement
        with self.assertRaises(ValueError):
            LyricVector(1.2, 0.5, 0.5, 0.5, 0.5, 0.5)
        with self.assertRaises(ValueError):
            LyricVector(float("nan"), 0.5, 0.5, 0.5, 0.5, 0.5)


if __name__ == "__main__":
    unittest.main()
