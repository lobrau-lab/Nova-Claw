#!/usr/bin/env python3
"""Mathematical invariant and reproducibility tests for skills/math_composer.py."""

import tempfile
import unittest
from fractions import Fraction
from pathlib import Path

from skills.math_composer import (
    CompositionConfig,
    MusicalProject,
    NoteEvent,
    Pitch,
    SplitMix64,
    UMRNote,
    assemble_composition,
    bjorklund,
    degree_to_midi,
    generate_drums,
    is_in_scale,
    midi_to_hz,
    motif_augment,
    motif_diminish,
    motif_invert,
    motif_retrograde,
    motif_transpose,
    polyrhythm_period,
    render_composition,
    subseed,
    substream_rng,
    to_umr_project,
)


class TestMathComposer(unittest.TestCase):
    def test_12tet_pitch_mapping_and_bounds(self):
        self.assertAlmostEqual(midi_to_hz(69), 440.0, places=6)
        self.assertAlmostEqual(midi_to_hz(57), 220.0, places=6)
        self.assertAlmostEqual(midi_to_hz(81), 880.0, places=6)
        with self.assertRaises(ValueError):
            midi_to_hz(-1)
        with self.assertRaises(ValueError):
            midi_to_hz(128)

    def test_bjorklund_euclidean_onsets_rotation_and_lcm(self):
        pat = bjorklund(3, 8, rotation=0)
        self.assertEqual(len(pat), 8)
        self.assertEqual(sum(pat), 3)

        pat_rot = bjorklund(3, 8, rotation=2)
        self.assertEqual(pat_rot, pat[-2:] + pat[:-2])

        self.assertEqual(bjorklund(0, 8), [0] * 8)
        self.assertEqual(bjorklund(8, 8), [1] * 8)
        self.assertEqual(polyrhythm_period(3, 4), 12)
        self.assertEqual(polyrhythm_period(6, 8), 24)

    def test_diatonic_motif_transforms_stay_in_scale(self):
        scale = (0, 2, 3, 5, 7, 8, 10)  # D minor
        root_midi = 62  # D4
        motif = [(0, 2), (2, 2), (4, 4)]

        for transformed in (
            motif_transpose(motif, 2),
            motif_invert(motif),
            motif_retrograde(motif),
            motif_augment(motif, 2),
            motif_diminish(motif, 2),
        ):
            for deg, dur in transformed:
                self.assertGreaterEqual(dur, 1)
                midi = degree_to_midi(root_midi, scale, deg)
                self.assertTrue(is_in_scale(midi, root_pc=2, scale=scale))

    def test_substream_rng_independence(self):
        r_drums_a = substream_rng(89123, "drums", 0)
        r_drums_b = substream_rng(89123, "drums", 0)
        r_lead = substream_rng(89123, "lead", 0)

        # Pulling from lead does not affect drums substream
        lead_vals = [r_lead.random() for _ in range(5)]
        drums_a = [r_drums_a.random() for _ in range(5)]
        drums_b = [r_drums_b.random() for _ in range(5)]

        self.assertEqual(drums_a, drums_b)
        self.assertNotEqual(drums_a, lead_vals)

    def test_assembler_keeps_bass_on_kick_and_resolves_minor2nd_clash(self):
        cfg = CompositionConfig()
        # Kick and Bass at tick 0 must BOTH survive; Lead at D#4 (63) clashes with D4 (62) in Harmony
        candidates = [
            NoteEvent("Drums", 9, 36, 0, 240, 110),
            NoteEvent("Bass", 0, 38, 0, 480, 100),       # D2
            NoteEvent("Harmony", 1, 62, 0, 1920, 80, source="chord:Dm"),  # D4
            NoteEvent("Lead", 2, 63, 0, 480, 90),        # Eb4 (1 semitone above D4)
        ]
        assembled = assemble_composition(cfg, candidates)
        tracks = {e.track for e in assembled}
        self.assertEqual(tracks, {"Drums", "Bass", "Harmony", "Lead"})

        lead = next(e for e in assembled if e.track == "Lead")
        self.assertTrue(is_in_scale(lead.pitch, root_pc=2, scale=cfg.scale))
        self.assertNotEqual(min((lead.pitch - 62) % 12, (62 - lead.pitch) % 12), 1)

    def test_config_validation_rejects_bad_transition_weights(self):
        cfg = CompositionConfig(harmony_transitions={"Dm": {"Bb": 0.5, "C": 0.2}})
        with self.assertRaises(ValueError):
            cfg.validate()

    def test_byte_identical_midi_reproducibility_and_smf_header(self):
        cfg = CompositionConfig(seed=424242, tempo=138, variation=0.3)
        with tempfile.TemporaryDirectory() as tmp:
            mid1 = Path(tmp) / "a.mid"
            mid2 = Path(tmp) / "b.mid"
            rec1 = Path(tmp) / "a.json"
            r1 = render_composition(cfg, output_midi=mid1, output_record=rec1)
            r2 = render_composition(cfg, output_midi=mid2)

            b1 = mid1.read_bytes()
            b2 = mid2.read_bytes()
            self.assertEqual(b1, b2)
            self.assertEqual(r1["record"]["midi_sha256"], r2["record"]["midi_sha256"])
            self.assertTrue(b1.startswith(b"MThd"))
            self.assertIn(b"MTrk", b1)
            self.assertGreater(r1["record"]["event_counts"]["Drums"], 0)
            self.assertGreater(r1["record"]["event_counts"]["Bass"], 0)
            self.assertGreater(r1["record"]["event_counts"]["Harmony"], 0)
            self.assertGreater(r1["record"]["event_counts"]["Lead"], 0)

    def test_splitmix64_golden_vector_and_umr_rational_time(self):
        # UAI_SPEC §6 golden vector: SplitMix64(0) first u64 == 0xE220A8397B1DCDAF
        self.assertEqual(SplitMix64(0).next_u64(), 0xE220A8397B1DCDAF)
        self.assertNotEqual(subseed(7, "melody", 0), subseed(7, "harmony", 0))

        # Exact rational time & UMR canonical hash reproducibility
        cfg = CompositionConfig(seed=89123, tempo=140)
        p = Pitch(midi=69, cents=0)
        self.assertAlmostEqual(p.hz, 440.0, places=6)
        ev = NoteEvent("Lead", 2, 62, 240, 120, 95)
        proj_a = to_umr_project(cfg, [ev], project_id="proj_001")
        proj_b = to_umr_project(cfg, [ev], project_id="proj_001")
        self.assertEqual(proj_a.owner_scope, "local:tk:music")
        self.assertEqual(proj_a.notes[0].start, Fraction(1, 2))
        self.assertEqual(proj_a.notes[0].duration, Fraction(1, 4))
        self.assertEqual(proj_a.canonical_hash(), proj_b.canonical_hash())


if __name__ == "__main__":
    unittest.main()
