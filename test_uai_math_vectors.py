#!/usr/bin/env python3
"""Cross-language golden-vector parity tests (Python side) against evr-universe/docs/uai_math_vectors.json."""

import hashlib
import json
import math
import unittest
from pathlib import Path

from skills.math_composer import SplitMix64, bjorklund, midi_to_hz, subseed

VECTORS_PATH = Path("/Users/tk/projects/evr-universe/docs/uai_math_vectors.json")


class TestUAIMathVectorsParity(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.vec = json.loads(VECTORS_PATH.read_text(encoding="utf-8"))

    def test_twelve_tet(self):
        tol = self.vec["twelve_tet"]["tol"]
        for c in self.vec["twelve_tet"]["cases"]:
            self.assertLessEqual(abs(midi_to_hz(c["midi"]) - c["hz"]), tol)

    def test_bjorklund_rot_right(self):
        for c in self.vec["bjorklund_rot_right"]:
            self.assertEqual(bjorklund(c["k"], c["n"], c["rotation"]), c["pattern"])

    def test_splitmix64_and_subseeds(self):
        sm0 = SplitMix64(0)
        got0 = [sm0.next_u64() for _ in range(4)]
        self.assertEqual(got0, self.vec["splitmix64"]["seed_0_u64"])
        self.assertEqual([f"{x:016x}" for x in got0], self.vec["splitmix64"]["seed_0_u64_hex"])
        sm7 = SplitMix64(7)
        self.assertEqual([sm7.next_u64() for _ in range(4)], self.vec["splitmix64"]["seed_7_u64"])
        for ss in self.vec["splitmix64"]["subseeds"]:
            self.assertEqual(subseed(ss["master"], ss["domain"], ss["index"]), ss["u64"])

    def test_transformer_params_and_kv_bytes(self):
        for c in self.vec["transformer_params"]:
            d, L, h, n_kv, d_ff, V, tied = c["d"], c["L"], c["h"], c["n_kv"], c["d_ff"], c["V"], c["tied"]
            d_head = d // h
            per_layer = d * h * d_head + 2 * d * n_kv * d_head + h * d_head * d + 3 * d * d_ff + 2 * d
            total = (V * d if tied else 2 * V * d) + L * per_layer + d
            self.assertEqual(total, c["params"])
        for c in self.vec["kv_cache_bytes_per_token"]:
            self.assertEqual(2 * c["L"] * c["n_kv"] * c["d_head"] * c["b_kv"], c["bytes"])

    def test_stable_softmax(self):
        tol = self.vec["stable_softmax"]["tol"]
        for c in self.vec["stable_softmax"]["cases"]:
            scaled = [z / c["T"] for z in c["logits"]]
            m = max(scaled)
            exps = [math.exp(x - m) for x in scaled]
            s = sum(exps)
            probs = [e / s for e in exps]
            for a, b in zip(probs, c["probs"]):
                self.assertLessEqual(abs(a - b), tol)

    def test_wilson_and_outcome_id(self):
        for c in self.vec["wilson_z196"]:
            s, n = c["s"], c["n"]
            if n == 0:
                got = [None, None, None]
            else:
                z = 1.96
                p = s / n
                denom = 1.0 + (z * z) / n
                center = (p + (z * z) / (2.0 * n)) / denom
                half = (z / denom) * math.sqrt((p * (1.0 - p)) / n + (z * z) / (4.0 * n * n))
                pr = round(p, 3)
                lo = min(pr, math.floor(max(0.0, center - half) * 1000.0) / 1000.0)
                hi = max(pr, math.ceil(min(1.0, center + half) * 1000.0) / 1000.0)
                got = [pr, lo, hi]
            self.assertEqual(got, c["result"])

        for c in self.vec["outcome_id"]:
            raw = json.dumps([c["trace_id"], c["task_id"], c["attempt_id"]], separators=(",", ":")).encode("utf-8")
            self.assertEqual(hashlib.sha256(raw).hexdigest()[:32], c["outcome_id"])


if __name__ == "__main__":
    unittest.main()
