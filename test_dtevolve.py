#!/usr/bin/env python3
"""Unit tests for consolidated Nova-Claw core/dtevolve.py."""

import tempfile
import unittest

from core.dtevolve import (
    Node,
    Policy,
    Proposal,
    Tree,
    TreeStore,
    apply_proposal,
    replay,
    traverse,
)


class TestDtEvolve(unittest.TestCase):
    def _seed_tree(self) -> Tree:
        return Tree(
            root="root",
            nodes={
                "root": Node(
                    id="root",
                    kind="branch",
                    branches=[{"when": {"field": "risk_score", "op": ">", "value": 0.7}, "goto": "high_stub"}],
                    default="safe_log",
                ),
                "high_stub": Node(id="high_stub", kind="stub", stub={"reason": "no high-risk policy"}),
                "safe_log": Node(
                    id="safe_log",
                    kind="action",
                    action={"tool": "log_message", "risk": "low", "reversible": True, "suppression_risk": "none"},
                ),
            },
        )

    def test_kleene_unknown_routes_to_review_not_default(self):
        tree = self._seed_tree()
        tr = traverse(tree, {})  # risk_score is missing -> UNKNOWN
        self.assertEqual(tr.outcome, "review")

        tr_low = traverse(tree, {"risk_score": 0.2})
        self.assertEqual(tr_low.outcome, "ok")
        self.assertEqual(tr_low.actions[0]["tool"], "log_message")

    def test_policy_gate_enforces_hard_approval_and_wildcard_rejection(self):
        pol = Policy(auto_approve_risk="low")
        p_ok = Proposal("safe", "low", True, [{"id": "a", "kind": "action", "action": {"tool": "log_message", "risk": "low"}}], [], target="src/app.py")
        self.assertEqual(pol.gate(p_ok), "auto_approve")

        p_wildcard = Proposal("wild", "low", True, p_ok.nodes, [], target="repo/*")
        self.assertEqual(pol.gate(p_wildcard), "reject")

        p_suppress = Proposal("mute", "low", True, p_ok.nodes, [], suppression_risk="high", target="inbox/1")
        self.assertEqual(pol.gate(p_suppress), "require_approval")

        p_irrev = Proposal("write", "low", False, p_ok.nodes, [], target="src/app.py")
        self.assertEqual(pol.gate(p_irrev), "require_approval")

    def test_versioned_store_evolve_diff_rollback_and_replay(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = TreeStore(tmp)
            t1 = store.save(self._seed_tree(), reason="seed", actor="human")
            self.assertEqual(t1.version, 2)

            prop = Proposal(
                rationale="close high_stub with safe log",
                risk="low",
                reversible=True,
                nodes=[
                    {
                        "id": "high_act",
                        "kind": "action",
                        "action": {"tool": "log_message", "risk": "low", "reversible": True, "suppression_risk": "none"},
                    }
                ],
                wires=[{"from": "high_stub", "rewire_to": "high_act"}],
                target="ops/high_risk",
            )
            t2 = store.save(apply_proposal(store.load(), prop), reason="evolve", actor="llm")
            self.assertEqual(t2.version, 3)

            d = store.diff(2, 3)
            self.assertIn("high_act", d["added"])
            self.assertIn("root", d["changed"])

            rep = replay(
                store.load(),
                [
                    {"context": {"risk_score": 0.9}, "expected_outcome": "ok", "expected_tools": ["log_message"]},
                    {"context": {"risk_score": 0.1}, "expected_outcome": "ok", "expected_tools": ["log_message"]},
                    {"context": {}, "expected_outcome": "review"},
                ],
            )
            self.assertEqual(rep["failed"], 0)
            self.assertEqual(rep["passed"], 3)

            rolled = store.rollback(2, actor="operator")
            self.assertEqual(rolled.version, 4)
            self.assertEqual(traverse(store.load(), {"risk_score": 0.9}).outcome, "gap")


if __name__ == "__main__":
    unittest.main()
