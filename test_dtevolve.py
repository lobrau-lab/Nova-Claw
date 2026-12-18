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
    evolve_on_gap,
    prune_branches,
    record_outcome,
    replay,
    traverse,
    wilson_lower_bound,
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

    def test_record_outcome_honors_null_not_failure_and_updates_wilson_lo(self):
        tree = self._seed_tree()
        tr = traverse(tree, {"risk_score": 0.2})
        self.assertEqual(tr.outcome, "ok")

        # None must leave accepts and overrides untouched and wilson_lo as None
        res_null = record_outcome(tree, tr, None)
        self.assertTrue(res_null["skipped"])
        self.assertEqual(tree.nodes["safe_log"].stats["accepts"], 0)
        self.assertEqual(tree.nodes["safe_log"].stats["overrides"], 0)
        self.assertIsNone(tree.nodes["safe_log"].stats["wilson_lo"])

        # True increments accepts; False increments overrides
        for _ in range(8):
            record_outcome(tree, tr, True)
        for _ in range(2):
            record_outcome(tree, tr, False)

        st = tree.nodes["safe_log"].stats
        self.assertEqual(st["accepts"], 8)
        self.assertEqual(st["overrides"], 2)
        self.assertAlmostEqual(st["wilson_lo"], wilson_lower_bound(8, 10, z=1.96), places=6)
        self.assertGreater(st["wilson_lo"], 0.48)
        self.assertLess(st["wilson_lo"], 0.50)

    def test_evolve_on_gap_gates_on_policy_and_mandatory_shadow_replay(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = TreeStore(tmp)
            seeded = store.save(self._seed_tree(), reason="seed", actor="human")
            pol = Policy(auto_approve_risk="low", allowed_tools={"log_message"})
            regressions = [
                {"context": {"risk_score": 0.2}, "expected_outcome": "ok", "expected_tools": ["log_message"]},
                {"context": {}, "expected_outcome": "review"},
            ]

            # 1. Non-gap context does not invoke proposer
            called = {"n": 0}
            def _should_not_run(_t, _c, _tr):
                called["n"] += 1
                return None
            r_no_gap = evolve_on_gap(store, {"risk_score": 0.2}, _should_not_run, regressions, pol)
            self.assertEqual(r_no_gap["status"], "no_gap")
            self.assertEqual(called["n"], 0)

            # 2. Proposal that breaks a regression record is auto-rejected before store.save()
            def _bad_replay_proposer(_t, _c, _tr):
                return Proposal(
                    rationale="accidentally break safe_log",
                    risk="low",
                    reversible=True,
                    nodes=[
                        {"id": "high_act", "kind": "action", "action": {"tool": "log_message", "risk": "low"}},
                        {"id": "safe_log", "kind": "stub", "stub": {"reason": "oops"}},
                    ],
                    wires=[{"from": "high_stub", "rewire_to": "high_act"}],
                    target="ops/high_risk",
                )
            r_fail = evolve_on_gap(store, {"risk_score": 0.9}, _bad_replay_proposer, regressions, pol)
            self.assertEqual(r_fail["status"], "rejected_by_replay")
            self.assertGreater(r_fail["replay"]["failed"], 0)
            self.assertEqual(store.load().version, seeded.version)

            # 3. High-risk proposal passes replay but parks for operator approval (no save)
            def _high_risk_proposer(_t, _c, _tr):
                return Proposal(
                    rationale="high risk branch",
                    risk="high",
                    reversible=True,
                    nodes=[{"id": "high_act", "kind": "action", "action": {"tool": "log_message", "risk": "high"}}],
                    wires=[{"from": "high_stub", "rewire_to": "high_act"}],
                    target="ops/high_risk",
                )
            r_park = evolve_on_gap(store, {"risk_score": 0.9}, _high_risk_proposer, regressions, pol)
            self.assertEqual(r_park["status"], "pending_approval")
            self.assertEqual(store.load().version, seeded.version)

            # 4. Low-risk reversible proposal passing replay auto-saves new version
            def _good_proposer(_t, _c, _tr):
                return Proposal(
                    rationale="safe high-risk logger",
                    risk="low",
                    reversible=True,
                    nodes=[{"id": "high_act", "kind": "action", "action": {"tool": "log_message", "risk": "low"}}],
                    wires=[{"from": "high_stub", "rewire_to": "high_act"}],
                    target="ops/high_risk",
                )
            r_ok = evolve_on_gap(store, {"risk_score": 0.9}, _good_proposer, regressions, pol)
            self.assertEqual(r_ok["status"], "saved")
            self.assertEqual(r_ok["replay"]["failed"], 0)
            self.assertEqual(store.load().version, seeded.version + 1)
            self.assertEqual(traverse(store.load(), {"risk_score": 0.9}).outcome, "ok")

    def test_prune_branches_demotes_drifting_node_and_supports_one_call_rollback(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = TreeStore(tmp)
            tree = self._seed_tree()
            # Replace high_stub with an active node that drifts badly (1 accept, 5 overrides -> wilson_lo ~ 0.03)
            tree.nodes["high_stub"] = Node(
                id="high_stub",
                kind="action",
                action={"tool": "log_message", "risk": "low", "reversible": True, "suppression_risk": "none"},
                stats={"hits": 6, "accepts": 1, "overrides": 5},
            )
            # Keep safe_log healthy (10 accepts, 0 overrides -> wilson_lo ~ 0.72)
            tree.nodes["safe_log"].stats = {"hits": 10, "accepts": 10, "overrides": 0}
            v_before = store.save(tree, reason="seed_active", actor="human").version

            pr = prune_branches(store, min_samples=5, min_wilson_lo=0.50)
            self.assertEqual(pr["status"], "pruned")
            self.assertEqual([p["node_id"] for p in pr["pruned"]], ["high_stub"])
            self.assertEqual(pr["version"], v_before + 1)

            after = store.load()
            self.assertEqual(after.nodes["high_stub"].kind, "stub")
            self.assertEqual(after.nodes["safe_log"].kind, "action")
            self.assertEqual(traverse(after, {"risk_score": 0.9}).outcome, "gap")
            self.assertEqual(traverse(after, {"risk_score": 0.2}).outcome, "ok")

            # One-call rollback restores the demoted branch cleanly
            store.rollback(v_before, actor="operator")
            self.assertEqual(traverse(store.load(), {"risk_score": 0.9}).outcome, "ok")

    def test_assistant_slash_commands_tree_evolve_replay_rollback(self):
        from voice.assistant import NovaVoiceAssistant

        with tempfile.TemporaryDirectory() as tmp:
            assistant = NovaVoiceAssistant.__new__(NovaVoiceAssistant)
            assistant.history = []
            assistant.last_stats = {}
            assistant.session_logger = None
            assistant.telemetry_emitter = None
            assistant.dtevolve_store = TreeStore(tmp)
            assistant.dtevolve_proposer = lambda _t, _c, _tr: Proposal(
                rationale="close high_stub",
                risk="low",
                reversible=True,
                nodes=[{"id": "high_act", "kind": "action", "action": {"tool": "log_message", "risk": "low"}}],
                wires=[{"from": "high_stub", "rewire_to": "high_act"}],
                target="ops/high_risk",
            )

            status_out = assistant.process_command("/tree status", voice_output=False)
            self.assertIn("v2", status_out)

            evolve_out = assistant.process_command('/evolve {"risk_score": 0.9}', voice_output=False)
            self.assertIn("status=`saved`", evolve_out)
            self.assertIn("v3", evolve_out)

            replay_out = assistant.process_command("/replay", voice_output=False)
            self.assertIn("2/2", replay_out)
            self.assertIn("failed=0", replay_out)

            rb_out = assistant.process_command("/rollback 2", voice_output=False)
            self.assertIn("Rolled back to `v2`", rb_out)
            self.assertIn("v4", rb_out)


if __name__ == "__main__":
    unittest.main()
