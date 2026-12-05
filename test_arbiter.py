#!/usr/bin/env python3
"""Unit tests for core/arbiter.py (SQLite Arbiter & Transactional Outbox)."""
from __future__ import annotations

import tempfile
import threading
import unittest
from pathlib import Path

from core.arbiter import (
    COMMUTATIVE_REBASE_WHITELIST,
    ArbiterStore,
    CandidateDelta,
    EffectIntent,
    OutboxOwnershipError,
    ZeroRowConditionalWriteError,
)
from core.supervisor import SqliteWriterActor


class ArbiterOutboxTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(dir="/tmp")
        self.db_path = Path(self._tmp.name) / "arbiter.db"
        self.writer = SqliteWriterActor(db_path=self.db_path)
        self.arbiter = ArbiterStore(self.writer)

    def tearDown(self) -> None:
        self.writer.close()
        self._tmp.cleanup()

    def test_commutative_whitelist_is_empty_and_stale_candidate_rejected(self):
        self.assertEqual(COMMUTATIVE_REBASE_WHITELIST, frozenset())

        res1 = self.arbiter.promote_candidate(
            CandidateDelta(
                candidate_id="cand-1",
                base_epoch=0,
                new_state={"step": 1},
                intents=(EffectIntent("notify", {"msg": "ok"}),),
            ),
            now=100.0,
        )
        self.assertEqual(res1.status, "PROMOTED")
        self.assertEqual(res1.promoted_epoch, 1)
        self.assertEqual(self.arbiter.get_epoch(), 1)

        stale = self.arbiter.promote_candidate(
            CandidateDelta(
                candidate_id="cand-stale",
                base_epoch=0,
                operation_type="append",
                new_state={"step": 99},
                intents=(EffectIntent("webhook", {"url": "http://example.invalid"}),),
            ),
            now=101.0,
        )
        self.assertEqual(stale.status, "STALE_EPOCH")
        self.assertIsNone(stale.promoted_epoch)
        self.assertEqual(self.arbiter.get_epoch(), 1)
        epoch, state = self.arbiter.get_state()
        self.assertEqual((epoch, state), (1, {"step": 1}))
        # Stale candidate must never enqueue outbox intents.
        self.assertEqual(self.arbiter.get_metrics(now=101.0)["outbox_counts"], {"PENDING": 1})

    def test_zero_row_conditional_update_aborts_and_rolls_back_epoch_and_outbox(self):
        with self.assertRaises(ZeroRowConditionalWriteError):
            self.arbiter.promote_candidate(
                CandidateDelta(
                    candidate_id="cand-missing-key",
                    base_epoch=0,
                    state_key="nonexistent_key",
                    new_state={"x": 1},
                    intents=(EffectIntent("external_call", {"a": 1}),),
                ),
                now=100.0,
            )

        self.assertEqual(self.arbiter.get_epoch(), 0)
        self.assertEqual(self.arbiter.get_metrics(now=100.0)["outbox_counts"], {})

    def test_transactional_outbox_idempotency_key_and_guardian_rejection(self):
        rejected = self.arbiter.promote_candidate(
            CandidateDelta(
                candidate_id="cand-bad",
                base_epoch=0,
                new_state={"unsafe": True},
                intents=(EffectIntent("deploy", {}),),
            ),
            invariant_fn=lambda _cur, cand: (not cand.new_state.get("unsafe"), "constraint_violation: unsafe"),
            now=100.0,
        )
        self.assertEqual(rejected.status, "REJECTED")
        self.assertEqual(self.arbiter.get_epoch(), 0)
        self.assertEqual(self.arbiter.get_metrics(now=100.0)["outbox_counts"], {})

        promoted = self.arbiter.promote_candidate(
            CandidateDelta(
                candidate_id="cand-good",
                base_epoch=0,
                new_state={"unsafe": False},
                intents=(
                    EffectIntent("email", {"to": "a@example.com"}, idempotent=False),
                    EffectIntent("metric", {"v": 1}, idempotent=True),
                ),
            ),
            now=101.0,
        )
        self.assertEqual(promoted.status, "PROMOTED")
        self.assertEqual(len(promoted.outbox_ids), 2)
        item0 = self.arbiter.get_outbox_item(promoted.outbox_ids[0])
        item1 = self.arbiter.get_outbox_item(promoted.outbox_ids[1])
        self.assertEqual(item0["idempotency_key"], "cand-good:0:1")
        self.assertEqual(item1["idempotency_key"], "cand-good:1:1")

    def test_concurrent_outbox_claims_never_double_claim_and_enforce_ownership(self):
        self.arbiter.promote_candidate(
            CandidateDelta(
                candidate_id="cand-batch",
                base_epoch=0,
                new_state={"batch": True},
                intents=tuple(EffectIntent("job", {"i": i}) for i in range(6)),
            ),
            now=100.0,
        )

        claimed_by: dict[str, list[int]] = {"w1": [], "w2": []}
        barrier = threading.Barrier(2)

        def _claim(wid: str) -> None:
            barrier.wait()
            rows = self.arbiter.claim_outbox_effects(wid, limit=4, lease_seconds=30.0, now=101.0)
            claimed_by[wid] = [r["id"] for r in rows]

        t1 = threading.Thread(target=_claim, args=("w1",))
        t2 = threading.Thread(target=_claim, args=("w2",))
        t1.start()
        t2.start()
        t1.join()
        t2.join()

        all_claimed = claimed_by["w1"] + claimed_by["w2"]
        self.assertEqual(len(all_claimed), 6)
        self.assertEqual(len(set(all_claimed)), 6)

        first_id = claimed_by["w1"][0] if claimed_by["w1"] else claimed_by["w2"][0]
        wrong_worker = "w2" if first_id in claimed_by["w1"] else "w1"
        right_worker = "w1" if wrong_worker == "w2" else "w2"

        with self.assertRaises(OutboxOwnershipError):
            self.arbiter.complete_outbox_effect(first_id, wrong_worker, success=True, now=102.0)

        status = self.arbiter.complete_outbox_effect(first_id, right_worker, success=True, now=102.0)
        self.assertEqual(status, "DELIVERED")

    def test_expired_outbox_leases_become_retry_required(self):
        res = self.arbiter.promote_candidate(
            CandidateDelta(
                candidate_id="cand-exp",
                base_epoch=0,
                new_state={"v": 1},
                intents=(EffectIntent("charge_card", {"amt": 5}, idempotent=False),),
            ),
            now=100.0,
        )
        claimed = self.arbiter.claim_outbox_effects("w1", limit=1, lease_seconds=5.0, now=100.0)
        self.assertEqual(len(claimed), 1)
        self.assertEqual(claimed[0]["status"], "IN_FLIGHT")

        expired_count = self.arbiter.expire_outbox_leases(now=106.0)
        self.assertEqual(expired_count, 1)
        row = self.arbiter.get_outbox_item(res.outbox_ids[0])
        self.assertEqual(row["status"], "RETRY_REQUIRED")

        # Stalled worker cannot complete an expired lease.
        with self.assertRaises(OutboxOwnershipError):
            self.arbiter.complete_outbox_effect(res.outbox_ids[0], "w1", success=True, now=107.0)

    def test_atomic_rollback_and_crash_recovery_metrics(self):
        self.arbiter.promote_candidate(
            CandidateDelta(candidate_id="c1", branch_id="b1", base_epoch=0, new_state={"k": "v1"}),
            now=100.0,
        )
        self.arbiter.promote_candidate(
            CandidateDelta(
                candidate_id="c2",
                branch_id="b2",
                base_epoch=1,
                new_state={"k": "v2"},
                intents=(EffectIntent("ping", {}),),
            ),
            now=101.0,
        )
        self.arbiter.claim_outbox_effects("crashed-worker", limit=1, lease_seconds=2.0, now=101.0)
        self.arbiter.submit_candidate(
            CandidateDelta(
                candidate_id="c-pending-old",
                branch_id="b2",
                base_epoch=2,
                new_state={"k": "v3"},
                ttl_seconds=5.0,
                created_at=99.0,
            ),
            now=101.0,
        )

        # Roll back canonical state to epoch 0 snapshot; epoch increments monotonically to 3.
        rolled_epoch = self.arbiter.rollback_to_epoch(0, now=102.0)
        self.assertEqual(rolled_epoch, 3)
        epoch, state = self.arbiter.get_state()
        self.assertEqual((epoch, state), (3, {}))

        # Simulate restart with a new SqliteWriterActor + ArbiterStore on the same DB.
        self.writer.close()
        self.writer = SqliteWriterActor(db_path=self.db_path)
        restarted = ArbiterStore(self.writer)
        recovery = restarted.recover_on_startup(now=110.0)
        self.assertEqual(recovery["epoch"], 3)
        self.assertEqual(recovery["expired_outbox_leases"], 1)
        self.assertEqual(recovery["expired_candidates"], 1)

        metrics = restarted.get_metrics(now=110.0)
        self.assertEqual(metrics["current_epoch"], 3)
        self.assertEqual(metrics["promoted_epochs"], 0)
        self.assertEqual(metrics["rollback_epochs"], 2)
        self.assertEqual(metrics["promotion_yield"], 0.0)
        self.assertEqual(metrics["rollback_rate"], 1.0)
        self.assertEqual(metrics["outbox_counts"], {"RETRY_REQUIRED": 1})

    def test_explicit_retry_required_disposition_and_supervisor_assistant_wiring(self):
        from unittest.mock import patch
        import config
        from core.supervisor import Supervisor
        from voice.assistant import NovaVoiceAssistant

        sock_path = Path(self._tmp.name) / "sup.sock"
        db_path = Path(self._tmp.name) / "sup.db"
        sup = Supervisor(db_path=db_path, socket_path=sock_path)
        try:
            self.assertIsNotNone(sup.arbiter)
            self.assertIn("arbiter", sup.status())

            # Inject a failing effect through NovaVoiceAssistant._run_with_arbiter_gate -> RETRY_REQUIRED
            with patch("core.supervisor.get_active_supervisor", return_value=sup), \
                 patch.object(config, "DB_PATH", db_path):
                assistant = NovaVoiceAssistant.__new__(NovaVoiceAssistant)
                with self.assertRaises(RuntimeError):
                    assistant._run_with_arbiter_gate(
                        "obsidian_write",
                        "obsidian_write",
                        {"rel_path": "Note.md"},
                        lambda: (_ for _ in ()).throw(RuntimeError("disk full")),
                    )

                retry_rows = sup.arbiter.list_outbox_effects(status="RETRY_REQUIRED")
                self.assertEqual(len(retry_rows), 1)
                oid = retry_rows[0]["id"]

                # Explicit human/policy disposition: requeue -> PENDING, or fail -> FAILED
                self.assertEqual(sup.arbiter.requeue_outbox_effect(oid), "PENDING")
                self.assertEqual(sup.arbiter.get_outbox_item(oid)["status"], "PENDING")

                # Successful gated call promotes epoch and delivers outbox item
                out = assistant._run_with_arbiter_gate(
                    "obsidian_write",
                    "obsidian_write",
                    {"rel_path": "Note2.md"},
                    lambda: {"ok": True},
                )
                self.assertEqual(out, {"ok": True})
                self.assertEqual(sup.arbiter.get_epoch(), 2)
        finally:
            sup.stop()


if __name__ == "__main__":
    unittest.main()
