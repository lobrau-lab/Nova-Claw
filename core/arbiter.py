#!/usr/bin/env python3
"""
core/arbiter.py — SQLite Arbiter & Transactional Outbox for Nova-Claw.

Enforces single-writer canonical state transitions via SqliteWriterActor:
- Atomic epoch/CAS conditional commits (asserting rowcount == 1 and SELECT changes() == 1)
- Transactional outbox intents with idempotency keys (candidate_id:effect_index:promoted_epoch)
- Leased outbox claiming (worker_id, leased_until) with RETRY_REQUIRED on expiry
- Empty commutative-rebase whitelist by default (stale candidates -> STALE_EPOCH)
- Separate observability metrics (promotion_yield, discard_rate, rollback_rate, candidate age)
"""
from __future__ import annotations

import json
import sqlite3
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple

from core.supervisor import SqliteWriterActor


SCHEMA_VERSION = 2
COMMUTATIVE_REBASE_WHITELIST: frozenset[str] = frozenset()


class ZeroRowConditionalWriteError(RuntimeError):
    """Raised inside a writer transaction when a conditional UPDATE affects 0 rows."""


class OutboxOwnershipError(RuntimeError):
    """Raised when completing/updating an outbox row not held by the caller's worker_id."""


@dataclass(frozen=True)
class EffectIntent:
    effect_type: str
    payload: Dict[str, Any] = field(default_factory=dict)
    idempotent: bool = True
    logical_key: str = ""
    target_resource: str = ""
    initiator: str = ""


@dataclass(frozen=True)
class CandidateDelta:
    candidate_id: str
    base_epoch: int
    new_state: Dict[str, Any]
    branch_id: str = "default"
    operation_type: str = "mutate"
    state_key: str = "root"
    intents: Tuple[EffectIntent, ...] = ()
    revision_count: int = 0
    ttl_seconds: float = 300.0
    created_at: Optional[float] = None


@dataclass(frozen=True)
class PromotionResult:
    status: str  # PROMOTED | STALE_EPOCH | REJECTED | DISCARDED
    promoted_epoch: Optional[int]
    observed_epoch: int
    reason: str = ""
    outbox_ids: Tuple[int, ...] = ()


class ArbiterStore:
    """Single-writer Arbiter & transactional outbox backed by SqliteWriterActor."""

    def __init__(
        self,
        writer: SqliteWriterActor,
        *,
        max_revisions: int = 2,
        commutative_whitelist: Optional[frozenset[str]] = None,
    ) -> None:
        self.writer = writer
        self.max_revisions = max(0, int(max_revisions))
        self.commutative_whitelist = (
            COMMUTATIVE_REBASE_WHITELIST
            if commutative_whitelist is None
            else frozenset(commutative_whitelist)
        )
        self._init_schema()

    @staticmethod
    def _assert_single_row_change(conn: sqlite3.Connection, cur: sqlite3.Cursor, context: str) -> None:
        changes = int(conn.execute("SELECT changes()").fetchone()[0])
        if cur.rowcount != 1 or changes != 1:
            raise ZeroRowConditionalWriteError(
                f"{context}: expected 1 affected row, got rowcount={cur.rowcount}, changes()={changes}"
            )

    def _init_schema(self) -> None:
        now = time.time()

        def init(conn: sqlite3.Connection) -> None:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS arbiter_meta (
                    singleton INTEGER PRIMARY KEY CHECK (singleton = 1),
                    epoch INTEGER NOT NULL DEFAULT 0,
                    updated_at REAL NOT NULL
                )
                """
            )
            conn.execute(
                "INSERT OR IGNORE INTO arbiter_meta(singleton, epoch, updated_at) VALUES (1, 0, ?)",
                (now,),
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS arbiter_state (
                    state_key TEXT PRIMARY KEY,
                    value_json TEXT NOT NULL,
                    epoch INTEGER NOT NULL,
                    updated_at REAL NOT NULL
                )
                """
            )
            conn.execute(
                "INSERT OR IGNORE INTO arbiter_state(state_key, value_json, epoch, updated_at) VALUES ('root', '{}', 0, ?)",
                (now,),
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS arbiter_snapshots (
                    epoch INTEGER PRIMARY KEY,
                    state_key TEXT NOT NULL,
                    value_json TEXT NOT NULL,
                    created_at REAL NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS arbiter_candidates (
                    candidate_id TEXT PRIMARY KEY,
                    branch_id TEXT NOT NULL,
                    base_epoch INTEGER NOT NULL,
                    promoted_epoch INTEGER,
                    status TEXT NOT NULL,
                    operation_type TEXT NOT NULL,
                    revision_count INTEGER NOT NULL DEFAULT 0,
                    ttl_expires_at REAL NOT NULL,
                    delta_json TEXT NOT NULL,
                    reason TEXT NOT NULL DEFAULT '',
                    created_at REAL NOT NULL,
                    updated_at REAL NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS arbiter_outbox (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    idempotency_key TEXT UNIQUE NOT NULL,
                    candidate_id TEXT NOT NULL,
                    effect_index INTEGER NOT NULL,
                    promoted_epoch INTEGER NOT NULL,
                    effect_type TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    idempotent INTEGER NOT NULL DEFAULT 1,
                    status TEXT NOT NULL DEFAULT 'PENDING',
                    worker_id TEXT,
                    leased_until REAL,
                    attempt_count INTEGER NOT NULL DEFAULT 0,
                    last_error TEXT NOT NULL DEFAULT '',
                    created_at REAL NOT NULL,
                    updated_at REAL NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS arbiter_schema_migrations (
                    version INTEGER PRIMARY KEY,
                    applied_at REAL NOT NULL,
                    notes TEXT NOT NULL DEFAULT ''
                )
                """
            )
            outbox_cols = {row[1] for row in conn.execute("PRAGMA table_info(arbiter_outbox)")}
            for col_name, col_ddl in (
                ("logical_key", "TEXT NOT NULL DEFAULT ''"),
                ("target_resource", "TEXT NOT NULL DEFAULT ''"),
                ("initiator", "TEXT NOT NULL DEFAULT ''"),
                ("error_class", "TEXT NOT NULL DEFAULT ''"),
                ("result_json", "TEXT NOT NULL DEFAULT ''"),
            ):
                if col_name not in outbox_cols:
                    conn.execute(f"ALTER TABLE arbiter_outbox ADD COLUMN {col_name} {col_ddl}")
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_arbiter_outbox_status ON arbiter_outbox(status, leased_until)"
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_arbiter_outbox_logical ON arbiter_outbox(logical_key, status)"
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_arbiter_candidates_status ON arbiter_candidates(status, created_at)"
            )
            conn.execute(
                "INSERT OR IGNORE INTO arbiter_schema_migrations(version, applied_at, notes) VALUES (1, ?, 'initial')",
                (now,),
            )
            conn.execute(
                "INSERT OR IGNORE INTO arbiter_schema_migrations(version, applied_at, notes) VALUES (?, ?, 'logical_key,target,initiator,error_class,result_json')",
                (SCHEMA_VERSION, now),
            )

        self.writer.submit_write(init)

    # -- Reads --------------------------------------------------------------

    def get_epoch(self) -> int:
        def q(conn: sqlite3.Connection) -> int:
            row = conn.execute("SELECT epoch FROM arbiter_meta WHERE singleton = 1").fetchone()
            return int(row["epoch"]) if row else 0

        return int(self.writer.read(q))

    def get_state(self, state_key: str = "root") -> Tuple[int, Dict[str, Any]]:
        def q(conn: sqlite3.Connection) -> Tuple[int, Dict[str, Any]]:
            row = conn.execute(
                "SELECT epoch, value_json FROM arbiter_state WHERE state_key = ?",
                (state_key,),
            ).fetchone()
            if not row:
                return 0, {}
            return int(row["epoch"]), json.loads(row["value_json"])

        return self.writer.read(q)

    def get_outbox_item(self, outbox_id: int) -> Optional[Dict[str, Any]]:
        def q(conn: sqlite3.Connection) -> Optional[Dict[str, Any]]:
            row = conn.execute("SELECT * FROM arbiter_outbox WHERE id = ?", (int(outbox_id),)).fetchone()
            return dict(row) if row else None

        return self.writer.read(q)

    # -- Candidate Submission & Atomic Epoch/CAS Promotion ------------------

    def submit_candidate(self, candidate: CandidateDelta, *, now: Optional[float] = None) -> None:
        ts = float(now if now is not None else time.time())
        created = float(candidate.created_at if candidate.created_at is not None else ts)
        ttl_expires = created + max(0.0, float(candidate.ttl_seconds))

        def txn(conn: sqlite3.Connection) -> None:
            conn.execute(
                """
                INSERT OR REPLACE INTO arbiter_candidates(
                    candidate_id, branch_id, base_epoch, promoted_epoch, status,
                    operation_type, revision_count, ttl_expires_at, delta_json,
                    reason, created_at, updated_at
                ) VALUES (?, ?, ?, NULL, 'PENDING', ?, ?, ?, ?, '', ?, ?)
                """,
                (
                    candidate.candidate_id,
                    candidate.branch_id,
                    int(candidate.base_epoch),
                    candidate.operation_type,
                    int(candidate.revision_count),
                    ttl_expires,
                    json.dumps(candidate.new_state, sort_keys=True),
                    created,
                    ts,
                ),
            )

        self.writer.submit_write(txn)

    def promote_candidate(
        self,
        candidate: CandidateDelta,
        *,
        invariant_fn: Optional[Callable[[Dict[str, Any], CandidateDelta], Tuple[bool, str]]] = None,
        now: Optional[float] = None,
    ) -> PromotionResult:
        """
        Atomically validate epoch + Guardian invariants, write canonical state with
        rowcount == 1 & SELECT changes() == 1, increment epoch, and enqueue outbox intents.
        """
        ts = float(now if now is not None else time.time())
        created = float(candidate.created_at if candidate.created_at is not None else ts)
        ttl_expires = created + max(0.0, float(candidate.ttl_seconds))

        def _record_candidate(
            conn: sqlite3.Connection, status: str, reason: str, promoted_epoch: Optional[int] = None
        ) -> None:
            conn.execute(
                """
                INSERT OR REPLACE INTO arbiter_candidates(
                    candidate_id, branch_id, base_epoch, promoted_epoch, status,
                    operation_type, revision_count, ttl_expires_at, delta_json,
                    reason, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    candidate.candidate_id,
                    candidate.branch_id,
                    int(candidate.base_epoch),
                    promoted_epoch,
                    status,
                    candidate.operation_type,
                    int(candidate.revision_count),
                    ttl_expires,
                    json.dumps(candidate.new_state, sort_keys=True),
                    reason,
                    created,
                    ts,
                ),
            )

        def txn(conn: sqlite3.Connection) -> PromotionResult:
            meta = conn.execute("SELECT epoch FROM arbiter_meta WHERE singleton = 1").fetchone()
            if not meta:
                raise RuntimeError("arbiter_meta singleton row missing")
            observed_epoch = int(meta["epoch"])

            # 1. TTL & revision bounds
            if ts > ttl_expires:
                _record_candidate(conn, "DISCARDED", "candidate_ttl_expired")
                return PromotionResult("DISCARDED", None, observed_epoch, "candidate_ttl_expired")

            if int(candidate.revision_count) > self.max_revisions:
                _record_candidate(conn, "DISCARDED", "max_revisions_exceeded")
                return PromotionResult("DISCARDED", None, observed_epoch, "max_revisions_exceeded")

            # 2. Epoch check (commutative rebase whitelist is empty by default)
            if int(candidate.base_epoch) != observed_epoch:
                if candidate.operation_type not in self.commutative_whitelist:
                    _record_candidate(conn, "STALE_EPOCH", f"base_epoch={candidate.base_epoch} != current={observed_epoch}")
                    return PromotionResult(
                        "STALE_EPOCH",
                        None,
                        observed_epoch,
                        f"base_epoch={candidate.base_epoch} != current={observed_epoch}",
                    )

            state_row = conn.execute(
                "SELECT epoch, value_json FROM arbiter_state WHERE state_key = ?",
                (candidate.state_key,),
            ).fetchone()
            current_state = json.loads(state_row["value_json"]) if state_row else {}

            # 3. Guardian fatal invariants
            if invariant_fn is not None:
                ok, reason = invariant_fn(current_state, candidate)
                if not ok:
                    status = "DISCARDED" if int(candidate.revision_count) >= self.max_revisions else "REJECTED"
                    _record_candidate(conn, status, reason or "constraint_violation")
                    return PromotionResult(status, None, observed_epoch, reason or "constraint_violation")

            # 4. Snapshot pre-mutation state for rollback
            conn.execute(
                """
                INSERT OR REPLACE INTO arbiter_snapshots(epoch, state_key, value_json, created_at)
                VALUES (?, ?, ?, ?)
                """,
                (observed_epoch, candidate.state_key, json.dumps(current_state, sort_keys=True), ts),
            )

            next_epoch = observed_epoch + 1

            # 5. Conditional canonical write — MUST affect exactly 1 row
            cur = conn.execute(
                """
                UPDATE arbiter_state
                SET value_json = ?, epoch = ?, updated_at = ?
                WHERE state_key = ? AND epoch = ?
                """,
                (
                    json.dumps(candidate.new_state, sort_keys=True),
                    next_epoch,
                    ts,
                    candidate.state_key,
                    int(candidate.base_epoch),
                ),
            )
            self._assert_single_row_change(conn, cur, "conditional canonical state update")

            # 6. Conditional epoch increment — MUST affect exactly 1 row
            meta_cur = conn.execute(
                """
                UPDATE arbiter_meta
                SET epoch = ?, updated_at = ?
                WHERE singleton = 1 AND epoch = ?
                """,
                (next_epoch, ts, observed_epoch),
            )
            self._assert_single_row_change(conn, meta_cur, "conditional epoch increment")

            # 7. Transactional outbox intents
            outbox_ids: List[int] = []
            for idx, intent in enumerate(candidate.intents):
                idem_key = f"{candidate.candidate_id}:{idx}:{next_epoch}"
                out_cur = conn.execute(
                    """
                    INSERT INTO arbiter_outbox(
                        idempotency_key, candidate_id, effect_index, promoted_epoch,
                        effect_type, payload_json, idempotent, status,
                        worker_id, leased_until, attempt_count, last_error,
                        logical_key, target_resource, initiator, error_class, result_json,
                        created_at, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, 'PENDING', NULL, NULL, 0, '', ?, ?, ?, '', '', ?, ?)
                    """,
                    (
                        idem_key,
                        candidate.candidate_id,
                        idx,
                        next_epoch,
                        intent.effect_type,
                        json.dumps(intent.payload, sort_keys=True),
                        1 if intent.idempotent else 0,
                        intent.logical_key,
                        intent.target_resource,
                        intent.initiator,
                        ts,
                        ts,
                    ),
                )
                outbox_ids.append(int(out_cur.lastrowid))

            # 8. Mark candidate PROMOTED
            _record_candidate(conn, "PROMOTED", "", promoted_epoch=next_epoch)
            return PromotionResult("PROMOTED", next_epoch, observed_epoch, "", tuple(outbox_ids))

        return self.writer.submit_write(txn)

    # -- Atomic Rollback ----------------------------------------------------

    def rollback_to_epoch(
        self, target_epoch: int, *, state_key: str = "root", now: Optional[float] = None
    ) -> int:
        ts = float(now if now is not None else time.time())

        def txn(conn: sqlite3.Connection) -> int:
            meta = conn.execute("SELECT epoch FROM arbiter_meta WHERE singleton = 1").fetchone()
            observed_epoch = int(meta["epoch"])
            snap = conn.execute(
                "SELECT value_json FROM arbiter_snapshots WHERE epoch = ? AND state_key = ?",
                (int(target_epoch), state_key),
            ).fetchone()
            if not snap:
                raise KeyError(f"No snapshot available for epoch={target_epoch}, state_key={state_key}")

            next_epoch = observed_epoch + 1
            cur = conn.execute(
                """
                UPDATE arbiter_state
                SET value_json = ?, epoch = ?, updated_at = ?
                WHERE state_key = ? AND epoch = ?
                """,
                (snap["value_json"], next_epoch, ts, state_key, observed_epoch),
            )
            self._assert_single_row_change(conn, cur, "conditional rollback state update")

            meta_cur = conn.execute(
                "UPDATE arbiter_meta SET epoch = ?, updated_at = ? WHERE singleton = 1 AND epoch = ?",
                (next_epoch, ts, observed_epoch),
            )
            self._assert_single_row_change(conn, meta_cur, "conditional rollback epoch increment")

            conn.execute(
                """
                UPDATE arbiter_candidates
                SET status = 'ROLLED_BACK', updated_at = ?
                WHERE status = 'PROMOTED' AND promoted_epoch > ?
                """,
                (ts, int(target_epoch)),
            )
            return next_epoch

        return int(self.writer.submit_write(txn))

    # -- Leased Outbox Claiming, Expiry & Completion ------------------------

    def expire_outbox_leases(self, *, now: Optional[float] = None) -> int:
        ts = float(now if now is not None else time.time())

        def txn(conn: sqlite3.Connection) -> int:
            cur = conn.execute(
                """
                UPDATE arbiter_outbox
                SET status = 'RETRY_REQUIRED', updated_at = ?
                WHERE status = 'IN_FLIGHT' AND leased_until IS NOT NULL AND leased_until <= ?
                """,
                (ts, ts),
            )
            return int(cur.rowcount)

        return int(self.writer.submit_write(txn))

    def claim_outbox_effects(
        self,
        worker_id: str,
        *,
        limit: int = 10,
        lease_seconds: float = 30.0,
        now: Optional[float] = None,
    ) -> List[Dict[str, Any]]:
        ts = float(now if now is not None else time.time())
        leased_until = ts + max(0.1, float(lease_seconds))

        def txn(conn: sqlite3.Connection) -> List[Dict[str, Any]]:
            # Expire stalled IN_FLIGHT leases into RETRY_REQUIRED before claiming new PENDING work.
            conn.execute(
                """
                UPDATE arbiter_outbox
                SET status = 'RETRY_REQUIRED', updated_at = ?
                WHERE status = 'IN_FLIGHT' AND leased_until IS NOT NULL AND leased_until <= ?
                """,
                (ts, ts),
            )
            rows = conn.execute(
                """
                SELECT * FROM arbiter_outbox
                WHERE status = 'PENDING'
                ORDER BY id ASC
                LIMIT ?
                """,
                (max(1, int(limit)),),
            ).fetchall()
            claimed: List[Dict[str, Any]] = []
            for row in rows:
                cur = conn.execute(
                    """
                    UPDATE arbiter_outbox
                    SET status = 'IN_FLIGHT', worker_id = ?, leased_until = ?,
                        attempt_count = attempt_count + 1, updated_at = ?
                    WHERE id = ? AND status = 'PENDING'
                    """,
                    (worker_id, leased_until, ts, int(row["id"])),
                )
                self._assert_single_row_change(conn, cur, f"claim outbox row {row['id']}")
                updated = conn.execute(
                    "SELECT * FROM arbiter_outbox WHERE id = ?", (int(row["id"]),)
                ).fetchone()
                claimed.append(dict(updated))
            return claimed

        return self.writer.submit_write(txn)

    def complete_outbox_effect(
        self,
        outbox_id: int,
        worker_id: str,
        *,
        success: bool = True,
        error: str = "",
        now: Optional[float] = None,
        result: Optional[Any] = None,
        error_class: str = "",
    ) -> str:
        ts = float(now if now is not None else time.time())
        new_status = "DELIVERED" if success else "RETRY_REQUIRED"
        res_json = json.dumps(result, sort_keys=True, default=str) if result is not None else ""

        def txn(conn: sqlite3.Connection) -> str:
            cur = conn.execute(
                """
                UPDATE arbiter_outbox
                SET status = ?, last_error = ?, error_class = ?, result_json = ?, leased_until = NULL, updated_at = ?
                WHERE id = ? AND status = 'IN_FLIGHT' AND worker_id = ?
                """,
                (new_status, error, error_class, res_json, ts, int(outbox_id), worker_id),
            )
            if cur.rowcount != 1:
                raise OutboxOwnershipError(
                    f"Worker '{worker_id}' does not hold an active IN_FLIGHT lease for outbox_id={outbox_id}"
                )
            self._assert_single_row_change(conn, cur, f"complete outbox row {outbox_id}")
            return new_status

        return str(self.writer.submit_write(txn))

    def find_applied_effect(self, logical_key: str) -> Optional[Dict[str, Any]]:
        """Return an already-DELIVERED outbox row matching `logical_key`, if any."""
        if not logical_key:
            return None

        def q(conn: sqlite3.Connection) -> Optional[Dict[str, Any]]:
            row = conn.execute(
                "SELECT * FROM arbiter_outbox WHERE logical_key = ? AND status = 'DELIVERED' ORDER BY id DESC LIMIT 1",
                (logical_key,),
            ).fetchone()
            return dict(row) if row else None

        return self.writer.read(q)

    def get_schema_status(self) -> Dict[str, Any]:
        def q(conn: sqlite3.Connection) -> Dict[str, Any]:
            rows = conn.execute(
                "SELECT version, applied_at, notes FROM arbiter_schema_migrations ORDER BY version ASC"
            ).fetchall()
            versions = [dict(r) for r in rows]
            current = max((int(r["version"]) for r in versions), default=0)
            return {"current_version": current, "target_version": SCHEMA_VERSION, "migrations": versions}

        return self.writer.read(q)

    def list_outbox_effects(
        self, *, status: Optional[str] = None, limit: int = 20, offset: int = 0, now: Optional[float] = None
    ) -> List[Dict[str, Any]]:
        ts = float(now if now is not None else time.time())

        def q(conn: sqlite3.Connection) -> List[Dict[str, Any]]:
            lim = max(1, int(limit))
            off = max(0, int(offset))
            if status:
                rows = conn.execute(
                    "SELECT * FROM arbiter_outbox WHERE status = ? ORDER BY id DESC LIMIT ? OFFSET ?",
                    (status, lim, off),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM arbiter_outbox ORDER BY id DESC LIMIT ? OFFSET ?",
                    (lim, off),
                ).fetchall()
            out: List[Dict[str, Any]] = []
            for r in rows:
                d = dict(r)
                d["age_s"] = round(max(0.0, ts - float(d["created_at"])), 3)
                d["lease_age_s"] = (
                    round(max(0.0, ts - float(d["updated_at"])), 3)
                    if d["status"] == "IN_FLIGHT"
                    else 0.0
                )
                out.append(d)
            return out

        return self.writer.read(q)

    def inspect_outbox_effect(self, outbox_id: int, *, now: Optional[float] = None) -> Optional[Dict[str, Any]]:
        ts = float(now if now is not None else time.time())

        def q(conn: sqlite3.Connection) -> Optional[Dict[str, Any]]:
            row = conn.execute("SELECT * FROM arbiter_outbox WHERE id = ?", (int(outbox_id),)).fetchone()
            if not row:
                return None
            d = dict(row)
            d["age_s"] = round(max(0.0, ts - float(d["created_at"])), 3)
            d["lease_age_s"] = round(max(0.0, ts - float(d["updated_at"])), 3) if d["status"] == "IN_FLIGHT" else 0.0
            cand = conn.execute(
                "SELECT candidate_id, branch_id, base_epoch, promoted_epoch, status, delta_json FROM arbiter_candidates WHERE candidate_id = ?",
                (d["candidate_id"],),
            ).fetchone()
            d["candidate"] = dict(cand) if cand else None
            return d

        return self.writer.read(q)

    def requeue_outbox_effect(self, outbox_id: int, *, now: Optional[float] = None) -> str:
        """Explicitly move a RETRY_REQUIRED outbox effect back to PENDING for replay."""
        ts = float(now if now is not None else time.time())

        def txn(conn: sqlite3.Connection) -> str:
            cur = conn.execute(
                """
                UPDATE arbiter_outbox
                SET status = 'PENDING', worker_id = NULL, leased_until = NULL, updated_at = ?
                WHERE id = ? AND status = 'RETRY_REQUIRED'
                """,
                (ts, int(outbox_id)),
            )
            if cur.rowcount != 1:
                raise OutboxOwnershipError(
                    f"outbox_id={outbox_id} is not in RETRY_REQUIRED state"
                )
            self._assert_single_row_change(conn, cur, f"requeue outbox row {outbox_id}")
            return "PENDING"

        return str(self.writer.submit_write(txn))

    def fail_outbox_effect(self, outbox_id: int, *, reason: str = "", now: Optional[float] = None) -> str:
        """Explicitly mark a RETRY_REQUIRED outbox effect as permanently FAILED."""
        ts = float(now if now is not None else time.time())

        def txn(conn: sqlite3.Connection) -> str:
            cur = conn.execute(
                """
                UPDATE arbiter_outbox
                SET status = 'FAILED', last_error = ?, worker_id = NULL, leased_until = NULL, updated_at = ?
                WHERE id = ? AND status = 'RETRY_REQUIRED'
                """,
                (reason, ts, int(outbox_id)),
            )
            if cur.rowcount != 1:
                raise OutboxOwnershipError(
                    f"outbox_id={outbox_id} is not in RETRY_REQUIRED state"
                )
            self._assert_single_row_change(conn, cur, f"fail outbox row {outbox_id}")
            return "FAILED"

        return str(self.writer.submit_write(txn))

    def discard_outbox_effect(self, outbox_id: int, *, reason: str = "", now: Optional[float] = None) -> str:
        """Explicitly cancel a PENDING or RETRY_REQUIRED outbox effect so it never runs."""
        ts = float(now if now is not None else time.time())

        def txn(conn: sqlite3.Connection) -> str:
            cur = conn.execute(
                """
                UPDATE arbiter_outbox
                SET status = 'CANCELED', last_error = ?, worker_id = NULL, leased_until = NULL, updated_at = ?
                WHERE id = ? AND status IN ('PENDING', 'RETRY_REQUIRED')
                """,
                (reason, ts, int(outbox_id)),
            )
            if cur.rowcount != 1:
                raise OutboxOwnershipError(
                    f"outbox_id={outbox_id} cannot be canceled (must be PENDING or RETRY_REQUIRED)"
                )
            self._assert_single_row_change(conn, cur, f"discard outbox row {outbox_id}")
            return "CANCELED"

        return str(self.writer.submit_write(txn))

    # -- Crash Recovery & Observability -------------------------------------

    def recover_on_startup(self, *, now: Optional[float] = None) -> Dict[str, Any]:
        """Rebuild authoritative state from SQLite on restart; expire stale leases & TTLs."""
        ts = float(now if now is not None else time.time())

        def txn(conn: sqlite3.Connection) -> Dict[str, Any]:
            expired_leases = conn.execute(
                """
                UPDATE arbiter_outbox
                SET status = 'RETRY_REQUIRED', updated_at = ?
                WHERE status = 'IN_FLIGHT' AND leased_until IS NOT NULL AND leased_until <= ?
                """,
                (ts, ts),
            ).rowcount
            expired_candidates = conn.execute(
                """
                UPDATE arbiter_candidates
                SET status = 'DISCARDED', reason = 'candidate_ttl_expired', updated_at = ?
                WHERE status = 'PENDING' AND ttl_expires_at <= ?
                """,
                (ts, ts),
            ).rowcount
            epoch = int(conn.execute("SELECT epoch FROM arbiter_meta WHERE singleton = 1").fetchone()["epoch"])
            return {
                "epoch": epoch,
                "expired_outbox_leases": int(expired_leases),
                "expired_candidates": int(expired_candidates),
            }

        return self.writer.submit_write(txn)

    def get_metrics(self, *, now: Optional[float] = None) -> Dict[str, Any]:
        ts = float(now if now is not None else time.time())

        def q(conn: sqlite3.Connection) -> Dict[str, Any]:
            epoch = int(conn.execute("SELECT epoch FROM arbiter_meta WHERE singleton = 1").fetchone()["epoch"])
            cand_rows = conn.execute(
                "SELECT branch_id, status, created_at FROM arbiter_candidates ORDER BY updated_at DESC"
            ).fetchall()
            promoted = sum(1 for r in cand_rows if r["status"] == "PROMOTED")
            rolled_back = sum(1 for r in cand_rows if r["status"] == "ROLLED_BACK")
            discarded = sum(1 for r in cand_rows if r["status"] in ("DISCARDED", "STALE_EPOCH", "REJECTED"))
            total = len(cand_rows)
            pending_ages = [max(0.0, ts - float(r["created_at"])) for r in cand_rows if r["status"] == "PENDING"]

            consecutive_discards = 0
            for r in cand_rows:
                if r["status"] in ("DISCARDED", "STALE_EPOCH", "REJECTED"):
                    consecutive_discards += 1
                else:
                    break

            per_branch: Dict[str, int] = {}
            for r in cand_rows:
                if r["status"] == "PROMOTED":
                    per_branch[r["branch_id"]] = per_branch.get(r["branch_id"], 0) + 1
            total_promoted = max(1, sum(per_branch.values()))
            per_branch_share = {k: round(v / total_promoted, 4) for k, v in per_branch.items()}

            outbox_counts: Dict[str, int] = {}
            for r in conn.execute("SELECT status, COUNT(*) AS cnt FROM arbiter_outbox GROUP BY status"):
                outbox_counts[r["status"]] = int(r["cnt"])

            denom_yield = promoted + rolled_back
            total_intents = sum(outbox_counts.values())
            return {
                "current_epoch": epoch,
                "promoted_epochs": promoted,
                "rollback_epochs": rolled_back,
                "promotion_yield": round(promoted / denom_yield, 4) if denom_yield else 1.0,
                "discard_rate": round(discarded / total, 4) if total else 0.0,
                "rollback_rate": round(rolled_back / denom_yield, 4) if denom_yield else 0.0,
                "oldest_pending_candidate_age_s": round(max(pending_ages), 4) if pending_ages else 0.0,
                "consecutive_discards": consecutive_discards,
                "per_branch_promotion_share": per_branch_share,
                "outbox_counts": outbox_counts,
                "candidate_progress": {"total": total, "promoted": promoted, "discarded": discarded, "rolled_back": rolled_back},
                "intent_progress": {"total_intents": total_intents},
                "claimed_progress": {"in_flight": outbox_counts.get("IN_FLIGHT", 0)},
                "applied_progress": {"delivered": outbox_counts.get("DELIVERED", 0)},
                "disposition_progress": {
                    "delivered": outbox_counts.get("DELIVERED", 0),
                    "retry_required": outbox_counts.get("RETRY_REQUIRED", 0),
                    "failed": outbox_counts.get("FAILED", 0),
                    "canceled": outbox_counts.get("CANCELED", 0),
                },
            }

        return self.writer.read(q)
