# SPEC: Arbiter & Transactional Outbox Topology

This specification freezes the implemented and tested contract of [`core/arbiter.py`](core/arbiter.py) (verified by [`test_arbiter.py`](test_arbiter.py)) and defines the integration contract required before wiring `ArbiterStore` into `Supervisor` and `NovaVoiceAssistant`.

> **Current Integration Status:** `ArbiterStore` is implemented and tested in isolation against `SqliteWriterActor`. It is **not yet wired** into `Supervisor` or `NovaVoiceAssistant`; runtime execution paths remain unchanged until the integration gates in Section 7 are satisfied.

---

## 1. Ownership Boundaries

| Concern | Owner | Mechanism |
|---|---|---|
| Canonical state writes & epoch increment | Arbiter (`ArbiterStore`) | `SqliteWriterActor.submit_write()` (`BEGIN IMMEDIATE ... COMMIT`) |
| Atomic rollback | Arbiter (`ArbiterStore`) | `rollback_to_epoch()` restoring from `arbiter_snapshots` |
| Fatal invariant evaluation | Guardian (`invariant_fn`) | Synchronous check inside `promote_candidate()` before write |
| Candidate generation | Vanguard (isolated worker) | Produces `CandidateDelta` + declared `EffectIntent` list |
| External effect execution | Effect dispatcher | `claim_outbox_effects()` + `complete_outbox_effect()` |

**Core Invariant:** No candidate may alter canonical state (`arbiter_state`) or enqueue an external side effect (`arbiter_outbox`) unless `promote_candidate()` atomically validates the epoch, passes Guardian invariants, and commits.

---

## 2. Atomic Epoch / CAS Promotion Rules

`ArbiterStore.promote_candidate(candidate, invariant_fn=..., now=...)` executes inside a single `SqliteWriterActor` `BEGIN IMMEDIATE` transaction:

1. **Read authoritative epoch:** `SELECT epoch FROM arbiter_meta WHERE singleton = 1` (`observed_epoch`).
2. **Candidate TTL & revision bounds:**
   - If `now > created_at + ttl_seconds`, record `DISCARDED` (`candidate_ttl_expired`) and return without touching `arbiter_state`, `arbiter_meta`, or `arbiter_outbox`.
   - If `revision_count > max_revisions` (default `2`), record `DISCARDED` (`max_revisions_exceeded`) and return.
3. **Epoch / staleness check:**
   - `COMMUTATIVE_REBASE_WHITELIST` is empty (`frozenset()`) by default.
   - If `candidate.base_epoch != observed_epoch` and `operation_type` is not whitelisted, record `STALE_EPOCH` and return without mutating state or outbox.
4. **Guardian fatal invariants:**
   - If `invariant_fn(current_state, candidate)` returns `(False, reason)`, record `DISCARDED` (if `revision_count >= max_revisions`) or `REJECTED` with sanitized reason; do not mutate state or outbox.
5. **Pre-mutation snapshot:** Store `current_state` for `observed_epoch` in `arbiter_snapshots`.
6. **Conditional canonical write & zero-row protection:**
   - Execute `UPDATE arbiter_state SET value_json = ?, epoch = ?, updated_at = ? WHERE state_key = ? AND epoch = ?` with `next_epoch = observed_epoch + 1`.
   - Assert `cur.rowcount == 1` **and** `SELECT changes() == 1`. On mismatch, raise `ZeroRowConditionalWriteError` to trigger full transaction `ROLLBACK`.
7. **Conditional epoch increment:**
   - Execute `UPDATE arbiter_meta SET epoch = ?, updated_at = ? WHERE singleton = 1 AND epoch = ?`.
   - Assert `cur.rowcount == 1` **and** `SELECT changes() == 1`.
8. **Transactional outbox insert:**
   - For each `EffectIntent` at `idx`, insert into `arbiter_outbox` with `status = 'PENDING'` and `idempotency_key = "{candidate_id}:{idx}:{next_epoch}"`.
9. **Candidate journal update:** Mark `candidate_id` as `PROMOTED` with `promoted_epoch = next_epoch`.

---

## 3. Snapshot & Atomic Rollback

`rollback_to_epoch(target_epoch, state_key="root")`:
- Reads `arbiter_snapshots` for `(target_epoch, state_key)` inside a `SqliteWriterActor` transaction (raises `KeyError` if missing).
- Restores `value_json` into `arbiter_state` using conditional `WHERE state_key = ? AND epoch = ?` (`rowcount == 1` and `SELECT changes() == 1`).
- Increments `arbiter_meta.epoch` monotonically (`observed_epoch + 1`) rather than decrementing epochs, preserving a strictly monotonic audit timeline.
- Marks previously promoted candidates with `promoted_epoch > target_epoch` as `ROLLED_BACK`.

---

## 4. Transactional Outbox Leasing & `RETRY_REQUIRED`

External effects are never executed inside the canonical transaction or by Vanguard directly.

- **Claiming (`claim_outbox_effects`):**
  1. First expires any `IN_FLIGHT` row where `leased_until <= now` to `RETRY_REQUIRED`.
  2. Selects up to `limit` `PENDING` rows (`ORDER BY id ASC`) and transitions each conditionally (`WHERE id = ? AND status = 'PENDING'`, asserting `rowcount == 1` and `SELECT changes() == 1`) to `IN_FLIGHT` with `worker_id`, `leased_until = now + lease_seconds`, and `attempt_count += 1`.
- **Completion (`complete_outbox_effect`):**
  - Requires `WHERE id = ? AND status = 'IN_FLIGHT' AND worker_id = ?` (`rowcount == 1` and `SELECT changes() == 1`), raising `OutboxOwnershipError` if another worker holds the row or the lease expired.
  - Transitions `success=True` to `DELIVERED` and `success=False` to `RETRY_REQUIRED`.
- **Disposition of `RETRY_REQUIRED`:**
  - Expired or failed outbox rows **do not** auto-requeue to `PENDING`. They remain `RETRY_REQUIRED` until an explicit human or policy-driven disposition decides whether to replay (safe for `idempotent=1`) or reconcile manually (required for `idempotent=0`).

---

## 5. Crash Recovery

`recover_on_startup(now=...)` rebuilds authoritative state exclusively from SQLite (`arbiter_meta`, `arbiter_state`, `arbiter_candidates`, `arbiter_outbox`):
- Transitions any `IN_FLIGHT` outbox rows with `leased_until <= now` to `RETRY_REQUIRED`.
- Transitions any `PENDING` candidates with `ttl_expires_at <= now` to `DISCARDED` (`candidate_ttl_expired`).
- Returns the authoritative `epoch` and recovery counts; unpersisted worker claims are never treated as promoted or delivered.

---

## 6. Observability Metrics (`get_metrics`)

`ArbiterStore.get_metrics()` separates progress, churn, and age instead of collapsing mixed units into one scalar:

| Metric | Definition |
|---|---|
| `current_epoch` | Current monotonic canonical epoch in `arbiter_meta` |
| `promoted_epochs` | Count of `PROMOTED` candidates |
| `rollback_epochs` | Count of `ROLLED_BACK` candidates |
| `promotion_yield` | `promoted_epochs / (promoted_epochs + rollback_epochs)` (`1.0` when `0/0`) |
| `discard_rate` | `(DISCARDED + STALE_EPOCH + REJECTED) / total_candidates` |
| `rollback_rate` | `rollback_epochs / (promoted_epochs + rollback_epochs)` (`0.0` when `0/0`) |
| `oldest_pending_candidate_age_s` | `max(now - created_at)` across `PENDING` candidates (`0.0` if none) |
| `consecutive_discards` | Trailing streak of `DISCARDED` / `STALE_EPOCH` / `REJECTED` candidates |
| `per_branch_promotion_share` | Fraction of promoted candidates per `branch_id` |
| `outbox_counts` | Row counts grouped by `status` (`PENDING`, `IN_FLIGHT`, `DELIVERED`, `RETRY_REQUIRED`) |

---

## 7. Integration Contract (Before Wiring into `Supervisor` / `NovaVoiceAssistant`)

Before `ArbiterStore` is placed on the live runtime path, the integration PR must explicitly define and test:

1. **Writer ownership:** Reuse `Supervisor.writer` (`SqliteWriterActor`) as the sole canonical writer so `nova_memory.db` / `arbiter` tables never contend across separate SQLite writers.
2. **Candidate boundary:** Enumerate which `NovaVoiceAssistant` / `ExecutionGovernor` mutations become `CandidateDelta` proposals vs. read-only or ephemeral local tool calls.
3. **Vanguard isolation:** Run speculative tool execution in an isolated worktree / shadow state with side-effecting tools emitting `EffectIntent` records instead of mutating external state directly.
4. **Failure surfacing:** Surface `STALE_EPOCH`, `REJECTED`, `DISCARDED`, and `ZeroRowConditionalWriteError` cleanly to the caller/HUD without leaking raw Guardian internal telemetry into Vanguard's prompt context.
5. **`RETRY_REQUIRED` policy:** Provide an explicit CLI/HUD disposition command (e.g., `/outbox retry <id>` / `/outbox fail <id>`) rather than silent background replay.
