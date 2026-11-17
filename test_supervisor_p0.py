#!/usr/bin/env python3
"""
P0 acceptance gates for the Nova-Claw Supervisor.

Gates proven here:
  1. Two GPU workers request the Metal lease concurrently -> one active owner at a time.
  2. A worker killed/crashed mid-GPU work -> SIGKILL + waitpid() + cooldown, no wedge.
  3. Concurrent SQLite writers -> serialized, zero unhandled SQLITE_BUSY / lost updates.
  4. Concurrent updates to one record -> VERSION_CONFLICT for stale versions,
     ALREADY_APPLIED for duplicate mutation ids.
  5. Embedding stall -> no SQLite write lock is held while the embedding is pending.
  6. Interrupted/failed vector mutation -> ROLLBACK keeps canonical + FTS5 + vec0 consistent.
  7. DEGRADED mode -> CPU fallback uses the P-core cap and DB reads/writes stay operational.
"""

import json
import os
import signal
import socket
import sqlite3
import struct
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

import config  # noqa: E402
from core.index_store import IndexStore  # noqa: E402
from core.supervisor import (  # noqa: E402
    ALREADY_APPLIED,
    APPLIED,
    NOT_FOUND,
    VERSION_CONFLICT,
    CASMemoryStore,
    CapabilityCache,
    LeaseState,
    Supervisor,
    capability_cache_key,
    cpu_fallback_threads,
    deterministic_embedding,
    p_core_count,
    settle_metal,
)

try:
    import sqlite_vec  # noqa: F401

    SQLITE_VEC_AVAILABLE = True
except ImportError:
    SQLITE_VEC_AVAILABLE = False


# ---------------------------------------------------------------------------
# Worker subprocess helpers
# ---------------------------------------------------------------------------

_PREAMBLE = """
import json, os, sys, time
sys.path.insert(0, sys.argv[1])
from core.supervisor import LeaseSession
SOCK = sys.argv[2]
"""

_HOLD_WORKER = _PREAMBLE + """
session = LeaseSession(SOCK, owner=sys.argv[4], deadline_s=60.0, op_name="training")
resp = session.acquire()
print(json.dumps({"event": "granted", "t": time.time(), "resp": resp}), flush=True)
time.sleep(float(sys.argv[3]))
print(json.dumps({"event": "released", "t": time.time(), "resp": session.release(settled=False)}), flush=True)
session.close()
"""

_PROBE_WORKER = _PREAMBLE + """
session = LeaseSession(SOCK, owner="probe", deadline_s=0.5, op_name="gpu_step")
events = []
deadline = time.time() + float(sys.argv[3])
granted = None
while time.time() < deadline:
    try:
        resp = session.acquire()
        events.append({"t": time.time(), "ok": True, "state": resp.get("state")})
        granted = resp
        break
    except Exception as exc:
        detail = getattr(exc, "response", {}) or {}
        events.append({"t": time.time(), "ok": False, "error": detail.get("error"), "state": detail.get("state")})
        time.sleep(float(sys.argv[4]))
if granted is not None:
    time.sleep(0.15)
    session.release(settled=False)
session.close()
print(json.dumps({"events": events, "granted": granted}), flush=True)
"""

_HANG_WORKER = _PREAMBLE + """
session = LeaseSession(SOCK, owner="hanger", deadline_s=float(sys.argv[3]), op_name="hung_step")
resp = session.acquire()
print(json.dumps({"event": "granted", "t": time.time(), "resp": resp}), flush=True)
time.sleep(300.0)  # never releases; supervisor must recover by SIGKILL
"""

_CRASH_WORKER = _PREAMBLE + """
session = LeaseSession(SOCK, owner="crasher", deadline_s=60.0, op_name="gpu_step")
resp = session.acquire()
print(json.dumps({"event": "granted", "t": time.time(), "resp": resp}), flush=True)
os._exit(9)  # abrupt death: supervisor sees EOF and must recover
"""


def spawn_worker(code: str, *args) -> subprocess.Popen:
    cmd = [sys.executable, "-c", code, str(ROOT)] + [str(a) for a in args]
    return subprocess.Popen(
        cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, cwd=str(ROOT)
    )


def uds_request(socket_path: Path, payload: dict, timeout: float = 2.0) -> dict:
    sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    try:
        sock.settimeout(timeout)
        sock.connect(str(socket_path))
        sock.sendall((json.dumps(payload) + "\n").encode("utf-8"))
        data = b""
        while b"\n" not in data:
            chunk = sock.recv(4096)
            if not chunk:
                break
            data += chunk
        return json.loads(data.decode("utf-8").strip())
    finally:
        sock.close()


def wait_for(predicate, timeout: float = 8.0, interval: float = 0.05) -> bool:
    deadline = time.time() + timeout
    while time.time() < deadline:
        if predicate():
            return True
        time.sleep(interval)
    return False


class SupervisorGateTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.addCleanup(self.tmp.cleanup)
        self.sup = Supervisor(
            db_path=self.root / "cas.db", socket_path=self.root / "supervisor.sock"
        )
        self.addCleanup(self.sup.stop)

    # -- gate 1 -------------------------------------------------------------

    def test_gate1_two_workers_one_active_lease_owner(self):
        # LOCAL_PEERPID verification: a mismatched declared pid is rejected.
        mismatch = uds_request(
            self.sup.lease.socket_path,
            {"op": "acquire", "pid": os.getpid() + 1, "owner": "impostor", "deadline_s": 1.0},
        )
        self.assertFalse(mismatch["ok"])
        self.assertEqual(mismatch["error"], "PID_MISMATCH")

        holder = spawn_worker(_HOLD_WORKER, self.sup.lease.socket_path, 2.0, "holder")
        granted_line = holder.stdout.readline()
        self.assertTrue(granted_line, "holder worker produced no output")
        granted = json.loads(granted_line)
        self.assertEqual(granted["event"], "granted")

        probe = spawn_worker(_PROBE_WORKER, self.sup.lease.socket_path, 8.0, 0.15)
        probe_out, _ = probe.communicate(timeout=20)
        probe_result = json.loads(probe_out.strip().splitlines()[-1])

        busy_events = [event for event in probe_result["events"] if not event["ok"]]
        self.assertGreaterEqual(len(busy_events), 2, probe_result["events"])
        self.assertTrue(probe_result["granted"], "probe never acquired the lease")

        holder.wait(timeout=10)
        if holder.stdout is not None:
            holder.stdout.close()
        self.assertTrue(
            wait_for(lambda: self.sup.lease.state == LeaseState.AVAILABLE),
            f"lease stuck in {self.sup.lease.state}",
        )

        grants = self.sup.lease.grant_history()
        self.assertEqual(len(grants), 2, grants)
        holder_grant = next(g for g in grants if g.owner == "holder")
        probe_grant = next(g for g in grants if g.owner == "probe")
        self.assertIsNotNone(holder_grant.released_at)
        self.assertGreaterEqual(probe_grant.granted_at, holder_grant.released_at - 1e-6,
                                "probe grant overlapped the holder's lease")

    # -- gate 2 -------------------------------------------------------------

    def _spawn_and_wait_grant(self, code: str, *args) -> subprocess.Popen:
        proc = spawn_worker(code, self.sup.lease.socket_path, *args)
        line = proc.stdout.readline()
        self.assertTrue(line, "worker produced no output")
        event = json.loads(line)
        self.assertEqual(event["event"], "granted", event)
        return proc

    @staticmethod
    def _close_worker(proc: subprocess.Popen) -> None:
        try:
            proc.wait(timeout=10)
        finally:
            if proc.stdout is not None:
                proc.stdout.close()

    def test_gate2_hung_worker_is_sigkilled_and_recovered(self):
        worker = self._spawn_and_wait_grant(_HANG_WORKER, 1.0)
        recovered = wait_for(
            lambda: self.sup.lease.state in (LeaseState.AVAILABLE, LeaseState.DEGRADED),
            timeout=10.0,
        )
        self.assertTrue(recovered, f"supervisor stuck in {self.sup.lease.state}")
        self._close_worker(worker)
        self.assertEqual(worker.returncode, -signal.SIGKILL)

        # Lease is immediately re-acquirable and releasable after recovery.
        token = self._acquire_raw("after-recovery")
        release = uds_request(
            self.sup.lease.socket_path,
            {"op": "release", "pid": os.getpid(), "token": token},
        )
        self.assertTrue(release["ok"], release)

    def test_gate2_crash_eof_recovers_without_wedge(self):
        worker = self._spawn_and_wait_grant(_CRASH_WORKER)
        self._close_worker(worker)
        self.assertEqual(worker.returncode, 9)
        recovered = wait_for(
            lambda: self.sup.lease.state in (LeaseState.AVAILABLE, LeaseState.DEGRADED),
            timeout=10.0,
        )
        self.assertTrue(recovered, f"supervisor stuck in {self.sup.lease.state}")
        self.assertIsNone(self.sup.lease.active_owner)
        token = self._acquire_raw("after-crash")
        self.assertTrue(token)

    def _acquire_raw(self, owner: str, deadline_s: float = 30.0) -> str:
        response = uds_request(
            self.sup.lease.socket_path,
            {
                "op": "acquire",
                "pid": os.getpid(),
                "owner": owner,
                "deadline_s": deadline_s,
                "op_name": "verification",
            },
        )
        self.assertTrue(response.get("ok"), response)
        return response["token"]

    # -- gate 3 -------------------------------------------------------------

    def test_gate3_concurrent_writers_serialize_with_zero_busy_or_lost_updates(self):
        self.sup.writer.submit_write(
            lambda conn: conn.execute("CREATE TABLE IF NOT EXISTS scratch (value TEXT)")
        )
        errors: list = []

        def writer(thread_index: int) -> None:
            try:
                for i in range(20):
                    self.sup.writer.submit_write(
                        lambda conn, t=thread_index, n=i: conn.execute(
                            "INSERT INTO scratch(value) VALUES (?)", (f"{t}:{n}",)
                        )
                    )
            except Exception as exc:  # pragma: no cover - failure path
                errors.append(exc)

        threads = [threading.Thread(target=writer, args=(n,)) for n in range(10)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout=30)
            self.assertFalse(thread.is_alive())

        self.assertEqual(errors, [])
        count = self.sup.writer.read(
            lambda conn: conn.execute("SELECT COUNT(*) FROM scratch").fetchone()[0]
        )
        self.assertEqual(count, 200)
        journal_mode = self.sup.writer.read(
            lambda conn: conn.execute("PRAGMA journal_mode").fetchone()[0]
        )
        self.assertEqual(journal_mode, "wal")

    # -- gate 4 -------------------------------------------------------------

    def test_gate4_cas_version_conflict_and_idempotent_retry(self):
        record_id = self.sup.memory.insert_record("original")
        self.assertEqual(
            self.sup.memory.apply_mutation(record_id, 1, "m1", content="v2"), APPLIED
        )
        self.assertEqual(self.sup.memory.get_record(record_id)["version"], 2)

        # Duplicate mutation id is idempotent even with a stale expected version.
        self.assertEqual(
            self.sup.memory.apply_mutation(record_id, 1, "m1", content="nope"), ALREADY_APPLIED
        )
        self.assertEqual(self.sup.memory.get_record(record_id)["content"], "v2")

        # Stale expected version never silently overwrites.
        self.assertEqual(
            self.sup.memory.apply_mutation(record_id, 1, "m2", content="nope"), VERSION_CONFLICT
        )
        record = self.sup.memory.get_record(record_id)
        self.assertEqual(record["version"], 2)
        self.assertEqual(record["content"], "v2")
        self.assertEqual(record["last_mutation_id"], "m1")

        self.assertEqual(
            self.sup.memory.apply_mutation(record_id, 2, "m2", content="v3"), APPLIED
        )
        self.assertEqual(self.sup.memory.get_record(record_id)["version"], 3)
        self.assertEqual(self.sup.memory.apply_mutation(999999, 1, "x"), NOT_FOUND)

    # -- gate 5 -------------------------------------------------------------

    def test_gate5_embedding_stall_holds_no_sqlite_write_lock(self):
        record_id = self.sup.memory.insert_record("before embedding")
        self.sup.writer.submit_write(
            lambda conn: conn.execute("CREATE TABLE IF NOT EXISTS stall_probe (x INTEGER)")
        )

        blocker = threading.Event()
        observed_threads: list = []

        def slow_embedding(text: str) -> bytes:
            observed_threads.append(threading.get_ident())
            self.assertTrue(blocker.wait(10.0), "embedding was never released")
            return deterministic_embedding(text, dim=4)

        results: dict = {}

        def run_mutation() -> None:
            results["status"] = self.sup.memory.mutate_with_embedding(
                record_id, 1, "embed-m1", slow_embedding, content="after embedding"
            )

        worker = threading.Thread(target=run_mutation, daemon=True)
        worker.start()

        started = wait_for(lambda: bool(observed_threads), timeout=5.0)
        self.assertTrue(started, "embedding function never ran")

        # The embedding is computed outside the writer: no write lock is held.
        self.assertFalse(self.sup.writer.write_active)
        self.assertNotEqual(observed_threads[0], self.sup.writer.writer_thread_id)

        # Independent writes still commit immediately (no SQLite write-lock contention).
        self.sup.writer.submit_write(
            lambda conn: conn.execute("INSERT INTO stall_probe VALUES (1)")
        )

        blocker.set()
        worker.join(timeout=10)
        self.assertFalse(worker.is_alive())
        self.assertEqual(results.get("status"), APPLIED)
        self.assertEqual(self.sup.memory.get_record(record_id)["version"], 2)
        self.assertEqual(
            self.sup.writer.read(lambda conn: conn.execute("SELECT x FROM stall_probe").fetchone()[0]),
            1,
        )

    # -- gate 6 -------------------------------------------------------------

    @unittest.skipUnless(SQLITE_VEC_AVAILABLE, "sqlite-vec is required for vec0 atomicity")
    def test_gate6_failed_vector_mutation_rolls_back_all_projections(self):
        record_id = self.sup.memory.insert_record(
            "stable text", embedding=deterministic_embedding("stable", dim=4)
        )
        before = self.sup.memory.get_record(record_id)

        # Wrong element count makes the vec0 INSERT fail inside the transaction.
        with self.assertRaises(sqlite3.OperationalError):
            self.sup.memory.apply_mutation(
                record_id, 1, "bad-vector", content="changed", embedding=b"\x00" * 7
            )

        after = self.sup.memory.get_record(record_id)
        self.assertEqual(after["version"], before["version"])
        self.assertEqual(after["content"], before["content"])
        self.assertIsNone(after["last_mutation_id"])

        # Canonical, FTS5 and vec0 are all unchanged (consistent after ROLLBACK).
        self.assertEqual([r["id"] for r in self.sup.memory.search("stable")], [record_id])
        self.assertEqual(self.sup.memory.search("changed"), [])

        def vec_rows(conn):
            CASMemoryStore._load_vec(conn)
            return conn.execute("SELECT id FROM memories_vec ORDER BY id").fetchall()

        self.assertEqual([row[0] for row in self.sup.writer.read(vec_rows)], [record_id])

        # A valid mutation updates all three projections in one transaction.
        self.assertEqual(
            self.sup.memory.apply_mutation(
                record_id, 1, "good-vector", content="changed",
                embedding=deterministic_embedding("changed", dim=4),
            ),
            APPLIED,
        )
        self.assertEqual([r["id"] for r in self.sup.memory.search("changed")], [record_id])
        hits = self.sup.memory.vector_search(deterministic_embedding("changed", dim=4))
        self.assertEqual(hits[0]["id"], record_id)
        self.assertAlmostEqual(hits[0]["distance"], 0.0, places=5)

    # -- gate 7 -------------------------------------------------------------

    def test_gate7_degraded_mode_cpu_fallback_and_db_operational(self):
        pressure = threading.Event()
        sup = Supervisor(
            db_path=self.root / "degraded.db",
            socket_path=self.root / "degraded.sock",
            memory_pressure_fn=lambda: pressure.is_set(),
        )
        self.addCleanup(sup.stop)

        # Force a recovery while memory pressure is high -> DEGRADED, never wedged.
        worker = spawn_worker(_HANG_WORKER, sup.lease.socket_path, 0.5)
        line = worker.stdout.readline()
        self.assertTrue(line)
        pressure.set()
        self.assertTrue(
            wait_for(lambda: sup.lease.state == LeaseState.DEGRADED, timeout=10.0),
            f"expected DEGRADED, got {sup.lease.state}",
        )
        self._close_worker(worker)
        self.assertEqual(worker.returncode, -signal.SIGKILL)
        self.assertEqual(sup.mode, "DEGRADED")

        # CPU-only fallback caps threads to performance cores (never os.cpu_count()).
        p_cores = p_core_count()
        self.assertGreaterEqual(p_cores, 1)
        self.assertLessEqual(cpu_fallback_threads(64), p_cores)
        self.assertEqual(cpu_fallback_threads(64), min(64, p_cores))

        # DB reads/writes stay operational in DEGRADED mode.
        record_id = sup.memory.insert_record(
            "degraded write", embedding=deterministic_embedding("degraded", dim=4)
        )
        self.assertEqual(
            sup.memory.apply_mutation(record_id, 1, "deg-m1", content="degraded v2"),
            APPLIED,
        )
        self.assertEqual(sup.memory.get_record(record_id)["content"], "degraded v2")
        self.assertEqual([r["id"] for r in sup.memory.search("degraded")], [record_id])

        # GPU leases are refused while degraded.
        response = uds_request(
            sup.lease.socket_path,
            {"op": "acquire", "pid": os.getpid(), "owner": "x", "deadline_s": 1.0},
        )
        self.assertFalse(response["ok"])
        self.assertEqual(response["error"], "DEGRADED")

        # When memory pressure clears the supervisor returns to AVAILABLE.
        pressure.clear()
        self.assertTrue(
            wait_for(lambda: sup.lease.state == LeaseState.AVAILABLE, timeout=6.0),
            f"supervisor never left DEGRADED: {sup.lease.state}",
        )

    # -- supporting checks --------------------------------------------------

    def test_capability_cache_key_invalidates_on_platform_changes(self):
        key = capability_cache_key()
        self.assertEqual(len(key), 6)
        self.assertTrue(all(isinstance(part, str) and part for part in key))
        cache = CapabilityCache()
        cache.set({"max_safe_ram_mb": 1})
        self.assertEqual(cache.get(), {"max_safe_ram_mb": 1})

        import core.supervisor as supervisor_module

        with patch.object(supervisor_module, "_sqlite_version", lambda: "999.0.0"):
            self.assertNotEqual(capability_cache_key(), key)
            self.assertIsNone(cache.get(), "stale calibrated limit survived a library update")

    def test_index_store_connection_leak_is_fixed(self):
        store = IndexStore(self.root / "index.db")
        store.index_memory("session", "leak probe", "conversation")
        with store._connect() as conn:
            conn.execute("SELECT 1").fetchone()
        with self.assertRaises(sqlite3.ProgrammingError):
            conn.execute("SELECT 1")

    def test_settle_metal_cooperative_release_hook(self):
        from core.supervisor import _import_mlx
        result = settle_metal()
        if _import_mlx() is not None:
            self.assertTrue(result)
        else:
            self.assertFalse(result)

    @unittest.skipUnless(SQLITE_VEC_AVAILABLE, "sqlite-vec is required for the semantics probe")
    def test_vec0_semantics_verified_for_pinned_version(self):
        """Document the pinned sqlite-vec 0.1.9 behaviour the store relies on."""
        import sqlite_vec

        self.assertEqual(getattr(sqlite_vec, "__version__", ""), "0.1.9")
        conn = sqlite3.connect(":memory:")
        conn.enable_load_extension(True)
        sqlite_vec.load(conn)
        conn.execute("CREATE VIRTUAL TABLE t USING vec0(id INTEGER PRIMARY KEY, embedding FLOAT[2])")
        conn.execute("INSERT INTO t(id, embedding) VALUES (1, '[1,0]')")

        # UPDATE on a vector column is accepted by 0.1.9 ...
        conn.execute("UPDATE t SET embedding = '[0,1]' WHERE id = 1")
        self.assertEqual(len(conn.execute("SELECT 1 FROM t WHERE id = 1").fetchall()), 1)

        # ... but the portable mutation is DELETE by primary key + INSERT.
        conn.execute("DELETE FROM t WHERE id = 1")
        conn.execute("INSERT INTO t(id, embedding) VALUES (1, '[1,0]')")
        self.assertEqual(len(conn.execute("SELECT 1 FROM t WHERE id = 1").fetchall()), 1)

        # rowid is NOT a usable key on vec0 with an explicit primary key.
        with self.assertRaises(sqlite3.OperationalError):
            conn.execute("DELETE FROM t WHERE rowid = 1")

    def test_memory_store_routes_writes_through_supervisor_actor(self):
        from memory.db import MemoryStore

        store = MemoryStore(self.root / "cas.db", writer=self.sup.writer)
        mid = store.add_memory("actor routed memory", category="test", importance=7.0)
        tid = store.record_trace("p", "c", tool_name="t", success=True)
        hid = store.record_harness_trace({"tool": "t", "valid": True, "success": True, "duration_ms": 1.0})
        self.assertGreater(mid, 0)
        self.assertGreater(tid, 0)
        self.assertGreater(hid, 0)
        hits = store.search_memories("actor routed")
        self.assertEqual(len(hits), 1)

    def test_consecutive_metal_lease_acquisitions_succeed(self):
        from core.supervisor import metal_lease

        with metal_lease(self.sup.lease.socket_path, owner="step-1"):
            pass
        with metal_lease(self.sup.lease.socket_path, owner="step-2"):
            pass
        self.assertEqual(len(self.sup.lease.grant_history()), 2)

    # -- additional multi-process & startup reliability tests ---------------

    def test_reliability_1_two_simultaneous_mlx_processes_fifo_serialized(self):
        waiter_code = _PREAMBLE + """
from core.supervisor import metal_lease
with metal_lease(SOCK, owner=sys.argv[3], deadline_s=10.0, wait_timeout=8.0):
    t_in = time.time()
    time.sleep(float(sys.argv[4]))
    t_out = time.time()
print(json.dumps({"owner": sys.argv[3], "in": t_in, "out": t_out}), flush=True)
"""
        p1 = spawn_worker(waiter_code, self.sup.lease.socket_path, "proc-1", 0.5)
        p2 = spawn_worker(waiter_code, self.sup.lease.socket_path, "proc-2", 0.3)
        out1, _ = p1.communicate(timeout=15)
        out2, _ = p2.communicate(timeout=15)
        self.assertEqual(p1.returncode, 0, out1)
        self.assertEqual(p2.returncode, 0, out2)
        r1 = json.loads(out1.strip().splitlines()[-1])
        r2 = json.loads(out2.strip().splitlines()[-1])
        first, second = sorted([r1, r2], key=lambda r: r["in"])
        self.assertGreaterEqual(second["in"], first["out"] - 0.02)

    def test_reliability_2_wait_timeout_distinguished_from_supervisor_failure(self):
        from core.supervisor import (
            ResourceLeaseInterrupted,
            ResourceLeaseTimeout,
            ResourceLeaseUnavailable,
            metal_lease,
        )

        holder = self._spawn_and_wait_grant(_HOLD_WORKER, 1.5, "long-gen")
        try:
            with self.assertRaises(ResourceLeaseTimeout):
                with metal_lease(self.sup.lease.socket_path, owner="impatient", wait_timeout=0.3):
                    pass

            cancel = threading.Event()
            cancel.set()
            with self.assertRaises(ResourceLeaseInterrupted):
                with metal_lease(
                    self.sup.lease.socket_path,
                    owner="canceled",
                    wait_timeout=5.0,
                    cancel_event=cancel,
                ):
                    pass
        finally:
            holder.wait(timeout=10)
            if holder.stdout is not None:
                holder.stdout.close()

        with self.assertRaises(ResourceLeaseUnavailable):
            with metal_lease(self.root / "missing.sock", owner="orphan", wait_timeout=0.5):
                pass

    def test_reliability_3_first_terminates_normally_while_second_waits(self):
        waiter_code = _PREAMBLE + """
from core.supervisor import metal_lease
with metal_lease(SOCK, owner="waiter", deadline_s=10.0, wait_timeout=6.0):
    print(json.dumps({"event": "waiter_acquired", "t": time.time()}), flush=True)
"""
        holder = self._spawn_and_wait_grant(_HOLD_WORKER, 0.8, "normal-holder")
        waiter = spawn_worker(waiter_code, self.sup.lease.socket_path)
        w_out, _ = waiter.communicate(timeout=15)
        self.assertEqual(waiter.returncode, 0, w_out)
        self.assertIn("waiter_acquired", w_out)
        holder.wait(timeout=10)
        if holder.stdout is not None:
            holder.stdout.close()

    def test_reliability_4_first_sigkilled_while_second_waits(self):
        waiter_code = _PREAMBLE + """
from core.supervisor import metal_lease
with metal_lease(SOCK, owner="waiter-after-kill", deadline_s=10.0, wait_timeout=8.0):
    print(json.dumps({"event": "acquired_after_kill", "t": time.time()}), flush=True)
"""
        holder = self._spawn_and_wait_grant(_HANG_WORKER, 30.0)
        waiter = spawn_worker(waiter_code, self.sup.lease.socket_path)
        time.sleep(0.3)
        os.kill(holder.pid, signal.SIGKILL)
        self._close_worker(holder)

        w_out, _ = waiter.communicate(timeout=15)
        self.assertEqual(waiter.returncode, 0, w_out)
        self.assertIn("acquired_after_kill", w_out)

    def test_reliability_5_concurrent_supervisor_startup_only_one_wins(self):
        from core.supervisor import ResourceLeaseError

        sock = self.root / "race.sock"
        db = self.root / "race.db"
        barrier = threading.Barrier(2)
        winners, errors = [], []

        def start_one():
            barrier.wait()
            try:
                s = Supervisor(db_path=db, socket_path=sock)
                winners.append(s)
            except ResourceLeaseError as exc:
                errors.append(exc)

        t1 = threading.Thread(target=start_one)
        t2 = threading.Thread(target=start_one)
        t1.start()
        t2.start()
        t1.join(timeout=10)
        t2.join(timeout=10)
        for w in winners:
            self.addCleanup(w.stop)

        self.assertEqual(len(winners), 1, f"expected 1 winner, got {len(winners)}")
        self.assertEqual(len(errors), 1, f"expected 1 failure, got {len(errors)}")
        self.assertTrue(sock.exists())
        status = uds_request(sock, {"op": "status"})
        self.assertTrue(status["ok"])

    def test_reliability_6_stale_recovery_never_unlinks_live_supervisor_socket(self):
        from core.supervisor import ResourceLeaseError

        with self.assertRaises(ResourceLeaseError):
            Supervisor(
                db_path=self.root / "cas2.db",
                socket_path=self.sup.lease.socket_path,
            )

        self.assertTrue(self.sup.lease.socket_path.exists())
        status = uds_request(self.sup.lease.socket_path, {"op": "status"})
        self.assertTrue(status["ok"])
        self.assertEqual(status["state"], "AVAILABLE")

    def test_invariant_monotonic_clock_immune_to_wall_clock_jump(self):
        from core.supervisor import metal_lease

        with patch("core.supervisor.time.time", side_effect=[1000.0, 500000.0, 100.0, 500000.0]):
            with metal_lease(self.sup.lease.socket_path, owner="wall-jump", deadline_s=2.0):
                self.assertEqual(self.sup.lease.state, LeaseState.GRANTED)
        self.assertTrue(wait_for(lambda: self.sup.lease.state == LeaseState.AVAILABLE, timeout=3.0))

    def test_invariant_expired_waiter_loses_fifo_position_and_cannot_jump_queue(self):
        self.sup.lease.waiter_ttl_s = 0.4
        resp1 = uds_request(
            self.sup.lease.socket_path,
            {"op": "acquire", "pid": os.getpid(), "owner": "holder", "deadline_s": 5.0},
        )
        self.assertTrue(resp1["ok"])

        # Waiter 1 enqueues, then pauses past waiter_ttl_s so it expires.
        w1 = uds_request(
            self.sup.lease.socket_path,
            {"op": "acquire", "pid": os.getpid(), "owner": "w1", "waiter_id": "w1", "enqueue": True},
        )
        self.assertFalse(w1["ok"])
        time.sleep(0.45)

        # Waiter 2 enqueues -> Waiter 1 was pruned, so Waiter 2 is queue_pos 0.
        w2 = uds_request(
            self.sup.lease.socket_path,
            {"op": "acquire", "pid": os.getpid(), "owner": "w2", "waiter_id": "w2", "enqueue": True},
        )
        self.assertEqual(w2["queue_pos"], 0)

        # Delayed Waiter 1 polls again -> goes to the back (queue_pos 1), never ahead of Waiter 2.
        w1_late = uds_request(
            self.sup.lease.socket_path,
            {"op": "acquire", "pid": os.getpid(), "owner": "w1", "waiter_id": "w1", "enqueue": True},
        )
        self.assertEqual(w1_late["queue_pos"], 1)

        uds_request(
            self.sup.lease.socket_path,
            {"op": "release", "pid": os.getpid(), "token": resp1["token"], "lease_id": resp1["lease_id"]},
        )
        self.assertTrue(wait_for(lambda: self.sup.lease.state == LeaseState.AVAILABLE, timeout=3.0))

        # Waiter 1 cannot steal ahead of Waiter 2 when lease becomes AVAILABLE.
        w1_steal = uds_request(
            self.sup.lease.socket_path,
            {"op": "acquire", "pid": os.getpid(), "owner": "w1", "waiter_id": "w1", "enqueue": True},
        )
        self.assertFalse(w1_steal["ok"])
        w2_win = uds_request(
            self.sup.lease.socket_path,
            {"op": "acquire", "pid": os.getpid(), "owner": "w2", "waiter_id": "w2", "enqueue": True},
        )
        self.assertTrue(w2_win["ok"])

    def test_invariant_stale_holder_cannot_release_reassigned_lease(self):
        # Holder 1 acquires with short deadline, expires and is recovered.
        h1 = self._spawn_and_wait_grant(_HANG_WORKER, 0.3)
        self.assertTrue(wait_for(lambda: self.sup.lease.state == LeaseState.AVAILABLE, timeout=6.0))
        self._close_worker(h1)
        old_grant = self.sup.lease.grant_history()[0]

        # Holder 2 acquires new lease.
        h2 = uds_request(
            self.sup.lease.socket_path,
            {"op": "acquire", "pid": os.getpid(), "owner": "holder-2", "deadline_s": 10.0},
        )
        self.assertTrue(h2["ok"])
        self.assertNotEqual(h2["lease_id"], old_grant.lease_id)

        # Stale release using Holder 1's token/lease_id is rejected and leaves Holder 2 intact.
        stale = uds_request(
            self.sup.lease.socket_path,
            {
                "op": "release",
                "pid": os.getpid(),
                "token": old_grant.token,
                "lease_id": old_grant.lease_id,
            },
        )
        self.assertFalse(stale["ok"])
        self.assertEqual(stale["error"], "NOT_OWNER")
        self.assertEqual(self.sup.lease.state, LeaseState.GRANTED)
        self.assertEqual(self.sup.lease.active_owner, "holder-2")

    def test_invariant_generation_scoped_lease_yields_during_external_tool(self):
        from core.supervisor import metal_lease

        with metal_lease(self.sup.lease.socket_path, owner="gen-1"):
            self.assertEqual(self.sup.lease.state, LeaseState.GRANTED)

        # Wait for drain cooldown to finish, then another process can use Metal between generations.
        self.assertTrue(wait_for(lambda: self.sup.lease.state == LeaseState.AVAILABLE, timeout=2.0))
        other = self._spawn_and_wait_grant(_HOLD_WORKER, 0.25, "other-agent")
        other.wait(timeout=10)
        if other.stdout is not None:
            other.stdout.close()

        with metal_lease(self.sup.lease.socket_path, owner="gen-2"):
            self.assertEqual(self.sup.lease.state, LeaseState.GRANTED)

    # -- compatibility & concurrency verification (7 tests) -----------------

    def test_compat_1_legacy_client_acquires_and_releases_without_lease_id(self):
        acq = uds_request(
            self.sup.lease.socket_path,
            {"op": "acquire", "pid": os.getpid(), "owner": "legacy-client", "deadline_s": 5.0},
        )
        self.assertTrue(acq["ok"])
        rel = uds_request(
            self.sup.lease.socket_path,
            {"op": "release", "pid": os.getpid(), "token": acq["token"]},
        )
        self.assertTrue(rel["ok"])
        self.assertTrue(wait_for(lambda: self.sup.lease.state == LeaseState.AVAILABLE, timeout=3.0))

    def test_compat_2_new_client_rejects_mismatched_lease_id(self):
        acq = uds_request(
            self.sup.lease.socket_path,
            {"op": "acquire", "pid": os.getpid(), "owner": "strict-client", "deadline_s": 5.0},
        )
        self.assertTrue(acq["ok"])
        bad = uds_request(
            self.sup.lease.socket_path,
            {
                "op": "release",
                "pid": os.getpid(),
                "token": acq["token"],
                "lease_id": "wrong-lease-id",
            },
        )
        self.assertFalse(bad["ok"])
        self.assertEqual(bad["error"], "NOT_OWNER")
        self.assertEqual(self.sup.lease.state, LeaseState.GRANTED)

    def test_compat_3_new_client_rejects_mismatched_token(self):
        acq = uds_request(
            self.sup.lease.socket_path,
            {"op": "acquire", "pid": os.getpid(), "owner": "strict-client", "deadline_s": 5.0},
        )
        self.assertTrue(acq["ok"])
        bad = uds_request(
            self.sup.lease.socket_path,
            {
                "op": "release",
                "pid": os.getpid(),
                "token": "wrong-token",
                "lease_id": acq["lease_id"],
            },
        )
        self.assertFalse(bad["ok"])
        self.assertEqual(bad["error"], "NOT_OWNER")
        self.assertEqual(self.sup.lease.state, LeaseState.GRANTED)

    def test_compat_4_expired_waiter_reenters_at_fifo_tail(self):
        self.sup.lease.waiter_ttl_s = 0.2
        acq = uds_request(
            self.sup.lease.socket_path,
            {"op": "acquire", "pid": os.getpid(), "owner": "holder", "deadline_s": 5.0},
        )
        self.assertTrue(acq["ok"])

        uds_request(
            self.sup.lease.socket_path,
            {"op": "acquire", "pid": os.getpid(), "owner": "w1", "waiter_id": "w1", "enqueue": True},
        )
        time.sleep(0.25)

        w2 = uds_request(
            self.sup.lease.socket_path,
            {"op": "acquire", "pid": os.getpid(), "owner": "w2", "waiter_id": "w2", "enqueue": True},
        )
        w3 = uds_request(
            self.sup.lease.socket_path,
            {"op": "acquire", "pid": os.getpid(), "owner": "w3", "waiter_id": "w3", "enqueue": True},
        )
        w1_reenter = uds_request(
            self.sup.lease.socket_path,
            {"op": "acquire", "pid": os.getpid(), "owner": "w1", "waiter_id": "w1", "enqueue": True},
        )
        self.assertEqual(w2["queue_pos"], 0)
        self.assertEqual(w3["queue_pos"], 1)
        self.assertEqual(w1_reenter["queue_pos"], 2)

    def test_compat_5_active_waiter_never_expires_during_normal_polling(self):
        self.sup.lease.waiter_ttl_s = 0.25
        holder = self._spawn_and_wait_grant(_HOLD_WORKER, 0.7, "holder")
        waiter_code = _PREAMBLE + """
from core.supervisor import metal_lease
with metal_lease(SOCK, owner="active-waiter", deadline_s=10.0, wait_timeout=5.0):
    print(json.dumps({"event": "active_waiter_won", "t": time.time()}), flush=True)
"""
        waiter = spawn_worker(waiter_code, self.sup.lease.socket_path)
        time.sleep(0.4)  # longer than waiter_ttl_s=0.25s; active 50ms polling must keep it alive
        # A newcomer enqueuing later must sit behind active-waiter.
        late = uds_request(
            self.sup.lease.socket_path,
            {"op": "acquire", "pid": os.getpid(), "owner": "latecomer", "waiter_id": "late", "enqueue": True},
        )
        self.assertEqual(late["queue_pos"], 1)

        w_out, _ = waiter.communicate(timeout=10)
        self.assertEqual(waiter.returncode, 0, w_out)
        self.assertIn("active_waiter_won", w_out)
        holder.wait(timeout=10)
        if holder.stdout is not None:
            holder.stdout.close()

    def test_compat_6_stalled_waiter_cannot_release_another_clients_lease(self):
        acq = uds_request(
            self.sup.lease.socket_path,
            {"op": "acquire", "pid": os.getpid(), "owner": "real-owner", "deadline_s": 5.0},
        )
        self.assertTrue(acq["ok"])
        stalled_rel = uds_request(
            self.sup.lease.socket_path,
            {"op": "release", "pid": os.getpid(), "token": "", "lease_id": acq["lease_id"]},
        )
        self.assertFalse(stalled_rel["ok"])
        self.assertEqual(stalled_rel["error"], "NOT_OWNER")
        self.assertEqual(self.sup.lease.state, LeaseState.GRANTED)
        self.assertEqual(self.sup.lease.active_owner, "real-owner")

    def test_compat_7_concurrent_requests_never_receive_same_active_grant(self):
        barrier = threading.Barrier(8)
        responses: list = []
        lock = threading.Lock()

        def try_acquire(idx: int):
            barrier.wait()
            resp = uds_request(
                self.sup.lease.socket_path,
                {"op": "acquire", "pid": os.getpid(), "owner": f"racer-{idx}", "deadline_s": 5.0},
            )
            with lock:
                responses.append(resp)

        threads = [threading.Thread(target=try_acquire, args=(i,)) for i in range(8)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=10)

        winners = [r for r in responses if r.get("ok")]
        losers = [r for r in responses if not r.get("ok")]
        self.assertEqual(len(winners), 1, responses)
        self.assertEqual(len(losers), 7, responses)
        self.assertTrue(all(r.get("error") == "BUSY" for r in losers))


if __name__ == "__main__":
    unittest.main(verbosity=2)
