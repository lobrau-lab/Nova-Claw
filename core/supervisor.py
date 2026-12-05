#!/usr/bin/env python3
"""
Nova-Claw P0 Supervisor

One supervisor, three internal responsibilities (no separate controller daemons):

  P0-A  MetalLeaseSupervisor  - supervisor-owned Unix-domain socket + flock lock,
                                exclusive GPU lease state machine with LOCAL_PEERPID
                                worker verification, per-step deadlines, SIGKILL +
                                waitpid recovery and a 100 ms IOGPU settle cooldown.
  P0-B  SqliteWriterActor      - async single-writer queue/actor. All writes run on
                                one connection inside explicit BEGIN IMMEDIATE/COMMIT
                                /ROLLBACK transactions; embeddings are computed before
                                enqueueing; WAL checkpoints run only when readers drain.
  P0-C  CASMemoryStore         - canonical memory records with optimistic-concurrency
                                version + last_mutation_id, mutated atomically with
                                their FTS5 and sqlite-vec (vec0) projections in the
                                same transaction.

The pinned sqlite-vec behaviour was verified against 0.1.9: vec0 vector columns can
be updated in place, but the portable, version-stable mutation path is DELETE by the
 INTEGER PRIMARY KEY (`id`) followed by INSERT. `WHERE rowid = ...` is invalid on a
vec0 table with an explicit primary key, so the code below never uses rowid.
"""

from __future__ import annotations

import concurrent.futures
import errno
import fcntl
import hashlib
import json
import os
import queue
import signal
import socket
import sqlite3
import struct
import subprocess
import threading
import time
import uuid
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import sys as _sys

_sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import config

# macOS exposes no SOL_LOCAL / LOCAL_PEERPID constants in the socket module on this
# build, so the SDK header values are used directly (sys/un.h).
SOL_LOCAL = getattr(socket, "SOL_LOCAL", 0)
LOCAL_PEERPID = getattr(socket, "LOCAL_PEERPID", 0x002)

DEFAULT_SOCKET_PATH = Path(os.getenv("NOVA_SUPERVISOR_SOCKET", str(config.APP_DIR / "supervisor.sock"))).expanduser()

# CAS outcomes returned by CASMemoryStore.apply_mutation.
APPLIED = "APPLIED"
ALREADY_APPLIED = "ALREADY_APPLIED"
VERSION_CONFLICT = "VERSION_CONFLICT"
NOT_FOUND = "NOT_FOUND"


# ---------------------------------------------------------------------------
# Platform-aware capability cache key (deliverable 4)
# ---------------------------------------------------------------------------

def _hardware_model() -> str:
    try:
        out = subprocess.check_output(["sysctl", "-n", "hw.model"], timeout=2)
        return out.decode("utf-8", "replace").strip() or "unknown"
    except Exception:
        return "unknown"


def _import_mlx() -> Any:
    """Import mlx.core at most once per process (shared with core.telemetry)."""
    from core.telemetry import _import_mlx as _telemetry_import_mlx
    return _telemetry_import_mlx()


def _mlx_version() -> str:
    mx = _import_mlx()
    if mx is None:
        return "unavailable"
    return str(getattr(mx, "__version__", "unknown"))


def _llama_cpp_version() -> str:
    try:
        import llama_cpp  # type: ignore
        return str(getattr(llama_cpp, "__version__", "unknown"))
    except Exception:
        return "unavailable"


def _sqlite_version() -> str:
    return sqlite3.sqlite_version


def _sqlite_vec_version() -> str:
    try:
        import sqlite_vec  # type: ignore
        return str(getattr(sqlite_vec, "__version__", "unknown"))
    except Exception:
        return "unavailable"


def capability_cache_key() -> Tuple[str, ...]:
    """Identity of the platform + libraries that calibrated limits depend on."""
    return (
        _hardware_model(),
        os.uname().release,
        _mlx_version(),
        _llama_cpp_version(),
        _sqlite_version(),
        _sqlite_vec_version(),
    )


class CapabilityCache:
    """Tiny cache keyed by capability_cache_key(); library/OS updates invalidate it."""

    def __init__(self) -> None:
        self._entries: Dict[Tuple[str, ...], Any] = {}
        self._lock = threading.Lock()

    def get(self, default: Any = None) -> Any:
        with self._lock:
            return self._entries.get(capability_cache_key(), default)

    def set(self, value: Any) -> None:
        with self._lock:
            self._entries[capability_cache_key()] = value

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()


# ---------------------------------------------------------------------------
# CPU-only fallback thread cap (deliverable 1, DEGRADED mode)
# ---------------------------------------------------------------------------

def p_core_count() -> int:
    """Apple Silicon performance-core count; never os.cpu_count() (that includes E-cores)."""
    for key in ("hw.perflevel0.physicalcpu", "hw.physicalcpu"):
        try:
            out = subprocess.check_output(["sysctl", "-n", key], timeout=2).decode("utf-8", "replace").strip()
            value = int(out)
            if value > 0:
                return value
        except Exception:
            continue
    return 1


def cpu_fallback_threads(configured_threads: int) -> int:
    """Cap CPU-only fallback threads to min(configured, P-core count)."""
    try:
        configured = max(1, int(configured_threads))
    except (TypeError, ValueError):
        configured = 1
    return max(1, min(configured, p_core_count()))


def settle_metal() -> bool:
    """Cooperative release step: MLX must synchronize and clear its Metal cache first."""
    mx = _import_mlx()
    if mx is None:
        return False
    try:
        mx.synchronize()
        clear = getattr(mx, "clear_cache", None) or getattr(getattr(mx, "metal", None), "clear_cache", None)
        if clear is not None:
            clear()
        return True
    except Exception:
        return False


def _default_memory_pressure() -> bool:
    try:
        from core.telemetry import get_system_metrics
        metrics = get_system_metrics()
        return float(metrics.get("avail_ram_mb", 0.0)) < float(config.RESERVE_RAM_MB)
    except Exception:
        return False


def _default_reap(pid: int, timeout: float = 1.0) -> bool:
    """waitpid() when the worker is our child; otherwise verify the kill landed.

    Only one WNOHANG waitpid attempt is made so a worker spawned by someone else
    (its real parent) is not stolen from that parent's Popen/waitpid.
    """
    try:
        reaped, _status = os.waitpid(pid, os.WNOHANG)
        if reaped == pid:
            return True
    except (ChildProcessError, OSError):
        pass
    deadline = time.time() + 0.2
    while time.time() < deadline:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return True
        except PermissionError:
            return True
        time.sleep(0.01)
    return False


# ---------------------------------------------------------------------------
# P0-A: single UDS Metal lease supervisor
# ---------------------------------------------------------------------------

class LeaseState(str, Enum):
    AVAILABLE = "AVAILABLE"
    GRANTED = "GRANTED"
    DRAINING = "DRAINING"
    RECOVERY = "RECOVERY"
    DEGRADED = "DEGRADED"


class ResourceLeaseError(Exception):
    pass


class ResourceLeaseUnavailable(ResourceLeaseError):
    """Raised when the supervisor UDS is unreachable or terminates mid-wait."""


class ResourceLeaseInterrupted(ResourceLeaseError):
    """Raised when a caller cancels while waiting for the Metal lease."""


class ResourceLeaseBusy(ResourceLeaseError):
    def __init__(self, response: Dict[str, Any]):
        self.response = response
        super().__init__(f"Metal lease busy: {response}")


class ResourceLeaseTimeout(ResourceLeaseBusy):
    """Raised when wait_timeout expires while the supervisor is healthy and busy."""

    def __init__(self, response: Dict[str, Any], wait_timeout: float):
        self.response = response
        self.wait_timeout = wait_timeout
        ResourceLeaseError.__init__(
            self, f"Metal lease wait timed out after {wait_timeout:.2f}s: {response}"
        )


@dataclass
class Grant:
    pid: int
    owner: str
    token: str
    granted_at: float
    expires_at: float
    op_name: str
    lease_id: str = ""
    granted_mono: float = 0.0
    released_at: Optional[float] = None
    recovered_at: Optional[float] = None
    peer_gone: bool = False


class MetalLeaseSupervisor:
    """Exclusive GPU lease broker over one supervisor-owned UDS."""

    def __init__(
        self,
        socket_path: Optional[Path] = None,
        monitor_interval: float = 0.25,
        drain_seconds: float = 0.1,
        waiter_ttl_s: float = 1.5,
        memory_pressure_fn: Optional[Callable[[], bool]] = None,
        kill_fn: Optional[Callable[[int], None]] = None,
        reap_fn: Optional[Callable[[int], bool]] = None,
    ) -> None:
        self.socket_path = Path(socket_path or DEFAULT_SOCKET_PATH).expanduser()
        self.lock_path = Path(f"{self.socket_path}.lock")
        self.monitor_interval = max(0.05, float(monitor_interval))
        self.drain_seconds = max(0.0, float(drain_seconds))
        self.waiter_ttl_s = max(0.05, float(waiter_ttl_s))
        self._memory_pressure_fn = memory_pressure_fn or _default_memory_pressure
        self._kill_fn = kill_fn or (lambda pid: os.kill(pid, signal.SIGKILL))
        self._reap_fn = reap_fn or _default_reap

        self._cond = threading.Condition()
        self._state = LeaseState.AVAILABLE
        self._grant: Optional[Grant] = None
        self._grants: List[Grant] = []
        self._waiters: List[Tuple[int, str, float]] = []
        self._recover_grant: Optional[Grant] = None
        self._drain_until = 0.0
        self._lock_handle: Optional[Any] = None
        self._server_sock: Optional[socket.socket] = None
        self.owns_socket = False
        self._accept_thread: Optional[threading.Thread] = None
        self._monitor_thread: Optional[threading.Thread] = None
        self._stop = threading.Event()
        self._handlers: set = set()

    # -- lifecycle ----------------------------------------------------------

    def start(self) -> None:
        self.socket_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock_handle = open(self.lock_path, "a+", encoding="utf-8")
        try:
            fcntl.flock(self._lock_handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            self._lock_handle.close()
            self._lock_handle = None
            raise ResourceLeaseError(
                f"Another supervisor already owns {self.lock_path}"
            ) from exc

        try:
            self._lock_handle.seek(0)
            self._lock_handle.truncate()
            self._lock_handle.write(f"{os.getpid()}\n")
            self._lock_handle.flush()
        except OSError:
            pass

        if self.socket_path.exists():
            if self._socket_is_live():
                try:
                    fcntl.flock(self._lock_handle.fileno(), fcntl.LOCK_UN)
                except OSError:
                    pass
                self._lock_handle.close()
                self._lock_handle = None
                raise ResourceLeaseError(
                    f"Live supervisor already listening on {self.socket_path}"
                )
            try:
                self.socket_path.unlink()
            except OSError:
                pass

        tmp_sock = self.socket_path.with_name(f".{self.socket_path.name}.{os.getpid()}.tmp")
        try:
            tmp_sock.unlink(missing_ok=True)
        except OSError:
            pass
        server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        try:
            server.bind(str(tmp_sock))
            server.listen(16)
            os.replace(str(tmp_sock), str(self.socket_path))
        except Exception:
            try:
                server.close()
            except OSError:
                pass
            try:
                tmp_sock.unlink(missing_ok=True)
            except OSError:
                pass
            raise
        self._server_sock = server
        self.owns_socket = True
        self._stop.clear()
        self._accept_thread = threading.Thread(target=self._accept_loop, name="lease-accept", daemon=True)
        self._accept_thread.start()
        self._monitor_thread = threading.Thread(target=self._monitor_loop, name="lease-monitor", daemon=True)
        self._monitor_thread.start()

    def _socket_is_live(self) -> bool:
        probe = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        try:
            probe.settimeout(0.5)
            probe.connect(str(self.socket_path))
            return True
        except OSError:
            return False
        finally:
            probe.close()

    def stop(self) -> None:
        if self._stop.is_set() and self._server_sock is None:
            return
        self._stop.set()
        server, self._server_sock = self._server_sock, None
        if server is not None:
            try:
                server.close()
            except OSError:
                pass
        try:
            if self.owns_socket:
                self.socket_path.unlink()
        except OSError:
            pass
        if self._accept_thread is not None:
            self._accept_thread.join(timeout=2.0)
            self._accept_thread = None
        if self._monitor_thread is not None:
            self._monitor_thread.join(timeout=2.0)
            self._monitor_thread = None
        if self._lock_handle is not None:
            try:
                fcntl.flock(self._lock_handle.fileno(), fcntl.LOCK_UN)
            except OSError:
                pass
            try:
                self._lock_handle.close()
            except OSError:
                pass
            self._lock_handle = None

    # -- introspection ------------------------------------------------------

    @property
    def state(self) -> LeaseState:
        with self._cond:
            return self._state

    @property
    def active_owner(self) -> Optional[str]:
        with self._cond:
            return self._grant.owner if self._grant else None

    @property
    def degraded(self) -> bool:
        return self.state == LeaseState.DEGRADED

    def status(self) -> Dict[str, Any]:
        with self._cond:
            return {
                "state": self._state.value,
                "owner": self._grant.owner if self._grant else None,
                "pid": self._grant.pid if self._grant else None,
                "grants": len(self._grants),
                "degraded": self._state == LeaseState.DEGRADED,
            }

    def grant_history(self) -> List[Grant]:
        with self._cond:
            return list(self._grants)

    # -- server -------------------------------------------------------------

    def _accept_loop(self) -> None:
        while not self._stop.is_set():
            try:
                conn, _addr = self._server_sock.accept()
            except OSError as exc:
                if exc.errno in (errno.EBADF, errno.ENOTSOCK, errno.EINVAL):
                    break
                if self._stop.is_set():
                    break
                continue
            handler = threading.Thread(target=self._handle_connection, args=(conn,), daemon=True)
            self._handlers.add(handler)
            handler.start()

    @staticmethod
    def _peer_pid(conn: socket.socket) -> Optional[int]:
        """Verify the connecting worker PID with macOS LOCAL_PEERPID."""
        try:
            raw = conn.getsockopt(SOL_LOCAL, LOCAL_PEERPID, 4)
            if isinstance(raw, bytes):
                if len(raw) >= 4:
                    return int.from_bytes(raw[:4], "little")
                return None
            return int(raw) or None
        except Exception:
            return None

    @staticmethod
    def _pid_alive(pid: int) -> bool:
        try:
            os.kill(pid, 0)
            return True
        except ProcessLookupError:
            return False
        except PermissionError:
            return True
        except OSError:
            return False

    def _handle_connection(self, conn: socket.socket) -> None:
        peer_pid = self._peer_pid(conn)
        reader = None
        try:
            reader = conn.makefile("r", encoding="utf-8")
            for line in reader:
                line = line.strip()
                if not line:
                    continue
                try:
                    payload = json.loads(line)
                except ValueError:
                    self._reply(conn, {"ok": False, "error": "BAD_JSON"})
                    continue
                response = self._dispatch(peer_pid, payload)
                self._reply(conn, response)
        except (OSError, ValueError):
            pass
        finally:
            if reader is not None:
                try:
                    reader.close()
                except OSError:
                    pass
            try:
                conn.close()
            except OSError:
                pass
            self._on_disconnect(peer_pid)
            try:
                self._handlers.discard(threading.current_thread())
            except Exception:
                pass

    @staticmethod
    def _reply(conn: socket.socket, payload: Dict[str, Any]) -> None:
        try:
            conn.sendall((json.dumps(payload) + "\n").encode("utf-8"))
        except OSError:
            pass

    def _dispatch(self, peer_pid: Optional[int], payload: Dict[str, Any]) -> Dict[str, Any]:
        op = str(payload.get("op") or "")
        if op == "status":
            return {"ok": True, **self.status()}
        if op == "acquire":
            return self._acquire(peer_pid, payload)
        if op == "release":
            return self._release(peer_pid, payload)
        if op == "heartbeat":
            return self._heartbeat(peer_pid, payload)
        return {"ok": False, "error": "UNKNOWN_OP", "op": op}

    def _prune_waiters_locked(self, now_mono: float) -> None:
        self._waiters = [
            (wpid, wid, exp)
            for (wpid, wid, exp) in self._waiters
            if exp > now_mono and self._pid_alive(wpid)
        ]

    def _enqueue_waiter_locked(self, pid: int, waiter_id: str, now_mono: float) -> int:
        ttl = now_mono + self.waiter_ttl_s
        for idx, (wpid, wid, _exp) in enumerate(self._waiters):
            if wid == waiter_id:
                self._waiters[idx] = (wpid, wid, ttl)
                return idx
        self._waiters.append((pid, waiter_id, ttl))
        return len(self._waiters) - 1

    def _acquire(self, peer_pid: Optional[int], payload: Dict[str, Any]) -> Dict[str, Any]:
        try:
            deadline_s = max(0.05, float(payload.get("deadline_s", 30.0)))
        except (TypeError, ValueError):
            deadline_s = 30.0
        declared = int(payload.get("pid") or 0)
        owner = str(payload.get("owner") or f"pid-{peer_pid or declared}")
        op_name = str(payload.get("op_name") or "gpu_step")
        waiter_id = str(payload.get("waiter_id") or "")
        enqueue = bool(payload.get("enqueue", False)) and bool(waiter_id)
        with self._cond:
            now_mono = time.monotonic()
            now_wall = time.time()
            if self._state == LeaseState.DRAINING and now_mono >= self._drain_until:
                self._finish_drain_locked()
            if self._state == LeaseState.DEGRADED:
                return {"ok": False, "state": self._state.value, "error": "DEGRADED"}
            if peer_pid and declared and peer_pid != declared:
                return {"ok": False, "state": self._state.value, "error": "PID_MISMATCH"}
            pid = peer_pid or declared
            if not pid or not self._pid_alive(pid):
                return {"ok": False, "state": self._state.value, "error": "WORKER_GONE"}

            self._prune_waiters_locked(now_mono)
            if self._state != LeaseState.AVAILABLE:
                pos = self._enqueue_waiter_locked(pid, waiter_id, now_mono) if enqueue else None
                return {"ok": False, "state": self._state.value, "error": "BUSY", "queue_pos": pos}

            if self._waiters and self._waiters[0][1] != waiter_id:
                pos = self._enqueue_waiter_locked(pid, waiter_id, now_mono) if enqueue else None
                return {"ok": False, "state": self._state.value, "error": "BUSY", "queue_pos": pos}

            if self._waiters and self._waiters[0][1] == waiter_id:
                self._waiters.pop(0)

            lease_id = uuid.uuid4().hex
            grant = Grant(
                pid=pid,
                owner=owner,
                token=f"{pid}:{uuid.uuid4().hex[:12]}",
                granted_at=now_wall,
                expires_at=now_mono + deadline_s,
                op_name=op_name,
                lease_id=lease_id,
                granted_mono=now_mono,
            )
            self._grant = grant
            self._grants.append(grant)
            self._state = LeaseState.GRANTED
            return {
                "ok": True,
                "state": self._state.value,
                "token": grant.token,
                "lease_id": grant.lease_id,
                "pid": pid,
                "expires_at": grant.expires_at,
            }

    def _release(self, peer_pid: Optional[int], payload: Dict[str, Any]) -> Dict[str, Any]:
        pid = peer_pid or int(payload.get("pid") or 0)
        token = str(payload.get("token") or "")
        lease_id = str(payload.get("lease_id") or "")
        with self._cond:
            grant = self._grant
            if self._state != LeaseState.GRANTED or not grant:
                return {"ok": False, "state": self._state.value, "error": "NOT_GRANTED"}
            if grant.pid != pid or grant.token != token or (lease_id and grant.lease_id != lease_id):
                return {"ok": False, "state": self._state.value, "error": "NOT_OWNER"}
            grant.released_at = time.time()
            self._state = LeaseState.DRAINING
            self._drain_until = time.monotonic() + self.drain_seconds
            return {"ok": True, "state": self._state.value}

    def _heartbeat(self, peer_pid: Optional[int], payload: Dict[str, Any]) -> Dict[str, Any]:
        pid = peer_pid or int(payload.get("pid") or 0)
        token = str(payload.get("token") or "")
        lease_id = str(payload.get("lease_id") or "")
        try:
            deadline_s = max(0.05, float(payload.get("deadline_s", 30.0)))
        except (TypeError, ValueError):
            deadline_s = 30.0
        with self._cond:
            grant = self._grant
            if self._state != LeaseState.GRANTED or not grant:
                return {"ok": False, "state": self._state.value, "error": "NOT_GRANTED"}
            if grant.pid != pid or grant.token != token or (lease_id and grant.lease_id != lease_id):
                return {"ok": False, "state": self._state.value, "error": "NOT_OWNER"}
            grant.expires_at = time.monotonic() + deadline_s
            return {"ok": True, "state": self._state.value, "expires_at": grant.expires_at}

    def _on_disconnect(self, peer_pid: Optional[int]) -> None:
        with self._cond:
            if peer_pid is not None and peer_pid != os.getpid() and self._waiters:
                self._waiters = [w for w in self._waiters if w[0] != peer_pid]
            grant = self._grant
            if grant and grant.pid != os.getpid() and (peer_pid is None or grant.pid == peer_pid):
                grant.peer_gone = True

    def _monitor_loop(self) -> None:
        while not self._stop.is_set():
            recovering: Optional[Grant] = None
            with self._cond:
                now_mono = time.monotonic()
                if self._state == LeaseState.GRANTED and self._grant is not None:
                    grant = self._grant
                    if now_mono >= grant.expires_at or grant.peer_gone:
                        self._state = LeaseState.RECOVERY
                        recovering = grant
                        self._recover_grant = grant
                elif self._state == LeaseState.DRAINING and now_mono >= self._drain_until:
                    self._finish_drain_locked()
                elif self._state == LeaseState.DEGRADED and not self._memory_pressure_fn():
                    self._state = LeaseState.AVAILABLE
            if recovering is not None:
                self._recover(recovering)
                with self._cond:
                    self._recover_grant = None
                    if self._state == LeaseState.RECOVERY:
                        self._state = (
                            LeaseState.DEGRADED if self._memory_pressure_fn() else LeaseState.AVAILABLE
                        )
                    self._grant = None
            self._stop.wait(self.monitor_interval)

    def _finish_drain_locked(self) -> None:
        self._state = LeaseState.DEGRADED if self._memory_pressure_fn() else LeaseState.AVAILABLE
        self._grant = None

    def _recover(self, grant: Grant) -> None:
        """SIGKILL + waitpid() + 100 ms IOGPU settle cooldown; never wedge permanently."""
        if grant.pid != os.getpid():
            try:
                self._kill_fn(grant.pid)
            except ProcessLookupError:
                pass
            except PermissionError:
                pass
            try:
                self._reap_fn(grant.pid)
            except Exception:
                pass
        time.sleep(0.1)  # IOGPU settle cooldown
        with self._cond:
            grant.recovered_at = time.time()
            self._grant = None
            self._state = LeaseState.RECOVERY


# ---------------------------------------------------------------------------
# P0-B: single-writer SQLite actor
# ---------------------------------------------------------------------------

class SqliteWriterActor:
    """Async single-writer queue/actor. Callers prepare embeddings before submit_write()."""

    def __init__(
        self,
        db_path: Optional[Path] = None,
        checkpoint_every: int = 8,
        checkpoint_interval_s: float = 5.0,
    ) -> None:
        self.db_path = Path(db_path or config.DB_PATH).expanduser()
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.checkpoint_every = max(1, int(checkpoint_every))
        self.checkpoint_interval_s = max(0.5, float(checkpoint_interval_s))

        self._conn = sqlite3.connect(
            str(self.db_path), isolation_level=None, timeout=30.0, check_same_thread=False
        )
        self._conn.row_factory = sqlite3.Row
        self._apply_pragmas(self._conn)

        self._queue: "queue.Queue[Optional[Tuple[Callable[[sqlite3.Connection], Any], concurrent.futures.Future]]]" = queue.Queue()
        self._readers = 0
        self._readers_lock = threading.Lock()
        self._write_active = threading.Event()
        self._writes_since_checkpoint = 0
        self._last_checkpoint = time.time()
        self._closed = False
        self._writer_thread_id: Optional[int] = None
        self._thread = threading.Thread(target=self._run, name="nova-sqlite-writer", daemon=True)
        self._thread.start()

    @staticmethod
    def _apply_pragmas(conn: sqlite3.Connection) -> None:
        conn.execute("PRAGMA journal_mode = WAL;")
        conn.execute("PRAGMA busy_timeout = 5000;")
        conn.execute("PRAGMA foreign_keys = ON;")
        conn.execute("PRAGMA synchronous = NORMAL;")

    # -- writer thread ------------------------------------------------------

    def _run(self) -> None:
        self._writer_thread_id = threading.get_ident()
        while True:
            item = self._queue.get()
            if item is None:
                return
            fn, future = item
            self._write_active.set()
            try:
                try:
                    self._conn.execute("BEGIN IMMEDIATE")
                except Exception as exc:
                    future.set_exception(exc)
                    continue
                try:
                    result = fn(self._conn)
                    self._conn.execute("COMMIT")
                    future.set_result(result)
                except BaseException as exc:
                    try:
                        self._conn.execute("ROLLBACK")
                    except Exception:
                        pass
                    future.set_exception(exc)
            finally:
                self._write_active.clear()
                self._maybe_checkpoint()

    def _maybe_checkpoint(self) -> None:
        with self._readers_lock:
            readers = self._readers
        self._writes_since_checkpoint += 1
        now = time.time()
        if readers == 0 and (
            self._writes_since_checkpoint >= self.checkpoint_every
            or now - self._last_checkpoint >= self.checkpoint_interval_s
        ):
            try:
                self._conn.execute("PRAGMA wal_checkpoint(TRUNCATE);")
            except Exception:
                pass
            self._last_checkpoint = time.time()
            self._writes_since_checkpoint = 0

    # -- public API ---------------------------------------------------------

    def submit_write(
        self, fn: Callable[[sqlite3.Connection], Any], timeout: Optional[float] = None
    ) -> Any:
        """Run fn inside the actor's single BEGIN IMMEDIATE...COMMIT transaction."""
        if self._closed:
            raise RuntimeError("sqlite writer actor is closed")
        future: concurrent.futures.Future = concurrent.futures.Future()
        self._queue.put((fn, future))
        return future.result(timeout=timeout)

    def read(self, fn: Callable[[sqlite3.Connection], Any], timeout: Optional[float] = None) -> Any:
        """Read on a separate connection; tracked so checkpoints wait for readers to drain."""
        if self._closed:
            raise RuntimeError("sqlite writer actor is closed")
        with self._readers_lock:
            self._readers += 1
        conn = None
        try:
            conn = sqlite3.connect(str(self.db_path), isolation_level=None, timeout=30.0)
            conn.row_factory = sqlite3.Row
            self._apply_pragmas(conn)
            return fn(conn)
        finally:
            if conn is not None:
                try:
                    conn.close()
                except Exception:
                    pass
            with self._readers_lock:
                self._readers -= 1

    @property
    def write_active(self) -> bool:
        return self._write_active.is_set()

    @property
    def writer_thread_id(self) -> Optional[int]:
        return self._writer_thread_id

    @property
    def reader_count(self) -> int:
        with self._readers_lock:
            return self._readers

    @property
    def pending_writes(self) -> int:
        return self._queue.qsize()

    def close(self, timeout: float = 5.0) -> None:
        if self._closed:
            return
        self._closed = True
        self._queue.put(None)
        self._thread.join(timeout=timeout)
        try:
            self._conn.close()
        except Exception:
            pass


# ---------------------------------------------------------------------------
# P0-C: CAS-versioned canonical memory records with FTS5 + sqlite-vec atomicity
# ---------------------------------------------------------------------------

class _VersionConflict(Exception):
    """Raised inside the writer transaction to force ROLLBACK on a stale version."""


def deterministic_embedding(text: str, dim: int = 4) -> bytes:
    """Dependency-free local embedding used by the supervisor's canonical memory store."""
    values: List[float] = []
    for i in range(dim):
        digest = hashlib.blake2b(f"{i}:{text}".encode("utf-8"), digest_size=4).digest()
        raw = struct.unpack("<I", digest)[0]
        values.append(((raw / 0xFFFFFFFF) * 2.0) - 1.0)
    return struct.pack(f"<{dim}f", *values)


class CASMemoryStore:
    """Canonical memory records mutated atomically with FTS5 + vec0 projections."""

    def __init__(self, writer: SqliteWriterActor, vector_dim: int = 4) -> None:
        self.writer = writer
        self.vector_dim = max(1, int(vector_dim))
        self.fts_available = True
        self._vec_available = True
        self._init_schema()

    # -- schema -------------------------------------------------------------

    def _init_schema(self) -> None:
        def init(conn: sqlite3.Connection) -> None:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS memories (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp REAL NOT NULL,
                    category TEXT NOT NULL DEFAULT 'general',
                    content TEXT NOT NULL,
                    importance REAL NOT NULL DEFAULT 5.0,
                    version INTEGER NOT NULL DEFAULT 1,
                    last_mutation_id TEXT,
                    embedding BLOB
                )
                """
            )
            columns = {row[1] for row in conn.execute("PRAGMA table_info(memories)")}
            if "version" not in columns:
                conn.execute("ALTER TABLE memories ADD COLUMN version INTEGER NOT NULL DEFAULT 1")
            if "last_mutation_id" not in columns:
                conn.execute("ALTER TABLE memories ADD COLUMN last_mutation_id TEXT")
            if "embedding" not in columns:
                conn.execute("ALTER TABLE memories ADD COLUMN embedding BLOB")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_memories_version ON memories(version)")
            try:
                conn.execute("CREATE VIRTUAL TABLE IF NOT EXISTS memories_fts USING fts5(content, category)")
            except sqlite3.OperationalError:
                self.fts_available = False
            try:
                self._load_vec(conn)
                conn.execute(
                    "CREATE VIRTUAL TABLE IF NOT EXISTS memories_vec USING vec0("
                    f"id INTEGER PRIMARY KEY, embedding FLOAT[{self.vector_dim}])"
                )
            except Exception:
                self._vec_available = False

        self.writer.submit_write(init)

    @staticmethod
    def _load_vec(conn: sqlite3.Connection) -> None:
        try:
            import sqlite_vec  # type: ignore
        except ImportError as exc:
            raise RuntimeError("sqlite-vec is not installed") from exc
        if hasattr(conn, "enable_load_extension"):
            conn.enable_load_extension(True)
        sqlite_vec.load(conn)

    # -- writes -------------------------------------------------------------

    def insert_record(
        self,
        content: str,
        category: str = "general",
        importance: float = 5.0,
        embedding: Optional[bytes] = None,
        mutation_id: Optional[str] = None,
    ) -> int:
        def txn(conn: sqlite3.Connection) -> int:
            cur = conn.execute(
                """INSERT INTO memories
                   (timestamp, category, content, importance, version, last_mutation_id, embedding)
                   VALUES (?, ?, ?, ?, 1, ?, ?)""",
                (time.time(), category, content, float(importance), mutation_id, embedding),
            )
            record_id = int(cur.lastrowid)
            if self.fts_available:
                conn.execute(
                    "INSERT INTO memories_fts(rowid, content, category) VALUES (?, ?, ?)",
                    (record_id, content, category),
                )
            if self._vec_available and embedding is not None:
                conn.execute(
                    "INSERT INTO memories_vec(id, embedding) VALUES (?, ?)", (record_id, embedding)
                )
            return record_id

        return int(self.writer.submit_write(txn))

    def apply_mutation(
        self,
        record_id: int,
        expected_version: int,
        mutation_id: str,
        *,
        content: Optional[str] = None,
        category: Optional[str] = None,
        importance: Optional[float] = None,
        embedding: Optional[bytes] = None,
    ) -> str:
        """CAS mutation: ALREADY_APPLIED, VERSION_CONFLICT, NOT_FOUND or APPLIED."""

        def txn(conn: sqlite3.Connection) -> str:
            row = conn.execute(
                "SELECT version, last_mutation_id, content, category FROM memories WHERE id = ?",
                (record_id,),
            ).fetchone()
            if row is None:
                return NOT_FOUND
            if row["last_mutation_id"] is not None and row["last_mutation_id"] == mutation_id:
                return ALREADY_APPLIED

            new_content = content if content is not None else row["content"]
            new_category = category if category is not None else row["category"]
            cur = conn.execute(
                """UPDATE memories
                   SET content = ?, category = ?, importance = COALESCE(?, importance),
                       embedding = COALESCE(?, embedding),
                       version = version + 1, last_mutation_id = ?, timestamp = ?
                   WHERE id = ? AND version = ?""",
                (
                    new_content,
                    new_category,
                    importance,
                    embedding,
                    mutation_id,
                    time.time(),
                    record_id,
                    expected_version,
                ),
            )
            if cur.rowcount == 0:
                raise _VersionConflict(record_id)

            if self.fts_available:
                conn.execute("DELETE FROM memories_fts WHERE rowid = ?", (record_id,))
                conn.execute(
                    "INSERT INTO memories_fts(rowid, content, category) VALUES (?, ?, ?)",
                    (record_id, new_content, new_category),
                )
            if self._vec_available and embedding is not None:
                # Verified on sqlite-vec 0.1.9: DELETE by primary key + INSERT.
                conn.execute("DELETE FROM memories_vec WHERE id = ?", (record_id,))
                conn.execute(
                    "INSERT INTO memories_vec(id, embedding) VALUES (?, ?)", (record_id, embedding)
                )
            return APPLIED

        try:
            return str(self.writer.submit_write(txn))
        except _VersionConflict:
            return VERSION_CONFLICT

    def mutate_with_embedding(
        self,
        record_id: int,
        expected_version: int,
        mutation_id: str,
        embed_fn: Callable[[str], bytes],
        *,
        content: Optional[str] = None,
        category: Optional[str] = None,
        importance: Optional[float] = None,
    ) -> str:
        """Compute the embedding BEFORE entering the SQLite write queue."""
        current = self.get_record(record_id)
        text = content if content is not None else (current["content"] if current else "")
        embedding = embed_fn(text)  # deliberately outside the write queue
        return self.apply_mutation(
            record_id,
            expected_version,
            mutation_id,
            content=content,
            category=category,
            importance=importance,
            embedding=embedding,
        )

    # -- reads --------------------------------------------------------------

    def get_record(self, record_id: int) -> Optional[Dict[str, Any]]:
        def txn(conn: sqlite3.Connection) -> Optional[Dict[str, Any]]:
            row = conn.execute("SELECT * FROM memories WHERE id = ?", (record_id,)).fetchone()
            return dict(row) if row is not None else None

        return self.writer.read(txn)

    def search(self, query: str, limit: int = 5) -> List[Dict[str, Any]]:
        limit = max(1, min(int(limit), 50))

        def txn(conn: sqlite3.Connection) -> List[Dict[str, Any]]:
            if self.fts_available and query.strip():
                try:
                    rows = conn.execute(
                        """SELECT m.* FROM memories_fts f
                           JOIN memories m ON m.id = f.rowid
                           WHERE memories_fts MATCH ?
                           ORDER BY bm25(memories_fts) LIMIT ?""",
                        (query, limit),
                    ).fetchall()
                    if rows:
                        return [dict(r) for r in rows]
                except sqlite3.OperationalError:
                    pass
            like = f"%{query.lower()}%"
            rows = conn.execute(
                "SELECT * FROM memories WHERE LOWER(content) LIKE ? ORDER BY timestamp DESC LIMIT ?",
                (like, limit),
            ).fetchall()
            return [dict(r) for r in rows]

        return self.writer.read(txn)

    def vector_search(self, embedding: bytes, limit: int = 5) -> List[Dict[str, Any]]:
        if not self._vec_available:
            return []

        def txn(conn: sqlite3.Connection) -> List[Dict[str, Any]]:
            self._load_vec(conn)
            rows = conn.execute(
                """SELECT m.id, m.content, v.distance
                   FROM memories_vec v JOIN memories m ON m.id = v.id
                   WHERE v.embedding MATCH ? AND k = ?
                   ORDER BY v.distance""",
                (bytes(embedding), max(1, min(int(limit), 50))),
            ).fetchall()
            return [dict(r) for r in rows]

        return self.writer.read(txn)


# ---------------------------------------------------------------------------
# Worker-side clients
# ---------------------------------------------------------------------------

class LeaseSession:
    """Persistent worker connection so the supervisor can detect peer death and verify the PID."""

    def __init__(
        self,
        socket_path: Optional[Path] = None,
        owner: str = "worker",
        deadline_s: float = 30.0,
        op_name: str = "gpu_step",
    ) -> None:
        self.socket_path = Path(socket_path or DEFAULT_SOCKET_PATH).expanduser()
        self.pid = os.getpid()
        self.owner = owner
        self.deadline_s = max(0.05, float(deadline_s))
        self.op_name = op_name
        self.token: Optional[str] = None
        self.lease_id: Optional[str] = None
        self._sock: Optional[socket.socket] = None
        self._reader: Optional[Any] = None
        self.connect()

    def connect(self) -> None:
        sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        sock.settimeout(5.0)
        try:
            sock.connect(str(self.socket_path))
        except OSError as exc:
            sock.close()
            raise ResourceLeaseUnavailable(
                f"Cannot connect to supervisor socket {self.socket_path}: {exc}"
            ) from exc
        self._sock = sock
        self._reader = sock.makefile("r", encoding="utf-8")

    def _roundtrip(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        if self._sock is None or self._reader is None:
            raise ResourceLeaseUnavailable("lease session is not connected")
        try:
            self._sock.sendall((json.dumps(payload) + "\n").encode("utf-8"))
            line = self._reader.readline()
        except OSError as exc:
            raise ResourceLeaseUnavailable(f"supervisor IPC error: {exc}") from exc
        if not line:
            raise ResourceLeaseUnavailable("supervisor closed the lease connection")
        try:
            return json.loads(line)
        except ValueError as exc:
            raise ResourceLeaseUnavailable(f"invalid supervisor response: {exc}") from exc

    def acquire(
        self,
        wait_timeout: float = 0.0,
        cancel_event: Optional[threading.Event] = None,
    ) -> Dict[str, Any]:
        wait_s = max(0.0, float(wait_timeout))
        deadline = time.monotonic() + wait_s
        waiter_id = f"{self.pid}:{uuid.uuid4().hex[:8]}" if wait_s > 0 else ""
        while True:
            if cancel_event is not None and cancel_event.is_set():
                raise ResourceLeaseInterrupted("Metal lease wait canceled")
            response = self._roundtrip(
                {
                    "op": "acquire",
                    "pid": self.pid,
                    "owner": self.owner,
                    "deadline_s": self.deadline_s,
                    "op_name": self.op_name,
                    "waiter_id": waiter_id,
                    "enqueue": wait_s > 0,
                }
            )
            if response.get("ok"):
                self.token = str(response.get("token") or "")
                self.lease_id = str(response.get("lease_id") or "")
                return response
            if wait_s > 0 and response.get("error") == "BUSY":
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise ResourceLeaseTimeout(response, wait_s)
                step = min(0.05, max(0.005, remaining))
                if cancel_event is not None:
                    if cancel_event.wait(step):
                        raise ResourceLeaseInterrupted("Metal lease wait canceled")
                else:
                    time.sleep(step)
                continue
            raise ResourceLeaseBusy(response)

    def heartbeat(self) -> Dict[str, Any]:
        return self._roundtrip(
            {
                "op": "heartbeat",
                "pid": self.pid,
                "token": self.token or "",
                "lease_id": self.lease_id or "",
                "deadline_s": self.deadline_s,
            }
        )

    def release(self, settled: bool = True) -> Dict[str, Any]:
        if settled:
            settle_metal()
        return self._roundtrip(
            {
                "op": "release",
                "pid": self.pid,
                "token": self.token or "",
                "lease_id": self.lease_id or "",
                "settled": settled,
            }
        )

    def close(self) -> None:
        if self._reader is not None:
            try:
                self._reader.close()
            except OSError:
                pass
            self._reader = None
        if self._sock is not None:
            try:
                self._sock.close()
            except OSError:
                pass
            self._sock = None


class LeaseClient:
    """One-shot lease client (each request opens its own verified connection)."""

    def __init__(self, socket_path: Optional[Path] = None, owner: str = "worker") -> None:
        self.socket_path = Path(socket_path or DEFAULT_SOCKET_PATH).expanduser()
        self.owner = owner

    def request(self, payload: Dict[str, Any], timeout: float = 2.0) -> Dict[str, Any]:
        sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        try:
            sock.settimeout(timeout)
            sock.connect(str(self.socket_path))
            sock.sendall((json.dumps(payload) + "\n").encode("utf-8"))
            data = b""
            while b"\n" not in data:
                chunk = sock.recv(4096)
                if not chunk:
                    break
                data += chunk
            if not data.strip():
                return {"ok": False, "error": "EMPTY_RESPONSE"}
            return json.loads(data.decode("utf-8").strip())
        finally:
            sock.close()

    def acquire(self, deadline_s: float = 30.0, op_name: str = "gpu_step") -> Dict[str, Any]:
        return self.request(
            {
                "op": "acquire",
                "pid": os.getpid(),
                "owner": self.owner,
                "deadline_s": deadline_s,
                "op_name": op_name,
            }
        )


def metal_lease(
    socket_path: Optional[Path] = None,
    owner: str = "mlx-worker",
    deadline_s: float = 60.0,
    op_name: str = "gpu_step",
    wait_timeout: Optional[float] = None,
    cancel_event: Optional[threading.Event] = None,
):
    """Context manager granting the lease for one GPU operation."""
    from contextlib import contextmanager

    effective_wait = (
        float(getattr(config, "METAL_LEASE_WAIT_SECONDS", 5.0))
        if wait_timeout is None
        else max(0.0, float(wait_timeout))
    )

    @contextmanager
    def _ctx():
        session = LeaseSession(socket_path, owner=owner, deadline_s=deadline_s, op_name=op_name)
        granted = False
        try:
            session.acquire(wait_timeout=effective_wait, cancel_event=cancel_event)
            granted = True
            yield session
        finally:
            if granted:
                try:
                    session.release(settled=True)  # cooperative release: MLX synchronize + clear_cache
                except Exception:
                    pass
            session.close()

    return _ctx()


# ---------------------------------------------------------------------------
# The one Supervisor
# ---------------------------------------------------------------------------

class Supervisor:
    """Single runtime supervisor owning the Metal lease, SQLite writer actor and CAS memory store."""

    def __init__(
        self,
        db_path: Optional[Path] = None,
        socket_path: Optional[Path] = None,
        vector_dim: int = 4,
        memory_pressure_fn: Optional[Callable[[], bool]] = None,
        auto_start: bool = True,
    ) -> None:
        self.lease = MetalLeaseSupervisor(
            socket_path=socket_path, memory_pressure_fn=memory_pressure_fn
        )
        if auto_start:
            self.start()
        self.writer = SqliteWriterActor(db_path=db_path)
        self.memory = CASMemoryStore(self.writer, vector_dim=vector_dim)
        from core.arbiter import ArbiterStore
        self.arbiter = ArbiterStore(self.writer)
        if auto_start:
            self.arbiter.recover_on_startup()
        self.cache = CapabilityCache()

    def start(self) -> "Supervisor":
        self.lease.start()
        if hasattr(self, "arbiter"):
            self.arbiter.recover_on_startup()
        return self

    @property
    def mode(self) -> str:
        return "DEGRADED" if self.lease.degraded else "GPU"

    def cpu_threads(self, configured_threads: int) -> int:
        return cpu_fallback_threads(configured_threads)

    def status(self) -> Dict[str, Any]:
        return {
            "mode": self.mode,
            "capability_key": "|".join(capability_cache_key()),
            "arbiter": self.arbiter.get_metrics() if hasattr(self, "arbiter") else None,
            **self.lease.status(),
        }

    def stop(self) -> None:
        self.lease.stop()
        self.writer.close()

    def __enter__(self) -> "Supervisor":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.stop()


_SUPERVISOR: Optional[Supervisor] = None
_SUPERVISOR_LOCK = threading.Lock()


def get_supervisor() -> Supervisor:
    global _SUPERVISOR
    with _SUPERVISOR_LOCK:
        if _SUPERVISOR is None:
            try:
                _SUPERVISOR = Supervisor()
            except ResourceLeaseError:
                # A live supervisor already owns the UDS lease (e.g. an interactive
                # REPL): share it and keep this process's writer/CAS store local.
                _SUPERVISOR = Supervisor(auto_start=False)
        return _SUPERVISOR


def get_active_supervisor() -> Optional[Supervisor]:
    """Returns the running Supervisor singleton without starting one."""
    with _SUPERVISOR_LOCK:
        return _SUPERVISOR


def shutdown_supervisor() -> None:
    global _SUPERVISOR
    with _SUPERVISOR_LOCK:
        if _SUPERVISOR is not None:
            _SUPERVISOR.stop()
            _SUPERVISOR = None


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Nova-Claw P0 supervisor self-check")
    parser.add_argument("--socket", default=str(DEFAULT_SOCKET_PATH))
    parser.add_argument("--db", default=str(config.DB_PATH))
    args = parser.parse_args()
    sup = Supervisor(db_path=Path(args.db), socket_path=Path(args.socket))
    try:
        record = sup.memory.insert_record("supervisor self-check", embedding=deterministic_embedding("self-check"))
        print("inserted", record, "mode", sup.mode, "threads", sup.cpu_threads(64))
        print(sup.memory.apply_mutation(record, 1, "m1", content="supervisor self-check v2"))
        print("search", sup.memory.search("self-check"))
        print("status", sup.status())
    finally:
        sup.stop()
