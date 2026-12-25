#!/usr/bin/env python3
"""Fail-closed Metal lease guard for EVR benchmarks.

Fixed lock order (prevents split-brain/deadlock):
  1. If supervisor socket exists: validate it, then acquire LeaseSession (UDS).
     NEVER fall back past an existing socket.
  2. Then acquire file ResourceLease("metal_compute").

Release is reverse order and exception-safe.
No --no-lease-dev escape hatch.
"""
from __future__ import annotations

import os
import stat
import sys
import threading
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator, Optional

# Repo root: /Users/tk/projects/Nova-Claw
_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from core.lease import ResourceLease, ResourceLeaseError as FileResourceLeaseError  # type: ignore
from core.supervisor import (  # type: ignore
    DEFAULT_SOCKET_PATH,
    LeaseSession,
    ResourceLeaseBusy as SupResourceLeaseBusy,
    ResourceLeaseError as SupResourceLeaseError,
    ResourceLeaseInterrupted as SupResourceLeaseInterrupted,
    ResourceLeaseTimeout as SupResourceLeaseTimeout,
    ResourceLeaseUnavailable as SupResourceLeaseUnavailable,
)


class LeaseUnavailableError(RuntimeError):
    """Lease could not be acquired (missing/busy/unreachable/invalid)."""


class LeaseLostError(RuntimeError):
    """Lease was lost or heartbeat/release failed."""


def _default_supervisor_sock() -> Path:
    return Path(os.getenv("NOVA_SUPERVISOR_SOCKET", str(DEFAULT_SOCKET_PATH))).expanduser()


def _validate_supervisor_socket(path: Path) -> None:
    try:
        st = os.lstat(path)
    except FileNotFoundError:
        return
    except OSError as exc:
        raise LeaseUnavailableError(f"cannot stat supervisor socket {path}: {exc}") from exc
    if stat.S_ISLNK(st.st_mode):
        raise LeaseUnavailableError(f"supervisor socket is a symlink (refusing): {path}")
    if not stat.S_ISSOCK(st.st_mode):
        raise LeaseUnavailableError(f"supervisor socket path is not a socket: {path}")
    mode = stat.S_IMODE(st.st_mode)
    if mode & (stat.S_IWGRP | stat.S_IWOTH):
        raise LeaseUnavailableError(f"supervisor socket is group/world-writable ({oct(mode)}): {path}")
    if hasattr(os, "getuid") and st.st_uid not in (os.getuid(), 0):
        raise LeaseUnavailableError(f"supervisor socket has unexpected owner uid={st.st_uid}: {path}")


class MetalLeaseGuard:
    def __init__(self, session: Optional[LeaseSession], file_lease: Optional[ResourceLease], heartbeat_interval_s: Optional[float]):
        self._session = session
        self._file_lease = file_lease
        self._lock = threading.Lock()
        self._heartbeat_interval_s = heartbeat_interval_s
        self._last_heartbeat = time.monotonic()

    @property
    def has_supervisor_session(self) -> bool:
        return self._session is not None

    def heartbeat_if_due(self, force: bool = False) -> None:
        """Thread-safe heartbeat callback for MemoryMonitor. No-op when no UDS session."""
        session = self._session
        if session is None:
            return
        interval = self._heartbeat_interval_s
        if interval is None or interval <= 0:
            interval = 30.0
        now = time.monotonic()
        with self._lock:
            if not force and (now - self._last_heartbeat) < interval:
                return
            try:
                resp = session.heartbeat()
            except (SupResourceLeaseError, OSError) as exc:
                raise LeaseLostError(f"metal lease heartbeat failed: {exc}") from exc
            if not isinstance(resp, dict) or not resp.get("ok"):
                raise LeaseLostError(f"metal lease heartbeat rejected: {resp!r}")
            self._last_heartbeat = now

    def release(self, *, settled: bool = True) -> None:
        """Release in reverse order: file lease first, then supervisor session."""
        errors = []
        # 1) file lease first
        if self._file_lease is not None:
            try:
                self._file_lease.release()
            except Exception as exc:
                errors.append(f"file_lease_release: {exc}")
            finally:
                self._file_lease = None
        # 2) supervisor session second
        session = self._session
        if session is not None:
            try:
                with self._lock:
                    resp = session.release(settled=settled)
                if isinstance(resp, dict) and resp.get("ok") is False:
                    errors.append(f"supervisor_release_rejected: {resp!r}")
            except Exception as exc:
                errors.append(f"supervisor_release: {exc}")
            finally:
                try:
                    session.close()
                except Exception as exc:
                    errors.append(f"supervisor_close: {exc}")
                self._session = None
        if errors:
            raise LeaseLostError("; ".join(errors))


@contextmanager
def hold_metal_lease(
    owner: str,
    op_name: str,
    deadline_s: float = 120.0,
    wait_timeout: float = 0.0,
    supervisor_sock: Optional[str] = None,
    heartbeat_interval_s: Optional[float] = None,
) -> Iterator[MetalLeaseGuard]:
    """Acquire Metal lease with fixed order. Fail closed; no fallback past existing socket."""
    deadline_s = max(float(deadline_s), 120.0)
    wait_timeout = max(0.0, float(wait_timeout))
    sock_path = Path(supervisor_sock).expanduser() if supervisor_sock else _default_supervisor_sock()

    _validate_supervisor_socket(sock_path)
    sock_exists = sock_path.exists()
    if sock_exists:
        # Revalidate after exists check (lstat already done, but keep explicit).
        _validate_supervisor_socket(sock_path)
        st = os.lstat(sock_path)
        if not stat.S_ISSOCK(st.st_mode):
            raise LeaseUnavailableError(f"supervisor socket path is not a socket: {sock_path}")

    session: Optional[LeaseSession] = None
    file_lease: Optional[ResourceLease] = None
    guard: Optional[MetalLeaseGuard] = None
    try:
        # Step 1: supervisor socket exists => MUST acquire UDS session (fail closed).
        if sock_exists:
            try:
                session = LeaseSession(
                    socket_path=sock_path,
                    owner=owner,
                    deadline_s=deadline_s,
                    op_name=op_name,
                )
                session.acquire(wait_timeout=wait_timeout, cancel_event=None)
            except (SupResourceLeaseBusy, SupResourceLeaseTimeout, SupResourceLeaseUnavailable,
                    SupResourceLeaseInterrupted, SupResourceLeaseError, OSError) as exc:
                # Never fall back past an existing socket.
                if session is not None:
                    try:
                        session.close()
                    except Exception:
                        pass
                    session = None
                raise LeaseUnavailableError(f"supervisor socket present but lease unavailable: {exc}") from exc

        # Step 2: file lease.
        try:
            file_lease = ResourceLease(resource_name="metal_compute", owner=owner, timeout=wait_timeout)
            ok = file_lease.acquire(blocking=True)
            if not ok:
                raise LeaseUnavailableError("file metal_compute lease busy/unavailable")
        except FileResourceLeaseError as exc:
            # Release supervisor session if we already acquired it (reverse order on setup failure).
            if session is not None:
                try:
                    session.release(settled=False)
                except Exception:
                    pass
                try:
                    session.close()
                except Exception:
                    pass
                session = None
            raise LeaseUnavailableError(f"file metal_compute lease unavailable: {exc}") from exc
        except Exception:
            if session is not None:
                try:
                    session.release(settled=False)
                except Exception:
                    pass
                try:
                    session.close()
                except Exception:
                    pass
                session = None
            raise

        guard = MetalLeaseGuard(session=session, file_lease=file_lease, heartbeat_interval_s=heartbeat_interval_s)
        yield guard
    except BaseException as body_exc:
        # Reverse-order cleanup; never mask body exception.
        cleanup_errors = []
        if guard is not None:
            try:
                guard.release(settled=True)
            except Exception as exc:
                cleanup_errors.append(str(exc))
        else:
            if file_lease is not None:
                try:
                    file_lease.release()
                except Exception as exc:
                    cleanup_errors.append(f"file_lease_release: {exc}")
            if session is not None:
                try:
                    with threading.Lock():
                        session.release(settled=False)
                except Exception as exc:
                    cleanup_errors.append(f"supervisor_release: {exc}")
                try:
                    session.close()
                except Exception as exc:
                    cleanup_errors.append(f"supervisor_close: {exc}")
        if cleanup_errors:
            # Attach cleanup info without masking original exception.
            try:
                body_exc.args = body_exc.args + (f"lease_cleanup_errors={cleanup_errors}",)
            except Exception:
                pass
        raise
    else:
        # Normal exit
        assert guard is not None
        guard.release(settled=True)
