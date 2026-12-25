#!/usr/bin/env python3
"""macOS telemetry for EVR Metal harness. Read-only, no sudo/sysctl shelling required for core."""
from __future__ import annotations

import ctypes
import ctypes.util
import json
import math
import os
import subprocess
import threading
import time
from typing import Any, Callable, Dict, Optional

RUSAGE_INFO_V2 = 2
# Verified against Xcode 27.3 macOS SDK sys/resource.h on this host:
# offsetof(struct rusage_info_v2, ri_phys_footprint) == 72 (uint64 bytes).
RI_PHYS_FOOTPRINT_OFFSET = 72
RI_PHYS_FOOTPRINT_SIZE = 8


def _libc() -> ctypes.CDLL:
    return ctypes.CDLL(ctypes.util.find_library("c"))


def get_phys_footprint_bytes(pid: Optional[int] = None) -> int:
    """Return ri_phys_footprint bytes for pid (default current process)."""
    pid = os.getpid() if pid is None else int(pid)
    libc = _libc()
    # raw buffer large enough for rusage_info_v2 (160 bytes) and future-safe
    buf = (ctypes.c_uint8 * 256)()
    res = libc.proc_pid_rusage(pid, RUSAGE_INFO_V2, ctypes.byref(buf), ctypes.sizeof(buf))
    if res != 0:
        err = ctypes.get_errno()
        raise OSError(f"proc_pid_rusage failed pid={pid} res={res} errno={err}")
    return int.from_bytes(bytes(buf[RI_PHYS_FOOTPRINT_OFFSET:RI_PHYS_FOOTPRINT_OFFSET + RI_PHYS_FOOTPRINT_SIZE]), "little")


def read_thermal_state_nsprocessinfo() -> Optional[int]:
    """Return NSProcessInfo thermalState: 0 nominal,1 fair,2 serious,3 critical."""
    try:
        # Avoid importing Foundation unless available; use pyobjc-free fallback via objc bridge is not available.
        # Use a tiny python snippet via /usr/bin/python3? No external python; use ctypes objc runtime.
        objc = ctypes.cdll.LoadLibrary(ctypes.util.find_library("objc"))
        objc.objc_getClass.restype = ctypes.c_void_p
        objc.sel_registerName.restype = ctypes.c_void_p
        objc.objc_msgSend.restype = ctypes.c_void_p
        objc.objc_msgSend.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        ns_process_info = objc.objc_getClass(b"NSProcessInfo")
        sel_process_info = objc.sel_registerName(b"processInfo")
        sel_thermal_state = objc.sel_registerName(b"thermalState")
        proc_info = objc.objc_msgSend(ns_process_info, sel_process_info)
        # thermalState returns NSInteger
        objc.objc_msgSend.restype = ctypes.c_long
        val = int(objc.objc_msgSend(proc_info, sel_thermal_state))
        return val
    except Exception:
        return None


def _sysctl_int(name: str) -> Optional[int]:
    libc = _libc()
    # sysctlbyname
    sysctlbyname = libc.sysctlbyname
    sysctlbyname.argtypes = [ctypes.c_char_p, ctypes.c_void_p, ctypes.POINTER(ctypes.c_size_t), ctypes.c_void_p, ctypes.c_size_t]
    sysctlbyname.restype = ctypes.c_int
    size = ctypes.c_size_t(8)
    val = ctypes.c_uint64(0)
    rc = sysctlbyname(name.encode("utf-8"), ctypes.byref(val), ctypes.byref(size), None, 0)
    if rc != 0:
        # try uint32
        size32 = ctypes.c_size_t(4)
        val32 = ctypes.c_uint32(0)
        rc2 = sysctlbyname(name.encode("utf-8"), ctypes.byref(val32), ctypes.byref(size32), None, 0)
        if rc2 != 0:
            return None
        return int(val32.value)
    # size may be 4
    if size.value == 4:
        return int(ctypes.c_uint32(val.value).value)
    return int(val.value)


def read_wired_limit_mb() -> Optional[int]:
    v = _sysctl_int("iogpu.wired_limit_mb")
    return int(v) if v is not None else None


def read_system_pressure_level() -> Optional[int]:
    v = _sysctl_int("kern.memorystatus_vm_pressure_level")
    return int(v) if v is not None else None


def _run_cmd(cmd: list[str], timeout: float = 5.0) -> Dict[str, Any]:
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        return {"rc": p.returncode, "stdout": p.stdout, "stderr": p.stderr}
    except Exception as exc:
        return {"rc": None, "stdout": "", "stderr": str(exc)}


def read_swap_used_mb() -> Optional[float]:
    # parse vm.swapusage sysctl string
    libc = _libc()
    sysctlbyname = libc.sysctlbyname
    sysctlbyname.argtypes = [ctypes.c_char_p, ctypes.c_void_p, ctypes.POINTER(ctypes.c_size_t), ctypes.c_void_p, ctypes.c_size_t]
    sysctlbyname.restype = ctypes.c_int
    size = ctypes.c_size_t(0)
    name = b"vm.swapusage"
    rc = sysctlbyname(name, None, ctypes.byref(size), None, 0)
    if rc != 0 or size.value == 0:
        return None
    buf = ctypes.create_string_buffer(size.value)
    rc = sysctlbyname(name, buf, ctypes.byref(size), None, 0)
    if rc != 0:
        return None
    s = buf.value.decode("utf-8", "replace")
    # example: total = 3072.00M  used = 2140.31M  free = 931.69M  (encrypted)
    import re
    m = re.search(r"used\s*=\s*([0-9.]+)M", s)
    if m:
        return float(m.group(1))
    m = re.search(r"used\s*=\s*([0-9.]+)G", s)
    if m:
        return float(m.group(1)) * 1024.0
    return None


def read_thermal_struct() -> Dict[str, Any]:
    # pmset -g therm (read-only); parse cpu_speed_limit and no warning.
    therm = _run_cmd(["pmset", "-g", "therm"], timeout=5.0)
    batt = _run_cmd(["pmset", "-g", "batt"], timeout=5.0)
    raw_therm = (therm.get("stdout") or "") + (("\n" + therm["stderr"]) if therm.get("stderr") else "")
    raw_batt = (batt.get("stdout") or "")
    cpu_speed_limit = None
    pmset_no_warning = None
    for line in raw_therm.splitlines():
        line_s = line.strip()
        low = line_s.lower()
        if "cpu_speed_limit" in low:
            # formats vary: CPU_Speed_Limit = 100
            import re
            m = re.search(r"(\d+)", line_s.split("=")[-1]) if "=" in line_s else re.search(r"cpu_speed_limit\s*=?\s*(\d+)", low)
            if m:
                cpu_speed_limit = int(m.group(1))
        if "no thermal warning level has been recorded" in low:
            pmset_no_warning = True
        if "thermal warning level" in low and "no" not in low:
            pmset_no_warning = False
    # power source
    power_source = "unknown"
    if "AC Power" in raw_batt:
        power_source = "ac"
    if "Battery Power" in raw_batt:
        power_source = "battery"
    if "AC Power" in raw_batt and "Battery Power" in raw_batt:
        # both present in header sometimes; prefer Now drawing from
        for line in raw_batt.splitlines():
            if "Now drawing from" in line:
                if "AC Power" in line:
                    power_source = "ac"
                elif "Battery Power" in line:
                    power_source = "battery"
                break
    return {
        "thermal_state": read_thermal_state_nsprocessinfo(),
        "cpu_speed_limit": cpu_speed_limit,
        "pmset_no_warning": pmset_no_warning,
        "power_source": power_source,
        "raw_therm": raw_therm.strip(),
    }


def read_tool_versions() -> Dict[str, Any]:
    xcode = _run_cmd(["xcodebuild", "-version"], timeout=10.0)
    metal = _run_cmd(["xcrun", "metal", "-v"], timeout=10.0)
    # capture stderr on metal -v too
    return {
        "xcodebuild_version": {
            "rc": xcode.get("rc"),
            "stdout": (xcode.get("stdout") or "").strip(),
            "stderr": (xcode.get("stderr") or "").strip(),
        },
        "metal_v": {
            "rc": metal.get("rc"),
            "stdout": (metal.get("stdout") or "").strip(),
            "stderr": (metal.get("stderr") or "").strip(),
        },
    }


def error_metrics(actual: Any, ref: Any) -> Dict[str, Any]:
    """Compute error metrics. Uses numpy if arrays, else scalar path."""
    try:
        import numpy as np  # lazy
        a = np.asarray(actual)
        r = np.asarray(ref)
        diff = a.astype(np.float64) - r.astype(np.float64)
        abs_err = np.abs(diff)
        finite = np.isfinite(diff)
        max_abs = float(np.max(abs_err[finite])) if np.any(finite) else float("inf")
        norm = float(np.max(np.abs(r.astype(np.float64))[finite])) if np.any(finite) else 0.0
        norm_max = float(max_abs / max(norm, 1e-12))
        denom = np.maximum(np.abs(r.astype(np.float64)), 1e-12)
        rel = np.where(np.isfinite(denom) & (denom > 0), abs_err / denom, 0.0)
        masked_max_rel = float(np.max(rel[finite])) if np.any(finite) else float("inf")
        return {
            "max_abs_err": max_abs,
            "norm_max_abs_err": norm_max,
            "masked_max_rel_err": masked_max_rel,
            "nan_count": int(np.isnan(a).sum() + np.isnan(r).sum()),
            "inf_count": int(np.isinf(a).sum() + np.isinf(r).sum()),
        }
    except Exception:
        # scalar fallback
        try:
            a = float(actual)
            r = float(ref)
            nan_count = int(math.isnan(a)) + int(math.isnan(r))
            inf_count = int(math.isinf(a)) + int(math.isinf(r))
            max_abs = abs(a - r) if (not math.isnan(a) and not math.isnan(r)) else float("inf")
            norm_max = max_abs / max(abs(r), 1e-12)
            masked_max_rel = max_abs / max(abs(r), 1e-12)
            return {
                "max_abs_err": max_abs,
                "norm_max_abs_err": norm_max,
                "masked_max_rel_err": masked_max_rel,
                "nan_count": nan_count,
                "inf_count": inf_count,
            }
        except Exception:
            return {
                "max_abs_err": None,
                "norm_max_abs_err": None,
                "masked_max_rel_err": None,
                "nan_count": None,
                "inf_count": None,
            }


class MemoryMonitor:
    """Background sampler with abort conditions for GPU harness runs."""

    def __init__(
        self,
        abort_event: threading.Event,
        interval_s: float = 0.05,
        sysctl_every: int = 10,
        swap_delta_limit_mb: float = 64.0,
        lease_check_fn: Optional[Callable[[], None]] = None,
    ):
        self.abort_event = abort_event
        self.interval_s = interval_s
        self.sysctl_every = max(1, int(sysctl_every))
        self.swap_delta_limit_mb = float(swap_delta_limit_mb)
        self.lease_check_fn = lease_check_fn
        self._thread: Optional[threading.Thread] = None
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self.samples = 0
        self.peak_phys_footprint_bytes = 0
        self.start_swap_used_mb: Optional[float] = None
        self.last_swap_used_mb: Optional[float] = None
        self.last_wired_limit_mb: Optional[int] = None
        self.last_pressure_level: Optional[int] = None
        self.last_thermal_state: Optional[int] = None
        self.abort_reason: Optional[str] = None

    def snapshot(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "samples": self.samples,
                "peak_phys_footprint_bytes": self.peak_phys_footprint_bytes,
                "start_swap_used_mb": self.start_swap_used_mb,
                "last_swap_used_mb": self.last_swap_used_mb,
                "swap_delta_mb": (None if self.start_swap_used_mb is None or self.last_swap_used_mb is None else self.last_swap_used_mb - self.start_swap_used_mb),
                "wired_limit_mb": self.last_wired_limit_mb,
                "pressure_level": self.last_pressure_level,
                "thermal_state": self.last_thermal_state,
                "abort_reason": self.abort_reason,
            }

    def _set_abort(self, reason: str) -> None:
        with self._lock:
            if self.abort_reason is None:
                self.abort_reason = reason
        self.abort_event.set()

    def _run(self) -> None:
        try:
            swap0 = read_swap_used_mb()
        except Exception:
            swap0 = None
        with self._lock:
            self.start_swap_used_mb = swap0
            self.last_swap_used_mb = swap0
        while not self._stop.is_set() and not self.abort_event.is_set():
            try:
                fp = get_phys_footprint_bytes()
                with self._lock:
                    self.samples += 1
                    n = self.samples
                    if fp > self.peak_phys_footprint_bytes:
                        self.peak_phys_footprint_bytes = fp
                if n == 1 or (n % self.sysctl_every) == 0:
                    wired = read_wired_limit_mb()
                    pressure = read_system_pressure_level()
                    swap = read_swap_used_mb()
                    thermal = read_thermal_state_nsprocessinfo()
                    with self._lock:
                        self.last_wired_limit_mb = wired
                        self.last_pressure_level = pressure
                        self.last_swap_used_mb = swap
                        self.last_thermal_state = thermal
                        start_swap = self.start_swap_used_mb
                    if wired is not None and wired > 0:
                        if fp > wired * 1024 * 1024 * 0.90:
                            self._set_abort(f"footprint {fp} > 90% wired_limit_mb {wired}")
                    if pressure is not None and pressure > 1:
                        self._set_abort(f"pressure_level {pressure} > 1")
                    if start_swap is not None and swap is not None and (swap - start_swap) > self.swap_delta_limit_mb:
                        self._set_abort(f"swap_delta_mb {swap - start_swap:.2f} > {self.swap_delta_limit_mb}")
                if self.lease_check_fn is not None:
                    try:
                        self.lease_check_fn()
                    except Exception as exc:
                        self._set_abort(f"lease_check_failed: {exc}")
            except Exception as exc:
                self._set_abort(f"monitor_error: {exc}")
            self._stop.wait(self.interval_s)

    def start(self) -> "MemoryMonitor":
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, name="evr-metal-memory-monitor", daemon=True)
        self._thread.start()
        return self

    def stop(self) -> None:
        self._stop.set()
        t = self._thread
        if t is not None:
            t.join(timeout=2.0)
        self._thread = None
