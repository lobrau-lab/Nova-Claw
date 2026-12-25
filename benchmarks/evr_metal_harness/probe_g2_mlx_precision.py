#!/usr/bin/env python3
"""G2 precision/throughput probe (hypothesis check, NOT standalone NAX proof).

Lease-gated. No MLX imports happen until inside hold_metal_lease().
"""
from __future__ import annotations

import argparse
import json
import os
import threading
import time
from typing import Any, Dict

from lease_guard import hold_metal_lease
from os_telemetry import MemoryMonitor, error_metrics, read_thermal_struct, read_tool_versions, read_wired_limit_mb, read_system_pressure_level, read_swap_used_mb


def _env(name: str) -> str:
    v = os.getenv(name)
    return v if v is not None and v != "" else "unset"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--owner", default="evr-metal-g2")
    ap.add_argument("--deadline-s", type=float, default=120.0)
    ap.add_argument("--wait-timeout", type=float, default=0.0)
    ap.add_argument("--heartbeat-interval-s", type=float, default=15.0)
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    result: Dict[str, Any] = {
        "probe": "g2_mlx_precision",
        "label": "precision/throughput hypothesis check (NOT standalone NAX proof)",
        "env": {
            "MACOSX_DEPLOYMENT_TARGET": _env("MACOSX_DEPLOYMENT_TARGET"),
            "MLX_ENABLE_TF32": _env("MLX_ENABLE_TF32"),
        },
    }
    abort_event = threading.Event()
    with hold_metal_lease(
        owner=args.owner,
        op_name="g2_mlx_precision",
        deadline_s=max(args.deadline_s, 120.0),
        wait_timeout=args.wait_timeout,
        heartbeat_interval_s=args.heartbeat_interval_s,
    ) as lease:
        mon = MemoryMonitor(
            abort_event=abort_event,
            interval_s=0.05,
            sysctl_every=10,
            swap_delta_limit_mb=64.0,
            lease_check_fn=lease.heartbeat_if_due,
        ).start()
        try:
            import numpy as np  # lazy
            import mlx.core as mx  # lazy, only inside lease

            result["mlx_version"] = getattr(mx, "__version__", "unknown")
            result["is_nax_available"] = bool(getattr(mx, "is_nax_available", lambda: False)()) if hasattr(mx, "is_nax_available") else None
            try:
                result["device_info"] = str(mx.device_info())
            except Exception as exc:
                result["device_info"] = f"error:{exc}"
            result["wired_limit_mb"] = read_wired_limit_mb()
            result["pressure_level"] = read_system_pressure_level()
            result["swap_used_mb_start"] = read_swap_used_mb()
            result["thermal"] = read_thermal_struct()
            result["tool_versions"] = read_tool_versions()

            # 256x256 FP32 vs FP64 error metrics
            rng = np.random.default_rng(0)
            a = rng.standard_normal((256, 256), dtype=np.float32)
            b = rng.standard_normal((256, 256), dtype=np.float32)
            ref = (a.astype(np.float64) @ b.astype(np.float64))
            t0 = time.perf_counter()
            out32 = np.array(mx.matmul(mx.array(a, dtype=mx.float32), mx.array(b, dtype=mx.float32)))
            mx.eval()
            t1 = time.perf_counter()
            result["matmul_256_fp32_ms"] = (t1 - t0) * 1000.0
            result["matmul_256_fp32_vs_fp64"] = error_metrics(out32, ref)

            # n=4096 FP32/FP16 GEMM throughput
            n = 4096
            a4 = rng.standard_normal((n, n), dtype=np.float32)
            b4 = rng.standard_normal((n, n), dtype=np.float32)
            for dtype_name, mx_dtype in (("fp32", mx.float32), ("fp16", mx.float16)):
                A = mx.array(a4, dtype=mx_dtype)
                B = mx.array(b4, dtype=mx_dtype)
                mx.eval(A, B)
                # warmup
                C = mx.matmul(A, B)
                mx.eval(C)
                iters = 5
                t0 = time.perf_counter()
                for _ in range(iters):
                    C = mx.matmul(A, B)
                    mx.eval(C)
                dt = (time.perf_counter() - t0) / iters
                flops = 2.0 * (n ** 3)
                result[f"gemm_{n}_{dtype_name}_ms"] = dt * 1000.0
                result[f"gemm_{n}_{dtype_name}_tflops"] = flops / dt / 1e12
                if abort_event.is_set():
                    break
        finally:
            mon.stop()
            result["memory_monitor"] = mon.snapshot()
            result["swap_used_mb_end"] = read_swap_used_mb()
            result["aborted"] = bool(abort_event.is_set())
    if args.out:
        with open(args.out, "w", encoding="utf-8") as fh:
            fh.write(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(result, ensure_ascii=False))
    return 2 if result.get("aborted") else 0


if __name__ == "__main__":
    raise SystemExit(main())
