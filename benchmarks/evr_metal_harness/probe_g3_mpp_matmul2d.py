#!/usr/bin/env python3
"""G3 MPP matmul2d correctness/indexing validation ONLY (no performance claim).

Lease-gated. No MLX imports until inside hold_metal_lease().
Uses Xcode 27.3 SDK headers via mx.fast.metal_kernel.
"""
from __future__ import annotations

import argparse
import json
import threading
from typing import Any, Dict, List

from lease_guard import hold_metal_lease
from os_telemetry import MemoryMonitor, error_metrics, read_thermal_struct, read_wired_limit_mb, read_system_pressure_level, read_swap_used_mb

HEADER = """
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
"""

# Multi-threadgroup kernel following the SDK MPPTensorOpsMatMul2d example:
# grid = (ceil(N/TN), ceil(M/TM)) threadgroups, each slicing its TMxTN tile
# in-kernel via threadgroup_position_in_grid. MLX steel_gemm_thin_nax pattern
# for tensor_inline views + cooperative destination.
# Metal extents order is (inner/contiguous, outer): A(K,M), B(N,K), C(N,M).
# {{ET}}/{{RELAX}} select input element type / descriptor relaxed_precision;
# destination cooperative tensor and Cout stay float32.
KERNEL_TMPL = r"""
constexpr int TM = {{TM}};
constexpr int TN = {{TN}};
constexpr int Kc = {{K}};
constexpr int Mg = {{M}};
constexpr int Ng = {{N}};

using extents_t = metal::dextents<int32_t, 2>;
using strides_t = metal::array<int32_t, 2>;
using tensor_t = metal::tensor<device {{ET}}, extents_t, metal::tensor_inline>;
using tensor_f_t = metal::tensor<device float, extents_t, metal::tensor_inline>;

// MLX passes inputs as const device T*; tensor ctor needs device T* (as in MLX steel kernels).
tensor_t tA((device {{ET}}*)Ain, extents_t(Kc, Mg), strides_t{1, Kc});
tensor_t tB((device {{ET}}*)Bin, extents_t(Ng, Kc), strides_t{1, Ng});
tensor_f_t tC((device float*)Cout, extents_t(Ng, Mg), strides_t{1, Ng});

uint2 tgid = threadgroup_position_in_grid.xy;
auto sA = tA.slice(0, int(tgid.y) * TM);
auto sB = tB.slice(int(tgid.x) * TN, 0);
auto sC = tC.slice(int(tgid.x) * TN, int(tgid.y) * TM);

constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
    TM, TN, static_cast<int>(metal::dynamic_extent),
    /*transpose_left=*/false, /*transpose_right=*/false,
    /*relaxed_precision=*/{{RELAX}});
mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroups<4>> op;

auto acc = op.get_destination_cooperative_tensor<decltype(sA), decltype(sB), float>();
for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
    acc[i] = 0.0f;
}
op.run(sA, sB, acc);
acc.store(sC);

// Stamp this threadgroup's tile at global coordinates (128 threads/threadgroup).
uint tid = thread_position_in_grid.x - tgid.x * 128u;
for (uint idx = tid; idx < uint(TM * TN); idx += 128u) {
    uint r = tgid.y * uint(TM) + idx / uint(TN);
    uint c = tgid.x * uint(TN) + idx % uint(TN);
    if (r < uint(Mg) && c < uint(Ng)) {
        Stamp[r * uint(Ng) + c] = nonce ^ (0x9E3779B9u + (r * 65537u) + c);
    }
}
"""


TM, TN = 64, 32


def _build_kernel(mx, M: int, N: int, K: int, et: str, relaxed: bool):
    src = (KERNEL_TMPL.replace("{{TM}}", str(TM)).replace("{{TN}}", str(TN))
           .replace("{{K}}", str(K)).replace("{{M}}", str(M)).replace("{{N}}", str(N))
           .replace("{{ET}}", et).replace("{{RELAX}}", "true" if relaxed else "false"))
    return mx.fast.metal_kernel(
        name=f"mpp_tgid_tm{TM}_tn{TN}_m{M}_n{N}_k{K}_{et}_{int(relaxed)}",
        input_names=["Ain", "Bin", "nonce"],
        output_names=["Cout", "Stamp"],
        header=HEADER,
        source=src,
        ensure_row_contiguous=True,
    )


def _launch(mx, np, kernel, A_in, B_in, M: int, N: int, nonce: int):
    return kernel(
        inputs=[A_in, B_in, np.uint32(nonce)],
        # MLX grid is total threads (not threadgroups): one 128-thread
        # threadgroup per TMxTN tile, 4 simdgroups cooperating per tile.
        grid=(((N + TN - 1) // TN) * 128, (M + TM - 1) // TM, 1),
        threadgroup=(32 * 4, 1, 1),
        output_shapes=[(M, N), (M, N)],
        output_dtypes=[mx.float32, mx.uint32],
    )


def _run_case(mx, np, M: int, N: int, K: int, seed: int) -> Dict[str, Any]:
    rng = np.random.default_rng(seed)
    A = rng.standard_normal((M, K), dtype=np.float32)
    B = rng.standard_normal((K, N), dtype=np.float32)
    nonce = int(rng.integers(1, 2**31 - 1, dtype=np.uint32))

    kernel = _build_kernel(mx, M, N, K, "float", False)
    Cout, Stamp = _launch(mx, np, kernel, mx.array(A), mx.array(B), M, N, nonce)
    mx.eval(Cout, Stamp)
    out = np.array(Cout)
    stamp = np.array(Stamp).astype(np.uint32)

    ref = (A.astype(np.float32) @ B.astype(np.float32)).astype(np.float32)
    metrics = error_metrics(out, ref)
    unwritten = int(np.count_nonzero(stamp == 0))
    expected = (np.uint32(nonce) ^ (np.uint32(0x9E3779B9)
                + (np.arange(M, dtype=np.uint32)[:, None] * np.uint32(65537))
                + np.arange(N, dtype=np.uint32)[None, :]))
    bad_stamp = int(np.count_nonzero(stamp != expected))
    _norm = metrics.get("norm_max_abs_err")
    ok = (unwritten == 0 and bad_stamp == 0 and (metrics.get("nan_count") or 0) == 0 and (metrics.get("inf_count") or 0) == 0 and (_norm if _norm is not None else 1.0) <= 1e-2)
    return {
        "shape": {"M": M, "N": N, "K": K, "TM": TM, "TN": TN},
        "seed": seed,
        "nonce": nonce,
        "metrics": metrics,
        "unwritten_elements": unwritten,
        "bad_stamp_elements": bad_stamp,
        "ok": ok,
    }


def _run_variant(mx, np, size: int, et: str, relaxed: bool, seed: int = 0) -> Dict[str, Any]:
    """Precision/perf measurement for one (dtype, relaxed) config at size^3.

    Error is measured end-to-end against the FP32 NumPy reference (FP16
    inputs are rounded first), so FP32's exact-zero result is never assumed
    to generalize. No pass gate: variants are reported, not asserted.
    """
    import time
    rng = np.random.default_rng(seed)
    A = rng.standard_normal((size, size), dtype=np.float32)
    B = rng.standard_normal((size, size), dtype=np.float32)
    ref = (A @ B).astype(np.float32)
    if et == "half":
        A_in, B_in = mx.array(A.astype(np.float16)), mx.array(B.astype(np.float16))
    else:
        A_in, B_in = mx.array(A), mx.array(B)
    kernel = _build_kernel(mx, size, size, size, et, relaxed)
    nonce = 7
    Cout, Stamp = _launch(mx, np, kernel, A_in, B_in, size, size, nonce)
    mx.eval(Cout, Stamp)  # warmup (also JIT-compiles)
    times_ms = []
    for _ in range(3):
        Cout, Stamp = _launch(mx, np, kernel, A_in, B_in, size, size, nonce)
        t0 = time.perf_counter()
        mx.eval(Cout, Stamp)
        times_ms.append((time.perf_counter() - t0) * 1e3)
    out = np.array(Cout)
    metrics = error_metrics(out, ref)
    med_ms = float(sorted(times_ms)[len(times_ms) // 2])
    return {
        "size": size, "dtype": et, "relaxed_precision": relaxed,
        "metrics_vs_fp32_ref": metrics,
        "median_ms": med_ms, "times_ms": times_ms,
        "tflops": (2.0 * size ** 3) / (med_ms / 1e3) / 1e12,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--owner", default="evr-metal-g3")
    ap.add_argument("--deadline-s", type=float, default=120.0)
    ap.add_argument("--wait-timeout", type=float, default=0.0)
    ap.add_argument("--heartbeat-interval-s", type=float, default=15.0)
    ap.add_argument("--out", default="")
    ap.add_argument("--perf-size", type=int, default=2048, help="perf/precision variant size (0 disables)")
    args = ap.parse_args()

    shapes = [(128, 64, 256), (64, 128, 256), (96, 80, 128), (73, 45, 130)]
    seeds = [0, 7, 42]
    result: Dict[str, Any] = {
        "probe": "g3_mpp_matmul2d",
        "label": "tgid-sliced MPP matmul2d correctness gates (FP32) + reported perf/precision variants (no gate)",
        "shapes": shapes,
        "seeds": seeds,
        "cases": [],
        "perf_variants": [],
    }
    abort_event = threading.Event()
    with hold_metal_lease(owner=args.owner, op_name="g3_mpp_matmul2d", deadline_s=max(args.deadline_s, 120.0), wait_timeout=args.wait_timeout, heartbeat_interval_s=args.heartbeat_interval_s) as lease:
        mon = MemoryMonitor(abort_event=abort_event, interval_s=0.05, sysctl_every=10, swap_delta_limit_mb=64.0, lease_check_fn=lease.heartbeat_if_due).start()
        try:
            import numpy as np  # lazy
            import mlx.core as mx  # lazy
            result["mlx_version"] = getattr(mx, "__version__", "unknown")
            result["wired_limit_mb"] = read_wired_limit_mb()
            result["pressure_level"] = read_system_pressure_level()
            result["swap_used_mb_start"] = read_swap_used_mb()
            result["thermal"] = read_thermal_struct()
            all_ok = True
            for (M, N, K) in shapes:
                for seed in seeds:
                    case = _run_case(mx, np, M, N, K, seed)
                    result["cases"].append(case)
                    if not case["ok"]:
                        all_ok = False
                    if abort_event.is_set():
                        all_ok = False
                        break
                if abort_event.is_set():
                    break
            result["ok"] = all_ok and not abort_event.is_set()
            if result["ok"] and args.perf_size > 0 and not abort_event.is_set():
                for et, relaxed in [("float", False), ("float", True), ("half", False), ("half", True)]:
                    result["perf_variants"].append(_run_variant(mx, np, args.perf_size, et, relaxed))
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
    print(json.dumps({"probe": result["probe"], "ok": result.get("ok"), "aborted": result.get("aborted"), "cases": len(result.get("cases", [])), "perf_variants": len(result.get("perf_variants", []))}, ensure_ascii=False))
    return 0 if result.get("ok") else 2


if __name__ == "__main__":
    raise SystemExit(main())
