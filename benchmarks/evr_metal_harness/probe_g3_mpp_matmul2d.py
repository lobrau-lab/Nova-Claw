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

# Single-tile kernel (TM x TN), specialized at build time by embedding constants.
# Follows SDK MPPTensorOpsMatMul2d example + MLX steel_gemm_thin_nax pattern:
# tensor_inline views over MLX device pointers, cooperative destination, store.
# Host side tiles over (M, N); each launch computes exactly one TMxTN tile.
# Metal extents order is (inner/contiguous, outer): A(K,TM), B(TN,K), C(TN,TM).
KERNEL_TMPL = r"""
constexpr int TM = {{TM}};
constexpr int TN = {{TN}};
constexpr int Kc = {{K}};

using extents_t = metal::dextents<int32_t, 2>;
using strides_t = metal::array<int32_t, 2>;
using tensor_t = metal::tensor<device float, extents_t, metal::tensor_inline>;

// MLX passes inputs as const device float*; tensor ctor needs device float* (as in MLX steel kernels).
tensor_t tA((device float*)Ain, extents_t(Kc, TM), strides_t{1, Kc});
tensor_t tB((device float*)Bin, extents_t(TN, Kc), strides_t{1, TN});
tensor_t tC((device float*)Cout, extents_t(TN, TM), strides_t{1, TN});

constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
    TM, TN, static_cast<int>(metal::dynamic_extent),
    /*transpose_left=*/false, /*transpose_right=*/false,
    /*relaxed_precision=*/false);
mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroups<4>> op;

auto acc = op.get_destination_cooperative_tensor<tensor_t, tensor_t, float>();
for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
    acc[i] = 0.0f;
}
op.run(tA, tB, acc);
acc.store(tC);

// Stamp every tile element (host grid is one threadgroup of 128 threads).
uint tid = thread_position_in_grid.x;
for (uint idx = tid; idx < uint(TM * TN); idx += 128u) {
    uint r = idx / uint(TN);
    uint c = idx % uint(TN);
    Stamp[idx] = nonce ^ (0x9E3779B9u + (r * 65537u) + c);
}
"""


def _run_case(mx, np, M: int, N: int, K: int, seed: int) -> Dict[str, Any]:
    TM, TN = 64, 32
    rng = np.random.default_rng(seed)
    A = rng.standard_normal((M, K), dtype=np.float32)
    B = rng.standard_normal((K, N), dtype=np.float32)
    nonce = int(rng.integers(1, 2**31 - 1, dtype=np.uint32))

    # One-tile kernel: tile host-side over (M, N), zero-padding edge tiles.
    src = KERNEL_TMPL.replace("{{TM}}", str(TM)).replace("{{TN}}", str(TN)).replace("{{K}}", str(K))
    kernel = mx.fast.metal_kernel(
        name=f"mpp_matmul2d_tm{TM}_tn{TN}_k{K}",
        input_names=["Ain", "Bin", "nonce"],
        output_names=["Cout", "Stamp"],
        header=HEADER,
        source=src,
        ensure_row_contiguous=True,
    )

    out = np.zeros((M, N), dtype=np.float32)
    stamp = np.zeros((M, N), dtype=np.uint32)
    bad_stamp = 0
    # Kernel stamps with tile-local indices; validate stamp pattern per tile.
    local_expected = (np.uint32(nonce) ^ (np.uint32(0x9E3779B9)
                      + (np.arange(TM, dtype=np.uint32)[:, None] * np.uint32(65537))
                      + np.arange(TN, dtype=np.uint32)[None, :]))
    for m0 in range(0, M, TM):
        rows = min(TM, M - m0)
        for n0 in range(0, N, TN):
            cols = min(TN, N - n0)
            A_tile = np.zeros((TM, K), dtype=np.float32)
            A_tile[:rows] = A[m0:m0 + rows]
            B_tile = np.zeros((K, TN), dtype=np.float32)
            B_tile[:, :cols] = B[:, n0:n0 + cols]
            Cout, Stamp = kernel(
                inputs=[mx.array(A_tile), mx.array(B_tile), np.uint32(nonce)],
                grid=(32 * 4, 1, 1),  # execution_simdgroups<4> -> 4*32 threads
                threadgroup=(32 * 4, 1, 1),
                output_shapes=[(TM, TN), (TM, TN)],
                output_dtypes=[mx.float32, mx.uint32],
            )
            mx.eval(Cout, Stamp)
            tile_out = np.array(Cout)
            tile_stamp = np.array(Stamp).astype(np.uint32)
            out[m0:m0 + rows, n0:n0 + cols] = tile_out[:rows, :cols]
            stamp[m0:m0 + rows, n0:n0 + cols] = tile_stamp[:rows, :cols]
            bad_stamp += int(np.count_nonzero(tile_stamp[:rows, :cols] != local_expected[:rows, :cols]))

    ref = (A.astype(np.float32) @ B.astype(np.float32)).astype(np.float32)
    metrics = error_metrics(out, ref)
    unwritten = int(np.count_nonzero(stamp == 0))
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


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--owner", default="evr-metal-g3")
    ap.add_argument("--deadline-s", type=float, default=120.0)
    ap.add_argument("--wait-timeout", type=float, default=0.0)
    ap.add_argument("--heartbeat-interval-s", type=float, default=15.0)
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    shapes = [(128, 64, 256), (64, 128, 256), (96, 80, 128), (73, 45, 130)]
    seeds = [0, 7, 42]
    result: Dict[str, Any] = {
        "probe": "g3_mpp_matmul2d",
        "label": "correctness/indexing validation ONLY (no performance claim)",
        "shapes": shapes,
        "seeds": seeds,
        "cases": [],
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
        finally:
            mon.stop()
            result["memory_monitor"] = mon.snapshot()
            result["swap_used_mb_end"] = read_swap_used_mb()
            result["aborted"] = bool(abort_event.is_set())
    if args.out:
        with open(args.out, "w", encoding="utf-8") as fh:
            fh.write(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({"probe": result["probe"], "ok": result.get("ok"), "aborted": result.get("aborted"), "cases": len(result.get("cases", []))}, ensure_ascii=False))
    return 0 if result.get("ok") else 2


if __name__ == "__main__":
    raise SystemExit(main())
