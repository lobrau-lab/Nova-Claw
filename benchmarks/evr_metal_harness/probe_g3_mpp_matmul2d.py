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

# Template kernel is specialized at build time by embedding constants.
KERNEL_TMPL = r"""
constant uint TM = {{TM}};
constant uint TN = {{TN}};
constant uint Kc = {{K}}; // dynamic extent in extents is allowed, but we pass K as arg too

// mpp::tensor_ops::matmul2d descriptor
auto desc = mpp::tensor_ops::matmul2d_descriptor(
    TM, TN, /*dynamic K*/ metal::dynamic_extent,
    /*transpose_left=*/false, /*transpose_right=*/false,
    /*reduced_precision=*/false
);

auto A = mpp_tensor_view(Ain, metal::extents<int, TM, metal::dynamic_extent>(int(K)));
auto B = mpp_tensor_view(Bin, metal::extents<int, metal::dynamic_extent, TN>(int(K), int(N)));
auto C = mpp_tensor_view(Cout, metal::extents<int, TM, TN>());

auto matmul = desc.cooperative_matmul2d<decltype(A), decltype(B), decltype(C)>(A, B, C);
matmul.run(
    /*left_block=*/A,
    /*right_block=*/B,
    /*c_block=*/C,
    /*k_tile=*/int(K),
    /*m_tile_origin=*/0,
    /*n_tile_origin=*/0
);

// Writeback to global memory; stamp every element via get_multidimensional_index.
constexpr auto c_layout = matmul.get_destination_cooperative_tensor_layout();
auto c_ct = matmul.get_destination_cooperative_tensor<decltype(C), c_layout>();
for (uint i = 0; i < c_ct.get_capacity(); ++i) {
    if (c_ct.is_valid_element(i)) {
        auto idx = c_ct.get_multidimensional_index(i);
        uint r = uint(idx[0]);
        uint c = uint(idx[1]);
        if (r < TM && c < TN) {
            // store float result
            Cout[r * N + c] = float(c_ct.get_element(i));
            // stamp as non-zero uint32 to detect unwritten elements
            Stamp[r * N + c] = nonce ^ (0x9E3779B9u + (r * 65537u) + c);
        }
    }
}
"""


def _build_kernel(mx, TM: int, TN: int):
    src = KERNEL_TMPL.replace("{{TM}}", str(TM)).replace("{{TN}}", str(TN)).replace("{{K}}", "0")
    # Use tensor arguments; shapes/extents are runtime for K.
    # A: (TM,K) float32, B: (K,TN) float32, C: (TM,TN) float32 output, Stamp: (TM,TN) uint32
    return mx.fast.metal_kernel(
        name=f"mpp_matmul2d_tm{TM}_tn{TN}",
        input_names=["Ain", "Bin"],
        output_names=["Cout", "Stamp"],
        header=HEADER,
        source=src,
        ensure_row_contiguous=True,
    )


def _run_case(mx, np, M: int, N: int, K: int, seed: int) -> Dict[str, Any]:
    TM, TN = 64, 32
    rng = np.random.default_rng(seed)
    # Pad to tile for this simple validation kernel (tile-only kernel, one tile).
    # We still test requested shape by placing data in top-left and checking that region.
    A = rng.standard_normal((TM, K), dtype=np.float32)
    B = rng.standard_normal((K, TN), dtype=np.float32)
    # zero outside requested logical shape to keep reference deterministic
    A_mask = np.zeros_like(A); A_mask[:M, :K] = 1.0
    B_mask = np.zeros_like(B); B_mask[:K, :N] = 1.0
    A = (A * A_mask).astype(np.float32)
    B = (B * B_mask).astype(np.float32)

    kernel = _build_kernel(mx, TM, TN)
    nonce = int(rng.integers(1, 2**31 - 1, dtype=np.uint32))
    # Stamp output buffer initialized to zero to detect unwritten elements.
    Cout_template = mx.zeros((TM, TN), dtype=mx.float32)
    Stamp_template = mx.zeros((TM, TN), dtype=mx.uint32)

    # The kernel uses K argument in extents; we pass via template? easier: compile per-K.
    # Rebuild with K constant for extents where needed.
    src = KERNEL_TMPL.replace("{{TM}}", str(TM)).replace("{{TN}}", str(TN)).replace("{{K}}", str(K))
    kernel = mx.fast.metal_kernel(
        name=f"mpp_matmul2d_tm{TM}_tn{TN}_k{K}",
        input_names=["Ain", "Bin"],
        output_names=["Cout", "Stamp"],
        header=HEADER,
        source=src,
        ensure_row_contiguous=True,
    )
    outputs = kernel(
        inputs=[mx.array(A), mx.array(B)],
        template=[Cout_template, Stamp_template],
        grid=(32 * 4, 1, 1),  # execution_simdgroups<4> -> 4*32 threads
        threadgroup=(32 * 4, 1, 1),
        output_shapes=[(TM, TN), (TM, TN)],
        output_dtypes=[mx.float32, mx.uint32],
    )
    Cout, Stamp = outputs
    mx.eval(Cout, Stamp)
    out = np.array(Cout)
    stamp = np.array(Stamp).astype(np.uint32)

    ref = (A.astype(np.float32) @ B.astype(np.float32)).astype(np.float32)
    # check only logical region
    out_region = out[:M, :N]
    ref_region = ref[:M, :N]
    stamp_region = stamp[:M, :N]

    metrics = error_metrics(out_region, ref_region)
    unwritten = int(np.count_nonzero(stamp_region == 0))
    # also verify stamp pattern for written elements
    expected = (np.uint32(nonce) ^ (np.uint32(0x9E3779B9) + (np.arange(M, dtype=np.uint32)[:, None] * np.uint32(65537)) + np.arange(N, dtype=np.uint32)[None, :]))
    bad_stamp = int(np.count_nonzero(stamp_region != expected))
    ok = (unwritten == 0 and bad_stamp == 0 and (metrics.get("nan_count") or 0) == 0 and (metrics.get("inf_count") or 0) == 0 and (metrics.get("norm_max_abs_err") or 1.0) <= 1e-2)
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
