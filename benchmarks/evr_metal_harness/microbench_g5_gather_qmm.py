#!/usr/bin/env python3
"""G5 synthetic dispatch microbenchmark (NOT a model trace).

Lease-gated. No MLX imports until inside hold_metal_lease().
"""
from __future__ import annotations

import argparse
import json
import threading
import time
from typing import Any, Dict, List

from lease_guard import hold_metal_lease
from os_telemetry import MemoryMonitor, read_swap_used_mb, read_system_pressure_level, read_thermal_struct, read_wired_limit_mb


def _bench(fn, mx, iters: int = 20, warmup: int = 5) -> float:
    for _ in range(warmup):
        y = fn()
        mx.eval(y)
    t0 = time.perf_counter()
    for _ in range(iters):
        y = fn()
        mx.eval(y)
    return (time.perf_counter() - t0) / iters


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--owner", default="evr-metal-g5")
    ap.add_argument("--deadline-s", type=float, default=120.0)
    ap.add_argument("--wait-timeout", type=float, default=0.0)
    ap.add_argument("--heartbeat-interval-s", type=float, default=15.0)
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    result: Dict[str, Any] = {
        "probe": "g5_gather_qmm",
        "label": "synthetic_dispatch_microbenchmark_not_model_trace",
        "config": {"layers": 24, "E": 32, "top_k": 4, "D": 2880, "H": 2880, "group_size": 64, "bits": 4, "dtype": "bfloat16"},
    }
    abort_event = threading.Event()
    with hold_metal_lease(owner=args.owner, op_name="g5_gather_qmm", deadline_s=max(args.deadline_s, 120.0), wait_timeout=args.wait_timeout, heartbeat_interval_s=args.heartbeat_interval_s) as lease:
        mon = MemoryMonitor(abort_event=abort_event, interval_s=0.05, sysctl_every=10, swap_delta_limit_mb=64.0, lease_check_fn=lease.heartbeat_if_due).start()
        try:
            import numpy as np
            import mlx.core as mx

            result["mlx_version"] = getattr(mx, "__version__", "unknown")
            result["thermal"] = read_thermal_struct()
            result["wired_limit_mb"] = read_wired_limit_mb()
            result["pressure_level"] = read_system_pressure_level()
            result["swap_used_mb_start"] = read_swap_used_mb()

            E, D, H = 32, 2880, 2880
            group_size, bits = 64, 4
            rng = np.random.default_rng(0)
            # weight per expert: (H, D) in MLX quantized_matmul convention? use (D,H) style by transposing as needed.
            w = rng.standard_normal((E, H, D), dtype=np.float32).astype(np.float16)
            # quantize per expert
            qw_list = []
            scales_list = []
            biases_list = []
            for e in range(E):
                qw, scales, biases = mx.quantize(mx.array(w[e]), group_size=group_size, bits=bits, mode="affine")
                qw_list.append(qw)
                scales_list.append(scales)
                biases_list.append(biases)
            # stack as (E, ...)
            qW = mx.stack(qw_list)
            Sc = mx.stack(scales_list)
            Bi = mx.stack(biases_list)
            mx.eval(qW, Sc, Bi)

            def run_case(M: int, top_k: int) -> Dict[str, Any]:
                x = mx.array(rng.standard_normal((M, D), dtype=np.float32).astype(np.float16))
                idx = mx.array(np.stack([rng.choice(E, size=top_k, replace=False) for _ in range(M)]).astype(np.int32))
                mx.eval(x, idx)
                # stable argsort perm applied to BOTH x and idx
                idx_np = np.array(idx)
                perm_np = np.argsort(idx_np.reshape(-1), kind="stable")
                perm = mx.array(perm_np.astype(np.int32))
                inv_perm = mx.array(np.argsort(perm_np, kind="stable").astype(np.int32))
                x_rep = mx.repeat(x, repeats=top_k, axis=0)  # (M*top_k, D)
                idx_flat = mx.reshape(idx, (-1,))
                x_sorted = mx.take(x_rep, perm, axis=0)
                idx_sorted = mx.take(idx_flat, perm, axis=0)
                mx.eval(x_sorted, idx_sorted, inv_perm)

                # equivalence verification before timing
                x_unsorted = mx.take(x_sorted, inv_perm, axis=0)
                idx_unsorted = mx.take(idx_sorted, inv_perm, axis=0)
                mx.eval(x_unsorted, idx_unsorted)
                # Check exact index equality and value equality
                eq_idx = bool(np.array_equal(np.array(idx_unsorted), np.array(idx_flat)))
                eq_x = bool(np.allclose(np.array(x_unsorted.astype(mx.float32)), np.array(x_rep.astype(mx.float32)), atol=0, rtol=0))
                if not (eq_idx and eq_x):
                    return {"M": M, "top_k": top_k, "ok": False, "equivalence": {"idx": eq_idx, "x": eq_x}}

                def gather_mm():
                    # gather expert weights by sorted indices and do per-token quantized matmul
                    # simple loop over unique experts (synthetic microbench)
                    ys = []
                    # process in blocks by expert id
                    idx_s = np.array(idx_sorted)
                    xs = x_sorted
                    for e in range(E):
                        mask = (idx_s == e)
                        if not np.any(mask):
                            continue
                        sel = mx.array(np.nonzero(mask)[0].astype(np.int32))
                        xe = mx.take(xs, sel, axis=0)
                        ye = mx.quantized_matmul(xe, qW[e], scales=Sc[e], biases=Bi[e], group_size=group_size, bits=bits, mode="affine")
                        ys.append((sel, ye))
                    # scatter back in sorted order
                    out = mx.zeros((idx_sorted.shape[0], H), dtype=mx.float32)
                    for sel, ye in ys:
                        out = out.at[sel].add(ye.astype(mx.float32))
                    # unsort and reduce per token (sum top_k)
                    out_unsorted = mx.take(out, inv_perm, axis=0)
                    out_tok = mx.sum(mx.reshape(out_unsorted, (M, top_k, H)), axis=1)
                    return out_tok

                ms = _bench(gather_mm, mx, iters=10, warmup=3) * 1000.0
                return {"M": M, "top_k": top_k, "ok": True, "equivalence": {"idx": eq_idx, "x": eq_x}, "gather_qmm_ms": ms}

            cases = []
            for M in (1, 128):
                cases.append(run_case(M, top_k=4))
                if abort_event.is_set():
                    break
            result["cases"] = cases

            # single-projection small-M quantized_matmul sweep
            qW0, Sc0, Bi0 = qW[0], Sc[0], Bi[0]
            sweep = []
            for M in (1, 3, 4, 6, 8, 16, 128, 512):
                X = mx.array(rng.standard_normal((M, D), dtype=np.float32).astype(np.float16))
                mx.eval(X)
                ms = _bench(lambda: mx.quantized_matmul(X, qW0, scales=Sc0, biases=Bi0, group_size=group_size, bits=bits, mode="affine"), mx, iters=20, warmup=5) * 1000.0
                sweep.append({"M": M, "quantized_matmul_ms": ms})
                if abort_event.is_set():
                    break
            result["single_projection_sweep"] = sweep
            result["ok"] = all(c.get("ok") for c in cases) and not abort_event.is_set()
        finally:
            mon.stop()
            result["memory_monitor"] = mon.snapshot()
            result["swap_used_mb_end"] = read_swap_used_mb()
            result["aborted"] = bool(abort_event.is_set())

    if args.out:
        with open(args.out, "w", encoding="utf-8") as fh:
            fh.write(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({"probe": result["probe"], "ok": result.get("ok"), "aborted": result.get("aborted")}, ensure_ascii=False))
    return 0 if result.get("ok") else 2


if __name__ == "__main__":
    raise SystemExit(main())
