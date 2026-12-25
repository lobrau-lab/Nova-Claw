#!/usr/bin/env python3
"""G5 custom-kernel parity check.

Compares fused FP32-intermediate kernel against both:
- fused FP32->cast reference
- stock MLX op

Emits --parity-json. Lease-gated. No MLX imports until inside hold_metal_lease().
"""
from __future__ import annotations

import argparse
import json
import threading
from typing import Any, Dict

from lease_guard import hold_metal_lease
from os_telemetry import MemoryMonitor, error_metrics, read_swap_used_mb


KERNEL_SRC = r"""
uint idx = thread_position_in_grid.x;
float a = float(A[idx]);
float b = float(B[idx]);
float c = float(C[idx]);
// fused: (a*b + c) in fp32 intermediate, then cast/store as out dtype (float16/bfloat16 via output dtype)
Out[idx] = T(a * b + c);
"""


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--owner", default="evr-metal-g5-parity")
    ap.add_argument("--deadline-s", type=float, default=120.0)
    ap.add_argument("--wait-timeout", type=float, default=0.0)
    ap.add_argument("--heartbeat-interval-s", type=float, default=15.0)
    ap.add_argument("--parity-json", required=True)
    args = ap.parse_args()

    result: Dict[str, Any] = {
        "probe": "g5_custom_kernel_parity",
        "label": "fused fp32-intermediate parity vs fp32->cast ref and stock MLX op",
        "ok": False,
    }
    abort_event = threading.Event()
    with hold_metal_lease(owner=args.owner, op_name="g5_custom_kernel_parity", deadline_s=max(args.deadline_s, 120.0), wait_timeout=args.wait_timeout, heartbeat_interval_s=args.heartbeat_interval_s) as lease:
        mon = MemoryMonitor(abort_event=abort_event, interval_s=0.05, sysctl_every=10, swap_delta_limit_mb=64.0, lease_check_fn=lease.heartbeat_if_due).start()
        try:
            import numpy as np
            import mlx.core as mx

            n = 1024 * 64
            rng = np.random.default_rng(0)
            a = rng.standard_normal(n, dtype=np.float32).astype(np.float16)
            b = rng.standard_normal(n, dtype=np.float32).astype(np.float16)
            c = rng.standard_normal(n, dtype=np.float32).astype(np.float16)

            A = mx.array(a); B = mx.array(b); C = mx.array(c)
            mx.eval(A, B, C)

            # stock MLX op (in MLX dtype semantics)
            stock = mx.add(mx.multiply(A, B), C)
            mx.eval(stock)

            # fused FP32->cast reference
            ref = ((a.astype(np.float32) * b.astype(np.float32)) + c.astype(np.float32)).astype(np.float16)

            # custom fused kernel with FP32 intermediate
            kernel = mx.fast.metal_kernel(
                name="fma_fp32_intermediate",
                input_names=["A", "B", "C"],
                output_names=["Out"],
                header="#include <metal_stdlib>\nusing namespace metal;\n",
                source=KERNEL_SRC,
                ensure_row_contiguous=True,
            )
            out = kernel(
                inputs=[A, B, C],
                template=[("T", mx.float16)],
                grid=(n, 1, 1),
                threadgroup=(256, 1, 1),
                output_shapes=[(n,)],
                output_dtypes=[mx.float16],
            )[0]
            mx.eval(out)
            out_np = np.array(out)

            m_ref = error_metrics(out_np, ref)
            m_stock = error_metrics(out_np, np.array(stock))
            # both comparisons required
            ok = (
                (m_ref.get("nan_count", 1) == 0) and (m_ref.get("inf_count", 1) == 0) and
                (m_stock.get("nan_count", 1) == 0) and (m_stock.get("inf_count", 1) == 0) and
                (m_ref.get("norm_max_abs_err", 1.0) <= 1e-3) and
                (m_stock.get("norm_max_abs_err", 1.0) <= 1e-3)
            )
            result.update({
                "ok": ok,
                "n": n,
                "dtype": "float16",
                "metrics_vs_fp32_cast_ref": m_ref,
                "metrics_vs_stock_mlx_op": m_stock,
                "aborted": bool(abort_event.is_set()),
                "memory_monitor": None,
            })
        finally:
            mon.stop()
            result["memory_monitor"] = mon.snapshot()
            result["swap_used_mb_end"] = read_swap_used_mb()
            result["aborted"] = bool(abort_event.is_set()) or bool(mon.snapshot().get("abort_reason"))
            result["ok"] = bool(result.get("ok")) and not result["aborted"]

    with open(args.parity_json, "w", encoding="utf-8") as fh:
        json.dump(result, fh, ensure_ascii=False, indent=2)
        fh.write("\n")
    print(json.dumps({"ok": result["ok"], "parity_json": args.parity_json}, ensure_ascii=False))
    return 0 if result["ok"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
