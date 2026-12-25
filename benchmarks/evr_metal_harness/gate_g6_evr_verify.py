#!/usr/bin/env python3
"""G6 strict promotion gate for EVR metal harness.

Decisions: PROMOTE / HOLD / REJECT.
Machine-generated --parity-json is required.
Missing telemetry => HOLD. Safety/parity/abort/pressure/lease violations => REJECT.
"""
from __future__ import annotations

import argparse
import json
import math
import statistics
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


def _load_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        rows.append(json.loads(line))
    return rows


def _mad_rel(values: List[float]) -> Optional[float]:
    if not values:
        return None
    med = statistics.median(values)
    if med == 0:
        return 0.0 if all(v == 0 for v in values) else float("inf")
    mad = statistics.median([abs(v - med) for v in values])
    return mad / abs(med)


def _get_num(row: Dict[str, Any], key: str) -> Optional[float]:
    v = row.get(key)
    if v is None:
        return None
    try:
        return float(v)
    except Exception:
        return None


def _mem_frac(row: Dict[str, Any]) -> Optional[float]:
    mon = row.get("memory_monitor") or {}
    peak = mon.get("peak_phys_footprint_bytes")
    wired_mb = row.get("iogpu_wired_limit_mb") or mon.get("wired_limit_mb")
    if peak is None or wired_mb in (None, 0):
        return None
    return float(peak) / (float(wired_mb) * 1024 * 1024)


def _swap_delta(row: Dict[str, Any]) -> Optional[float]:
    mon = row.get("memory_monitor") or {}
    d = mon.get("swap_delta_mb")
    if d is not None:
        return float(d)
    s0 = row.get("swap_used_mb_start")
    s1 = row.get("swap_used_mb_end")
    if s0 is None or s1 is None:
        return None
    return float(s1) - float(s0)


def _thermal_ok(row: Dict[str, Any]) -> Tuple[bool, str]:
    thermal = row.get("thermal") or {}
    state = thermal.get("thermal_state", row.get("thermal_state"))
    cpu_limit = thermal.get("cpu_speed_limit")
    # Apple Silicon gate supports thermal_state==0 when cpu_speed_limit is absent.
    if state == 0:
        if cpu_limit is None or cpu_limit == 100:
            return True, "ok"
        return False, f"thermal_state_0_but_cpu_speed_limit_{cpu_limit}"
    if state is None:
        # if explicit state missing, require no-warning+100% cpu limit
        no_warn = thermal.get("pmset_no_warning")
        if no_warn is True and (cpu_limit is None or cpu_limit == 100):
            return True, "pmset_no_warning"
        return False, "thermal_state_missing"
    return False, f"thermal_state_{state}"


def _check_common(rows: List[Dict[str, Any]], args: argparse.Namespace) -> Tuple[List[str], List[str], Dict[str, Any]]:
    rejects: List[str] = []
    holds: List[str] = []
    info: Dict[str, Any] = {}

    if len(rows) < args.min_rounds:
        holds.append(f"rounds<{args.min_rounds}")

    # required telemetry
    required = [
        "turn2_decode_tok_s", "turn2_ttft_ms", "memory_monitor", "thermal", "power_source", "iogpu_wired_limit_mb"
    ]
    for i, row in enumerate(rows):
        for k in required:
            if k not in row or row.get(k) is None:
                holds.append(f"missing_{k}_row{i}")
        # machine-generated parity json required at gate invocation, not per row

    # unique PIDs for process-scoped env vars (if provided)
    pids = [row.get("pid") for row in rows if row.get("pid") is not None]
    if pids and len(set(pids)) != len(pids):
        rejects.append("non_unique_pids")

    # power source consistency
    power_sources = [row.get("power_source") for row in rows if row.get("power_source") is not None]
    if power_sources and len(set(power_sources)) != 1:
        rejects.append(f"inconsistent_power_source:{sorted(set(power_sources))}")
    if power_sources and power_sources[0] not in ("ac", "battery", "unknown"):
        rejects.append(f"invalid_power_source:{power_sources[0]}")

    # abort/pressure/lease/safety
    for i, row in enumerate(rows):
        mon = row.get("memory_monitor") or {}
        if row.get("aborted") or mon.get("abort_reason"):
            rejects.append(f"abort_row{i}:{mon.get('abort_reason')}")
        pressure = row.get("pressure_level")
        if pressure is None:
            pressure = mon.get("pressure_level")
        if pressure is None:
            holds.append(f"missing_pressure_row{i}")
        elif float(pressure) > 1:
            rejects.append(f"pressure_level_row{i}:{pressure}")
        # lease violations
        if row.get("lease_violation"):
            rejects.append(f"lease_violation_row{i}")
        # memory fraction
        mf = _mem_frac(row)
        info.setdefault("mem_fracs", []).append(mf)
        if mf is None:
            holds.append(f"missing_mem_frac_row{i}")
        elif mf > args.max_mem_frac:
            rejects.append(f"mem_frac_row{i}:{mf:.4f}>{args.max_mem_frac}")
        sd = _swap_delta(row)
        info.setdefault("swap_deltas", []).append(sd)
        if sd is None:
            holds.append(f"missing_swap_delta_row{i}")
        elif sd > args.max_swap_delta_mb:
            rejects.append(f"swap_delta_row{i}:{sd:.2f}>{args.max_swap_delta_mb}")
        ok_th, th_reason = _thermal_ok(row)
        if not ok_th:
            rejects.append(f"thermal_row{i}:{th_reason}")

    return rejects, holds, info


def evaluate(rows_a: List[Dict[str, Any]], rows_b: Optional[List[Dict[str, Any]]], parity: Dict[str, Any], args: argparse.Namespace) -> Dict[str, Any]:
    rejects: List[str] = []
    holds: List[str] = []
    info: Dict[str, Any] = {}

    # parity required and machine-generated file loaded
    if not parity:
        rejects.append("missing_parity_json")
    else:
        if parity.get("ok") is not True:
            rejects.append("parity_not_ok")
        mref = parity.get("metrics_vs_fp32_cast_ref") or {}
        mstock = parity.get("metrics_vs_stock_mlx_op") or {}
        for name, m in (("ref", mref), ("stock", mstock)):
            if not m:
                rejects.append(f"missing_parity_metrics_{name}")
                continue
            for k in ("nan_count", "inf_count", "norm_max_abs_err"):
                if m.get(k) is None:
                    rejects.append(f"missing_parity_{name}_{k}")
            nan = m.get("nan_count")
            inf = m.get("inf_count")
            nerr = m.get("norm_max_abs_err")
            if nan is None or inf is None or nerr is None:
                rejects.append(f"missing_parity_{name}_values")
            else:
                if int(nan) != 0 or int(inf) != 0:
                    rejects.append(f"parity_{name}_nan_inf")
                if float(nerr) > args.max_norm_err:
                    rejects.append(f"parity_{name}_norm_err:{nerr}")

    rA, hA, iA = _check_common(rows_a, args)
    rejects.extend(rA); holds.extend(hA); info["A"] = iA

    if rows_b is not None:
        rB, hB, iB = _check_common(rows_b, args)
        rejects.extend(rB); holds.extend(hB); info["B"] = iB
    else:
        holds.append("missing_B_rows_single_arm")

    # performance stats
    dec_a = [v for v in (_get_num(r, "turn2_decode_tok_s") for r in rows_a) if v is not None]
    ttft_a = [v for v in (_get_num(r, "turn2_ttft_ms") for r in rows_a) if v is not None]
    dec_b = [v for v in (_get_num(r, "turn2_decode_tok_s") for r in (rows_b or [])) if v is not None]
    ttft_b = [v for v in (_get_num(r, "turn2_ttft_ms") for r in (rows_b or [])) if v is not None]

    if len(dec_a) < args.min_rounds or len(ttft_a) < args.min_rounds:
        holds.append("insufficient_A_metrics")
    if rows_b is not None and (len(dec_b) < args.min_rounds or len(ttft_b) < args.min_rounds):
        holds.append("insufficient_B_metrics")

    mad_dec_a = _mad_rel(dec_a); mad_ttft_a = _mad_rel(ttft_a)
    info["mad"] = {"decode_a": mad_dec_a, "ttft_a": mad_ttft_a, "decode_b": _mad_rel(dec_b), "ttft_b": _mad_rel(ttft_b)}
    for name, mad in ("decode_a", mad_dec_a), ("ttft_a", mad_ttft_a):
        if mad is None:
            holds.append(f"missing_mad_{name}")
        elif mad > args.max_rel_mad:
            holds.append(f"mad_{name}:{mad:.4f}>{args.max_rel_mad}")
    if rows_b is not None:
        for name, mad in ("decode_b", _mad_rel(dec_b)), ("ttft_b", _mad_rel(ttft_b)):
            if mad is None:
                holds.append(f"missing_mad_{name}")
            elif mad > args.max_rel_mad:
                holds.append(f"mad_{name}:{mad:.4f}>{args.max_rel_mad}")

    # gain/regress only when B present
    gain_pct = None
    ttft_regress_pct = None
    if rows_b is not None and dec_a and dec_b and ttft_a and ttft_b:
        med_a = statistics.median(dec_a)
        med_b = statistics.median(dec_b)
        med_ttft_a = statistics.median(ttft_a)
        med_ttft_b = statistics.median(ttft_b)
        gain_pct = ((med_b - med_a) / med_a * 100.0) if med_a else None
        ttft_regress_pct = ((med_ttft_b - med_ttft_a) / med_ttft_a * 100.0) if med_ttft_a else None
        info["medians"] = {"decode_a": med_a, "decode_b": med_b, "ttft_a": med_ttft_a, "ttft_b": med_ttft_b}
        info["gain_pct_decode"] = gain_pct
        info["ttft_regress_pct"] = ttft_regress_pct
        if gain_pct is None:
            holds.append("missing_gain_pct")
        elif gain_pct < args.min_gain_pct:
            holds.append(f"gain_pct:{gain_pct:.3f}<{args.min_gain_pct}")
        if ttft_regress_pct is None:
            holds.append("missing_ttft_regress_pct")
        elif ttft_regress_pct > args.max_ttft_regress_pct:
            rejects.append(f"ttft_regress_pct:{ttft_regress_pct:.3f}>{args.max_ttft_regress_pct}")
        # secondary regress check (placeholder: use decode as primary only; no secondary metric available)
        info["secondary_regress_pct"] = None

    if rejects:
        decision = "REJECT"
    elif holds:
        decision = "HOLD"
    else:
        decision = "PROMOTE"

    return {
        "decision": decision,
        "rejects": sorted(set(rejects)),
        "holds": sorted(set(holds)),
        "info": info,
        "thresholds": {
            "min_rounds": args.min_rounds,
            "min_gain_pct": args.min_gain_pct,
            "max_secondary_regress_pct": args.max_secondary_regress_pct,
            "max_ttft_regress_pct": args.max_ttft_regress_pct,
            "max_rel_mad": args.max_rel_mad,
            "max_mem_frac": args.max_mem_frac,
            "max_swap_delta_mb": args.max_swap_delta_mb,
            "max_norm_err": args.max_norm_err,
        },
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--a-jsonl", required=True, help="Baseline JSONL (A)")
    ap.add_argument("--b-jsonl", default=None, help="Candidate JSONL (B)")
    ap.add_argument("--parity-json", required=True, help="Machine-generated parity JSON")
    ap.add_argument("--min-rounds", type=int, default=3)
    ap.add_argument("--min-gain-pct", type=float, default=5.0)
    ap.add_argument("--max-secondary-regress-pct", type=float, default=2.0)
    ap.add_argument("--max-ttft-regress-pct", type=float, default=5.0)
    ap.add_argument("--max-rel-mad", type=float, default=0.05)
    ap.add_argument("--max-mem-frac", type=float, default=0.85)
    ap.add_argument("--max-swap-delta-mb", type=float, default=64.0)
    ap.add_argument("--max-norm-err", type=float, default=1e-2)
    args = ap.parse_args()

    rows_a = _load_jsonl(Path(args.a_jsonl))
    rows_b = _load_jsonl(Path(args.b_jsonl)) if args.b_jsonl else None
    parity = json.loads(Path(args.parity_json).read_text(encoding="utf-8"))
    out = evaluate(rows_a, rows_b, parity, args)
    print(json.dumps(out, ensure_ascii=False))
    return 0 if out["decision"] == "PROMOTE" else 2


if __name__ == "__main__":
    raise SystemExit(main())
