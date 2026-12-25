#!/usr/bin/env python3
"""G4 Gemma VLM (text-only loader path) benchmark.

--dry-run validates config/manifest with ZERO MLX/VLM imports.
Live mode is lease-gated and lazy-imports mlx.core/mlx_vlm inside hold_metal_lease().
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from lease_guard import hold_metal_lease
from os_telemetry import MemoryMonitor, read_swap_used_mb, read_system_pressure_level, read_thermal_struct, read_wired_limit_mb

SCHEMA = "evr.metal_bench.v3"


def _env(name: str) -> str:
    v = os.getenv(name)
    return v if v is not None and v != "" else "unset"


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _resolve_model_path(model: str) -> Path:
    p = Path(model).expanduser()
    # follow symlink cleanly for the root itself
    try:
        return p.resolve()
    except Exception:
        return p


def _collect_shards(model_root: Path, config: Dict[str, Any]) -> List[Path]:
    # Prefer safetensors index if present
    index = model_root / "model.safetensors.index.json"
    files: List[Path] = []
    if index.exists():
        idx = json.loads(index.read_text(encoding="utf-8"))
        weight_map = idx.get("weight_map", {}) if isinstance(idx, dict) else {}
        names = sorted(set(weight_map.values()))
        for name in names:
            files.append((model_root / name))
    else:
        for p in sorted(model_root.glob("*.safetensors")):
            files.append(p)
        for p in sorted(model_root.glob("*.gguf")):
            files.append(p)
    # Also include config/tokenizer files? No, manifest is for model artifacts; include config + shards.
    return files


def _manifest(model_root: Path) -> Dict[str, Any]:
    config_path = model_root / "config.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    shards = _collect_shards(model_root, config)
    manifest_entries = []
    for p in [config_path] + shards:
        rp = p.resolve()  # follow symlinks cleanly
        st = rp.stat()
        manifest_entries.append({
            "path": str(p),
            "resolved_path": str(rp),
            "size_bytes": st.st_size,
            "mtime_ns": st.st_mtime_ns,
            "sha256": _sha256_file(rp),
        })
    manifest_hash = hashlib.sha256(json.dumps(manifest_entries, sort_keys=True).encode("utf-8")).hexdigest()
    text_cfg = config.get("text_config", {}) if isinstance(config.get("text_config"), dict) else {}
    vision_cfg = config.get("vision_config", {}) if isinstance(config.get("vision_config"), dict) else {}
    summary = {
        "model_type": config.get("model_type"),
        "architectures": config.get("architectures"),
        "text_config": {
            "model_type": text_cfg.get("model_type"),
            "num_hidden_layers": text_cfg.get("num_hidden_layers"),
            "num_attention_heads": text_cfg.get("num_attention_heads"),
            "num_key_value_heads": text_cfg.get("num_key_value_heads"),
            "head_dim": text_cfg.get("head_dim"),
            "max_position_embeddings": text_cfg.get("max_position_embeddings"),
            "sliding_window": text_cfg.get("sliding_window"),
            "hidden_size": text_cfg.get("hidden_size"),
            "vocab_size": text_cfg.get("vocab_size"),
        },
        "vision_config": {
            "model_type": vision_cfg.get("model_type"),
            "num_hidden_layers": vision_cfg.get("num_hidden_layers"),
            "num_attention_heads": vision_cfg.get("num_attention_heads"),
            "num_key_value_heads": vision_cfg.get("num_key_value_heads"),
            "head_dim": vision_cfg.get("head_dim"),
            "max_position_embeddings": vision_cfg.get("max_position_embeddings"),
            "hidden_size": vision_cfg.get("hidden_size"),
        },
        "quantization": config.get("quantization"),
    }
    return {
        "config_path": str(config_path),
        "config_sha256": _sha256_file(config_path.resolve()),
        "config_summary": summary,
        "artifacts": manifest_entries,
        "model_artifact_manifest_sha256": manifest_hash,
    }


def _append_jsonl(path: Path, obj: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(obj, ensure_ascii=False) + "\n")


def _token_ids(tokenizer: Any, text: str) -> List[int]:
    if hasattr(tokenizer, "encode"):
        ids = tokenizer.encode(text)
        if isinstance(ids, list):
            return ids
        try:
            return list(ids)
        except Exception:
            pass
    # fallback: tokenize via apply_chat_template path not used here
    raise RuntimeError("tokenizer.encode unavailable")


def _ttft_decode_metrics(token_times: List[float], prompt_n: int, gen_n: int, start_t: float, first_t: Optional[float], end_t: float) -> Dict[str, Any]:
    ttft_ms = ((first_t - start_t) * 1000.0) if first_t is not None else None
    prefill_tok_s = (prompt_n / (first_t - start_t)) if (first_t is not None and first_t > start_t) else None
    if first_t is not None and end_t > first_t and gen_n > 1:
        decode_tok_s = (gen_n - 1) / (end_t - first_t)
    elif first_t is not None and end_t > first_t and gen_n == 1:
        decode_tok_s = 1.0 / (end_t - first_t)
    else:
        decode_tok_s = None
    return {
        "ttft_ms": ttft_ms,
        "prefill_tok_s": prefill_tok_s,
        "decode_tok_s": decode_tok_s,
    }


def run_live(args: argparse.Namespace, manifest: Dict[str, Any]) -> Dict[str, Any]:
    if args.kv_bits is not None and not args.kv_manifest:
        raise SystemExit("--kv-bits is blocked unless --kv-manifest certifies config_sha256 (kv_quant_compatible:true)")
    kv_manifest = None
    if args.kv_manifest:
        kv_manifest = json.loads(Path(args.kv_manifest).read_text(encoding="utf-8"))
        if kv_manifest.get("config_sha256") != manifest["config_sha256"] or not kv_manifest.get("kv_quant_compatible"):
            raise SystemExit("--kv-manifest does not certify this config_sha256 as kv_quant_compatible:true")

    out_path = Path(args.out)
    abort_event = threading.Event()
    with hold_metal_lease(owner=args.owner, op_name="g4_gemma_vlm", deadline_s=max(args.deadline_s, 120.0), wait_timeout=args.wait_timeout, heartbeat_interval_s=args.heartbeat_interval_s) as lease:
        mon = MemoryMonitor(abort_event=abort_event, interval_s=0.05, sysctl_every=10, swap_delta_limit_mb=64.0, lease_check_fn=lease.heartbeat_if_due).start()
        try:
            import mlx.core as mx  # lazy
            from mlx_vlm import generate as vlm_generate, load as vlm_load  # lazy
            try:
                from mlx_vlm.models.cache import make_prompt_cache  # type: ignore
            except Exception:
                make_prompt_cache = None
            # mlx_vlm 0.7.11 prefix reuse + cached_tokens accounting requires
            # prompt_cache_state (PromptCacheState), not a raw prompt_cache list:
            # dispatch.stream_generate only sets reused_prefix_len on that path.
            try:
                from mlx_vlm.generate.common import PromptCacheState  # type: ignore
            except Exception:
                PromptCacheState = None

            try:
                mx.set_cache_limit(2 * 1024**3)
            except Exception:
                pass

            model, processor = vlm_load(args.model)
            tokenizer = getattr(processor, "tokenizer", processor)

            def run_turn(prompt: str, max_tokens: int, prompt_cache_state: Any = None) -> Dict[str, Any]:
                start = time.perf_counter()
                # mlx_vlm.generate returns GenerationResult(text, prompt_tokens, generation_tokens, ...)
                # For TTFT we approximate from total timing when streaming hooks unavailable.
                # Use generate() directly; capture timing around call.
                gen_kwargs = dict(
                    model=model,
                    processor=processor,
                    prompt=prompt,
                    max_tokens=max_tokens,
                    temperature=0.0,
                    verbose=False,
                )
                if prompt_cache_state is not None:
                    gen_kwargs["prompt_cache_state"] = prompt_cache_state
                first_t = None
                out = vlm_generate(**gen_kwargs)
                end = time.perf_counter()
                # no token callback available here; TTFT unavailable precisely without stream hooks.
                # Use end-start and mark ttft as unavailable rather than guessing.
                text = getattr(out, "text", str(out))
                prompt_tokens = int(getattr(out, "prompt_tokens", 0) or 0)
                gen_tokens = int(getattr(out, "generation_tokens", 0) or 0)
                cached_tokens = getattr(out, "prompt_cache_tokens", None)
                if cached_tokens is None:
                    cached_tokens = getattr(out, "cached_tokens", None)
                # TTFT has no direct field/timestamp in GenerationResult; leave null.
                # prompt_tps is measured by mlx_vlm up to first token: report as prefill rate.
                _ptps = getattr(out, "prompt_tps", None)
                metrics = {
                    "ttft_ms": None,
                    "prefill_tok_s": float(_ptps) if _ptps else None,
                    "decode_tok_s": (gen_tokens / (end - start)) if (end > start and gen_tokens > 0) else None,
                    "wall_s": end - start,
                    "text": text,
                    "prompt_tokens": prompt_tokens,
                    "generation_tokens": gen_tokens,
                    "cached_tokens": cached_tokens,
                    "cached_tokens_unknown": cached_tokens is None,
                }
                return metrics

            prompt1 = ("Please read the following instructions carefully and then reply with exactly: OK. " * 6)
            prompt2 = prompt1 + "\nNow reply with exactly: OK2"
            max_tokens = args.max_tokens

            # warmup
            _ = vlm_generate(model=model, processor=processor, prompt="Say hi.", max_tokens=4, temperature=0.0, verbose=False)

            prompt_cache_state = PromptCacheState() if PromptCacheState is not None else None

            turn1 = run_turn(prompt1, max_tokens=max_tokens, prompt_cache_state=prompt_cache_state)
            if abort_event.is_set():
                raise RuntimeError(f"aborted: {mon.snapshot().get('abort_reason')}")
            turn2 = run_turn(prompt2, max_tokens=max_tokens, prompt_cache_state=prompt_cache_state)
            if abort_event.is_set():
                raise RuntimeError(f"aborted: {mon.snapshot().get('abort_reason')}")

            rec = {
                "schema": SCHEMA,
                "ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "tag": args.tag,
                "model": args.model,
                "resolved_model": str(Path(args.model).expanduser().resolve()),
                "loader_path": "mlx_vlm_text_only",
                "config_sha256": manifest["config_sha256"],
                "model_artifact_manifest_sha256": manifest["model_artifact_manifest_sha256"],
                "env": {
                    "MACOSX_DEPLOYMENT_TARGET": _env("MACOSX_DEPLOYMENT_TARGET"),
                    "MLX_ENABLE_TF32": _env("MLX_ENABLE_TF32"),
                    "MLX_MAX_MB_PER_BUFFER": _env("MLX_MAX_MB_PER_BUFFER"),
                    "MLX_MAX_OPS_PER_BUFFER": _env("MLX_MAX_OPS_PER_BUFFER"),
                },
                "power_source": read_thermal_struct().get("power_source"),
                "thermal": read_thermal_struct(),
                "iogpu_wired_limit_mb": read_wired_limit_mb(),
                "pressure_level": read_system_pressure_level(),
                "swap_used_mb_start": read_swap_used_mb(),
                "mlx_version": getattr(mx, "__version__", "unknown"),
                "mlx_vlm_version": __import__("mlx_vlm").__version__ if hasattr(__import__("mlx_vlm"), "__version__") else "unknown",
                "turn1_prompt_tokens": turn1["prompt_tokens"],
                "turn1_generation_tokens": turn1["generation_tokens"],
                "turn1_cached_tokens": turn1["cached_tokens"],
                "turn1_ttft_ms": turn1["ttft_ms"],
                "turn1_prefill_tok_s": turn1["prefill_tok_s"],
                "turn1_decode_tok_s": turn1["decode_tok_s"],
                "turn1_wall_s": turn1["wall_s"],
                "turn2_prompt_tokens": turn2["prompt_tokens"],
                "turn2_generation_tokens": turn2["generation_tokens"],
                "turn2_cached_tokens": turn2["cached_tokens"],
                "turn2_ttft_ms": turn2["ttft_ms"],
                "turn2_prefill_tok_s": turn2["prefill_tok_s"],
                "turn2_decode_tok_s": turn2["decode_tok_s"],
                "turn2_wall_s": turn2["wall_s"],
                "aborted": bool(abort_event.is_set()),
            }
        finally:
            mon.stop()
            rec_monitor = mon.snapshot()
        rec["memory_monitor"] = rec_monitor
        rec["swap_used_mb_end"] = read_swap_used_mb()
        rec["aborted"] = bool(abort_event.is_set()) or bool(rec_monitor.get("abort_reason"))
        _append_jsonl(out_path, rec)
        return rec


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--owner", default="evr-metal-g4")
    ap.add_argument("--deadline-s", type=float, default=120.0)
    ap.add_argument("--wait-timeout", type=float, default=0.0)
    ap.add_argument("--heartbeat-interval-s", type=float, default=15.0)
    ap.add_argument("--max-tokens", type=int, default=32)
    ap.add_argument("--kv-bits", type=int, default=None)
    ap.add_argument("--kv-manifest", default=None)
    args = ap.parse_args()

    model_root = _resolve_model_path(args.model)
    manifest = _manifest(model_root)
    if args.dry_run:
        out = {
            "schema": SCHEMA,
            "dry_run": True,
            "model": args.model,
            "resolved_model": str(model_root),
            "tag": args.tag,
            "out": args.out,
            **manifest,
            "loader_path_expected": "mlx_vlm_text_only",
            "note": "dry-run only: no MLX/VLM imports, no GPU/model execution",
        }
        print(json.dumps(out, ensure_ascii=False))
        return 0

    rec = run_live(args, manifest)
    print(json.dumps({"ok": not rec.get("aborted"), "out": args.out, "tag": args.tag, "turn2_cached_tokens": rec.get("turn2_cached_tokens")}, ensure_ascii=False))
    return 0 if not rec.get("aborted") else 2


if __name__ == "__main__":
    raise SystemExit(main())
