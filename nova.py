#!/usr/bin/env python3
"""
Nova-Claw - Main Unified System Controller & Voice Agent CLI
Designed for Mac M5 (32GB Unified Memory Architecture).
Supports:
- Model Auto-Tuning, Selection & Downloading (Gemma, Qwen, DeepSeek, gpt-oss / get-oss)
- Restored Interactive `claw hud` Agentic Runner
- Open-Source Whisper STT & Zero-Shot Voice Clone TTS with `--additional-flags`
- Desktop Note Creation (`~/Desktop/DeepClaw_Notes`), App Takeover, and Plugin Management
"""

import sys
import os
import json
import argparse
import time
from pathlib import Path
from typing import Optional, List, Dict, Any

# Add project root to sys.path
sys.path.insert(0, str(Path(__file__).parent))

import config
from core.telemetry import get_system_metrics
from core.throttling import UnifiedMemoryGovernor
from core.residency import ModelResidencyManager, diagnose_evr_generation
from core.harness import auto_tune_environment, get_harness_profile
from core.model_manager import (
    select_and_tune_model,
    download_model_weights,
)
from core.hud import run_hud, handle_hud_command, SLASH_COMMANDS
from core.model_discovery import (
    apply_fastest_accurate_tuning,
    discover_inference_servers,
    list_omlx_models,
    recommend_best_model,
)
from core.onboard import apply_onboard_defaults, load_onboard_config, reset_all_config, run_onboard, save_last_run_defaults, show_all_config
from core.static_router import save_note_to_desktop
from core.workspace import register_launch_workspace
from memory.compactor import ContinuousCompactor
from skills.obsidian_brain import discover_obsidian_vaults, search_obsidian_notes, sync_obsidian_vault
from memory.db import MemoryStore
from training.trainer import ModelTrainer
from tools.system import clean_system_caches, get_system_health
from voice.assistant import NovaVoiceAssistant
from core.job_store import JobStore
from core.supervisor import get_supervisor, shutdown_supervisor

NOVA_CLI_API = "1"
SESSION_HISTORY_LIMIT = 20


def _session_path() -> Path:
    return config.APP_DIR / "last_session.json"


def _load_session(assistant: NovaVoiceAssistant) -> int:
    path = _session_path()
    if not path.is_file():
        return 0
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        hist = data.get("history") or []
        valid = [
            {"role": str(m["role"]), "content": str(m["content"])}
            for m in hist
            if isinstance(m, dict) and m.get("role") in ("user", "assistant") and isinstance(m.get("content"), str)
        ][-SESSION_HISTORY_LIMIT:]
        if valid:
            assistant.history = valid
        return len(valid)
    except Exception:
        return 0


def _save_session(assistant: NovaVoiceAssistant) -> None:
    path = _session_path()
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "model": getattr(assistant.residency, "model_name", config.DEFAULT_MODEL),
            "backend": getattr(assistant.residency, "backend", config.MODEL_BACKEND),
            "history": list(getattr(assistant, "history", []))[-SESSION_HISTORY_LIMIT:],
            "updated_at": time.time(),
        }
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        tmp.replace(path)
    except Exception:
        pass


def _clear_session() -> None:
    try:
        _session_path().unlink(missing_ok=True)
    except Exception:
        pass


def _build_assistant_from_args(args: argparse.Namespace) -> NovaVoiceAssistant:
    extra_flags = config.parse_additional_flags(getattr(args, "additional_flags", None))
    if getattr(args, "backend", None):
        config.MODEL_BACKEND = config.normalize_backend(args.backend)
        os.environ["NOVA_MODEL_BACKEND"] = config.MODEL_BACKEND
    if getattr(args, "model", None):
        select_and_tune_model(args.model, backend=getattr(args, "backend", None), persist=False)
    return NovaVoiceAssistant(
        model_name=getattr(args, "model", None) or config.DEFAULT_MODEL,
        whisper_model=getattr(args, "whisper_model", None),
        whisper_backend=getattr(args, "whisper_backend", None),
        voice_name=getattr(args, "voice_name", None),
        tts_backend=getattr(args, "tts_backend", None),
        voice_clone_model=getattr(args, "voice_clone_model", None),
        voice_clone_ref=getattr(args, "voice_clone_ref", None),
        voice_clone_text=getattr(args, "voice_clone_text", None),
        additional_flags=extra_flags,
    )


def cmd_status():
    metrics = get_system_metrics()
    health = get_system_health()
    residency = ModelResidencyManager()
    profile = get_harness_profile(config.DEFAULT_MODEL)
    try:
        residency.ensure_resident()
        residency.start_residency_watchdog()
    except Exception:
        pass
    store = MemoryStore()

    print("\033[1;36m====================================================================\033[0m")
    print("\033[1;37m 🐺 NOVA-CLAW · APPLE SILICON M5 MISSION CONTROL\033[0m")
    print("\033[1;36m====================================================================\033[0m")
    print(f"\033[1;33m[UNIFIED MEMORY & HARDWARE (32GB UMA · +5% STRICT GOVERNOR)]\033[0m")
    print(f"  • Host Unified RAM : {metrics['used_ram_mb']:.1f} MB used / {metrics['total_ram_mb']:.1f} MB total ({metrics['avail_ram_mb']:.1f} MB free)")
    print(f"  • Safe RAM Ceiling : {config.MAX_SAFE_RAM_MB:.1f} MB (Reserve: {config.RESERVE_RAM_MB:.1f} MB)")
    print(f"  • macOS Swap Space : {metrics['swap_used_mb']:.1f} MB active (Trigger: {config.MAX_SWAP_MB:.1f} MB)")
    print(f"  • Disk Free Space  : {health['disk_free_gb']} GB / {health['disk_total_gb']} GB")
    print(f"  • Desktop Notes Dir: {config.DESKTOP_STORAGE_DIR}")
    print(f"  • Metal GPU Core   : {metrics.get('gpu_arch', 'Apple M5 Metal')} [ACTIVE]")
    sme_str = "ACTIVE (FEAT_SME / SME2)" if metrics.get("cpu_sme_active") else "STANDBY"
    print(f"  • CPU Matrix/SME   : {sme_str}")

    print(f"\033[1;34m[NEURAL MODEL RESIDENCY & AUTO-TUNING]\033[0m")
    res_str = "\033[1;32m● MANAGED BY EVR UNIVERSE\033[0m"
    print(f"  • Model Name       : {config.DEFAULT_MODEL}")
    print(f"  • Detected Family  : {profile.family.upper()} (temp={profile.temperature}, top_p={profile.top_p}, kv_slots={profile.kv_cache_slots})")
    print(f"  • Residency Status : {res_str}")
    print(f"  • Model Backend    : {config.MODEL_BACKEND}")
    print(f"  • Engine Endpoint  : {config.OMLX_URL}")
    print(f"  • Voice / Whisper  : STT={config.WHISPER_MODEL} ({config.WHISPER_BACKEND}) | TTS={config.VOICE_CLONE_MODEL or config.VOICE_NAME}")

    print(f"\033[1;35m[KNOWLEDGE & MEMORY RETENTION]\033[0m")
    with store.get_connection() as conn:
        m_count = conn.execute("SELECT COUNT(*) FROM memories").fetchone()[0]
        f_count = conn.execute("SELECT COUNT(*) FROM file_compaction").fetchone()[0]
        s_count = conn.execute("SELECT COUNT(*) FROM skills_ledger").fetchone()[0]
        t_count = conn.execute("SELECT COUNT(*) FROM training_traces").fetchone()[0]

    print(f"  • Synthesized Memories : {m_count} records")
    print(f"  • Compacted Documents  : {f_count} files")
    print(f"  • Self-Authored Skills : {s_count} active tools")
    print(f"  • Execution Traces     : {t_count} training samples")
    print("\033[1;36m====================================================================\033[0m")


def cmd_ask(prompt: str, voice: bool = True, args: Optional[argparse.Namespace] = None):
    assistant = _build_assistant_from_args(args) if args else NovaVoiceAssistant()
    read_only = bool(getattr(args, "read_only", False)) if args is not None else False
    print(f"\n\033[1;34mUser:\033[0m {prompt}")
    ans = assistant.process_command(prompt, voice_output=voice, oneshot=True, read_only=read_only)
    try:
        save_last_run_defaults(last_input=prompt, last_output=ans)
    except Exception:
        pass
    if getattr(assistant, "last_turn_failed", False):
        print(ans, file=sys.stderr)
        raise SystemExit(1)
    st = assistant.last_stats
    if st.get("tokens_per_sec"):
        print(f"  \033[90m[{st.get('eval_count', 0)} gen tok @ {st['tokens_per_sec']} tok/s · KV cached {st.get('cached_tokens', 0)}/{st.get('prompt_tokens', 0)} · {st.get('duration_sec', 0)}s]\033[0m")
    elif st.get("tokens_saved"):
        print(f"  \033[90m[Static Router Hit · Saved ~{st['tokens_saved']} LLM tokens · 0.00s]\033[0m")
    print(f"\033[1;32mNova:\033[0m {ans}\n")


def cmd_continue(task_id: str, voice: bool = True):
    assistant = NovaVoiceAssistant()
    ans = assistant.resume_task(task_id, voice_output=voice)
    print(f"\033[1;32mNova:\033[0m {ans}\n")


def cmd_discard_task(task_id: str):
    if JobStore().delete_agent_task(task_id):
        print(f"Discarded task {task_id} and its checkpoint.")
    else:
        print(f"Task {task_id} was not found or is still active.")


def cmd_model(action: str = "list", target: Optional[str] = None, backend: Optional[str] = None, extra_flags: Optional[List[str]] = None, revision: Optional[str] = None):
    act = (action or "list").lower()
    if act in ("list", "servers"):
        server_models = list_omlx_models()
        print(f"\033[1;36m=== AVAILABLE MODELS ON THIS SYSTEM ({config.OMLX_URL}) ===\033[0m")
        if server_models:
            for idx, entry in enumerate(server_models, 1):
                mid = entry["id"]
                mark = "★" if mid == config.DEFAULT_MODEL else " "
                tag = f" [{entry['owned_by']}]"
                print(f"  {mark} [{idx}] {mid}{tag}")
        else:
            print("  (none discovered — start the universal server with `universal` or run discover_providers.py to scan local models)")
        print("\n\033[1;36m=== INFERENCE SERVERS ON DEVICE ===\033[0m")
        for srv in discover_inference_servers():
            active_mark = "★" if srv["backend"] == config.MODEL_BACKEND else " "
            models_str = ", ".join(srv["models"][:6]) if srv["models"] else "none"
            print(f"  {active_mark} [{srv['backend']:<8}] {srv['status']:<16} {srv['endpoint']} (models: {models_str})")
        if act == "servers":
            return
        if server_models:
            rec = recommend_best_model(goal="fastest_accurate")
            print(f"\n\033[1;32m★ Recommended (fastest accurate):\033[0m {rec['recommended_model']} via {rec['recommended_backend']}")
        return

    if act == "recommend":
        rec = recommend_best_model(goal="fastest_accurate")
        print(json.dumps(rec, indent=2))
        return

    if act in ("select", "use", "tune"):
        if not target:
            print("Error: specify an EVR model (evr/auto, evr/evr-model-a-chat, evr/evr-model-b-code) or server model ID.")
            return
        try:
            tuned = select_and_tune_model(target, backend=backend, persist=True)
        except ValueError as exc:
            print(f"Error: {exc}")
            return
        tuned = apply_fastest_accurate_tuning(tuned["model_name"], persist=True)
        print(f"\033[1;32m✔ Auto-tuned (fastest accurate) for model:\033[0m {tuned['model_name']} [{config.MODEL_BACKEND}]")
        print(json.dumps(tuned, indent=2))
        return

    if act in ("download", "pull"):
        if not target:
            print("Error: model downloads are unsupported; EVR Universe serves the weights.")
            return
        print(f"⬇ Downloading model '{target}' into {config.MODELS_DIR} and auto-tuning environment...")
        res = download_model_weights(target, additional_flags=extra_flags, revision=revision)
        print(json.dumps(res, indent=2))
        return


def _read_repl_prompt(prompt_str: str = "\n\033[1;36m✦ claw>\033[0m ") -> str:
    """Read a single or pasted multi-line prompt with live spelling-prediction hover box for /define /thesaurus /webster /wiki."""
    import select as _select

    if sys.stdin.isatty() and sys.stdout.isatty():
        try:
            evr_root = "/Users/tk/projects/evr-universe"
            if evr_root not in sys.path:
                sys.path.insert(0, evr_root)
            from evr.term_predict import read_prompt_with_predictions

            first = read_prompt_with_predictions(prompt_str)
        except Exception:
            first = input(prompt_str)
    else:
        first = input(prompt_str)
    lines = [first.replace("\x1b[200~", "").replace("\x1b[201~", "")]
    # If the user pasted a multi-line block, additional lines are already buffered on stdin.
    if sys.stdin.isatty():
        while True:
            try:
                ready = _select.select([sys.stdin], [], [], 0.05)[0]
            except Exception:
                break
            if not ready:
                break
            nxt = sys.stdin.readline()
            if not nxt:
                break
            cleaned = nxt.rstrip("\r\n").replace("\x1b[200~", "").replace("\x1b[201~", "")
            lines.append(cleaned)
    full = "\n".join(lines).strip()
    if len(lines) > 1:
        print(f"  \033[90m[Captured pasted prompt: {len(lines)} lines, {len(full)} chars as 1 turn]\033[0m")
    return full


def cmd_repl(voice: bool = False, args: Optional[argparse.Namespace] = None):
    assistant = _build_assistant_from_args(args) if args else NovaVoiceAssistant()
    restored = 0 if getattr(args, "new_session", False) else _load_session(assistant)
    if getattr(args, "new_session", False):
        _clear_session()
    try:
        import readline
        _slash_names = [c for c, _ in SLASH_COMMANDS] + ["/hud-dock", "/telemetry"]
        def _slash_completer(text: str, state: int) -> Optional[str]:
            if not text.startswith("/"):
                return None
            opts = [c for c in _slash_names if c.startswith(text.lower())]
            return opts[state] if state < len(opts) else None
        readline.set_completer_delims(" \t\n")
        readline.set_completer(_slash_completer)
        readline.parse_and_bind("tab: complete")
    except Exception:
        pass
    from core.numops_client import EvrNumOpsClient, FloatingHudOverlay
    active_model = getattr(assistant.residency, "model_name", config.DEFAULT_MODEL)
    _numops = EvrNumOpsClient(timeout=1.5)
    _floating_hud = FloatingHudOverlay(model_name=active_model, base_url=_numops.base_url)
    _floating_hud.start()
    print("\033[38;5;141m╭════════════════════════════════════════════════════════════════════════╮\033[0m")
    print("\033[38;5;141m│\033[0m  \033[1;38;5;213m◈ NOVA-CLAW\033[0m \033[38;5;87m· Cyber-Obsidian Agent REPL (Apple M5 MLX + ANE)\033[0m        \033[38;5;141m│\033[0m")
    print("\033[38;5;141m│\033[0m  \033[38;5;250m/monitor · /hud · /hud-dock · /model · /skills · /settings · /exit\033[0m  \033[38;5;141m│\033[0m")
    print("\033[38;5;141m│\033[0m  \033[38;5;48m● Auto-connecting live EVR-NO SSE stream pinned above & right\033[0m       \033[38;5;141m│\033[0m")
    print("\033[38;5;141m╰════════════════════════════════════════════════════════════════════════╯\033[0m")
    if restored:
        print(f"\033[38;5;244m[Resumed persistent session: {restored} prior messages · use /new to start fresh]\033[0m")
    try:
        while True:
            try:
                line = _read_repl_prompt("\n\033[1;38;5;213m◈ claw\033[38;5;87m›\033[0m ")
            except (EOFError, KeyboardInterrupt):
                print("\nExiting REPL.")
                break
            if not line:
                continue
            if line in ("/exit", "/quit"):
                break
            if line in ("/hud-dock", "/telemetry"):
                state = _floating_hud.toggle()
                print(f"  \033[38;5;87m[Floating EVR-NO HUD {'ENABLED' if state else 'HIDDEN'}]\033[0m")
                continue
            if line == "/hud":
                _floating_hud.stop(keep_stream=True)
                run_hud(assistant=assistant, once=False, voice=voice)
                _floating_hud.start()
                continue
            if line in ("/monitor", "/numops") or line.startswith(("/monitor ", "/numops ")):
                parts = line.split()
                win = parts[1] if len(parts) > 1 else "all"
                print(EvrNumOpsClient.format_monitor_panel(_numops.fetch_snapshot(window=win)))
                continue
            if line == "/status":
                cmd_status()
                print(EvrNumOpsClient.format_monitor_panel(_numops.fetch_snapshot()))
                continue
            if line == "/jobs":
                cmd_jobs()
                continue
            if line.startswith("/"):
                should_exit, handled_resp = handle_hud_command(assistant, line)
                if should_exit:
                    break
                if handled_resp is not None:
                    print(handled_resp)
                    continue
            ans = assistant.process_command(line, voice_output=voice)
            _save_session(assistant)
            st = assistant.last_stats
            if st.get("tokens_per_sec"):
                print(f"  \033[38;5;244m[{st.get('eval_count', 0)} tok · {st['tokens_per_sec']} tok/s · {st.get('duration_sec', 0)}s]\033[0m")
            elif st.get("tokens_saved"):
                print(f"  \033[38;5;244m[Zero-Token Router · Saved ~{st['tokens_saved']} tok]\033[0m")
            print(f"\033[1;38;5;87mNova:\033[0m {ans}")
    finally:
        _floating_hud.stop()


def cmd_live(mode=None, args: Optional[argparse.Namespace] = None):
    mode = mode or config.VOICE_MODE
    if mode not in ("hands-free", "push-to-talk"):
        raise ValueError("voice mode must be hands-free or push-to-talk")
    print(f"\033[1;35mStarting Nova-Claw voice assistant ({mode})...\033[0m")
    assistant = _build_assistant_from_args(args) if args else NovaVoiceAssistant()
    assistant.residency.start_residency_watchdog()
    compactor = ContinuousCompactor()

    assistant.tts.speak("Nova-Claw online. I am listening.")
    if mode == "hands-free":
        print("Nova is active. Speak commands (wake words: " + ", ".join(config.WAKE_WORDS) + ") or press Ctrl+C to stop.")
    else:
        print("Nova is active. Press Enter to record, or type /exit to stop.")

    last_sweep = time.time()
    try:
        while True:
            if mode == "push-to-talk":
                command = input("\n[Enter] record · [/exit] stop: ").strip().lower()
                if command in ("/exit", "/quit"):
                    break
            audio_file = assistant.stt.record_microphone(duration_seconds=config.VOICE_RECORD_SECONDS)
            if audio_file:
                try:
                    transcript = assistant.stt.transcribe_audio_file(audio_file).strip()
                finally:
                    audio_file.unlink(missing_ok=True)
                low = transcript.lower()
                if transcript and not transcript.startswith("[Speech") and (
                    mode == "push-to-talk" or any(w in low for w in config.WAKE_WORDS)
                ):
                    print(f"\n\033[1;34mHeard:\033[0m {transcript}")
                    ans = assistant.process_command(transcript, voice_output=True)
                    print(f"\033[1;32mNova:\033[0m {ans}")

            if time.time() - last_sweep > 300:
                compactor.run_sweep()
                compactor.synthesize_round()
                last_sweep = time.time()
            time.sleep(0.5)
    except KeyboardInterrupt:
        print("\nNova stopping gracefully.")
        assistant.residency.stop_residency_watchdog()


def cmd_train():
    print("\033[1;33mInitiating On-Device Training Round via Apple Metal...\033[0m")
    trainer = ModelTrainer()
    res = trainer.train_lora_round()
    print(f"Training Result: {res['status']}")
    if "duration_seconds" in res:
        print(f"Trained {res.get('traces_trained', 0)} traces in {res['duration_seconds']:.2f}s.")
    if "adapter_path" in res:
        print(f"LoRA Adapter saved to: {res['adapter_path']}")


def cmd_clean():
    res = clean_system_caches()
    print(f"Reclaimed {res['reclaimed_mb']:.2f} MB from system caches.")


def cmd_benchmark():
    from benchmarks.harness_benchmark import run_benchmark
    result = run_benchmark()
    print(f"Harness benchmark: {result['passed']}/{result['total']}")
    for name, passed in result["checks"].items():
        print(f"  {'PASS' if passed else 'FAIL'} {name}")
    return result["passed"] == result["total"]


def cmd_doctor() -> int:
    checks = {
        "nova.py": Path(__file__).is_file(),
        "config": Path(config.__file__).is_file(),
        "model": bool(config.DEFAULT_MODEL),
        "notes_dir": config.DESKTOP_STORAGE_DIR.parent.exists(),
    }
    try:
        config.normalize_backend(config.MODEL_BACKEND)
        checks["backend=EVR"] = True
    except ValueError:
        checks["backend=EVR"] = False
    print("Nova-Claw doctor")
    for name, ok in checks.items():
        print(f"  {'✓' if ok else '✗'} {name}")

    diag: Optional[Dict[str, Any]] = None
    if os.getenv("NOVA_SKIP_EVR_DIAGNOSTIC") != "1":
        diag = diagnose_evr_generation()
        print(f"  {'✓' if diag['ok'] else '✗'} EVR generation ({diag['model']} @ {diag['endpoint']})")
        if diag.get("status"):
            print(f"      status: {diag['status']}")
        if diag.get("issues"):
            print(f"      issues: {', '.join(diag['issues'])}")
        if diag.get("warnings"):
            print(f"      warnings: {', '.join(diag['warnings'])}")
        if diag.get("sample"):
            print(f"      sample: {diag['sample']!r}")
        if not diag["ok"]:
            print("      fix: start EVR Universe (`scripts/claw repl`) and check ~/.evr/evrd.log;")
            print("           the server must run a real model, not a deterministic placeholder backend.")
    ok = all(checks.values()) and (diag is None or bool(diag["ok"]))
    return 0 if ok else 1


def cmd_jobs(status=None, limit=50):
    store = JobStore()
    jobs = store.list_jobs(limit=limit, status=status)
    if not jobs:
        print("No jobs found.")
        return
    print(f"{'JOB ID':<18} {'STATUS':<16} {'CLASS':<12} {'OWNER':<10} {'RETRIES':<8}")
    print("-" * 70)
    for j in jobs:
        print(f"{j['job_id']:<18} {j['status']:<16} {j['resource_class']:<12} {j['owner']:<10} {j['retry_count']:<8}")


def _add_shared_runtime_flags(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--model", type=str, default=None, help="Select an EVR model (evr/auto, evr/evr-model-a-chat, evr/evr-model-b-code, or server model ID)")
    parser.add_argument("--backend", type=str, choices=("omlx",), default=None, help="Use the EVR Universe backend")
    parser.add_argument("--whisper-model", type=str, default=None, help="Open-source Whisper model (e.g. base.en, small.en, large-v3-turbo)")
    parser.add_argument("--whisper-backend", type=str, default=None, help="Whisper engine (auto, mlx_whisper, openai_whisper, faster_whisper, whisper_cpp)")
    parser.add_argument("--voice-clone-model", type=str, default=None, help="Zero-shot voice clone TTS model (e.g. mlx-community/F5-TTS, chatterbox, xtts_v2)")
    parser.add_argument("--voice-clone-ref", type=str, default=None, help="Path to reference .wav audio file for voice cloning")
    parser.add_argument("--voice-clone-text", type=str, default=None, help="Transcript of reference audio for voice cloning")
    parser.add_argument("--tts-backend", type=str, default=None, help="TTS backend (auto, voice_clone, mlx_audio, xtts, macos_say)")
    parser.add_argument("--voice-name", type=str, default=None, help="Fallback macOS voice name (default: Samantha)")
    parser.add_argument("--additional-flags", type=str, action="append", default=[], help="Pass-through flags for Whisper, Voice Clone, or LLM engine")
    parser.add_argument("--model-revision", type=str, default=None, help="Immutable Hugging Face revision required for model downloads")


def _execute_command(args: argparse.Namespace) -> None:
    if args.command == "status" or not args.command:
        if getattr(args, "backend", None):
            config.MODEL_BACKEND = config.normalize_backend(args.backend)
            os.environ["NOVA_MODEL_BACKEND"] = config.MODEL_BACKEND
        if getattr(args, "model", None):
            try:
                select_and_tune_model(args.model, backend=getattr(args, "backend", None), persist=False)
            except ValueError as exc:
                raise SystemExit(f"Error: {exc}")
        cmd_status()
    elif args.command == "hud":
        assistant = _build_assistant_from_args(args)
        if getattr(args, "new_session", False):
            _clear_session()
        else:
            _load_session(assistant)
        run_hud(assistant=assistant, once=args.once, voice=args.voice)
    elif args.command == "repl":
        cmd_repl(voice=args.voice, args=args)
    elif args.command == "ask":
        cmd_ask(args.query, voice=bool(args.voice and not args.no_voice), args=args)
    elif args.command == "model":
        cmd_model(
            action=args.action,
            target=args.target or args.model,
            backend=args.backend,
            extra_flags=config.parse_additional_flags(args.additional_flags),
            revision=args.model_revision,
        )
    elif args.command == "onboard":
        if getattr(args, "status", False):
            print(json.dumps(load_onboard_config(), indent=2))
        else:
            res = run_onboard(
                interactive=not getattr(args, "defaults", False),
                apply_defaults=getattr(args, "defaults", False),
            )
            print(json.dumps(res, indent=2))
    elif args.command == "obsidian":
        act = getattr(args, "obsidian_action", "vaults")
        if act == "vaults":
            vaults = [str(v) for v in discover_obsidian_vaults()]
            print(json.dumps({"vaults": vaults}, indent=2))
        elif act == "sync":
            targets = [Path(args.obsidian_target)] if getattr(args, "obsidian_target", None) else discover_obsidian_vaults()
            print(json.dumps([sync_obsidian_vault(v) for v in targets], indent=2))
        elif act == "search":
            q = getattr(args, "obsidian_target", None) or ""
            print(json.dumps(search_obsidian_notes(q), indent=2, default=str))
    elif args.command == "outbox":
        from core.supervisor import get_active_supervisor
        sup = get_active_supervisor()
        if sup is None or not hasattr(sup, "arbiter"):
            print(json.dumps({"error": "Supervisor Arbiter is not active."}, indent=2))
            return
        act = getattr(args, "outbox_action", "list")
        if act == "list":
            print(json.dumps(sup.arbiter.list_outbox_effects(status=getattr(args, "status", None), limit=getattr(args, "limit", 25), offset=getattr(args, "offset", 0)), indent=2))
        elif act == "inspect":
            print(json.dumps(sup.arbiter.inspect_outbox_effect(int(args.outbox_id)), indent=2))
        elif act == "schema":
            print(json.dumps(sup.arbiter.get_schema_status(), indent=2))
        elif act == "metrics":
            print(json.dumps(sup.arbiter.get_metrics(), indent=2))
        elif act == "retry":
            oid = int(args.outbox_id)
            print(json.dumps({"id": oid, "status": sup.arbiter.requeue_outbox_effect(oid)}, indent=2))
        elif act == "fail":
            oid = int(args.outbox_id)
            print(json.dumps({"id": oid, "status": sup.arbiter.fail_outbox_effect(oid, reason="cli_operator_failed")}, indent=2))
        elif act == "discard":
            oid = int(args.outbox_id)
            print(json.dumps({"id": oid, "status": sup.arbiter.discard_outbox_effect(oid, reason="cli_operator_canceled")}, indent=2))
    elif args.command == "config":
        from core.config_manager import ConfigSnapshotManager
        mgr = ConfigSnapshotManager()
        act = getattr(args, "config_action", "show")
        if act == "status":
            print(json.dumps(mgr.status(), indent=2, default=str))
        elif act == "show":
            print(json.dumps(mgr.show(), indent=2, default=str))
        elif act == "verify":
            res = mgr.verify()
            print(json.dumps(res, indent=2, default=str))
            if not res.get("ok"):
                raise SystemExit(1)
        elif act == "reset":
            print(json.dumps(mgr.reset(), indent=2, default=str))
        elif act == "apply":
            print(json.dumps(mgr.apply_profile(getattr(args, "config_target", None) or "fast"), indent=2, default=str))
        elif act == "lock":
            print(json.dumps(mgr.lock(), indent=2, default=str))
        elif act == "unlock":
            print(json.dumps(mgr.unlock(), indent=2, default=str))
        elif act == "save-last":
            print(json.dumps(save_last_run_defaults(), indent=2, default=str))
    elif args.command == "tools":
        from skills.system_discovery import discover_system_tools, inspect_system_tool, search_system_tools
        act = getattr(args, "tools_action", "refresh")
        if act in ("refresh", "scan"):
            print(json.dumps(discover_system_tools(), indent=2))
        elif act == "search":
            print(json.dumps(search_system_tools(getattr(args, "tools_query", None) or ""), indent=2, default=str))
        elif act == "inspect":
            print(json.dumps(inspect_system_tool(getattr(args, "tools_query", None) or ""), indent=2, default=str))
    elif args.command == "mcp":
        from core.mcp_client import MCPRegistry, call_mcp_tool, list_mcp_tools
        reg = MCPRegistry()
        act = getattr(args, "mcp_action", "list")
        if act == "list":
            print(json.dumps(reg.load(), indent=2))
        elif act == "add-stdio":
            cmd = (getattr(args, "mcp_target", None) or "").split()
            print(json.dumps(reg.register(args.mcp_name, transport="stdio", command=cmd), indent=2))
        elif act == "add-http":
            print(json.dumps(reg.register(args.mcp_name, transport="http", url=args.mcp_target), indent=2))
        elif act == "tools":
            print(json.dumps(list_mcp_tools(args.mcp_name, registry=reg), indent=2))
        elif act == "call":
            payload = json.loads(args.mcp_args) if getattr(args, "mcp_args", None) else {}
            print(json.dumps(call_mcp_tool(args.mcp_name, args.mcp_target, payload, registry=reg), indent=2))
        elif act == "remove":
            print(json.dumps({"removed": reg.remove(args.mcp_name)}, indent=2))
    elif args.command == "self-check":
        from core.self_improve import self_inspect
        from core.supervisor import get_active_supervisor
        sup = get_active_supervisor()
        print(json.dumps(self_inspect(arbiter=getattr(sup, "arbiter", None)), indent=2))
    elif args.command == "minutes":
        from voice.minutes import MinutesKeeper
        mk = MinutesKeeper(title=getattr(args, "title", "") or "")
        if getattr(args, "text", None):
            for line in args.text.splitlines():
                mk.add_utterance(line)
        else:
            print("Dictation minute-keeper active. Enter lines (blank or /done to finish):")
            while True:
                try:
                    line = input("minutes> ").strip()
                except (EOFError, KeyboardInterrupt):
                    break
                if not line or line in ("/done", "/exit"):
                    break
                mk.add_utterance(line)
        print(json.dumps(mk.finalize(), indent=2))
    elif args.command == "download-model":
        cmd_model(
            action="download",
            target=args.target,
            backend=args.backend,
            extra_flags=config.parse_additional_flags(args.additional_flags),
            revision=args.model_revision,
        )
    elif args.command == "note":
        saved = save_note_to_desktop(title=args.title, content=args.content, subfolder=args.subfolder)
        print(f"Saved note to Desktop folder: {saved}")
    elif args.command == "agent-card":
        print(json.dumps(NovaVoiceAssistant().get_agent_card(), indent=2))
    elif args.command == "serve-a2a":
        from core.a2a_server import serve_a2a
        serve_a2a(port=args.port)
    elif args.command == "continue":
        cmd_continue(args.task_id, voice=bool(args.voice and not args.no_voice))
    elif args.command == "discard-task":
        cmd_discard_task(args.task_id)
    elif args.command == "live":
        cmd_live(mode=args.mode, args=args)
    elif args.command == "train":
        cmd_train()
    elif args.command == "clean":
        cmd_clean()
    elif args.command == "benchmark":
        raise SystemExit(0 if cmd_benchmark() else 1)
    elif args.command == "doctor":
        raise SystemExit(cmd_doctor())
    elif args.command == "pick-launch":
        from core.model_discovery import choose_universal_model
        evr_url = os.getenv("EVR_URL", "http://127.0.0.1:8080").rstrip("/")
        chosen = choose_universal_model(evr_url=evr_url)
        if not chosen:
            raise SystemExit(1)
        config.OMLX_URL = evr_url
        config.MODEL_BACKEND = "omlx"
        config.DEFAULT_MODEL = chosen
        os.environ["OMLX_URL"] = evr_url
        os.environ["NOVA_MODEL_BACKEND"] = "omlx"
        os.environ["NOVA_MODEL"] = chosen
        print(f"\n\033[1;32m✔ Serving '{chosen}' via EVR Universal Server ({evr_url}) -> Nova-Claw ({args.target_mode})\033[0m\n")
        if args.target_mode == "hud":
            assistant = _build_assistant_from_args(args)
            if getattr(args, "new_session", False):
                _clear_session()
            else:
                _load_session(assistant)
            run_hud(assistant=assistant, once=getattr(args, "once", False), voice=getattr(args, "voice", False))
        else:
            cmd_repl(voice=getattr(args, "voice", False), args=args)
    elif args.command == "jobs":
        cmd_jobs(status=args.status, limit=args.limit)


def main():
    parser = argparse.ArgumentParser(description="Nova-Claw System Controller (Mac M5)")
    parser.add_argument("--api-version", action="version", version=NOVA_CLI_API)
    _add_shared_runtime_flags(parser)
    subparsers = parser.add_subparsers(dest="command")

    subparsers.add_parser("status", help="Display hardware, memory, auto-tune, and model status")

    hud_p = subparsers.add_parser("hud", help="Launch live full-screen Mission Control HUD & Agentic Runner")
    hud_p.add_argument("--once", action="store_true", help="Render single HUD snapshot and exit")
    hud_p.add_argument("--voice", action="store_true", help="Enable spoken voice output in HUD")
    hud_p.add_argument("--new", dest="new_session", action="store_true", help="Start a fresh conversation instead of resuming last session")
    _add_shared_runtime_flags(hud_p)

    repl_p = subparsers.add_parser("repl", help="Start interactive multi-turn agent REPL")
    repl_p.add_argument("--voice", action="store_true", help="Enable spoken voice output in REPL")
    repl_p.add_argument("--new", dest="new_session", action="store_true", help="Start a fresh conversation instead of resuming last session")
    _add_shared_runtime_flags(repl_p)

    live_p = subparsers.add_parser("live", help="Run live voice assistant loop (Whisper STT + Voice Clone / TTS)")
    live_p.add_argument("--mode", choices=("hands-free", "push-to-talk"), default=None)
    _add_shared_runtime_flags(live_p)

    model_p = subparsers.add_parser("model", help="Discover servers, recommend, auto-tune, list, or download models")
    model_p.add_argument("action", nargs="?", choices=("list", "servers", "recommend", "select", "use", "tune", "download", "pull"), default="list")
    model_p.add_argument("target", nargs="?", default=None, help="EVR model ID (evr/auto, evr/evr-model-a-chat, evr/evr-model-b-code) or server model ID")
    _add_shared_runtime_flags(model_p)

    onboard_p = subparsers.add_parser("onboard", help="Interactive setup wizard for server, model, tools, workspaces, and Obsidian")
    onboard_p.add_argument("--defaults", action="store_true", help="Apply recommended fastest-accurate defaults non-interactively")
    onboard_p.add_argument("--status", action="store_true", help="Print saved onboarding defaults")

    obs_p = subparsers.add_parser("obsidian", help="Obsidian 2nd-brain vault discovery, sync, and search")
    obs_p.add_argument("obsidian_action", nargs="?", choices=("vaults", "sync", "search"), default="vaults")
    obs_p.add_argument("obsidian_target", nargs="?", default=None, help="Vault path (sync) or query (search)")

    outbox_p = subparsers.add_parser("outbox", help="Inspect and dispose Arbiter transactional outbox effects")
    outbox_p.add_argument("outbox_action", nargs="?", choices=("list", "inspect", "retry", "fail", "discard", "schema", "metrics"), default="list")
    outbox_p.add_argument("outbox_id", nargs="?", type=int, default=None, help="Outbox row ID for inspect/retry/fail/discard")
    outbox_p.add_argument("--status", type=str, default=None, help="Filter outbox list by status")
    outbox_p.add_argument("--limit", type=int, default=25)
    outbox_p.add_argument("--offset", type=int, default=0)

    cfg_p = subparsers.add_parser("config", help="Unified versioned config control (`claw-config`)")
    cfg_p.add_argument("config_action", nargs="?", choices=("status", "show", "verify", "reset", "apply", "lock", "unlock", "save-last"), default="show")
    cfg_p.add_argument("config_target", nargs="?", default=None, help="Profile name for `apply` (fast, accurate, safe_mutation)")

    tools_p = subparsers.add_parser("tools", help="Refresh, search, and inspect installed system CLIs and macOS apps")
    tools_p.add_argument("tools_action", nargs="?", choices=("refresh", "scan", "search", "inspect"), default="refresh")
    tools_p.add_argument("tools_query", nargs="?", default=None)

    mcp_p = subparsers.add_parser("mcp", help="Manage and invoke generic MCP servers")
    mcp_p.add_argument("mcp_action", nargs="?", choices=("list", "add-stdio", "add-http", "tools", "call", "remove"), default="list")
    mcp_p.add_argument("mcp_name", nargs="?", default=None)
    mcp_p.add_argument("mcp_target", nargs="?", default=None)
    mcp_p.add_argument("--args", dest="mcp_args", type=str, default=None)

    subparsers.add_parser("self-check", help="Inspect Nova-Claw codebase, tests, and Arbiter health")

    min_p = subparsers.add_parser("minutes", help="Dictation / court-minute keeper")
    min_p.add_argument("--title", type=str, default="")
    min_p.add_argument("--text", type=str, default=None)

    dl_p = subparsers.add_parser("download-model", help="Download a model (gemma, qwen, deepseek, gpt-oss / get-oss) and auto-tune environment")
    dl_p.add_argument("target", type=str, help="Model family or Hugging Face repo ID")
    _add_shared_runtime_flags(dl_p)

    note_p = subparsers.add_parser("note", help="Save a note or text directly into ~/Desktop/DeepClaw_Notes")
    note_p.add_argument("title", type=str, help="Note title or filename")
    note_p.add_argument("content", type=str, help="Text content to save")
    note_p.add_argument("--subfolder", type=str, default="", help="Optional subfolder on Desktop")

    subparsers.add_parser("train", help="Run on-device fine-tuning round")
    subparsers.add_parser("clean", help="Clean developer and app caches")
    subparsers.add_parser("benchmark", help="Run deterministic harness checks")
    subparsers.add_parser("doctor", help="Check the Nova installation and runtime configuration")
    pick_p = subparsers.add_parser("pick-launch", help="Pick a model from EVR universal server and launch REPL or HUD")
    pick_p.add_argument("target_mode", nargs="?", choices=("repl", "hud"), default="repl")
    pick_p.add_argument("--once", action="store_true")
    pick_p.add_argument("--voice", action="store_true")
    pick_p.add_argument("--new", dest="new_session", action="store_true")
    _add_shared_runtime_flags(pick_p)
    subparsers.add_parser("agent-card", help="Print Google A2A /.well-known/agent.json card")
    a2a_p = subparsers.add_parser("serve-a2a", help="Serve the local A2A JSON-RPC/SSE daemon")
    a2a_p.add_argument("--port", type=int, default=8090)

    jobs_p = subparsers.add_parser("jobs", help="List governor jobs")
    jobs_p.add_argument("--status", type=str, default=None)
    jobs_p.add_argument("--limit", type=int, default=50)

    ask_p = subparsers.add_parser(
        "ask",
        help="Send a one-shot command or prompt (non-zero exit if the model cannot answer)",
        description=(
            "Send a one-shot prompt. Exits non-zero and prints the error on stderr "
            "if the selected model cannot answer. Use --read-only to block file writes "
            "and other side-effecting tools."
        ),
    )
    ask_p.add_argument("query", type=str, help="Text instruction for Nova")
    ask_p.add_argument("--voice", action="store_true", help="Enable spoken voice output")
    ask_p.add_argument("--no-voice", action="store_true", help=argparse.SUPPRESS)
    ask_p.add_argument(
        "--read-only",
        action="store_true",
        help="Answer without file writes or other side-effecting tools (read-only tools still allowed)",
    )
    _add_shared_runtime_flags(ask_p)

    continue_p = subparsers.add_parser("continue", help="Resume a paused or interrupted agent task")
    continue_p.add_argument("task_id", type=str, help="Task ID printed when Nova paused")
    continue_p.add_argument("--voice", action="store_true", help="Enable spoken voice output")
    continue_p.add_argument("--no-voice", action="store_true", help=argparse.SUPPRESS)

    discard_p = subparsers.add_parser("discard-task", help="Delete a paused/completed task and its checkpoint")
    discard_p.add_argument("task_id", type=str, help="Agent task ID")

    args = parser.parse_args()
    apply_onboard_defaults()
    if os.getenv("NOVA_MODEL_BACKEND"):
        config.MODEL_BACKEND = os.environ["NOVA_MODEL_BACKEND"].lower()
    if os.getenv("NOVA_MODEL"):
        config.DEFAULT_MODEL = os.environ["NOVA_MODEL"]
    register_launch_workspace(Path.cwd())
    # One supervisor per CLI process: Metal lease + SQLite writer + CAS memory.
    disable_sup = os.getenv("NOVA_DISABLE_SUPERVISOR", "0") == "1"
    if disable_sup:
        print("⚠️ [UNSAFE/DEV MODE] NOVA_DISABLE_SUPERVISOR=1 — Arbiter mutation gate is bypassed.")
    supervisor = None if disable_sup else get_supervisor()
    try:
        _execute_command(args)
    finally:
        if supervisor is not None:
            shutdown_supervisor()


if __name__ == "__main__":
    main()
