#!/usr/bin/env python3
"""
Nova-Claw - Interactive Mission Control HUD & Agentic Runner (claw hud)
Restores and upgrades the historical `claw hud` dashboard for OpenCode-style
agentic execution on Apple Silicon M5.

The legacy Go `claw-cli/pkg/hud/hud.go` repainted every 1s and wiped typed
characters. This HUD keeps a cursor-aware input buffer with command history in
raw mode, pads rows by *display* width so ANSI colours and wide glyphs never
skew the border, rewrites only the prompt row while you type, and refreshes
telemetry asynchronously on a 1 Hz background thread off the typing path.
"""

import json
import os
import re
import sys
import time
import select
import shutil
import termios
import threading
import tty
import unicodedata
from typing import Iterator, List, Optional, Tuple
import config
from core.telemetry import get_system_metrics
from core.harness import get_harness_profile
from tools.system import get_system_health

_CYAN = "\033[1;36m"
_BOLD = "\033[1;37m"
_YELLOW = "\033[1;33m"
_RESET = "\033[0m"

_ANSI_RE = re.compile(r"\x1b\[[0-9;?]*[A-Za-z]")
_ESCAPE_RE = re.compile(rb"\x1b(?:\[[0-9;]*[A-Za-z~]|O[A-Za-z])")
_PROMPT = " claw-hud> "
_REFRESH_SECONDS = 1.0
_DEBUG_LOG = "/tmp/nova_hud_debug.log" if os.getenv("NOVA_HUD_DEBUG") else None


def _debug(message: str) -> None:
    if _DEBUG_LOG is None:
        return
    try:
        with open(_DEBUG_LOG, "a", encoding="utf-8") as handle:
            handle.write(f"{time.time():.3f} {message}\n")
    except OSError:
        pass


def _terminal_size() -> Tuple[int, int]:
    size = shutil.get_terminal_size((90, 28))
    return (size.columns, size.lines)


def display_width(text: str) -> int:
    """Terminal cells used by `text`, ignoring ANSI escapes.

    shortcut: ZWJ emoji sequences are summed glyph by glyph, ~1 cell over.
    """
    width = 0
    for ch in _ANSI_RE.sub("", text):
        if unicodedata.combining(ch):
            continue
        width += 2 if unicodedata.east_asian_width(ch) in ("W", "F") else 1
    return width


def clip_display(text: str, width: int) -> str:
    if display_width(text) <= width:
        return text
    out, used = [], 0
    for ch in _ANSI_RE.sub("", text):
        step = 0 if unicodedata.combining(ch) else 2 if unicodedata.east_asian_width(ch) in ("W", "F") else 1
        if used + step > width:
            break
        out.append(ch)
        used += step
    return "".join(out)


def pad_display(text: str, width: int) -> str:
    return text + " " * max(0, width - display_width(text))


def _row(content: str, width: int, color: str = "") -> str:
    body = pad_display(clip_display(content, width), width)
    return f"{_CYAN}║{_RESET}{color}{body}{_RESET}{_CYAN}║{_RESET}"


def _border(width: int, left: str, right: str) -> str:
    return f"{_CYAN}{left}{'═' * width}{right}{_RESET}"


def _input_row(text: str, cursor: int, width: int) -> str:
    """Prompt row with the caret shown as reverse video (or a block at end)."""
    avail = max(1, width - len(_PROMPT) - 1)
    start = max(0, cursor - avail + 1) if cursor >= avail else 0
    shown = text[start:start + avail]
    offset = cursor - start
    caret = f"\033[7m{shown[offset]}{_RESET}" + shown[offset + 1:] if offset < len(shown) else "█"
    return _row(_PROMPT + shown[:offset] + caret, width)


def collect_telemetry(active_jobs_count: int = 0) -> dict:
    """Collects live telemetry off the typing path."""
    try:
        metrics = get_system_metrics()
        health = get_system_health()
    except Exception as exc:  # telemetry must never take the HUD down or freeze it
        _debug(f"telemetry error {exc!r}")
        metrics = {"used_ram_mb": 0.0, "total_ram_mb": float(config.TOTAL_RAM_MB)}
        health = {"disk_free_gb": 0.0}
    supervisor_status = None
    try:
        from core.supervisor import get_active_supervisor
        sup = get_active_supervisor()
        if sup is not None:
            supervisor_status = sup.status()
    except Exception:
        pass
    return {
        "metrics": metrics,
        "health": health,
        "profile": get_harness_profile(config.DEFAULT_MODEL),
        "active_jobs": active_jobs_count,
        "supervisor": supervisor_status,
    }


def render_hud_snapshot(
    input_buffer: str = "",
    last_response: str = "",
    tokens_saved: int = 0,
    active_jobs_count: int = 0,
    cursor: Optional[int] = None,
    telemetry: Optional[dict] = None,
) -> str:
    """Builds a deterministic single HUD frame, preserving the input buffer and caret."""
    sz = shutil.get_terminal_size((90, 28))
    width = max(50, min(sz.columns - 2, 110))
    live = telemetry or collect_telemetry(active_jobs_count)
    metrics = live["metrics"]
    health = live["health"]
    profile = live["profile"]
    active_jobs_count = live["active_jobs"]
    sup = live.get("supervisor")

    ram_pct = min(100.0, (metrics["used_ram_mb"] / max(1.0, metrics["total_ram_mb"])) * 100.0)
    filled = int((ram_pct / 100.0) * 24)
    bar = "█" * filled + "░" * (24 - filled)

    lease_label = f" | {sup.get('state', '?')}/{sup.get('mode', '?')}" if isinstance(sup, dict) else ""
    telemetry_rows = [
        f"  • UMA RAM    : [{bar}] {metrics['used_ram_mb']:.0f}/{metrics['total_ram_mb']:.0f} MB (Strict Cap: {config.MAX_SAFE_RAM_MB:.0f} MB)",
        f"  • Model      : {config.DEFAULT_MODEL[:48]} (Family: {profile.family.upper()} | Temp: {profile.temperature})",
        f"  • Voice/STT  : Whisper={config.WHISPER_MODEL} ({config.WHISPER_BACKEND}) | TTS={config.TTS_BACKEND} ({config.VOICE_NAME})",
        f"  • Notes Dir  : {str(config.DESKTOP_STORAGE_DIR)[:58]}",
        f"  • Governor   : {active_jobs_count} active job(s){lease_label} | Saved: {tokens_saved} tok | Disk Free: {health['disk_free_gb']} GB",
    ]

    response = last_response or "Ready. Type any task or command below — your keystrokes are buffered across HUD refreshes."
    # Keep the frame inside the window: header/separators/prompt take 13 rows.
    max_response = max(1, sz.lines - 13)
    response_lines = (response.splitlines() or [""])[-max_response:]

    lines = [
        _border(width, "╔", "╗"),
        _row(" 🐺 NOVA-CLAW · INTERACTIVE HUD & AGENTIC RUNNER (M5 UMA)", width, _BOLD),
        _border(width, "╠", "╣"),
        *(_row(line, width) for line in telemetry_rows),
        _border(width, "╠", "╣"),
        _row(" [AGENT RUNNER STREAM] (Commands: /model <name>, /note <text>, /status, /jobs, /clear, /exit)", width, _YELLOW),
        *(_row(f"   {line}", width) for line in response_lines),
        _border(width, "╠", "╣"),
        _input_row(input_buffer, len(input_buffer) if cursor is None else max(0, min(cursor, len(input_buffer))), width),
        _border(width, "╚", "╝"),
    ]
    return "\n".join(lines)


def repaint_sequence(
    frame: str,
    previous_rows: List[str],
    size: Tuple[int, int],
    previous_size: Optional[Tuple[int, int]],
) -> Optional[str]:
    """Terminal writes needed to show `frame`, or None when nothing changed.

    Typing only changes the prompt row, so it is repainted on its own line instead
    of re-sending the whole screen (no flicker, no scroll on every keystroke).
    """
    rows = frame.splitlines()
    if previous_rows and frame == "\n".join(previous_rows):
        return None
    prompt_row = len(rows) - 1  # 1-based row number of the input line
    if previous_rows and size == previous_size and prompt_row == len(previous_rows) - 1 and rows[:-2] == previous_rows[:-2]:
        return f"\033[{prompt_row};1H\033[2K{rows[-2]}"
    return "\033[H" + frame + "\033[J"


def _iter_keys(data: bytes) -> Iterator[str]:
    """Splits a raw read into keys, keeping escape sequences (arrows, Home, …) whole."""
    i = 0
    while i < len(data):
        if data[i] == 0x1B:
            match = _ESCAPE_RE.match(data, i)
            if match:
                yield match.group(0).decode("latin-1")
                i = match.end()
            else:
                yield "\x1b"
                i += 1
            continue
        for size in (1, 2, 3, 4):
            try:
                ch = data[i:i + size].decode("utf-8")
            except UnicodeDecodeError:
                continue
            yield ch
            i += size
            break
        else:
            i += 1


def apply_key(buffer: List[str], cursor: int, key: str) -> Tuple[List[str], int, Optional[str]]:
    """Applies one key in place. Returns (buffer, cursor, action) where action is
    None, "submit", "exit", "repaint", "history_prev", or "history_next"."""
    if key in ("\x03", "\x04"):
        return buffer, cursor, "exit"
    if key in ("\r", "\n"):
        return buffer, cursor, "submit"
    if key == "\x1b[A":
        return buffer, cursor, "history_prev"
    if key == "\x1b[B":
        return buffer, cursor, "history_next"
    if key in ("\x1b[D", "\x02"):
        return buffer, max(0, cursor - 1), None
    if key in ("\x1b[C", "\x06"):
        return buffer, min(len(buffer), cursor + 1), None
    if key in ("\x1b[H", "\x1b[1~", "\x1bOH", "\x01"):
        return buffer, 0, None
    if key in ("\x1b[F", "\x1b[4~", "\x1bOF", "\x05"):
        return buffer, len(buffer), None
    if key == "\x1b[3~":
        if cursor < len(buffer):
            del buffer[cursor]
        return buffer, cursor, None
    if key in ("\x7f", "\b"):
        if cursor:
            del buffer[cursor - 1]
            cursor -= 1
        return buffer, cursor, None
    if key == "\x15":  # Ctrl+U: clear left of caret
        del buffer[:cursor]
        return buffer, 0, None
    if key == "\x0b":  # Ctrl+K: clear right of caret
        del buffer[cursor:]
        return buffer, cursor, None
    if key == "\x17":  # Ctrl+W: delete previous word
        start = cursor
        while start and buffer[start - 1] == " ":
            start -= 1
        while start and buffer[start - 1] != " ":
            start -= 1
        del buffer[start:cursor]
        return buffer, start, None
    if key == "\x0c":  # Ctrl+L: force repaint
        return buffer, cursor, "repaint"
    if key.isprintable():
        buffer.insert(cursor, key)
        cursor += 1
    return buffer, cursor, None


def handle_hud_command(agent, cmd: str, telemetry: Optional[dict] = None) -> Tuple[bool, Optional[str]]:
    """Handles built-in HUD slash commands without invoking the LLM.

    Returns (should_exit, response_text). If response_text is None, caller should
    dispatch `cmd` to `agent.process_command`.
    """
    stripped = cmd.strip()
    if stripped in ("/exit", "/quit"):
        return True, "Exiting HUD."
    if stripped == "/help":
        return False, (
            "HUD commands:\n"
            "  /model [name|list|servers|auto|backend <name>]  Manage models & servers\n"
            "  /obsidian [sync|search <q>]                     Sync/search Obsidian 2nd brain\n"
            "  /outbox [list|inspect|retry|fail|discard|schema|metrics]  Arbiter outbox\n"
            "  /tools [scan|search <q>]                        Index/search installed CLIs\n"
            "  /minutes <text>                                 Log dictation minutes\n"
            "  /note <text>                                    Save a note to Desktop notes\n"
            "  /janitor                                        Clear Python caches & stale temp files\n"
            "  /solo-level                                     Run self-analysis & write report\n"
            "  /update                                         Apply queued fixes from solo-level report\n"
            "  /github [commit message]                        Test-gate & push updates to origin main\n"
            "  /license                                        Show optional commercial license status\n"
            "  /status                                         Show RAM, model, lease & job status\n"
            "  /jobs                                           List recent governor jobs\n"
            "  /clear, /new                                    Clear conversation history\n"
            "  /exit                                           Quit HUD"
        )
    if stripped == "/license":
        from core.licensing import verify_license
        lic = verify_license()
        return False, lic["display"]
    if stripped in ("/clear", "/new"):
        agent.reset_history()
        try:
            (config.APP_DIR / "last_session.json").unlink(missing_ok=True)
        except Exception:
            pass
        return False, "Conversation history cleared."
    if stripped == "/status":
        live = telemetry or collect_telemetry(len(agent.governor.store.get_active_jobs()))
        metrics = live["metrics"]
        health = live["health"]
        sup = live.get("supervisor")
        lease_line = f"Supervisor: {sup.get('mode', '?')} / Lease={sup.get('state', '?')}" if isinstance(sup, dict) else "Supervisor: standalone"
        from core.licensing import verify_license
        lic = verify_license()
        return False, (
            f"RAM: {metrics['used_ram_mb']:.0f}/{metrics['total_ram_mb']:.0f} MB "
            f"(Swap: {metrics.get('swap_used_mb', 0.0):.0f} MB, Disk Free: {health['disk_free_gb']} GB)\n"
            f"Model: {getattr(agent.residency, 'model_name', config.DEFAULT_MODEL)} "
            f"({getattr(agent.residency, 'backend', config.MODEL_BACKEND)})\n"
            f"{lease_line} | Active jobs: {live['active_jobs']} | "
            f"Static Router saved: {agent.static_router.tokens_saved_total} tok\n"
            f"{lic['display']}"
        )
    if stripped == "/note" or stripped.startswith("/note "):
        note_body = stripped.partition(" ")[2].strip()
        if not note_body:
            return False, "Usage: /note <text>"
        from core.static_router import save_note_to_desktop
        saved_path = save_note_to_desktop(title=f"hud_note_{int(time.time())}", content=note_body)
        return False, f"Saved note to Desktop folder: {saved_path}"
    if stripped == "/jobs":
        jobs = agent.governor.store.list_jobs(limit=5)
        if not jobs:
            return False, "No governor jobs recorded."
        return False, "\n".join(
            f"{j['job_id']} [{j['status']}] ({j['resource_class']}) {str(j['command'])[:48]}"
            for j in jobs
        )
    if stripped == "/model" or stripped.startswith("/model "):
        arg = stripped.partition(" ")[2].strip()
        from core.model_discovery import list_omlx_models
        server_models = list_omlx_models()
        if not arg or arg == "list":
            active = getattr(agent.residency, "model_name", config.DEFAULT_MODEL)
            lines: List[str] = []
            if server_models:
                lines.append(f"Universal Server ({config.OMLX_URL}):")
                for idx, entry in enumerate(server_models, 1):
                    mid = entry["id"]
                    mark = "★" if mid == active else " "
                    tag = " (default)" if mid == "evr-local" else f" [{entry['owned_by']}]"
                    lines.append(f"  {mark} [{idx}] {mid}{tag}")
            lines.append("Catalog:")
            for key, info in config.MODEL_CATALOG.items():
                mark = "★" if info["repo_id"] == active else " "
                lines.append(f"  {mark} {key}: {info['repo_id']}")
            return False, "\n".join(lines)
        if arg == "servers":
            from core.model_discovery import discover_inference_servers
            return False, "\n".join(
                f"{'★' if s['backend'] == getattr(agent.residency, 'backend', config.MODEL_BACKEND) else ' '} {s['backend']}: {s['status']} ({s['endpoint']})"
                for s in discover_inference_servers()
            )
        if arg == "auto":
            from core.model_discovery import apply_fastest_accurate_tuning, recommend_best_model
            from core.model_manager import select_and_tune_model
            rec = recommend_best_model(goal="fastest_accurate")
            tuned = select_and_tune_model(rec["recommended_model"], backend=rec["recommended_backend"])
            apply_fastest_accurate_tuning(tuned["model_name"], persist=True)
            if hasattr(agent.residency, "switch_model"):
                agent.residency.switch_model(tuned["model_name"], tuned.get("backend"))
            return False, f"Auto-selected (fastest accurate): {tuned['model_name']} [{tuned.get('backend')}]"
        if arg.startswith("backend "):
            new_backend = arg.partition(" ")[2].strip().lower()
            try:
                new_backend = config.normalize_backend(new_backend)
            except ValueError as exc:
                return False, str(exc)
            from core.model_manager import select_and_tune_model
            cur_model = getattr(agent.residency, "model_name", config.DEFAULT_MODEL)
            tuned = select_and_tune_model(cur_model, backend=new_backend)
            if hasattr(agent.residency, "switch_model"):
                agent.residency.switch_model(tuned["model_name"], new_backend)
            return False, f"Switched inference backend -> {new_backend} ({tuned['model_name']})"
        from core.model_manager import select_and_tune_model
        chosen_target = arg
        chosen_backend = None
        if arg.isdigit() and server_models:
            idx = int(arg) - 1
            if 0 <= idx < len(server_models):
                chosen_target = server_models[idx]["id"]
                chosen_backend = "omlx"
        elif any(e["id"] == arg for e in server_models):
            chosen_backend = "omlx"
        tuned = select_and_tune_model(chosen_target, backend=chosen_backend)
        if hasattr(agent.residency, "switch_model"):
            agent.residency.switch_model(tuned["model_name"], tuned.get("backend"))
        else:
            agent.residency.model_name = tuned["model_name"]
        return False, f"Switched & auto-tuned model -> {tuned['model_name']} ({tuned['family']})"
    if stripped == "/obsidian" or stripped.startswith("/obsidian "):
        arg = stripped.partition(" ")[2].strip()
        from skills.obsidian_brain import discover_obsidian_vaults, search_obsidian_notes, sync_obsidian_vault
        if not arg or arg == "sync":
            vaults = discover_obsidian_vaults()
            if not vaults:
                return False, "No Obsidian vaults found. Run `claw onboard` to set one."
            res = [sync_obsidian_vault(v) for v in vaults]
            return False, "\n".join(f"Synced {r['vault']}: {r['indexed']} indexed / {r['total_notes']} total" for r in res)
        if arg.startswith("search "):
            q = arg.partition(" ")[2].strip()
            hits = search_obsidian_notes(q, limit=5)
            if not hits:
                return False, f"No Obsidian notes matched '{q}'."
            return False, "\n".join(f"- {h.get('title')} ({h.get('source')})" for h in hits)
        return False, "Usage: /obsidian [sync|search <query>]"
    if stripped == "/outbox" or stripped.startswith("/outbox "):
        arg = stripped.partition(" ")[2].strip()
        from core.supervisor import get_active_supervisor
        sup = get_active_supervisor()
        if sup is None or not hasattr(sup, "arbiter"):
            return False, "Supervisor Arbiter is not active."
        if not arg or arg == "list":
            rows = sup.arbiter.list_outbox_effects(limit=10)
            if not rows:
                return False, "Arbiter outbox is empty."
            return False, "\n".join(
                f"#{r['id']} [{r['status']}] {r['effect_type']} target={r.get('target_resource') or '-'} attempts={r['attempt_count']} age={r['age_s']}s"
                for r in rows
            )
        if arg == "metrics":
            return False, json.dumps(sup.arbiter.get_metrics(), indent=2)
        if arg == "schema":
            return False, json.dumps(sup.arbiter.get_schema_status(), indent=2)
        if arg.startswith("inspect "):
            oid = int(arg.partition(" ")[2].strip())
            return False, json.dumps(sup.arbiter.inspect_outbox_effect(oid), indent=2)
        if arg.startswith("retry "):
            oid = int(arg.partition(" ")[2].strip())
            return False, f"Outbox #{oid} -> {sup.arbiter.requeue_outbox_effect(oid)}"
        if arg.startswith("fail "):
            oid = int(arg.partition(" ")[2].strip())
            return False, f"Outbox #{oid} -> {sup.arbiter.fail_outbox_effect(oid, reason='operator_failed')}"
        if arg.startswith("discard "):
            oid = int(arg.partition(" ")[2].strip())
            return False, f"Outbox #{oid} -> {sup.arbiter.discard_outbox_effect(oid, reason='operator_canceled')}"
        return False, "Usage: /outbox [list|inspect <id>|retry <id>|fail <id>|discard <id>|schema|metrics]"
    if stripped == "/tools" or stripped.startswith("/tools "):
        arg = stripped.partition(" ")[2].strip()
        from skills.system_discovery import discover_system_tools, search_system_tools
        if not arg or arg == "scan":
            res = discover_system_tools(include_help=False)
            return False, f"Indexed {res['cli_count']} CLIs and {res['app_count']} macOS apps."
        q = arg.partition(" ")[2].strip() if arg.startswith("search ") else arg
        hits = search_system_tools(q, limit=6)
        return False, "\n".join(f"- {h['name']}: {h.get('description', '')[:80]}" for h in hits) or f"No tools matched '{q}'."
    if stripped == "/minutes" or stripped.startswith("/minutes "):
        body = stripped.partition(" ")[2].strip()
        if not body:
            return False, "Usage: /minutes <dictated lines>"
        from voice.minutes import MinutesKeeper
        mk = MinutesKeeper()
        for line in body.splitlines():
            mk.add_utterance(line)
        saved = mk.finalize()
        return False, f"Saved minutes -> {saved['desktop_path']} ({saved['counts']})"
    if stripped == "/janitor":
        from core.self_improve import run_janitor
        res = run_janitor()
        return False, f"Janitor [{res['status']}]: removed {res['removed_entries']} entries, freed {res['freed_mb']} MB."
    if stripped == "/solo-level":
        from core.self_improve import run_solo_level
        res = run_solo_level()
        return False, (
            f"Solo-Level: tests_ok={res['tests_ok']}, evrd_ok={res['evrd_ok']}, "
            f"ace_mcp={res['ace_mcp_ok']}, ace_cli={res['ace_cli_ok']}\n"
            f"Report -> {res['report_md']}"
        )
    if stripped == "/update":
        from core.self_improve import run_update_from_report
        res = run_update_from_report()
        if res.get("status") == "NO_REPORT":
            return False, res["detail"]
        return False, f"Update [{res['status']}]: applied={res.get('applied', [])}, skipped={res.get('skipped', [])}"
    if stripped == "/github" or stripped.startswith("/github "):
        msg = stripped.partition(" ")[2].strip() or "chore: solo-level verified update"
        from core.self_improve import run_github_sync
        res = run_github_sync(message=msg)
        return False, f"GitHub [{res['status']}]: {res.get('stdout') or res.get('stderr') or res.get('detail', '')}"
    return False, None


def _snapshot(agent, buffer: str, cursor: int, last_response: str, telemetry: dict) -> str:
    return render_hud_snapshot(
        input_buffer=buffer,
        last_response=last_response,
        tokens_saved=agent.static_router.tokens_saved_total,
        cursor=cursor,
        telemetry=telemetry,
    )


def run_hud(assistant=None, once: bool = False, voice: bool = False) -> str:
    """
    Launches the interactive full-screen `claw hud` agentic runner.

    Repaint policy: keystrokes rewrite only the prompt row, telemetry/probes run on
    a 1 Hz background thread off the typing path, and the full frame is re-sent
    only when its content or the window size changes.
    """
    from voice.assistant import NovaVoiceAssistant
    agent = assistant or NovaVoiceAssistant()
    last_resp = "Nova-Claw HUD initialized. Persistent input bar active."
    telemetry = collect_telemetry(len(agent.governor.store.get_active_jobs()))
    snapshot = _snapshot(agent, "", 0, last_resp, telemetry)
    if once or not sys.stdin.isatty():
        print(snapshot)
        _debug(f"one-shot once={once} tty={sys.stdin.isatty()}")
        if not once:
            print("(stdin is not a terminal: rendered a single frame. Run `claw hud` directly in Terminal.)")
        return snapshot

    fd = sys.stdin.fileno()
    old_settings = termios.tcgetattr(fd)
    buffer: List[str] = []
    cursor = 0
    cmd_history: List[str] = []
    history_idx: Optional[int] = None
    draft_buf = ""
    last_rows: List[str] = []
    last_size: Optional[Tuple[int, int]] = None
    last_paint = 0.0
    dirty = True
    keys_seen = 0

    telemetry_lock = threading.Lock()
    telemetry_stop = threading.Event()
    telemetry_dirty = threading.Event()

    def _telemetry_loop() -> None:
        nonlocal telemetry
        while not telemetry_stop.wait(_REFRESH_SECONDS):
            try:
                latest = collect_telemetry(len(agent.governor.store.get_active_jobs()))
                with telemetry_lock:
                    telemetry = latest
                telemetry_dirty.set()
            except Exception as exc:
                _debug(f"telemetry refresh failed {exc!r}")

    telemetry_thread = threading.Thread(target=_telemetry_loop, name="hud-telemetry", daemon=True)
    telemetry_thread.start()

    def paint(frame: str) -> None:
        nonlocal last_rows, last_size, last_paint
        current = _terminal_size()
        sequence = repaint_sequence(frame, last_rows, current, last_size)
        if sequence is None:
            last_paint = time.monotonic()
            return
        if last_size is not None and current != last_size:
            sys.stdout.write("\033[2J")
        sys.stdout.write(sequence)
        sys.stdout.flush()
        if not last_rows:
            _debug(f"first paint rows={len(frame.splitlines())} cols={display_width(frame.splitlines()[0])}")
        last_rows = frame.splitlines()
        last_size = current
        last_paint = time.monotonic()

    try:
        tty.setcbreak(fd)
        _debug(f"interactive fd={fd} tty={sys.stdin.isatty()} size={shutil.get_terminal_size((90, 28))}")
        sys.stdout.write("\033[?25l")
        while True:
            now = time.monotonic()
            current = _terminal_size()
            if current != last_size or telemetry_dirty.is_set():
                telemetry_dirty.clear()
                dirty = True
            if dirty or now - last_paint >= _REFRESH_SECONDS:
                with telemetry_lock:
                    current_telemetry = telemetry
                paint(_snapshot(agent, "".join(buffer), cursor, last_resp, current_telemetry))
                dirty = False

            try:
                readable = select.select([fd], [], [], 0.1)[0]
            except InterruptedError:
                continue
            if not readable:
                continue

            try:
                data = os.read(fd, 64)
            except InterruptedError:
                continue
            if not data:
                continue
            keys_seen += len(data)
            _debug(f"keys={data!r} total_bytes={keys_seen}")

            done = False
            for key in _iter_keys(data):
                buffer, cursor, action = apply_key(buffer, cursor, key)
                dirty = True
                if action == "exit":
                    done = True
                    break
                if action == "history_prev":
                    if cmd_history:
                        if history_idx is None:
                            draft_buf = "".join(buffer)
                            history_idx = len(cmd_history) - 1
                        elif history_idx > 0:
                            history_idx -= 1
                        buffer = list(cmd_history[history_idx])
                        cursor = len(buffer)
                    continue
                if action == "history_next":
                    if history_idx is not None:
                        if history_idx + 1 < len(cmd_history):
                            history_idx += 1
                            buffer = list(cmd_history[history_idx])
                        else:
                            history_idx = None
                            buffer = list(draft_buf)
                        cursor = len(buffer)
                    continue
                if action != "submit":
                    continue

                cmd = "".join(buffer).strip()
                buffer, cursor = [], 0
                history_idx = None
                draft_buf = ""
                if cmd:
                    cmd_history.append(cmd)
                _debug(f"submit {cmd!r}")

                with telemetry_lock:
                    current_telemetry = telemetry
                should_exit, handled_resp = handle_hud_command(agent, cmd, telemetry=current_telemetry)
                if should_exit:
                    done = True
                    break
                if handled_resp is not None:
                    last_resp = handled_resp
                    dirty = True
                elif cmd:
                    paint(_snapshot(agent, "", 0, f"Running: {cmd} ...", current_telemetry))
                    last_resp = agent.process_command(cmd, voice_output=voice)
                    try:
                        sess_path = config.APP_DIR / "last_session.json"
                        sess_path.parent.mkdir(parents=True, exist_ok=True)
                        sess_path.write_text(
                            json.dumps({
                                "model": getattr(agent.residency, "model_name", config.DEFAULT_MODEL),
                                "backend": getattr(agent.residency, "backend", config.MODEL_BACKEND),
                                "history": list(getattr(agent, "history", []))[-20:],
                                "updated_at": time.time(),
                            }, indent=2),
                            encoding="utf-8",
                        )
                    except Exception:
                        pass
                    dirty = True
            if done:
                break
    except KeyboardInterrupt:
        _debug("keyboard interrupt")
    finally:
        telemetry_stop.set()
        telemetry_thread.join(timeout=1.0)
        _debug(f"exit keys_bytes={keys_seen}")
        termios.tcsetattr(fd, termios.TCSADRAIN, old_settings)
        sys.stdout.write("\033[?25h\n")
        sys.stdout.flush()
    return last_resp
