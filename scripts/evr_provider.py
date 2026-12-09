#!/usr/bin/env python3
"""Minimal evrd CommandBackend adapter for Nova-Claw."""

from __future__ import annotations

import contextlib
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

NOVA_ROOT = Path(__file__).resolve().parent.parent
if str(NOVA_ROOT) not in sys.path:
    sys.path.insert(0, str(NOVA_ROOT))


def _extract_text(content: Any) -> str:
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts = [
            str(item.get("text", "")).strip()
            for item in content
            if isinstance(item, dict) and item.get("type") == "text"
        ]
        return "\n".join(p for p in parts if p).strip()
    return str(content or "").strip()


def messages_to_prompt_and_history(messages: List[Dict[str, Any]]) -> Tuple[str, List[Dict[str, str]]]:
    if not messages:
        raise ValueError("messages must not be empty")

    system_notes: List[str] = []
    dialogue: List[Dict[str, str]] = []
    for msg in messages:
        if not isinstance(msg, dict):
            continue
        role = str(msg.get("role", "user")).strip().lower()
        text = _extract_text(msg.get("content", ""))
        if not text:
            continue
        if role == "system":
            system_notes.append(text)
        elif role in ("user", "assistant"):
            dialogue.append({"role": role, "content": text})

    if not dialogue:
        raise ValueError("no user or assistant message content provided")

    last_user_idx = next(
        (i for i in range(len(dialogue) - 1, -1, -1) if dialogue[i]["role"] == "user"),
        len(dialogue) - 1,
    )
    prompt = dialogue[last_user_idx]["content"]
    history = dialogue[:last_user_idx]
    if system_notes:
        prompt = "\n\n".join(system_notes) + "\n\n" + prompt
    return prompt, history


def handle_request(payload: Dict[str, Any], assistant_factory: Any = None) -> Dict[str, str]:
    op = str(payload.get("operation", "")).strip().lower()
    if op != "chat":
        raise ValueError(f"unsupported operation {op!r}; Nova-Claw supports 'chat' only")

    prompt, history = messages_to_prompt_and_history(payload.get("messages") or [])

    if assistant_factory is None:
        from core.supervisor import get_supervisor, shutdown_supervisor
        from voice.assistant import NovaVoiceAssistant

        disable_sup = os.getenv("NOVA_DISABLE_SUPERVISOR", "0") == "1"
        supervisor = None if disable_sup else get_supervisor()
        try:
            assistant = NovaVoiceAssistant(
                allow_shell=os.getenv("NOVA_EVR_ALLOW_SHELL", "0") == "1",
                allow_mac_control=os.getenv("NOVA_EVR_ALLOW_MAC", "0") == "1",
            )
            assistant.history = history
            reply = assistant.process_command(prompt, voice_output=False)
        finally:
            if supervisor is not None:
                shutdown_supervisor()
    else:
        assistant = assistant_factory()
        assistant.history = history
        reply = assistant.process_command(prompt, voice_output=False)

    return {"content": str(reply)}


def main() -> int:
    raw = sys.stdin.read()
    try:
        payload = json.loads(raw) if raw.strip() else {}
        if not isinstance(payload, dict):
            raise ValueError("request payload must be a JSON object")
        real_stdout = sys.stdout
        with contextlib.redirect_stdout(sys.stderr):
            response = handle_request(payload)
    except Exception as exc:
        print(f"nova-claw evr_provider error: {exc}", file=sys.stderr)
        return 1

    real_stdout.write(json.dumps(response) + "\n")
    real_stdout.flush()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
