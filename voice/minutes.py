#!/usr/bin/env python3
"""
voice/minutes.py — Continuous dictation & court-minute keeper for Nova-Claw.

Captures spoken/dictated lines with minimal token burn, classifies decisions,
action items, questions, and notes deterministically, and writes concise
scannable Markdown minutes to Desktop notes and/or an Obsidian vault.
"""
from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import config
from core.index_store import IndexStore
from core.static_router import save_note_to_desktop


_DECISION_RE = re.compile(r"\b(decided|decision|approved|agreed|locked|confirmed|we will|let's go with)\b", re.I)
_ACTION_RE = re.compile(r"\b(todo|action item|need to|must|remember to|follow up|build|fix|ship|send|schedule)\b", re.I)


@dataclass
class MinutesKeeper:
    title: str = ""
    entries: List[Dict[str, str]] = field(default_factory=list)
    decisions: List[str] = field(default_factory=list)
    actions: List[str] = field(default_factory=list)
    questions: List[str] = field(default_factory=list)
    notes: List[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        if not self.title:
            self.title = time.strftime("Minutes_%Y-%m-%d_%H%M")

    def add_utterance(self, text: str) -> str:
        clean = (text or "").strip()
        if not clean:
            return "ignored"
        stamp = time.strftime("%H:%M:%S")
        if clean.endswith("?"):
            kind = "question"
            self.questions.append(clean)
        elif _DECISION_RE.search(clean):
            kind = "decision"
            self.decisions.append(clean)
        elif _ACTION_RE.search(clean):
            kind = "action"
            self.actions.append(clean)
        else:
            kind = "note"
            self.notes.append(clean)
        self.entries.append({"time": stamp, "kind": kind, "text": clean})
        return kind

    def render_markdown(self) -> str:
        lines = [f"# {self.title}", ""]
        if self.decisions:
            lines.append("## Decisions")
            lines.extend(f"- {d}" for d in self.decisions)
            lines.append("")
        if self.actions:
            lines.append("## Action Items")
            lines.extend(f"- [ ] {a}" for a in self.actions)
            lines.append("")
        if self.questions:
            lines.append("## Open Questions")
            lines.extend(f"- {q}" for q in self.questions)
            lines.append("")
        if self.notes:
            lines.append("## Notes")
            lines.extend(f"- {n}" for n in self.notes)
            lines.append("")
        if self.entries:
            lines.append("## Transcript Log")
            lines.extend(f"- `[{e['time']}]` ({e['kind']}) {e['text']}" for e in self.entries)
        return "\n".join(lines).strip() + "\n"

    def finalize(
        self,
        *,
        obsidian_vault: Optional[Path] = None,
        index_store: Optional[IndexStore] = None,
    ) -> Dict[str, Any]:
        md = self.render_markdown()
        desktop_path = save_note_to_desktop(title=self.title, content=md, subfolder="Minutes")
        vault_result: Optional[Dict[str, Any]] = None
        if obsidian_vault is not None:
            from skills.obsidian_brain import write_obsidian_note
            vault_result = write_obsidian_note(
                obsidian_vault, f"Minutes/{self.title}.md", md, index_store=index_store
            )
        else:
            store = index_store or IndexStore()
            store.index_knowledge(
                source=str(desktop_path),
                title=self.title,
                category="minutes",
                text=md,
                metadata={"decisions": len(self.decisions), "actions": len(self.actions)},
            )
        return {
            "title": self.title,
            "desktop_path": str(desktop_path),
            "obsidian": vault_result,
            "counts": {
                "decisions": len(self.decisions),
                "actions": len(self.actions),
                "questions": len(self.questions),
                "notes": len(self.notes),
            },
        }
