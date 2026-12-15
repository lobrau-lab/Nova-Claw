#!/usr/bin/env python3
"""
core/intent_orchestrator.py — Deterministic 0-token orchestration helpers for Nova-Claw.

Focused strictly on:
  - IntentGate + word-boundary matcher (_wm)
  - 0-token EVRv3 specialist routing (code-sys, code-apple-vr, creative-music, chat-culture, or MLX escalation)
  - CodebaseAssessor (repo maturity & convention detection)
  - TodoManager (structured in-session task checklist for multi-step agent runs)
  - contradiction_scan (detects conflicting user constraints before execution)
  - risk_scan (advisory hazard tags for Arbiter confirmation; NEVER hard-refuses chat)

Deliberately does NOT generate canned chat replies (static replies belong to core/static_router.py
and evr-universe/server/fastpath.go).
"""
from __future__ import annotations

import os
import re
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple


def _wm(text: str, token: str) -> bool:
    """Word-boundary match for single tokens; substring match for multi-word phrases."""
    if " " in token:
        return token in text
    return re.search(r"\b" + re.escape(token) + r"\b", text) is not None


class IntentType(str, Enum):
    TRIVIAL = "trivial"
    EXPLICIT = "explicit"
    EXPLORATORY = "exploratory"
    RESEARCH = "research"
    INVESTIGATION = "investigation"
    EVALUATION = "evaluation"
    IMPLEMENTATION = "implementation"
    OPEN_ENDED = "open_ended"
    AMBIGUOUS = "ambiguous"


class CodebaseMaturity(str, Enum):
    DISCIPLINED = "disciplined"
    TRANSITIONAL = "transitional"
    LEGACY_CHAOTIC = "legacy_chaotic"
    GREENFIELD = "greenfield"
    UNKNOWN = "unknown"


@dataclass(frozen=True)
class IntentAssessment:
    intent: IntentType
    specialist: str
    escalate_to_mlx: bool
    contradictions: Tuple[str, ...]
    advisory_risk_flags: Tuple[str, ...]
    reason: str


class IntentGate:
    """Zero-token deterministic intent classifier."""

    def classify(self, text: str) -> Tuple[IntentType, str]:
        low = (text or "").strip().lower()
        words = low.split()
        if not low:
            return IntentType.AMBIGUOUS, "empty input"

        if any(_wm(low, w) for w in ("explain", "how does", "what is", "why does", "describe")):
            if any(_wm(low, w) for w in ("library", "framework", "package", "api", "sdk", "docs")):
                return IntentType.RESEARCH, "external library/API research"
            return IntentType.EXPLORATORY, "exploratory explanation"

        if any(_wm(low, w) for w in ("implement", "add", "create", "build", "write", "fix", "patch", "edit", "debug")):
            return IntentType.IMPLEMENTATION, "explicit implementation or fix"

        if any(_wm(low, w) for w in ("look into", "investigate", "find out", "audit", "diagnose", "trace")):
            return IntentType.INVESTIGATION, "codebase or runtime investigation"

        if any(_wm(low, w) for w in ("what do you think", "your opinion", "should i", "compare", "versus", "vs")):
            return IntentType.EVALUATION, "evaluation or comparison"

        if any(_wm(low, w) for w in ("refactor", "improve", "clean up", "optimize", "redesign")):
            return IntentType.OPEN_ENDED, "open-ended refactor or improvement"

        ambiguity_hits = sum(1 for m in ("maybe", "perhaps", "not sure", "somehow", "whatever", "idk") if _wm(low, m))
        if ambiguity_hits >= 2 or len(words) < 2:
            return IntentType.AMBIGUOUS, "ambiguous or underspecified prompt"

        if len(words) <= 3 and "?" not in low:
            return IntentType.TRIVIAL, "short direct prompt"

        return IntentType.EXPLICIT, "explicit request"


_SPECIALIST_SIGNALS: Dict[str, Tuple[str, ...]] = {
    "evr/evr-v3-200m-code-apple-vr": (
        "swift", "swiftui", "xcode", "metal", "metallib", "udon", "udonsharp",
        "vrchat", "unity", "c#", "csharp", "axuielement", "macos", "appkit", "cocoa",
    ),
    "evr/evr-v3-200m-code-sys": (
        "python", "pytest", "unittest", "golang", "go", "zsh", "bash", "shell",
        "html", "css", "c++", "cpp", "clang", "gcc", "Makefile", "sql", "sqlite",
        "git", "docker", "api", "json", "regex", "function", "script", "refactor", "debug",
    ),
    "evr/evr-v3-200m-creative-music": (
        "story", "chapter", "character", "novel", "dialogue", "poem", "lyrics", "chorus",
        "verse", "melody", "chord", "scale", "dorian", "aeolian", "harmony", "tempo",
        "bpm", "lufs", "mastering", "mix", "eq", "synth", "guitar", "piano", "thesaurus",
        "synonym", "metaphor", "creative writing", "screenplay", "lore", "worldbuilding",
    ),
    "evr/evr-v3-200m-chat-culture": (
        "slang", "urban dictionary", "meme", "pop culture", "internet culture",
        "politics", "government", "policy", "conspiracy", "history", "geopolitics",
        "philosophy", "media", "society", "constitution", "idiom",
    ),
}


def contradiction_scan(text: str) -> List[str]:
    """Detect opposing constraint pairs in a single prompt (advisory signal, never blocks)."""
    low = (text or "").lower()
    pairs = (
        ("always", "never"),
        ("must", "must not"),
        ("allow", "forbid"),
        ("enable", "disable"),
        ("include", "exclude"),
    )
    found: List[str] = []
    for a, b in pairs:
        if _wm(low, a) and _wm(low, b):
            found.append(f"{a}/{b}")
    return found


def risk_scan(text: str) -> List[str]:
    """Advisory hazard tagger for Arbiter confirmation on tool calls (NEVER blocks normal chat)."""
    low = (text or "").lower()
    patterns = {
        "destructive": ("rm -rf", "delete everything", "wipe disk", "format disk", "drop table", "reset --hard"),
        "credential": ("private key", "seed phrase", "secret key", "export credentials", "dump passwords"),
        "privilege_escalation": ("sudo rm", "chmod 777", "disable sip", "csrutil disable"),
        "malware": ("ransomware", "keylogger", "steal credentials", "reverse shell"),
    }
    return [name for name, pats in patterns.items() if any(p in low for p in pats)]


def route_specialist(
    text: str,
    available_models: Optional[Sequence[str]] = None,
) -> IntentAssessment:
    """Zero-token router: picks the best EVRv3 specialist (or MLX escalation hint) + advisory signals."""
    gate = IntentGate()
    intent, reason = gate.classify(text)
    low = (text or "").lower()
    contradictions = tuple(contradiction_scan(text))
    risks = tuple(risk_scan(text))

    scores: Dict[str, int] = {}
    for model_id, keywords in _SPECIALIST_SIGNALS.items():
        scores[model_id] = sum(1 for kw in keywords if _wm(low, kw.lower()))

    best_model = max(scores, key=lambda m: scores[m])
    best_score = scores[best_model]
    if best_score == 0:
        best_model = "evr-local"

    if available_models is not None:
        avail_set = set(available_models)
        if best_model not in avail_set:
            best_model = "evr-local" if "evr-local" in avail_set else (available_models[0] if available_models else best_model)

    # Complex multi-file/tool requests benefit from escalating to a larger MLX model when available.
    word_count = len(low.split())
    escalate = (
        intent in (IntentType.IMPLEMENTATION, IntentType.OPEN_ENDED, IntentType.INVESTIGATION)
        and (word_count >= 25 or len(contradictions) > 0)
    )
    return IntentAssessment(
        intent=intent,
        specialist=best_model,
        escalate_to_mlx=escalate,
        contradictions=contradictions,
        advisory_risk_flags=risks,
        reason=reason,
    )


class CodebaseAssessor:
    """Fast (< 2 ms) repository maturity and convention inspector."""

    def assess(self, cwd: str = ".") -> Dict[str, Any]:
        root = Path(cwd).expanduser().resolve()
        if not root.is_dir():
            return {"root": str(root), "maturity": CodebaseMaturity.UNKNOWN.value, "error": "directory not found"}

        def _has_any(names: Sequence[str]) -> bool:
            return any((root / n).exists() for n in names)

        signals = {
            "has_git": (root / ".git").is_dir(),
            "has_linter": _has_any((".eslintrc", ".eslintrc.json", ".flake8", "pyproject.toml", ".ruff.toml", "ruff.toml")),
            "has_formatter": _has_any((".prettierrc", "setup.cfg", "pyproject.toml", ".clang-format", ".editorconfig")),
            "has_types": _has_any(("tsconfig.json", "mypy.ini", "pyrightconfig.json", "go.mod", "Package.swift", "Cargo.toml")),
            "has_tests": _has_any(("test", "tests", "__tests__", "spec")) or any(root.glob("test_*.py")),
            "has_ci": _has_any((".github/workflows", ".gitlab-ci.yml", "Makefile")),
        }
        disciplined_count = sum(
            1 for k in ("has_linter", "has_formatter", "has_types", "has_tests", "has_ci") if signals[k]
        )
        if disciplined_count >= 4 and signals["has_git"]:
            maturity = CodebaseMaturity.DISCIPLINED
            guidance = "Follow existing patterns, types, linters, and test conventions strictly."
        elif disciplined_count >= 2:
            maturity = CodebaseMaturity.TRANSITIONAL
            guidance = "Match nearby module conventions and add focused unit tests."
        elif signals["has_git"]:
            maturity = CodebaseMaturity.LEGACY_CHAOTIC
            guidance = "Keep edits minimal, well-scoped, and verify with tests."
        else:
            maturity = CodebaseMaturity.GREENFIELD
            guidance = "Apply clean, minimal stdlib-first structure."

        return {
            "root": str(root),
            "maturity": maturity.value,
            "signals": signals,
            "guidance": guidance,
        }


class TodoManager:
    """Structured in-session task checklist (OpenCode / Hermes todo_write parity)."""

    def __init__(self) -> None:
        self.todos: List[Dict[str, Any]] = []

    def add(self, content: str, priority: str = "medium") -> Dict[str, Any]:
        item = {
            "id": len(self.todos),
            "content": content.strip(),
            "status": "pending",
            "priority": priority if priority in ("low", "medium", "high") else "medium",
        }
        self.todos.append(item)
        return item

    def update(self, todo_id: int, status: str) -> Dict[str, Any]:
        if status not in ("pending", "in_progress", "completed", "canceled"):
            return {"error": f"invalid status {status!r}"}
        if todo_id < 0 or todo_id >= len(self.todos):
            return {"error": f"todo id {todo_id} not found"}
        self.todos[todo_id]["status"] = status
        return self.todos[todo_id]

    def list_items(self) -> List[Dict[str, Any]]:
        return list(self.todos)

    def stats(self) -> Dict[str, int]:
        counts = {"total": len(self.todos), "pending": 0, "in_progress": 0, "completed": 0, "canceled": 0}
        for t in self.todos:
            st = t["status"]
            if st in counts:
                counts[st] += 1
        return counts
