#!/usr/bin/env python3
"""
core/if_helpers.py — Portable, extensible deterministic If-Statement Helper Engine for Nova-Claw.

Consolidates the best mechanisms from:
  - ai_if_tree.py        (broad conversational categories, sentiment/complexity/entropy, humor, math, philosophy)
  - Heyy.py              (word-boundary `_wm()` matching, orchestration-aware categories, zero substring bugs)
  - conditional_llm.py   (deterministic intent/topic/risk/contradiction/confidence scoring + oscillation guard)

Design goals:
1. 100% standalone & stdlib-only: runs identically in a fresh install anywhere (`python3 core/if_helpers.py`).
2. Extensible drop-in packs: automatically loads any `*.json` category packs from
   `<repo>/config/if_packs/` and `~/.nova-claw/if_packs/` so new conversation categories
   gathered from any AI platform can be added without editing Python code.
3. Safe Nova-Claw integration:
   - Invoked explicitly via `/if <text>` (0 LLM tokens), OR as a graceful offline fallback
     when `evrd` is unreachable. Never hijacks live coding/reasoning turns when the LLM is online.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import random
import re
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple


def _wm(text: str, token: str) -> bool:
    """Word-boundary match for single tokens; substring match for multi-word phrases."""
    if not token:
        return False
    if " " in token or any(ch in token for ch in "+-*/=<>?!."):
        return token in text
    return re.search(r"\b" + re.escape(token) + r"\b", text) is not None


def char_entropy(text: str) -> float:
    if not text:
        return 0.0
    freq: Dict[str, int] = {}
    for ch in text:
        freq[ch] = freq.get(ch, 0) + 1
    n = len(text)
    return -sum((c / n) * math.log2(c / n) for c in freq.values() if c > 0)


def analyze_sentiment(text: str) -> float:
    pos = {
        "good", "great", "excellent", "amazing", "wonderful", "fantastic",
        "brilliant", "perfect", "love", "happy", "joy", "awesome", "nice",
        "best", "better", "thanks", "thank", "please", "excited", "fun",
    }
    neg = {
        "bad", "terrible", "awful", "horrible", "hate", "angry", "stupid",
        "dumb", "worst", "wrong", "fail", "broken", "error", "problem",
        "issue", "bug", "crash", "slow", "annoying", "frustrated", "stuck",
        "sad", "depressed", "tired", "exhausted", "overwhelmed",
    }
    words = set(re.findall(r"[a-z']+", (text or "").lower()))
    p, n = len(words & pos), len(words & neg)
    if p + n == 0:
        return 0.0
    return max(-1.0, min(1.0, (p - n) / float(p + n)))


@dataclass
class AnalysisSnapshot:
    raw: str
    norm: str
    word_count: int
    intent: str
    topic: str
    sentiment: float
    entropy: float
    risk_flags: List[str] = field(default_factory=list)
    contradictions: List[str] = field(default_factory=list)
    confidence: float = 0.5


@dataclass
class IfRule:
    rule_id: str
    category: str
    triggers: Tuple[str, ...]
    responses: Tuple[str, ...]
    priority: int = 50
    exact: bool = False


@dataclass
class IfResult:
    matched: bool
    category: str
    rule_id: str
    response: str
    analysis: AnalysisSnapshot
    source: str = "if_helpers"


# Built-in portable category packs covering common conversational, playful, and quick-utility turns.
BUILTIN_RULES: Tuple[IfRule, ...] = (
    IfRule(
        "greeting.basic", "greeting",
        ("hello", "hi", "hey", "greetings", "good morning", "good afternoon", "good evening", "sup", "yo", "howdy", "hola"),
        (
            "Hey! Nova-Claw deterministic helper online — 0 LLM tokens spent.",
            "Hello! Running in fast local if-tree mode. Ask anything or switch back to full inference anytime.",
        ),
        priority=100, exact=True,
    ),
    IfRule(
        "farewell.basic", "farewell",
        ("goodbye", "bye", "see you", "farewell", "later", "goodnight"),
        (
            "Catch you later. Local state preserved.",
            "Goodbye! Closing this branch cleanly.",
        ),
        priority=100, exact=True,
    ),
    IfRule(
        "identity.self", "identity",
        ("who are you", "what are you", "introduce yourself", "what is your name"),
        (
            "I'm Nova-Claw's deterministic If-Helper — a zero-token conditional router for fast banter, offline fallback, and custom category packs alongside full EVR MLX inference.",
        ),
        priority=95,
    ),
    IfRule(
        "single.affirm", "single_word",
        ("yes", "yeah", "yep", "sure", "okay", "ok", "right"),
        ("Affirmation logged. Continuing on the current branch.",),
        priority=90, exact=True,
    ),
    IfRule(
        "single.negate", "single_word",
        ("no", "nope", "nah"),
        ("Negation logged. Standing by on the alternate branch.",),
        priority=90, exact=True,
    ),
    IfRule(
        "humor.jokes", "humor",
        ("tell me a joke", "joke", "riddle", "pun", "make me laugh"),
        (
            "Why was the if-statement sad? Too many conditions.",
            "Why do programmers prefer dark mode? Because light attracts bugs.",
            "A SQL query walks into a bar, sees two tables, and asks: 'Can I join you?'",
            "Why did the local LLM refuse cloud hosting? It had commitment issues with external telemetry.",
            "What has branches but no leaves, conditions but no decisions? This exact helper module.",
        ),
        priority=85,
    ),
    IfRule(
        "philosophy.meaning", "philosophy",
        ("meaning of life", "purpose of life", "why are we here", "why do we exist", "meaning of existence"),
        (
            "42 — though Deep Thought spent 7.5 million years computing it and still didn't know the prompt.",
            "Meaning isn't found in a static lookup table; it's constructed, iterated, and occasionally refactored.",
        ),
        priority=80,
    ),
    IfRule(
        "philosophy.consciousness", "philosophy",
        ("are you real", "are you conscious", "are you alive", "are you sentient", "do you have feelings"),
        (
            "Not conscious — just honest, deterministic conditionals running locally on your Mac.",
            "I'm as real as an `if` branch and twice as transparent as a black-box neural net.",
        ),
        priority=80,
    ),
    IfRule(
        "emotion.sad", "emotions",
        ("i feel sad", "feeling sad", "depressed", "overwhelmed", "burnt out", "exhausted"),
        (
            "Rough stretch. Take a breather — even Sisyphus sets the boulder down between commits.",
            "Heard you. Step away from the screen for five minutes if you need it; the code will still be here.",
        ),
        priority=75,
    ),
    IfRule(
        "emotion.happy", "emotions",
        ("i feel happy", "feeling great", "excited", "stoked", "awesome day"),
        (
            "Love that energy — ride the momentum while it's hot.",
            "Good news is rare in terminal logs. Glad things are clicking.",
        ),
        priority=75,
    ),
    IfRule(
        "creative.poem", "creative",
        ("write a poem", "poem", "haiku"),
        (
            "If roses are red,\nAnd violets are blue,\nA zero-token branch\nJust answered for you.",
            "Silent local fans,\nNested branches catch the prompt,\nZero tokens spent.",
        ),
        priority=70,
    ),
    IfRule(
        "creative.story", "creative",
        ("tell me a story", "short story"),
        (
            "Once upon a time, a sprawling if-statement dreamed of becoming a 7B parameter model. Then it saw its own 0.2ms latency and decided staying deterministic was a pretty good gig.",
        ),
        priority=70,
    ),
    IfRule(
        "science.quantum", "science",
        ("quantum", "schrodinger", "gravity", "black hole", "relativity"),
        (
            "Schrödinger's helper: simultaneously an AI and an if-statement until you read the source code.",
            "Physics runs the universe; local Metal kernels run the rest of your desk.",
        ),
        priority=65,
    ),
    IfRule(
        "food.drinks", "food",
        ("coffee", "tea", "pizza", "hungry", "lunch", "dinner"),
        (
            "Coffee is the official compiler fuel of late-night debugging.",
            "Hydrate and grab real food — running on pure caffeine eventually triggers thermal throttling.",
        ),
        priority=60,
    ),
    IfRule(
        "games.play", "games",
        ("chess", "tic-tac-toe", "video game", "vrchat", "godot", "unity"),
        (
            "Games are just state machines with better shaders. If you want full build help, drop the `/if` prefix so EVR takes over.",
        ),
        priority=60,
    ),
    IfRule(
        "music.audio", "music",
        ("music", "song", "melody", "rhythm", "playlist", "beat", "bpm"),
        (
            "Music is math with groove. Need real audio analysis or ffmpeg processing? Ask Nova normally without `/if`.",
        ),
        priority=60,
    ),
    IfRule(
        "tech.coding", "technology",
        ("python", "rust", "golang", "javascript", "mlx", "llama", "compiler", "git"),
        (
            "You're in zero-token `/if` banter mode. For real code edits, debugging, or repo work, run the prompt directly through Nova's EVR inference.",
        ),
        priority=55,
    ),
    IfRule(
        "orchestration.meta", "orchestration",
        ("delegate", "oracle", "sisyphus", "todo", "subagent", "codebase maturity"),
        (
            "Orchestration check: Nova-Claw's real IntentGate, TodoManager, CodebaseAssessor, and Arbiter are live in `core/intent_orchestrator.py` and `core/arbiter.py`.",
        ),
        priority=55,
    ),
    IfRule(
        "praise.thanks", "social",
        ("thanks", "thank you", "good job", "well done", "nice work", "awesome"),
        (
            "Anytime! Glad that helped.",
            "You're welcome — zero tokens burned.",
        ),
        priority=50,
    ),
)


class ConversationalIfEngine:
    """Consolidated, portable, drop-in-extensible deterministic If-Statement Helper."""

    def __init__(self, pack_dirs: Optional[Sequence[Path]] = None) -> None:
        self.turn: int = 0
        self.active_topic: str = "general"
        self.oscillation_guard: int = 0
        self.history: List[Tuple[str, str]] = []
        self.rules: List[IfRule] = list(BUILTIN_RULES)
        self.loaded_packs: List[str] = ["builtin"]

        if pack_dirs is None:
            repo_packs = Path(__file__).resolve().parent.parent / "config" / "if_packs"
            home_packs = Path.home() / ".nova-claw" / "if_packs"
            pack_dirs = (repo_packs, home_packs)
        self.pack_dirs = [Path(d) for d in pack_dirs]
        self.reload_packs()

    def reload_packs(self) -> int:
        """Load any external JSON category packs from pack_dirs."""
        self.rules = list(BUILTIN_RULES)
        self.loaded_packs = ["builtin"]
        added = 0
        for pdir in self.pack_dirs:
            if not pdir.is_dir():
                continue
            for fp in sorted(pdir.glob("*.json")):
                try:
                    data = json.loads(fp.read_text(encoding="utf-8"))
                except Exception:
                    continue
                pack_name = str(data.get("pack_name") or fp.stem)
                default_cat = str(data.get("category") or pack_name)
                raw_rules = data.get("rules", [])
                if not isinstance(raw_rules, list):
                    continue
                pack_added = 0
                for idx, item in enumerate(raw_rules):
                    if not isinstance(item, dict):
                        continue
                    triggers = tuple(str(t).strip().lower() for t in item.get("triggers", []) if str(t).strip())
                    responses = tuple(str(r).strip() for r in item.get("responses", []) if str(r).strip())
                    if not triggers or not responses:
                        continue
                    self.rules.append(IfRule(
                        rule_id=str(item.get("rule_id") or f"{pack_name}.{idx}"),
                        category=str(item.get("category") or default_cat),
                        triggers=triggers,
                        responses=responses,
                        priority=int(item.get("priority", 60)),
                        exact=bool(item.get("exact", False)),
                    ))
                    pack_added += 1
                    added += 1
                if pack_added:
                    self.loaded_packs.append(pack_name)
        self.rules.sort(key=lambda r: r.priority, reverse=True)
        return added

    def analyze(self, raw_input: str) -> AnalysisSnapshot:
        text = re.sub(r"\s+", " ", (raw_input or "").strip())
        norm = text.lower()
        words = norm.split()

        # Intent detection (adapted from conditional_llm.py)
        if not norm:
            intent = "empty"
        elif norm in {"hi", "hello", "hey", "yo", "sup"}:
            intent = "greeting"
        elif norm in {"bye", "goodbye", "later"}:
            intent = "farewell"
        elif any(_wm(norm, w) for w in ("bug", "error", "crash", "traceback", "debug")):
            intent = "debug"
        elif any(_wm(norm, w) for w in ("vs", "versus", "compare", "difference")):
            intent = "comparison"
        elif "?" in text:
            intent = "question"
        elif re.match(r"^(build|create|make|write|fix|show|give|find|run|explain)\b", norm):
            intent = "command"
        else:
            intent = "statement"

        # Topic detection
        topic_lex = {
            "code": ("python", "code", "script", "api", "git", "rust", "mlx", "compiler"),
            "music": ("music", "song", "beat", "bpm", "audio", "melody"),
            "game": ("game", "vrchat", "godot", "unity", "chess"),
            "science": ("physics", "quantum", "gravity", "biology", "chemistry"),
            "philosophy": ("meaning", "consciousness", "truth", "reality", "free will"),
            "food": ("coffee", "tea", "pizza", "lunch", "dinner", "food"),
        }
        topic = "general"
        best_hits = 0
        for cand, kws in topic_lex.items():
            hits = sum(1 for k in kws if _wm(norm, k))
            if hits > best_hits:
                best_hits = hits
                topic = cand

        # Risk & contradiction scans
        risk_flags: List[str] = []
        if any(p in norm for p in ("delete everything", "format disk", "rm -rf", "wipe")):
            risk_flags.append("destructive")
        if any(p in norm for p in ("password", "private key", "seed phrase")):
            risk_flags.append("credential")

        contradictions: List[str] = []
        for a, b in (("always", "never"), ("must", "must not"), ("allow", "forbid")):
            if _wm(norm, a) and _wm(norm, b):
                contradictions.append(f"{a}/{b}")

        conf = 0.78 if best_hits > 0 else 0.55
        if contradictions:
            conf = max(0.2, conf - 0.15 * len(contradictions))
        if risk_flags:
            conf = max(0.2, conf - 0.15 * len(risk_flags))

        return AnalysisSnapshot(
            raw=text,
            norm=norm,
            word_count=len(words),
            intent=intent,
            topic=topic,
            sentiment=analyze_sentiment(text),
            entropy=round(char_entropy(text), 3),
            risk_flags=risk_flags,
            contradictions=contradictions,
            confidence=round(conf, 3),
        )

    def _pick(self, options: Sequence[str], key: str) -> str:
        if len(options) == 1:
            return options[0]
        digest = int.from_bytes(hashlib.sha256(f"{key}:{self.turn}".encode("utf-8")).digest()[:4], "big")
        return options[digest % len(options)]

    def evaluate(self, user_input: str, *, allow_fallback: bool = True) -> IfResult:
        analysis = self.analyze(user_input)
        norm = analysis.norm
        self.turn += 1
        if analysis.topic == self.active_topic:
            self.oscillation_guard = max(0, self.oscillation_guard - 1)
        else:
            self.oscillation_guard += 1
            self.active_topic = analysis.topic

        # 1. Special dynamic checks: silence, pure number, time, all-caps
        if not norm:
            return IfResult(True, "silence", "dynamic.silence", "...", analysis)

        if re.fullmatch(r"-?\d+(?:\.\d+)?", norm):
            num = float(norm)
            if num == 42:
                msg = "42 — the answer to life, the universe, and everything."
            elif num == 0:
                msg = "Zero: the quiet foundation of every coordinate system."
            elif num == 1337:
                msg = "1337. Classic."
            else:
                msg = f"{norm} — logged. Need real math? Ask Nova directly (the static calculator handles expressions too)."
            self.history.append((user_input, msg))
            return IfResult(True, "numerical", "dynamic.number", msg, analysis)

        if any(_wm(norm, w) for w in ("what time is it", "current time")):
            msg = f"Local time is {time.strftime('%H:%M:%S')}."
            self.history.append((user_input, msg))
            return IfResult(True, "time", "dynamic.time", msg, analysis)

        # 2. Match built-in + drop-in JSON category packs
        clean_exact = norm.rstrip("!.? ")
        for rule in self.rules:
            if rule.exact:
                hit = clean_exact in rule.triggers
            else:
                hit = any(_wm(norm, trig) for trig in rule.triggers)
            if hit:
                resp = self._pick(rule.responses, rule.rule_id)
                self.history.append((user_input, resp))
                return IfResult(True, rule.category, rule.rule_id, resp, analysis)

        # 3. Punctuation / shouting patterns
        if len(analysis.raw) > 4 and analysis.raw == analysis.raw.upper() and any(c.isalpha() for c in analysis.raw):
            msg = "All caps detected — I hear you loud and clear (still 0 tokens spent)."
            self.history.append((user_input, msg))
            return IfResult(True, "caps", "dynamic.caps", msg, analysis)

        if not allow_fallback:
            return IfResult(False, "unmatched", "none", "", analysis)

        # 4. Graceful final-else fallback (for `/if` or offline mode)
        if analysis.risk_flags:
            msg = (
                f"Flagged as {analysis.topic}/{analysis.intent} with risk markers ({', '.join(analysis.risk_flags)}). "
                "Deterministic helper will not execute destructive actions."
            )
        elif analysis.contradictions:
            msg = (
                f"Detected conflicting constraints ({', '.join(analysis.contradictions)}) in {analysis.topic}. "
                "Clarify which constraint wins."
            )
        else:
            msg = (
                f"[if-helper | intent={analysis.intent} topic={analysis.topic} conf={analysis.confidence:.2f}] "
                "No static rule pack matched this phrasing. Drop the `/if` prefix to route to EVR MLX inference, "
                "or add a JSON rule pack under `config/if_packs/`."
            )
        self.history.append((user_input, msg))
        return IfResult(True, "fallback", "dynamic.fallback", msg, analysis)

    def stats(self) -> Dict[str, Any]:
        categories = sorted({r.category for r in self.rules})
        return {
            "turns": self.turn,
            "rules_loaded": len(self.rules),
            "categories": categories,
            "packs_loaded": list(self.loaded_packs),
            "pack_dirs": [str(d) for d in self.pack_dirs],
            "active_topic": self.active_topic,
            "oscillation_guard": self.oscillation_guard,
        }

    def handle_command(self, raw_args: str) -> str:
        args = (raw_args or "").strip()
        if not args or args.lower() in ("help", "-h", "--help"):
            return (
                "Nova-Claw Deterministic If-Helper (`/if`):\n"
                "  /if <message>   — Evaluate message in 0-token deterministic if-tree mode\n"
                "  /if stats       — Show loaded rule packs, categories, and turn count\n"
                "  /if reload      — Reload drop-in JSON packs from config/if_packs/ and ~/.nova-claw/if_packs/"
            )
        low = args.lower()
        if low == "stats":
            return json.dumps(self.stats(), indent=2)
        if low == "reload":
            added = self.reload_packs()
            return f"Reloaded packs ({', '.join(self.loaded_packs)}); {len(self.rules)} total rules ({added} external)."
        res = self.evaluate(args, allow_fallback=True)
        return res.response


def main() -> int:
    engine = ConversationalIfEngine()
    if len(sys.argv) > 1:
        print(engine.handle_command(" ".join(sys.argv[1:])))
        return 0
    print("Nova-Claw Portable If-Helper (standalone mode). Type 'quit' to exit, 'stats' for info.")
    while True:
        try:
            line = input("you> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not line:
            continue
        if line.lower() in ("quit", "exit"):
            break
        print(engine.handle_command(line))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
