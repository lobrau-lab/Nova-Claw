#!/usr/bin/env python3
"""
core/duel_mode.py — Co-Evolutionary LLM-Avoidance Challenge ("/duel") for Nova-Claw.

How the game works:
  - User's goal: Write richer, more creative, more specific prompts to force the real
    EVR MLX LLM to fire ("Breakthrough").
  - Nova-Claw's goal: Intercept predictable, trope-heavy, or previously-solved prompts
    at 0 LLM tokens using:
        Tier 0 (Exact Cache)
        -> Tier 1 (Static Rules + Conversational If-Packs)
        -> Tier 2 (Semantic Weighted Vote, tau >= 0.85, polarity-safe)
  - Honesty valve (`/duel bad`): If Nova intercepts with a weak or mismatched reply,
    the user calls BS -> Nova loses the intercept point, the bad semantic cache entry
    is purged (if it came from Tier 0/2), and the prompt is re-run on EVR MLX.
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any, Dict, Optional


def _default_state_path() -> Path:
    env_p = os.environ.get("NOVA_DUEL_STATE", "").strip()
    if env_p:
        return Path(env_p).expanduser().resolve()
    return (Path.home() / ".nova-claw" / "duel_stats.json").resolve()


class DuelChallengeManager:
    def __init__(self, state_path: Optional[Path] = None) -> None:
        self.state_path = Path(state_path) if state_path is not None else _default_state_path()
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        self.active: bool = False
        self.nova_intercepts: int = 0
        self.user_breakthroughs: int = 0
        self.false_intercepts_called: int = 0
        self.current_streak_owner: str = "none"  # "nova" | "user" | "none"
        self.current_streak: int = 0
        self.last_turn: Optional[Dict[str, Any]] = None
        self._load()

    def _load(self) -> None:
        try:
            data = json.loads(self.state_path.read_text(encoding="utf-8"))
            self.active = bool(data.get("active", False))
            self.nova_intercepts = int(data.get("nova_intercepts", 0))
            self.user_breakthroughs = int(data.get("user_breakthroughs", 0))
            self.false_intercepts_called = int(data.get("false_intercepts_called", 0))
            self.current_streak_owner = str(data.get("current_streak_owner", "none"))
            self.current_streak = int(data.get("current_streak", 0))
        except Exception:
            pass

    def _save(self) -> None:
        payload = {
            "active": self.active,
            "nova_intercepts": self.nova_intercepts,
            "user_breakthroughs": self.user_breakthroughs,
            "false_intercepts_called": self.false_intercepts_called,
            "current_streak_owner": self.current_streak_owner,
            "current_streak": self.current_streak,
        }
        tmp = self.state_path.with_name(f"{self.state_path.name}.tmp.{os.getpid()}")
        tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        os.replace(tmp, self.state_path)

    def _bump_streak(self, owner: str) -> None:
        if self.current_streak_owner == owner:
            self.current_streak += 1
        else:
            self.current_streak_owner = owner
            self.current_streak = 1

    def record_intercept(
        self,
        prompt: str,
        response: str,
        *,
        tier_label: str,
        latency_ms: float,
        source_case_id: Optional[str] = None,
    ) -> str:
        self.nova_intercepts += 1
        self._bump_streak("nova")
        self.last_turn = {
            "kind": "intercept",
            "prompt": prompt,
            "response": response,
            "tier_label": tier_label,
            "latency_ms": round(latency_ms, 2),
            "source_case_id": source_case_id,
            "ts": time.time(),
        }
        self._save()
        return (
            f"{response}\n\n"
            f"[⚡ DUEL INTERCEPT | {tier_label} | {latency_ms:.2f}ms | 0 LLM tokens | "
            f"Score: Nova {self.nova_intercepts} – You {self.user_breakthroughs} | "
            f"Weak match? Run `/duel bad`]"
        )

    def record_breakthrough(self, prompt: str, response: str, *, latency_ms: float) -> str:
        self.user_breakthroughs += 1
        self._bump_streak("user")
        self.last_turn = {
            "kind": "breakthrough",
            "prompt": prompt,
            "response": response,
            "tier_label": "Tier 3 (EVR MLX)",
            "latency_ms": round(latency_ms, 1),
            "source_case_id": None,
            "ts": time.time(),
        }
        self._save()
        return (
            f"{response}\n\n"
            f"[🔥 BREAKTHROUGH | EVR MLX activated ({latency_ms:.0f}ms) — retained for next time | "
            f"Score: Nova {self.nova_intercepts} – You {self.user_breakthroughs}]"
        )

    def call_false_intercept(self) -> Optional[Dict[str, Any]]:
        """Revoke Nova's last intercept point and return the last turn so caller can purge & re-run LLM."""
        if not self.last_turn or self.last_turn.get("kind") != "intercept":
            return None
        self.nova_intercepts = max(0, self.nova_intercepts - 1)
        self.false_intercepts_called += 1
        turn = dict(self.last_turn)
        self.last_turn = None
        self._save()
        return turn

    def stats(self) -> Dict[str, Any]:
        total = self.nova_intercepts + self.user_breakthroughs
        return {
            "active": self.active,
            "nova_intercepts": self.nova_intercepts,
            "user_breakthroughs": self.user_breakthroughs,
            "intercept_rate_pct": round(100.0 * self.nova_intercepts / total, 1) if total else 0.0,
            "false_intercepts_called": self.false_intercepts_called,
            "streak": f"{self.current_streak_owner}:{self.current_streak}",
        }

    def reset(self) -> None:
        self.nova_intercepts = 0
        self.user_breakthroughs = 0
        self.false_intercepts_called = 0
        self.current_streak_owner = "none"
        self.current_streak = 0
        self.last_turn = None
        self._save()
