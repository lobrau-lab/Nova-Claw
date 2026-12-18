#!/usr/bin/env python3
"""
core/cognitive.py — Explicit Agent Cognitive Architecture Layers for Nova-Claw.

Provides:
- WorkingMemory: bounded active scratchpad & attention-weighted slots
- PerceptionLayer / ObservationProcessor: normalizes multimodal/tool observations
- GoalManager: active goal & subgoal lifecycle tracking
- Planner: structured step decomposition & progress tracking
- WorldModel: environment state tracking, effect prediction & prediction-error reconciliation
- AttentionSelector: salience-ranked context budget allocation
- RewardEvaluator: structured turn/task evaluation & scalar reward scoring
- ReflectionEngine: post-turn/failure lesson distillation into episodic memory & experience ledger
"""
from __future__ import annotations

import re
import time
import uuid
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Sequence


def _keywords(text: str) -> set[str]:
    return {t for t in re.findall(r"[a-zA-Z0-9_.-]{3,}", (text or "").lower())}


@dataclass
class Observation:
    obs_id: str
    source: str
    modality: str
    summary: str
    entities: List[str] = field(default_factory=list)
    is_error: bool = False
    untrusted: bool = True
    timestamp: float = field(default_factory=time.time)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class ObservationProcessor:
    """Normalizes raw inputs and tool outputs into structured Observation records."""

    @staticmethod
    def extract_entities(text: str, limit: int = 8) -> List[str]:
        paths = re.findall(r"(?:/|~/)[^\s,;\"')]+", text or "")
        tokens = re.findall(r"\b[A-Za-z][A-Za-z0-9_.-]{2,}\b", text or "")
        seen: List[str] = []
        for item in [*paths, *tokens]:
            if item not in seen:
                seen.append(item)
                if len(seen) >= limit:
                    break
        return seen

    def process(
        self,
        raw_content: Any,
        *,
        source: str,
        modality: str = "text",
        untrusted: bool = True,
    ) -> Observation:
        text = " ".join(str(raw_content or "").split())
        is_error = (
            text.startswith("Error:")
            or "[Status: BLOCKED" in text
            or "[Status: FAILED" in text
            or "[Status: TIMEOUT" in text
            or "[Status: CANCELED" in text
        )
        return Observation(
            obs_id=f"obs-{uuid.uuid4().hex[:8]}",
            source=source,
            modality=modality,
            summary=text[:400],
            entities=self.extract_entities(text),
            is_error=is_error,
            untrusted=untrusted,
        )


class PerceptionLayer:
    """Unified ingress for user prompts, voice transcripts, and tool observations."""

    def __init__(self, processor: Optional[ObservationProcessor] = None):
        self.processor = processor or ObservationProcessor()

    def ingest_input(self, text: str, *, modality: str = "text", source: str = "user") -> Observation:
        return self.processor.process(text, source=source, modality=modality, untrusted=False)

    def process_tool_output(self, tool_name: str, args: Dict[str, Any], output: str) -> Observation:
        obs = self.processor.process(output, source=f"tool:{tool_name}", modality="tool_output", untrusted=True)
        for v in (args or {}).values():
            if isinstance(v, str) and v and v not in obs.entities and len(obs.entities) < 10:
                obs.entities.append(v[:120])
        return obs


@dataclass
class WorkingMemorySlot:
    key: str
    value: Any
    salience: float = 1.0
    updated_at: float = field(default_factory=time.time)


class WorkingMemory:
    """Bounded active scratchpad holding current task state, variables, and recent observations."""

    def __init__(self, max_slots: int = 16, max_observations: int = 12):
        self.max_slots = max(1, int(max_slots))
        self.max_observations = max(1, int(max_observations))
        self.slots: Dict[str, WorkingMemorySlot] = {}
        self.observations: List[Observation] = []

    def set(self, key: str, value: Any, salience: float = 1.0) -> None:
        if key not in self.slots and len(self.slots) >= self.max_slots:
            victim = min(self.slots.values(), key=lambda s: (s.salience, s.updated_at))
            self.slots.pop(victim.key, None)
        self.slots[key] = WorkingMemorySlot(key=key, value=value, salience=float(salience))

    def get(self, key: str, default: Any = None) -> Any:
        slot = self.slots.get(key)
        return slot.value if slot is not None else default

    def add_observation(self, obs: Observation) -> None:
        self.observations.append(obs)
        if len(self.observations) > self.max_observations:
            self.observations = self.observations[-self.max_observations:]

    def clear(self) -> None:
        self.slots.clear()
        self.observations.clear()

    def render(self, max_chars: int = 800) -> str:
        lines: List[str] = []
        for slot in sorted(self.slots.values(), key=lambda s: (s.salience, s.updated_at), reverse=True):
            lines.append(f"- {slot.key}: {str(slot.value)[:160]}")
        for obs in self.observations[-4:]:
            tag = "ERR" if obs.is_error else "OBS"
            lines.append(f"- [{tag} {obs.source}] {obs.summary[:160]}")
        text = "\n".join(lines)
        return text[:max_chars]


@dataclass
class Goal:
    goal_id: str
    description: str
    priority: int = 1
    status: str = "active"
    criteria: str = "Verify observable outcome before completion."
    created_at: float = field(default_factory=time.time)
    completed_at: Optional[float] = None


class GoalManager:
    """Manages active user goals, subgoals, priority, and completion state."""

    def __init__(self):
        self.goals: Dict[str, Goal] = {}
        self.active_goal_id: Optional[str] = None

    def set_goal(self, description: str, *, priority: int = 1, criteria: str = "") -> Goal:
        gid = f"goal-{uuid.uuid4().hex[:8]}"
        goal = Goal(
            goal_id=gid,
            description=description.strip(),
            priority=priority,
            criteria=criteria or "Verify observable outcome before completion.",
        )
        self.goals[gid] = goal
        self.active_goal_id = gid
        return goal

    def get_active(self) -> Optional[Goal]:
        if self.active_goal_id and self.active_goal_id in self.goals:
            return self.goals[self.active_goal_id]
        return None

    def complete_goal(self, goal_id: str, *, success: bool = True) -> Optional[Goal]:
        goal = self.goals.get(goal_id)
        if goal is None:
            return None
        goal.status = "completed" if success else "paused"
        goal.completed_at = time.time()
        return goal


@dataclass
class PlanStep:
    step_id: int
    description: str
    expected_outcome: str
    status: str = "pending"


@dataclass
class Plan:
    plan_id: str
    goal: str
    steps: List[PlanStep] = field(default_factory=list)
    current_index: int = 0

    def advance(self, *, success: bool = True) -> None:
        if not self.steps or self.current_index >= len(self.steps):
            return
        self.steps[self.current_index].status = "completed" if success else "failed"
        if success and self.current_index + 1 < len(self.steps):
            self.current_index += 1
            self.steps[self.current_index].status = "in_progress"

    def finalize(self, *, success: bool) -> None:
        for step in self.steps:
            if step.status in ("pending", "in_progress"):
                step.status = "completed" if success else "paused"

    def summary(self) -> str:
        return " -> ".join(f"[{s.status}] {s.description}" for s in self.steps)


class Planner:
    """Decomposes a user goal into a lightweight, trackable step plan."""

    def create_plan(self, goal_text: str) -> Plan:
        low = (goal_text or "").lower()
        steps: List[PlanStep] = [
            PlanStep(1, "Inspect context and requirements", "Relevant context gathered", status="in_progress"),
        ]
        if any(k in low for k in ("write", "edit", "create", "fix", "build", "run", "test", "patch")):
            steps.append(PlanStep(2, "Execute action or tool operations", "Target state modified"))
            steps.append(PlanStep(3, "Verify observable result", "Verification passes"))
        else:
            steps.append(PlanStep(2, "Synthesize grounded response", "User request answered"))
        return Plan(plan_id=f"plan-{uuid.uuid4().hex[:8]}", goal=goal_text.strip(), steps=steps)


@dataclass
class ActionPrediction:
    action: str
    expected_effect: str
    target: str = ""


class WorldModel:
    """Maintains workspace/environment beliefs and reconciles predicted vs. observed outcomes."""

    def __init__(self):
        self.state: Dict[str, Any] = {}
        self.prediction_errors: List[Dict[str, Any]] = []

    def update_state(self, key: str, value: Any) -> None:
        self.state[key] = value

    def predict_effect(self, tool_name: str, args: Optional[Dict[str, Any]] = None) -> ActionPrediction:
        args = args or {}
        target = str(args.get("path") or args.get("command") or args.get("query") or args.get("target") or "")[:120]
        if tool_name in ("write_file", "edit_file"):
            expected = f"File {target} updated without error"
        elif tool_name == "run_terminal_command":
            expected = f"Command {target} exits 0"
        elif tool_name == "verify_file":
            expected = f"File {target} verified"
        else:
            expected = f"Tool {tool_name} succeeds"
        return ActionPrediction(action=tool_name, expected_effect=expected, target=target)

    def reconcile(self, prediction: ActionPrediction, observation: Observation) -> bool:
        matched = not observation.is_error
        self.state[f"last:{prediction.action}"] = {
            "target": prediction.target,
            "ok": matched,
            "ts": observation.timestamp,
        }
        if not matched:
            self.prediction_errors.append({
                "action": prediction.action,
                "expected": prediction.expected_effect,
                "observed": observation.summary[:240],
                "ts": observation.timestamp,
            })
            if len(self.prediction_errors) > 20:
                self.prediction_errors = self.prediction_errors[-20:]
        return matched


class AttentionSelector:
    """Salience-scores candidate context items by relevance, recency, and importance."""

    @staticmethod
    def score(text: str, query: str, *, importance: float = 5.0, age_seconds: float = 0.0) -> float:
        q_kw = _keywords(query)
        t_kw = _keywords(text)
        overlap = len(q_kw & t_kw) / max(1, len(q_kw)) if q_kw else 0.0
        recency = 1.0 / (1.0 + max(0.0, age_seconds) / 3600.0)
        imp = min(max(importance, 0.0), 10.0) / 10.0
        return round(0.5 * overlap + 0.3 * imp + 0.2 * recency, 4)

    def select(self, candidates: Sequence[Dict[str, Any]], query: str, *, limit: int = 5) -> List[Dict[str, Any]]:
        now = time.time()
        ranked = []
        for item in candidates:
            content = str(item.get("content") or item.get("summary") or "")
            ts = float(item.get("timestamp", now))
            imp = float(item.get("importance", 5.0))
            s = self.score(content, query, importance=imp, age_seconds=max(0.0, now - ts))
            ranked.append((s, item))
        ranked.sort(key=lambda pair: pair[0], reverse=True)
        return [item for _, item in ranked[:limit]]


@dataclass
class TurnEvaluation:
    score: float
    completed: bool
    tool_calls: int
    tool_errors: int
    duration_sec: float
    notes: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class RewardEvaluator:
    """Scores turn execution quality for feedback loops and trace ranking."""

    def evaluate_turn(
        self,
        *,
        completed: bool,
        tool_calls: int = 0,
        tool_errors: int = 0,
        duration_sec: float = 0.0,
    ) -> TurnEvaluation:
        base = 0.7 if completed else 0.2
        if tool_calls > 0:
            success_rate = max(0.0, (tool_calls - tool_errors) / tool_calls)
            base += 0.3 * success_rate
        elif completed:
            base = 0.9
        score = round(max(0.0, min(1.0, base)), 3)
        notes = "completed cleanly" if completed and tool_errors == 0 else f"errors={tool_errors}/{tool_calls}"
        return TurnEvaluation(
            score=score,
            completed=completed,
            tool_calls=tool_calls,
            tool_errors=tool_errors,
            duration_sec=round(duration_sec, 3),
            notes=notes,
        )


class ReflectionEngine:
    """Distills post-turn outcomes and prediction errors into lessons in memory & experience ledger."""

    def __init__(self, memory_store: Optional[Any] = None):
        self.memory_store = memory_store
        self.history: List[Dict[str, Any]] = []

    def reflect(
        self,
        *,
        goal: Optional[Goal],
        plan: Optional[Plan],
        evaluation: TurnEvaluation,
        world_model: Optional[WorldModel] = None,
    ) -> Dict[str, Any]:
        goal_desc = goal.description[:120] if goal else "turn"
        err_count = len(world_model.prediction_errors) if world_model else 0
        if evaluation.completed and evaluation.tool_errors == 0:
            lesson = f"Goal '{goal_desc}' succeeded (score={evaluation.score})."
        else:
            last_err = ""
            if world_model and world_model.prediction_errors:
                last_err = f" Last mismatch: {world_model.prediction_errors[-1]['observed'][:120]}"
            lesson = (
                f"Goal '{goal_desc}' finished with score={evaluation.score} "
                f"(tool_errors={evaluation.tool_errors}, prediction_errors={err_count}).{last_err}"
            )
        entry = {
            "goal": goal_desc,
            "plan": plan.summary() if plan else "",
            "score": evaluation.score,
            "completed": evaluation.completed,
            "lesson": lesson,
            "ts": time.time(),
        }
        self.history.append(entry)
        if len(self.history) > 50:
            self.history = self.history[-50:]

        if self.memory_store is not None and not evaluation.completed:
            try:
                self.memory_store.add_memory(lesson, category="reflection", importance=7.0)
            except Exception:
                pass
        try:
            from core.self_improve import record_experience
            record_experience(
                "turn_reflection",
                evaluation.notes,
                success=evaluation.completed and evaluation.tool_errors == 0,
                detail=lesson,
            )
        except Exception:
            pass
        return entry
