#!/usr/bin/env python3
"""
UAI-2 Music Intelligence Stage 3 — Musical Intent Compiler, Fusion Engine & Non-Destructive UMR Editor
------------------------------------------------------------------------------------------------------
Owner scope: local:tk:music (strictly isolated from local:tk:ops).

Governing pipeline:
  Natural Language / Spec -> Intent Compiler -> Typed ExecutionPlan
    -> Deterministic UMR Engine (Motif/Harmonic/Rhythmic Fusion + Editor)
    -> Validation -> Immutable Artifact + Provenance Hash

Invariants:
  - Original MusicalProject is NEVER mutated in-place.
  - All musical time uses exact `fractions.Fraction` (zero cumulative float drift).
  - All stochastic choices use locked cross-language `SplitMix64` + `subseed`.
  - Contradictory or ambiguous intents raise `IntentConflictError` (fail-closed).
"""
from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import dataclass, field
from fractions import Fraction
from typing import Any, Dict, List, Optional, Sequence, Tuple

from skills.math_composer import (
    D_MINOR_CHORDS,
    ENGINE_VERSION,
    NOTE_TO_PC,
    RNG_ALGORITHM,
    SCALES,
    MusicalProject,
    Pitch,
    SplitMix64,
    UMRNote,
    bjorklund,
    is_in_scale,
    snap_to_scale,
    subseed,
)

STAGE3_VERSION = "0.3.0"


class IntentConflictError(ValueError):
    """Raised when a musical intent is ambiguous, unsupported, or self-contradictory."""


# ---------------------------------------------------------------------------
# 1. Typed Region, Operation & ExecutionPlan (Musical Intent Compiler)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Region:
    start: Fraction
    end: Fraction
    voices: Optional[Tuple[str, ...]] = None

    def __post_init__(self) -> None:
        if self.start < 0 or self.end <= self.start:
            raise IntentConflictError(f"invalid region [{self.start}, {self.end})")

    def contains(self, note: UMRNote) -> bool:
        if not (self.start <= note.start < self.end):
            return False
        if self.voices is not None and note.voice not in self.voices:
            return False
        return True

    def to_dict(self) -> Dict[str, Any]:
        return {
            "start": [self.start.numerator, self.start.denominator],
            "end": [self.end.numerator, self.end.denominator],
            "voices": list(self.voices) if self.voices is not None else None,
        }


@dataclass(frozen=True)
class TransformOp:
    op_type: str  # transpose | velocity_scale | half_time | fuse_motifs | fuse_harmony | fuse_rhythm | delete_voice
    target_voices: Tuple[str, ...]
    params: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "op_type": self.op_type,
            "target_voices": list(self.target_voices),
            "params": self.params,
        }


@dataclass(frozen=True)
class ExecutionPlan:
    plan_version: str
    owner_scope: str
    operation: str
    region: Region
    preserve: Tuple[str, ...]
    transformations: Tuple[TransformOp, ...]
    constraints: Dict[str, Any]
    seed: int

    def to_dict(self) -> Dict[str, Any]:
        return {
            "plan_version": self.plan_version,
            "owner_scope": self.owner_scope,
            "operation": self.operation,
            "region": self.region.to_dict(),
            "preserve": list(self.preserve),
            "transformations": [t.to_dict() for t in self.transformations],
            "constraints": self.constraints,
            "seed": self.seed,
            "engine_version": STAGE3_VERSION,
            "rng_algorithm": RNG_ALGORITHM,
        }

    def canonical_hash(self) -> str:
        raw = json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(raw).hexdigest()


def _validate_plan_invariants(plan: ExecutionPlan) -> None:
    preserve_set = set(plan.preserve)
    if not plan.transformations:
        raise IntentConflictError("execution plan must contain at least one concrete transformation")
    for tr in plan.transformations:
        if "lead_melody_identity" in preserve_set and "lead" in tr.target_voices:
            if tr.op_type in ("delete_voice", "transpose"):
                raise IntentConflictError(
                    f"contradictory intent: cannot '{tr.op_type}' on 'lead' while preserving 'lead_melody_identity'"
                )
        if "harmonic_identity" in preserve_set and "harmony" in tr.target_voices:
            if tr.op_type in ("delete_voice", "fuse_harmony"):
                raise IntentConflictError(
                    f"contradictory intent: cannot '{tr.op_type}' on 'harmony' while preserving 'harmonic_identity'"
                )
        if tr.op_type == "velocity_scale":
            factor = float(tr.params.get("factor", 1.0))
            if factor <= 0.0 or factor > 3.0:
                raise IntentConflictError(f"velocity_scale factor out of safe bounds (0, 3.0]: {factor}")


def compile_musical_intent(
    request: str | Dict[str, Any],
    *,
    default_end: Fraction = Fraction(16, 1),
    seed: int = 89123,
) -> ExecutionPlan:
    """Compile natural-language or structured intent into a validated ExecutionPlan.

    Raises IntentConflictError on empty, ambiguous, or contradictory instructions.
    """
    if isinstance(request, dict):
        reg_raw = request.get("region") or {}
        start = Fraction(reg_raw.get("start", 0))
        end = Fraction(reg_raw.get("end", default_end))
        voices = tuple(reg_raw["voices"]) if reg_raw.get("voices") else None
        region = Region(start=start, end=end, voices=voices)
        preserve = tuple(request.get("preserve") or ("original_project",))
        ops_raw = request.get("transformations") or []
        ops = tuple(
            TransformOp(
                op_type=str(o["op_type"]),
                target_voices=tuple(o.get("target_voices") or ("lead",)),
                params=dict(o.get("params") or {}),
            )
            for o in ops_raw
        )
        plan = ExecutionPlan(
            plan_version="1.0",
            owner_scope="local:tk:music",
            operation=str(request.get("operation") or "revise_arrangement"),
            region=region,
            preserve=preserve,
            transformations=ops,
            constraints=dict(request.get("constraints") or {"allow_chromatic": False}),
            seed=int(request.get("seed", seed)),
        )
        _validate_plan_invariants(plan)
        return plan

    text = (request or "").strip()
    if not text:
        raise IntentConflictError("empty musical intent")
    low = text.lower()

    preserve: List[str] = ["original_project"]
    if "preserve" in low and ("melody" in low or "lead" in low):
        preserve.append("lead_melody_identity")
    if "preserve" in low and ("harmony" in low or "chord" in low):
        preserve.append("harmonic_identity")
    if "preserve" in low and "meter" in low:
        preserve.append("meter")

    transforms: List[TransformOp] = []
    if "delete lead" in low or "remove lead" in low:
        transforms.append(TransformOp("delete_voice", ("lead",), {}))
    if "half-time" in low or "half time" in low:
        transforms.append(TransformOp("half_time", ("drums",), {"scale": 2}))
    if "aggressive" in low or "louder" in low or "escalat" in low:
        transforms.append(TransformOp("velocity_scale", ("drums", "bass"), {"factor": 1.15}))
    m_tr = re.search(r"transpose(?:\s+(lead|bass|harmony))?\s+(?:by\s+)?([+-]?\d+)", low)
    if m_tr:
        voice = m_tr.group(1) or "lead"
        semi = int(m_tr.group(2))
        transforms.append(TransformOp("transpose", (voice,), {"semitones": semi}))
    if "fuse" in low and "motif" in low:
        transforms.append(TransformOp("fuse_motifs", ("lead",), {"blend": 0.5}))
    if "fuse" in low and ("rhythm" in low or "percussion" in low or "drum" in low):
        transforms.append(TransformOp("fuse_rhythm", ("drums",), {"mode": "union"}))
    if "reharmonize" in low or ("fuse" in low and "harmon" in low):
        transforms.append(TransformOp("fuse_harmony", ("harmony",), {"mode": "interleave"}))

    if not transforms:
        raise IntentConflictError(
            f"ambiguous musical intent (no concrete deterministic transformation resolved): {text!r}"
        )

    plan = ExecutionPlan(
        plan_version="1.0",
        owner_scope="local:tk:music",
        operation="revise_arrangement",
        region=Region(start=Fraction(0, 1), end=default_end, voices=None),
        preserve=tuple(dict.fromkeys(preserve)),
        transformations=tuple(transforms),
        constraints={"allow_chromatic": "chromatic" in low and "no chromatic" not in low},
        seed=seed,
    )
    _validate_plan_invariants(plan)
    return plan


# ---------------------------------------------------------------------------
# 2. Motif Fusion Engine
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class MotifFusionResult:
    notes: Tuple[UMRNote, ...]
    source_provenance: Tuple[Dict[str, Any], ...]
    fusion_hash: str


def fuse_motifs(
    motif_a: Sequence[UMRNote],
    motif_b: Sequence[UMRNote],
    *,
    root_pc: int = 2,  # D
    scale: Sequence[int] = SCALES["natural_minor"],
    blend: float = 0.5,
    seed: int = 89123,
) -> MotifFusionResult:
    """Deterministically fuse two UMR motifs using interval contours and SplitMix64."""
    if not motif_a or not motif_b:
        raise ValueError("both motifs must be non-empty")
    if not (0.0 <= blend <= 1.0):
        raise ValueError(f"blend must be in [0, 1], got {blend}")

    rng = SplitMix64(subseed(seed, "motif_fusion", 0))
    anchor_pitch = motif_a[0].pitch.midi
    intervals_a = [n.pitch.midi - motif_a[0].pitch.midi for n in motif_a]
    intervals_b = [n.pitch.midi - motif_b[0].pitch.midi for n in motif_b]

    length = max(len(motif_a), len(motif_b))
    fused: List[UMRNote] = []
    prov: List[Dict[str, Any]] = []
    cursor = Fraction(0, 1)

    for i in range(length):
        na = motif_a[i % len(motif_a)]
        nb = motif_b[i % len(motif_b)]
        ia = intervals_a[i % len(intervals_a)]
        ib = intervals_b[i % len(intervals_b)]

        pick_b = rng.random() < blend
        chosen_interval = ib if pick_b else ia
        raw_midi = max(24, min(108, anchor_pitch + chosen_interval))
        snapped = snap_to_scale(raw_midi, root_pc, scale, low=24, high=108)
        dur = nb.duration if pick_b else na.duration
        vel = int(round((1.0 - blend) * na.velocity + blend * nb.velocity))
        vel = max(1, min(127, vel))

        eid = f"fused_m_{i:04d}"
        fused.append(
            UMRNote(
                event_id=eid,
                start=cursor,
                duration=dur,
                pitch=Pitch(midi=snapped, cents=0),
                velocity=vel,
                articulation=nb.articulation if pick_b else na.articulation,
                voice=na.voice,
                instrument=na.instrument,
            )
        )
        prov.append({
            "event_id": eid,
            "source_ids": [na.event_id, nb.event_id],
            "dominant_source": "B" if pick_b else "A",
            "snapped_to_scale": snapped != raw_midi,
        })
        cursor += dur

    payload = {
        "notes": [n.to_dict() for n in fused],
        "provenance": prov,
        "seed": seed,
        "blend": blend,
        "rng_algorithm": RNG_ALGORITHM,
    }
    fhash = hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()
    return MotifFusionResult(notes=tuple(fused), source_provenance=tuple(prov), fusion_hash=fhash)


# ---------------------------------------------------------------------------
# 3. Harmonic Fusion Engine
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class HarmonicFusionResult:
    progression: Tuple[str, ...]
    max_root_leap_semitones: int
    fusion_hash: str


def _chord_root_pc(name: str) -> int:
    if name in D_MINOR_CHORDS:
        return int(D_MINOR_CHORDS[name]["root_pc"])
    base = name.rstrip("m7dimaug")
    if base in NOTE_TO_PC:
        return NOTE_TO_PC[base]
    raise ValueError(f"unknown chord symbol: {name!r}")


def fuse_harmony(
    prog_a: Sequence[str],
    prog_b: Sequence[str],
    *,
    mode: str = "interleave",
    max_leap: int = 7,
    seed: int = 89123,
) -> HarmonicFusionResult:
    """Deterministically fuse two chord progressions with voice-leading leap auditing."""
    if not prog_a or not prog_b:
        raise ValueError("both harmonic progressions must be non-empty")
    if mode not in ("interleave", "substitute", "cadential_blend"):
        raise ValueError(f"unsupported harmonic fusion mode: {mode!r}")

    rng = SplitMix64(subseed(seed, "harmonic_fusion", 0))
    n = max(len(prog_a), len(prog_b))
    out: List[str] = []
    for i in range(n):
        ca = prog_a[i % len(prog_a)]
        cb = prog_b[i % len(prog_b)]
        _chord_root_pc(ca)
        _chord_root_pc(cb)
        if mode == "interleave":
            out.append(ca if i % 2 == 0 else cb)
        elif mode == "cadential_blend":
            out.append(cb if i == n - 1 else ca)
        else:
            out.append(cb if rng.random() < 0.5 else ca)

    worst_leap = 0
    for i in range(1, len(out)):
        r1 = _chord_root_pc(out[i - 1])
        r2 = _chord_root_pc(out[i])
        dist = min((r2 - r1) % 12, (r1 - r2) % 12)
        if dist > worst_leap:
            worst_leap = dist

    if worst_leap > max_leap:
        raise IntentConflictError(f"voice-leading constraint violated: max root leap {worst_leap} > {max_leap}")

    raw = json.dumps({"progression": out, "mode": mode, "seed": seed}, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return HarmonicFusionResult(
        progression=tuple(out),
        max_root_leap_semitones=worst_leap,
        fusion_hash=hashlib.sha256(raw).hexdigest(),
    )


# ---------------------------------------------------------------------------
# 4. Rhythmic Fusion Engine
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class RhythmicFusionResult:
    pattern: Tuple[int, ...]
    period: int
    density: float
    fusion_hash: str


def fuse_rhythms(
    pat_a: Sequence[int],
    pat_b: Sequence[int],
    *,
    mode: str = "union",
    rotation: int = 0,
) -> RhythmicFusionResult:
    """Fuse two rhythmic patterns over lcm(len(a), len(b)) preserving rational meter."""
    if not pat_a or not pat_b:
        raise ValueError("both rhythm patterns must be non-empty")
    if mode not in ("union", "xor", "intersection"):
        raise ValueError(f"unsupported rhythm fusion mode: {mode!r}")

    period = math.lcm(len(pat_a), len(pat_b))
    combined: List[int] = []
    for i in range(period):
        a = 1 if pat_a[i % len(pat_a)] else 0
        b = 1 if pat_b[i % len(pat_b)] else 0
        if mode == "union":
            combined.append(1 if (a or b) else 0)
        elif mode == "xor":
            combined.append(1 if (a ^ b) else 0)
        else:
            combined.append(1 if (a and b) else 0)

    rot = rotation % period
    if rot:
        combined = combined[-rot:] + combined[:-rot]

    density = round(sum(combined) / period, 4)
    raw = json.dumps({"pattern": combined, "mode": mode, "rotation": rotation}, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return RhythmicFusionResult(
        pattern=tuple(combined),
        period=period,
        density=density,
        fusion_hash=hashlib.sha256(raw).hexdigest(),
    )


# ---------------------------------------------------------------------------
# 5. Non-Destructive UMR Editor (Versioning, Undo & Deterministic Replay)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class EditRecord:
    edit_id: str
    plan_hash: str
    before_hash: str
    after_hash: str
    affected_event_ids: Tuple[str, ...]
    preserved_invariants: Tuple[str, ...]


class UMREditor:
    """Non-destructive editor over MusicalProject with undo and deterministic replay."""

    def __init__(self, initial_project: MusicalProject) -> None:
        self._stack: List[MusicalProject] = [self._clone(initial_project)]
        self._plans: List[ExecutionPlan] = []
        self._records: List[EditRecord] = []

    @staticmethod
    def _clone(proj: MusicalProject) -> MusicalProject:
        return MusicalProject(
            project_id=proj.project_id,
            tempo_bpm=proj.tempo_bpm,
            meter=proj.meter,
            key_root=proj.key_root,
            scale_name=proj.scale_name,
            notes=list(proj.notes),
            owner_scope=proj.owner_scope,
            provenance=dict(proj.provenance),
        )

    @property
    def current(self) -> MusicalProject:
        return self._clone(self._stack[-1])

    @property
    def history(self) -> Tuple[EditRecord, ...]:
        return tuple(self._records)

    def apply_plan(self, plan: ExecutionPlan) -> Tuple[MusicalProject, EditRecord]:
        _validate_plan_invariants(plan)
        before_proj = self._stack[-1]
        before_hash = before_proj.canonical_hash()
        root_pc = NOTE_TO_PC.get(before_proj.key_root, 2)
        scale = SCALES.get(before_proj.scale_name, SCALES["natural_minor"])
        allow_chromatic = bool(plan.constraints.get("allow_chromatic", False))

        new_notes: List[UMRNote] = []
        affected: List[str] = []

        for note in before_proj.notes:
            if not plan.region.contains(note):
                new_notes.append(note)
                continue

            cur = note
            dropped = False
            for tr in plan.transformations:
                if cur.voice not in tr.target_voices:
                    continue
                if tr.op_type == "delete_voice":
                    dropped = True
                    affected.append(cur.event_id)
                    break
                if tr.op_type == "transpose":
                    semi = int(tr.params.get("semitones", 0))
                    raw_p = max(0, min(127, cur.pitch.midi + semi))
                    final_p = raw_p if allow_chromatic else snap_to_scale(raw_p, root_pc, scale)
                    cur = UMRNote(
                        event_id=cur.event_id,
                        start=cur.start,
                        duration=cur.duration,
                        pitch=Pitch(midi=final_p, cents=cur.pitch.cents),
                        velocity=cur.velocity,
                        articulation=cur.articulation,
                        voice=cur.voice,
                        instrument=cur.instrument,
                    )
                    affected.append(cur.event_id)
                elif tr.op_type == "velocity_scale":
                    factor = float(tr.params.get("factor", 1.0))
                    new_vel = max(1, min(127, int(round(cur.velocity * factor))))
                    cur = UMRNote(
                        event_id=cur.event_id,
                        start=cur.start,
                        duration=cur.duration,
                        pitch=cur.pitch,
                        velocity=new_vel,
                        articulation=cur.articulation,
                        voice=cur.voice,
                        instrument=cur.instrument,
                    )
                    affected.append(cur.event_id)
                elif tr.op_type == "half_time":
                    scale_f = int(tr.params.get("scale", 2))
                    cur = UMRNote(
                        event_id=cur.event_id,
                        start=cur.start * scale_f,
                        duration=cur.duration * scale_f,
                        pitch=cur.pitch,
                        velocity=cur.velocity,
                        articulation=cur.articulation,
                        voice=cur.voice,
                        instrument=cur.instrument,
                    )
                    affected.append(cur.event_id)

            if not dropped:
                new_notes.append(cur)

        updated = MusicalProject(
            project_id=before_proj.project_id,
            tempo_bpm=before_proj.tempo_bpm,
            meter=before_proj.meter,
            key_root=before_proj.key_root,
            scale_name=before_proj.scale_name,
            notes=new_notes,
            owner_scope=before_proj.owner_scope,
            provenance={
                **before_proj.provenance,
                "parent_hash": before_hash,
                "last_plan_hash": plan.canonical_hash(),
                "stage3_version": STAGE3_VERSION,
            },
        )
        after_hash = updated.canonical_hash()
        rec = EditRecord(
            edit_id=f"edit_{len(self._records) + 1:04d}",
            plan_hash=plan.canonical_hash(),
            before_hash=before_hash,
            after_hash=after_hash,
            affected_event_ids=tuple(dict.fromkeys(affected)),
            preserved_invariants=plan.preserve,
        )
        self._stack.append(updated)
        self._plans.append(plan)
        self._records.append(rec)
        return self.current, rec

    def undo(self) -> MusicalProject:
        if len(self._stack) <= 1:
            raise IndexError("nothing to undo")
        self._stack.pop()
        self._plans.pop()
        self._records.pop()
        return self.current

    @staticmethod
    def replay(initial_project: MusicalProject, plans: Sequence[ExecutionPlan]) -> MusicalProject:
        ed = UMREditor(initial_project)
        for p in plans:
            ed.apply_plan(p)
        return ed.current
