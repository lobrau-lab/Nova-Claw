#!/usr/bin/env python3
"""
Deterministic Mathematical Music Composition Engine (v0.1.0)
------------------------------------------------------------
Every mathematical expression has an explicit musical coordinate mapping,
valid units, domain/range bounds, and reproducible provenance:

- Pitch: 12-TET MIDI note numbers, f(m) = 440 * 2^((m - 69) / 12) Hz
- Scale: Explicit semitone offset sets (e.g., D minor = {0, 2, 3, 5, 7, 8, 10})
- Rhythm: Bjorklund Euclidean E(k, n) with explicit rotation + lcm(n1, n2) polyrhythms
- Harmony: Validated chord-transition probability matrix (design weights)
- Motif: Diatonic scale-degree vectors with transpose/invert/retrograde/augment/diminish
- Arrangement: Explicit sections with density gates and metric velocity accent curves
- Assembler: Within-track polyphony/range/scale enforcement + cross-track bass-kick
  locking and harmonic minor-2nd clash resolution
- Reproducibility: Per-generator SHA-256 RNG substreams + pure-Python SMF Type 1 (.mid) export
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import struct
from dataclasses import asdict, dataclass, field
from fractions import Fraction
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

ENGINE_VERSION = "0.2.0"
RNG_ALGORITHM = "splitmix64"
MASK64 = (1 << 64) - 1
PPQN = 480  # Ticks per quarter note (standard DAW resolution)

# ---------------------------------------------------------------------------
# 1. Pitch & Scale Mathematics
# ---------------------------------------------------------------------------

SCALES: Dict[str, Tuple[int, ...]] = {
    "natural_minor": (0, 2, 3, 5, 7, 8, 10),
    "harmonic_minor": (0, 2, 3, 5, 7, 8, 11),
    "phrygian": (0, 1, 3, 5, 7, 8, 10),
    "dorian": (0, 2, 3, 5, 7, 9, 10),
    "major": (0, 2, 4, 5, 7, 9, 11),
}

# Root pitch classes (0=C .. 11=B)
NOTE_TO_PC: Dict[str, int] = {
    "C": 0, "C#": 1, "Db": 1, "D": 2, "D#": 3, "Eb": 3, "E": 4,
    "F": 5, "F#": 6, "Gb": 6, "G": 7, "G#": 8, "Ab": 8, "A": 9,
    "A#": 10, "Bb": 10, "B": 11,
}

# Standard D minor chord dictionary (root pitch-class + intervals in semitones)
D_MINOR_CHORDS: Dict[str, Dict[str, Any]] = {
    "Dm": {"degree": "i", "function": "tonic", "root_pc": 2, "intervals": (0, 3, 7)},
    "F":  {"degree": "III", "function": "relative_major", "root_pc": 5, "intervals": (0, 4, 7)},
    "Gm": {"degree": "iv", "function": "subdominant", "root_pc": 7, "intervals": (0, 3, 7)},
    "Am": {"degree": "v", "function": "minor_dominant", "root_pc": 9, "intervals": (0, 3, 7)},
    "A":  {"degree": "V", "function": "harmonic_dominant", "root_pc": 9, "intervals": (0, 4, 7)},
    "Bb": {"degree": "VI", "function": "submediant", "root_pc": 10, "intervals": (0, 4, 7)},
    "C":  {"degree": "VII", "function": "subtonic", "root_pc": 0, "intervals": (0, 4, 7)},
}

GM_DRUM_NOTES: Dict[str, int] = {
    "kick": 36,
    "snare": 38,
    "hihat": 42,
    "open_hat": 46,
    "crash": 49,
}


def midi_to_hz(midi_note: int) -> float:
    """Convert 12-TET MIDI note number [0, 127] to frequency in Hz."""
    if not isinstance(midi_note, int) or not (0 <= midi_note <= 127):
        raise ValueError(f"MIDI note must be int in [0, 127], got {midi_note!r}")
    return 440.0 * (2.0 ** ((midi_note - 69) / 12.0))


def degree_to_midi(
    root_midi: int,
    scale: Sequence[int],
    degree: int,
    octave_offset: int = 0,
    alteration: int = 0,
) -> int:
    """Map a diatonic scale degree (can be negative or >= len(scale)) to a MIDI note."""
    if not scale:
        raise ValueError("scale must be non-empty")
    n = len(scale)
    extra_octaves, deg_idx = divmod(degree, n)
    midi = root_midi + scale[deg_idx] + 12 * (octave_offset + extra_octaves) + alteration
    return max(0, min(127, int(midi)))


def is_in_scale(midi_note: int, root_pc: int, scale: Sequence[int]) -> bool:
    """Return True if midi_note's pitch class belongs to root_pc + scale (mod 12)."""
    allowed = {(root_pc + s) % 12 for s in scale}
    return (midi_note % 12) in allowed


def snap_to_scale(midi_note: int, root_pc: int, scale: Sequence[int], low: int = 0, high: int = 127) -> int:
    """Snap a MIDI note to the nearest pitch within [low, high] belonging to the scale."""
    clamped = max(low, min(high, int(midi_note)))
    if is_in_scale(clamped, root_pc, scale):
        return clamped
    for delta in range(1, 12):
        up = clamped + delta
        down = clamped - delta
        if up <= high and is_in_scale(up, root_pc, scale):
            return up
        if down >= low and is_in_scale(down, root_pc, scale):
            return down
    return clamped


# ---------------------------------------------------------------------------
# 2. Cross-Language SplitMix64 PRNG & Domain-Separated Substreams (UAI_SPEC §6)
# ---------------------------------------------------------------------------

class SplitMix64:
    """Bit-exact cross-language SplitMix64 PRNG (period 2^64, uint64 wrapping)."""

    def __init__(self, seed: int) -> None:
        self.state: int = int(seed) & MASK64

    def next_u64(self) -> int:
        self.state = (self.state + 0x9E3779B97F4A7C15) & MASK64
        z = self.state
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & MASK64
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & MASK64
        return (z ^ (z >> 31)) & MASK64

    def random(self) -> float:
        return (self.next_u64() >> 11) * (2.0 ** -53)

    def uniform(self, a: float, b: float) -> float:
        return a + (b - a) * self.random()

    def randbelow(self, n: int) -> int:
        if n <= 0:
            raise ValueError(f"n must be > 0, got {n}")
        limit = (1 << 64) - ((1 << 64) % n)
        for _ in range(64):
            x = self.next_u64()
            if x < limit:
                return x % n
        return self.next_u64() % n

    def randint(self, a: int, b: int) -> int:
        if b < a:
            raise ValueError(f"empty range [{a}, {b}]")
        return a + self.randbelow(b - a + 1)

    def choice(self, seq: Sequence[Any]) -> Any:
        if not seq:
            raise IndexError("cannot choose from an empty sequence")
        return seq[self.randbelow(len(seq))]


def subseed(master: int, domain: str, index: int = 0) -> int:
    """UAI_SPEC §6 canonical subseed: u64_le(SHA256(canonical_json([u64(master), domain, index]))[:8])."""
    canonical = json.dumps([int(master) & MASK64, str(domain), int(index)], separators=(",", ":")).encode("utf-8")
    return int.from_bytes(hashlib.sha256(canonical).digest()[:8], "little")


def substream_rng(seed: int, generator_name: str, section_index: int = 0) -> SplitMix64:
    """Deterministic, cross-language SplitMix64 substream keyed by (seed, domain, section_index)."""
    return SplitMix64(subseed(seed, generator_name, section_index))


# ---------------------------------------------------------------------------
# 2b. Stage 1 Unified Musical Representation (UMR — Exact Rational Time)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Pitch:
    midi: int
    cents: int = 0

    def __post_init__(self) -> None:
        if not (0 <= self.midi <= 127):
            raise ValueError(f"MIDI pitch out of range [0, 127]: {self.midi}")
        if not (-100 <= self.cents <= 100):
            raise ValueError(f"cents out of range [-100, 100]: {self.cents}")

    @property
    def hz(self) -> float:
        return 440.0 * (2.0 ** ((self.midi - 69 + self.cents / 100.0) / 12.0))


@dataclass(frozen=True)
class UMRNote:
    event_id: str
    start: Fraction
    duration: Fraction
    pitch: Pitch
    velocity: int
    articulation: str = "normal"
    voice: str = "lead"
    instrument: str = "synth"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "event_id": self.event_id,
            "start": [self.start.numerator, self.start.denominator],
            "duration": [self.duration.numerator, self.duration.denominator],
            "pitch": {"midi": self.pitch.midi, "cents": self.pitch.cents},
            "velocity": self.velocity,
            "articulation": self.articulation,
            "voice": self.voice,
            "instrument": self.instrument,
        }


@dataclass
class MusicalProject:
    project_id: str
    tempo_bpm: int
    meter: Tuple[int, int]
    key_root: str
    scale_name: str
    notes: List[UMRNote]
    owner_scope: str = "local:tk:music"
    provenance: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "project_id": self.project_id,
            "owner_scope": self.owner_scope,
            "tempo_bpm": self.tempo_bpm,
            "meter": list(self.meter),
            "key_root": self.key_root,
            "scale_name": self.scale_name,
            "provenance": self.provenance,
            "notes": [n.to_dict() for n in self.notes],
        }

    def canonical_hash(self) -> str:
        raw = json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(raw).hexdigest()


def to_umr_project(
    cfg: "CompositionConfig",
    events: Sequence["NoteEvent"],
    project_id: str = "project_001",
) -> MusicalProject:
    """Convert assembled tick-based NoteEvents into a drift-free rational-time UMR MusicalProject."""
    umr_notes: List[UMRNote] = []
    for idx, ev in enumerate(events):
        umr_notes.append(
            UMRNote(
                event_id=f"note_{idx:05d}",
                start=Fraction(ev.start_tick, PPQN),
                duration=Fraction(ev.duration_ticks, PPQN),
                pitch=Pitch(midi=ev.pitch, cents=0),
                velocity=ev.velocity,
                articulation="staccato" if ev.duration_ticks <= PPQN // 4 else "normal",
                voice=ev.track.lower(),
                instrument=ev.track.lower(),
            )
        )
    return MusicalProject(
        project_id=project_id,
        tempo_bpm=cfg.tempo,
        meter=cfg.meter,
        key_root=cfg.root_note,
        scale_name=cfg.scale_name,
        notes=umr_notes,
        owner_scope="local:tk:music",
        provenance={
            "engine_version": ENGINE_VERSION,
            "rng_algorithm": RNG_ALGORITHM,
            "seed": cfg.seed,
            "ppqn": PPQN,
        },
    )


# ---------------------------------------------------------------------------
# 3. Rhythm Mathematics (Bjorklund Euclidean + Polyrhythm LCM)
# ---------------------------------------------------------------------------

def bjorklund(k: int, n: int, rotation: int = 0) -> List[int]:
    """Compute Euclidean rhythm E(k, n) via Bjorklund's algorithm with explicit rotation.

    Returns a list of length n containing exactly k ones (onsets) and (n - k) zeros.
    """
    if n <= 0:
        raise ValueError(f"n must be > 0, got {n}")
    if k < 0 or k > n:
        raise ValueError(f"k must satisfy 0 <= k <= n, got k={k}, n={n}")
    if k == 0:
        return [0] * n
    if k == n:
        return [1] * n

    groups: List[List[int]] = [[1] for _ in range(k)] + [[0] for _ in range(n - k)]
    remainder_count = n - k
    count = k

    while remainder_count > 1:
        pair_count = min(count, remainder_count)
        new_groups: List[List[int]] = []
        for i in range(pair_count):
            new_groups.append(groups[i] + groups[len(groups) - 1 - i])
        leftover_start = pair_count
        leftover_end = len(groups) - pair_count
        leftovers = groups[leftover_start:leftover_end]
        groups = new_groups + leftovers
        count = pair_count
        remainder_count = len(leftovers)
        if remainder_count == 0:
            break

    pattern = [bit for grp in groups for bit in grp]
    rot = rotation % n
    if rot:
        pattern = pattern[-rot:] + pattern[:-rot]
    return pattern


def polyrhythm_period(n1: int, n2: int) -> int:
    """Combined cycle length of two rhythmic periods n1 and n2."""
    if n1 <= 0 or n2 <= 0:
        raise ValueError("Polyrhythm periods must be positive integers")
    return math.lcm(n1, n2)


# ---------------------------------------------------------------------------
# 4. Motif Transformations (Diatonic Scale Degrees)
# ---------------------------------------------------------------------------

# Each motif element is (diatonic_degree, duration_in_16th_steps)
Motif = List[Tuple[int, int]]


def motif_transpose(motif: Motif, steps: int) -> Motif:
    return [(deg + steps, dur) for deg, dur in motif]


def motif_invert(motif: Motif, axis: Optional[int] = None) -> Motif:
    if not motif:
        return []
    pivot = motif[0][0] if axis is None else axis
    return [(pivot - (deg - pivot), dur) for deg, dur in motif]


def motif_retrograde(motif: Motif) -> Motif:
    return list(reversed(motif))


def motif_augment(motif: Motif, factor: int = 2) -> Motif:
    return [(deg, max(1, int(dur * factor))) for deg, dur in motif]


def motif_diminish(motif: Motif, divisor: int = 2) -> Motif:
    return [(deg, max(1, int(round(dur / divisor)))) for deg, dur in motif]


def motif_expand_intervals(motif: Motif, factor: int = 2) -> Motif:
    if not motif:
        return []
    base = motif[0][0]
    return [(base + int(round((deg - base) * factor)), dur) for deg, dur in motif]


# ---------------------------------------------------------------------------
# 5. Configuration & Candidate Event Data Models
# ---------------------------------------------------------------------------

@dataclass
class NoteEvent:
    track: str
    channel: int
    pitch: int
    start_tick: int
    duration_ticks: int
    velocity: int
    section: str = ""
    source: str = ""

    @property
    def end_tick(self) -> int:
        return self.start_tick + self.duration_ticks


@dataclass
class SectionSpec:
    name: str
    bars: int
    density: float
    motif_transform: str = "identity"  # identity | transpose | invert | retrograde | augment


@dataclass
class CompositionConfig:
    engine_version: str = ENGINE_VERSION
    seed: int = 89123
    tempo: int = 140
    root_note: str = "D"
    scale_name: str = "natural_minor"
    scale: Tuple[int, ...] = (0, 2, 3, 5, 7, 8, 10)
    meter: Tuple[int, int] = (4, 4)
    swing_ticks: int = 0
    variation: float = 0.25
    rhythm: Dict[str, Dict[str, Any]] = field(default_factory=lambda: {
        "kick":  {"algorithm": "euclidean", "k": 3, "n": 8,  "rotation": 0},
        "snare": {"algorithm": "euclidean", "k": 2, "n": 8,  "rotation": 2},
        "hihat": {"algorithm": "euclidean", "k": 7, "n": 16, "rotation": 0},
    })
    harmony_transitions: Dict[str, Dict[str, float]] = field(default_factory=lambda: {
        "Dm": {"Bb": 0.30, "C": 0.25, "Gm": 0.25, "F": 0.20},
        "Bb": {"C": 0.35, "Gm": 0.30, "Dm": 0.20, "A": 0.15},
        "C":  {"Dm": 0.45, "F": 0.25, "Am": 0.15, "Bb": 0.15},
        "Gm": {"A": 0.35, "C": 0.25, "Dm": 0.25, "Bb": 0.15},
        "F":  {"C": 0.35, "Gm": 0.30, "Bb": 0.20, "Dm": 0.15},
        "Am": {"Dm": 0.45, "Bb": 0.30, "Gm": 0.25},
        "A":  {"Dm": 0.70, "Bb": 0.30},
    })
    motif: List[Tuple[int, int]] = field(default_factory=lambda: [
        (0, 2), (2, 2), (4, 4), (3, 2), (6, 2), (4, 4),
    ])
    sections: List[SectionSpec] = field(default_factory=lambda: [
        SectionSpec("Intro",     4, 0.25, "identity"),
        SectionSpec("Verse 1",   8, 0.50, "identity"),
        SectionSpec("Chorus",    8, 0.90, "transpose"),
        SectionSpec("Verse 2",   8, 0.60, "invert"),
        SectionSpec("Breakdown", 4, 1.00, "retrograde"),
        SectionSpec("Outro",     4, 0.25, "augment"),
    ])
    track_ranges: Dict[str, Tuple[int, int]] = field(default_factory=lambda: {
        "Bass":    (36, 55),
        "Harmony": (48, 72),
        "Lead":    (60, 86),
    })
    track_polyphony: Dict[str, int] = field(default_factory=lambda: {
        "Drums":   4,
        "Bass":    1,
        "Harmony": 3,
        "Lead":    1,
    })

    def validate(self) -> None:
        if not (20 <= self.tempo <= 300):
            raise ValueError(f"tempo must be in [20, 300], got {self.tempo}")
        if self.root_note not in NOTE_TO_PC:
            raise ValueError(f"unknown root_note: {self.root_note}")
        if not (0.0 <= self.variation <= 1.0):
            raise ValueError(f"variation must be in [0.0, 1.0], got {self.variation}")
        if self.meter[0] <= 0 or self.meter[1] not in (2, 4, 8, 16):
            raise ValueError(f"invalid meter: {self.meter}")
        for chord, targets in self.harmony_transitions.items():
            if chord not in D_MINOR_CHORDS:
                raise ValueError(f"unknown source chord: {chord}")
            total = sum(targets.values())
            if abs(total - 1.0) > 1e-6:
                raise ValueError(f"transition weights for {chord} must sum to 1.0, got {total}")
            for tgt, w in targets.items():
                if tgt not in D_MINOR_CHORDS:
                    raise ValueError(f"unknown target chord: {tgt}")
                if w < 0.0:
                    raise ValueError(f"negative transition weight for {chord}->{tgt}")
        for sec in self.sections:
            if sec.bars <= 0 or not (0.0 <= sec.density <= 1.0):
                raise ValueError(f"invalid section spec: {sec}")

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def config_sha256(self) -> str:
        raw = json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(raw).hexdigest()


# ---------------------------------------------------------------------------
# 6. Generators (Candidate Event Emitters)
# ---------------------------------------------------------------------------

def _metric_accent(step_in_bar: int, steps_per_bar: int) -> int:
    """Return velocity accent delta based on metric position within the bar."""
    if step_in_bar == 0:
        return 14
    if steps_per_bar >= 8 and step_in_bar == steps_per_bar // 2:
        return 8
    if step_in_bar % 4 == 0:
        return 4
    if step_in_bar % 2 == 0:
        return -4
    return -10


def _weighted_choice(rng: random.Random, weights: Dict[str, float], variation: float) -> str:
    items = sorted(weights.items(), key=lambda kv: (-kv[1], kv[0]))
    if variation <= 0.0:
        return items[0][0]
    r = rng.random()
    acc = 0.0
    for key, w in items:
        acc += w
        if r <= acc:
            return key
    return items[-1][0]


def generate_chord_progression(cfg: CompositionConfig) -> List[Tuple[str, str]]:
    """Return one (section_name, chord_name) entry per bar across the whole composition."""
    progression: List[Tuple[str, str]] = []
    current = "Dm"
    for sec_idx, sec in enumerate(cfg.sections):
        rng = substream_rng(cfg.seed, "harmony", sec_idx)
        for bar in range(sec.bars):
            if bar == 0 and sec_idx == 0:
                current = "Dm"
            else:
                transitions = cfg.harmony_transitions.get(current, {"Dm": 1.0})
                current = _weighted_choice(rng, transitions, cfg.variation)
            progression.append((sec.name, current))
    return progression


def generate_drums(cfg: CompositionConfig) -> Tuple[List[NoteEvent], set[int]]:
    """Generate candidate drum events and return (events, kick_start_ticks)."""
    events: List[NoteEvent] = []
    kick_ticks: set[int] = set()
    beats_per_bar = cfg.meter[0] * (4 / cfg.meter[1])
    bar_ticks = int(round(beats_per_bar * PPQN))
    step16_ticks = PPQN // 4
    steps_per_bar = max(1, bar_ticks // step16_ticks)

    patterns: Dict[str, List[int]] = {}
    for voice, spec in cfg.rhythm.items():
        patterns[voice] = bjorklund(int(spec["k"]), int(spec["n"]), int(spec.get("rotation", 0)))

    bar_offset = 0
    for sec_idx, sec in enumerate(cfg.sections):
        rng = substream_rng(cfg.seed, "drums", sec_idx)
        for _bar in range(sec.bars):
            bar_start = bar_offset * bar_ticks
            for voice, pat in patterns.items():
                if voice == "hihat" and sec.density < 0.30:
                    continue
                if voice == "snare" and sec.density < 0.25:
                    continue
                n = len(pat)
                voice_step_ticks = bar_ticks // n
                midi_pitch = GM_DRUM_NOTES.get(voice, 36)
                for idx, hit in enumerate(pat):
                    if not hit:
                        continue
                    # Density gate for non-downbeat hits
                    if idx != 0 and rng.random() > min(1.0, sec.density + 0.35):
                        continue
                    swing = cfg.swing_ticks if (idx % 2 == 1 and n >= 16) else 0
                    start = bar_start + idx * voice_step_ticks + swing
                    accent = _metric_accent(int((idx * steps_per_bar) // n), steps_per_bar)
                    base_vel = {"kick": 106, "snare": 98, "hihat": 74}.get(voice, 85)
                    vel = max(35, min(127, base_vel + accent + rng.randint(-4, 4)))
                    events.append(NoteEvent(
                        track="Drums",
                        channel=9,
                        pitch=midi_pitch,
                        start_tick=start,
                        duration_ticks=max(60, voice_step_ticks // 2),
                        velocity=vel,
                        section=sec.name,
                        source=f"euclidean:{voice}",
                    ))
                    if voice == "kick":
                        kick_ticks.add(start)
            bar_offset += 1
    return events, kick_ticks


def generate_harmony_and_bass(
    cfg: CompositionConfig,
    progression: List[Tuple[str, str]],
    kick_ticks: set[int],
) -> Tuple[List[NoteEvent], List[NoteEvent]]:
    """Generate candidate Harmony pads/chords and Kick-locked Bass events."""
    harmony_events: List[NoteEvent] = []
    bass_events: List[NoteEvent] = []
    beats_per_bar = cfg.meter[0] * (4 / cfg.meter[1])
    bar_ticks = int(round(beats_per_bar * PPQN))
    step8_ticks = PPQN // 2

    bar_idx = 0
    for sec_idx, sec in enumerate(cfg.sections):
        rng_h = substream_rng(cfg.seed, "harmony_voicing", sec_idx)
        rng_b = substream_rng(cfg.seed, "bass", sec_idx)
        for _bar in range(sec.bars):
            _, chord_name = progression[bar_idx]
            chord_def = D_MINOR_CHORDS[chord_name]
            root_pc = chord_def["root_pc"]
            bar_start = bar_idx * bar_ticks

            # Harmony chord tones around octave 3-4 (MIDI 48..72)
            base_chord_root = 48 + root_pc
            vel_h = max(40, min(115, int(62 + sec.density * 32) + rng_h.randint(-4, 4)))
            for interval in chord_def["intervals"]:
                harmony_events.append(NoteEvent(
                    track="Harmony",
                    channel=1,
                    pitch=base_chord_root + interval,
                    start_tick=bar_start,
                    duration_ticks=bar_ticks - 30,
                    velocity=vel_h,
                    section=sec.name,
                    source=f"chord:{chord_name}",
                ))

            # Bass: root around octave 2 (MIDI 36..55), locking to kick onsets in this bar
            bass_pitch = 36 + root_pc
            bar_kicks = sorted(t for t in kick_ticks if bar_start <= t < bar_start + bar_ticks)
            if not bar_kicks:
                bar_kicks = [bar_start]
            for i, onset in enumerate(bar_kicks):
                next_onset = bar_kicks[i + 1] if i + 1 < len(bar_kicks) else (bar_start + bar_ticks)
                dur = max(step8_ticks // 2, min(next_onset - onset - 20, PPQN * 2))
                vel_b = max(55, min(124, int(82 + sec.density * 28) + rng_b.randint(-3, 3)))
                bass_events.append(NoteEvent(
                    track="Bass",
                    channel=0,
                    pitch=bass_pitch,
                    start_tick=onset,
                    duration_ticks=dur,
                    velocity=vel_b,
                    section=sec.name,
                    source=f"bass_lock:{chord_name}",
                ))
            bar_idx += 1

    return harmony_events, bass_events


def generate_lead(cfg: CompositionConfig) -> List[NoteEvent]:
    """Generate candidate Lead melody events from diatonic motif transformations."""
    events: List[NoteEvent] = []
    root_pc = NOTE_TO_PC[cfg.root_note]
    root_midi = 60 + root_pc  # Middle register (D4 = 62)
    beats_per_bar = cfg.meter[0] * (4 / cfg.meter[1])
    bar_ticks = int(round(beats_per_bar * PPQN))
    step16_ticks = PPQN // 4

    bar_offset = 0
    for sec_idx, sec in enumerate(cfg.sections):
        rng = substream_rng(cfg.seed, "lead", sec_idx)
        sec_start = bar_offset * bar_ticks
        sec_end = (bar_offset + sec.bars) * bar_ticks
        bar_offset += sec.bars

        if sec.density < 0.35:
            continue

        motif = list(cfg.motif)
        if sec.motif_transform == "transpose":
            motif = motif_transpose(motif, 2)
        elif sec.motif_transform == "invert":
            motif = motif_invert(motif)
        elif sec.motif_transform == "retrograde":
            motif = motif_retrograde(motif)
        elif sec.motif_transform == "augment":
            motif = motif_augment(motif, 2)
        elif sec.motif_transform == "diminish":
            motif = motif_diminish(motif, 2)

        cursor = sec_start
        idx = 0
        while cursor < sec_end:
            deg, dur_steps = motif[idx % len(motif)]
            idx += 1
            dur_ticks = max(step16_ticks, dur_steps * step16_ticks)
            if cursor + dur_ticks > sec_end:
                dur_ticks = sec_end - cursor
            if dur_ticks <= 0:
                break

            # Density gate for motif notes
            if rng.random() <= min(1.0, sec.density + 0.15):
                # Optional small diatonic variation
                deg_var = deg + (rng.choice([-1, 0, 1]) if rng.random() < cfg.variation * 0.4 else 0)
                pitch = degree_to_midi(root_midi, cfg.scale, deg_var)
                vel = max(50, min(122, int(74 + sec.density * 30) + rng.randint(-6, 6)))
                events.append(NoteEvent(
                    track="Lead",
                    channel=2,
                    pitch=pitch,
                    start_tick=cursor,
                    duration_ticks=max(60, dur_ticks - 20),
                    velocity=vel,
                    section=sec.name,
                    source=f"motif:{sec.motif_transform}",
                ))
            cursor += dur_ticks
    return events


# ---------------------------------------------------------------------------
# 7. Composition Assembler (Constraint & Clash Resolution)
# ---------------------------------------------------------------------------

def assemble_composition(
    cfg: CompositionConfig,
    candidates: List[NoteEvent],
) -> List[NoteEvent]:
    """Resolve within-track and cross-track constraints deterministically.

    - Within-track: range clamping, scale membership (tonal tracks), polyphony cap,
      and overlap truncation for monophonic voices.
    - Cross-track: Kick and Bass intentionally coexist on downbeats; Lead notes that
      form a harsh minor-2nd (1 semitone) clash with active Harmony chord tones are
      nudged to the nearest consonant scale degree.
    """
    root_pc = NOTE_TO_PC[cfg.root_note]
    by_track: Dict[str, List[NoteEvent]] = {}
    for ev in candidates:
        by_track.setdefault(ev.track, []).append(ev)

    assembled_by_track: Dict[str, List[NoteEvent]] = {}

    for track, evs in by_track.items():
        evs_sorted = sorted(evs, key=lambda e: (e.start_tick, -e.velocity, e.pitch))
        low, high = cfg.track_ranges.get(track, (0, 127))
        max_poly = cfg.track_polyphony.get(track, 8)
        cleaned: List[NoteEvent] = []

        for ev in evs_sorted:
            pitch = max(low, min(high, ev.pitch))
            if track != "Drums":
                # Allow raised leading tone (C# in A major harmonic dominant) on Harmony;
                # otherwise enforce scale membership.
                if not (track == "Harmony" and ev.source == "chord:A"):
                    pitch = snap_to_scale(pitch, root_pc, cfg.scale, low=low, high=high)

            # Active overlapping notes on this same track
            active = [p for p in cleaned if p.start_tick <= ev.start_tick < p.end_tick]
            if max_poly == 1 and active:
                # Truncate previous monophonic note cleanly instead of dropping the new note
                prev = active[-1]
                if prev.start_tick == ev.start_tick:
                    continue
                prev.duration_ticks = max(30, ev.start_tick - prev.start_tick - 10)
            elif len(active) >= max_poly:
                continue

            cleaned.append(NoteEvent(
                track=ev.track,
                channel=ev.channel,
                pitch=pitch,
                start_tick=ev.start_tick,
                duration_ticks=max(30, ev.duration_ticks),
                velocity=max(1, min(127, ev.velocity)),
                section=ev.section,
                source=ev.source,
            ))
        assembled_by_track[track] = cleaned

    # Cross-track harmonic clash resolution: Lead vs. active Harmony (avoid minor-2nd rubs)
    harmony_list = assembled_by_track.get("Harmony", [])
    lead_list = assembled_by_track.get("Lead", [])
    lead_low, lead_high = cfg.track_ranges.get("Lead", (60, 86))
    for lead in lead_list:
        active_chord_pcs = {
            h.pitch % 12
            for h in harmony_list
            if h.start_tick <= lead.start_tick < h.end_tick
        }
        if not active_chord_pcs:
            continue
        lead_pc = lead.pitch % 12
        clashes = any(min((lead_pc - c) % 12, (c - lead_pc) % 12) == 1 for c in active_chord_pcs)
        if clashes:
            for step in (1, -1, 2, -2, 3, -3):
                cand = lead.pitch + step
                if lead_low <= cand <= lead_high and is_in_scale(cand, root_pc, cfg.scale):
                    cand_pc = cand % 12
                    if not any(min((cand_pc - c) % 12, (c - cand_pc) % 12) == 1 for c in active_chord_pcs):
                        lead.pitch = cand
                        break

    final_events: List[NoteEvent] = []
    for track_name in ("Drums", "Bass", "Harmony", "Lead"):
        final_events.extend(assembled_by_track.get(track_name, []))
    return final_events


# ---------------------------------------------------------------------------
# 8. Pure-Python Standard MIDI File (SMF Type 1) Encoder
# ---------------------------------------------------------------------------

def _encode_vlq(value: int) -> bytes:
    """Encode a non-negative integer as a MIDI Variable-Length Quantity."""
    if value < 0:
        raise ValueError(f"VLQ value must be >= 0, got {value}")
    buf = [value & 0x7F]
    value >>= 7
    while value:
        buf.append((value & 0x7F) | 0x80)
        value >>= 7
    return bytes(reversed(buf))


def _make_track_chunk(raw_events: List[Tuple[int, bytes]]) -> bytes:
    """Build an MTrk chunk from a list of (absolute_tick, event_bytes)."""
    ordered = sorted(raw_events, key=lambda item: item[0])
    body = bytearray()
    last_tick = 0
    for abs_tick, payload in ordered:
        delta = max(0, abs_tick - last_tick)
        body.extend(_encode_vlq(delta))
        body.extend(payload)
        last_tick = abs_tick
    # End-of-track meta event
    body.extend(_encode_vlq(0))
    body.extend(b"\xFF\x2F\x00")
    return b"MTrk" + struct.pack(">I", len(body)) + bytes(body)


def encode_midi_bytes(cfg: CompositionConfig, events: List[NoteEvent]) -> bytes:
    """Encode assembled NoteEvents into a Standard MIDI File (Type 1) byte string."""
    # Track 0: tempo & time signature meta track
    us_per_quarter = int(round(60_000_000 / cfg.tempo))
    tempo_bytes = b"\xFF\x51\x03" + us_per_quarter.to_bytes(3, "big")
    denom_pow = int(round(math.log2(cfg.meter[1])))
    timesig_bytes = b"\xFF\x58\x04" + bytes([cfg.meter[0], denom_pow, 24, 8])
    meta_track = _make_track_chunk([(0, tempo_bytes), (0, timesig_bytes)])

    tracks: List[bytes] = [meta_track]
    by_track: Dict[str, List[NoteEvent]] = {}
    for ev in events:
        by_track.setdefault(ev.track, []).append(ev)

    for track_name in ("Drums", "Bass", "Harmony", "Lead"):
        evs = by_track.get(track_name, [])
        if not evs:
            continue
        name_bytes = track_name.encode("ascii", errors="ignore")
        raw: List[Tuple[int, bytes]] = [(0, b"\xFF\x03" + _encode_vlq(len(name_bytes)) + name_bytes)]
        for ev in evs:
            ch = ev.channel & 0x0F
            raw.append((ev.start_tick, bytes([0x90 | ch, ev.pitch & 0x7F, ev.velocity & 0x7F])))
            raw.append((ev.end_tick, bytes([0x80 | ch, ev.pitch & 0x7F, 0])))
        tracks.append(_make_track_chunk(raw))

    header = b"MThd" + struct.pack(">IHHH", 6, 1, len(tracks), PPQN)
    return header + b"".join(tracks)


# ---------------------------------------------------------------------------
# 9. End-to-End Render & CLI
# ---------------------------------------------------------------------------

def render_composition(
    cfg: CompositionConfig,
    output_midi: Optional[Path] = None,
    output_record: Optional[Path] = None,
) -> Dict[str, Any]:
    """Validate config, generate candidates, assemble, and encode reproducible MIDI."""
    cfg.validate()
    progression = generate_chord_progression(cfg)
    drum_events, kick_ticks = generate_drums(cfg)
    harmony_events, bass_events = generate_harmony_and_bass(cfg, progression, kick_ticks)
    lead_events = generate_lead(cfg)

    assembled = assemble_composition(cfg, drum_events + harmony_events + bass_events + lead_events)
    midi_bytes = encode_midi_bytes(cfg, assembled)
    midi_sha = hashlib.sha256(midi_bytes).hexdigest()

    if output_midi is not None:
        output_midi.parent.mkdir(parents=True, exist_ok=True)
        output_midi.write_bytes(midi_bytes)

    record = {
        "engine_version": cfg.engine_version,
        "config_sha256": cfg.config_sha256(),
        "midi_sha256": midi_sha,
        "midi_bytes_len": len(midi_bytes),
        "total_bars": sum(s.bars for s in cfg.sections),
        "event_counts": {
            t: sum(1 for e in assembled if e.track == t)
            for t in ("Drums", "Bass", "Harmony", "Lead")
        },
        "config": cfg.to_dict(),
    }
    if output_record is not None:
        output_record.parent.mkdir(parents=True, exist_ok=True)
        output_record.write_text(json.dumps(record, indent=2), encoding="utf-8")

    return {"record": record, "events": assembled, "midi_bytes": midi_bytes}


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Deterministic Mathematical MIDI Composition Engine")
    parser.add_argument("--seed", type=int, default=89123)
    parser.add_argument("--tempo", type=int, default=140)
    parser.add_argument("--variation", type=float, default=0.25)
    parser.add_argument("--out", type=Path, default=Path("/tmp/math_composition.mid"))
    parser.add_argument("--record", type=Path, default=Path("/tmp/math_composition.record.json"))
    args = parser.parse_args(argv)

    cfg = CompositionConfig(seed=args.seed, tempo=args.tempo, variation=args.variation)
    res = render_composition(cfg, output_midi=args.out, output_record=args.record)
    print(json.dumps(res["record"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
