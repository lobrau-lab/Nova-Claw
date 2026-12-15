"""Explicit, cancellable audio capture wrapper."""

from __future__ import annotations

from threading import Event
from typing import Optional

import numpy as np


def record(seconds: float, sample_rate: int = 16_000, channels: int = 1, stop_event: Optional[Event] = None) -> np.ndarray:
    if seconds <= 0 or seconds > 300:
        raise ValueError("seconds must be between 0 and 300")
    if sample_rate < 8_000 or sample_rate > 192_000:
        raise ValueError("unsupported sample rate")
    if channels < 1 or channels > 2:
        raise ValueError("channels must be 1 or 2")
    if stop_event and stop_event.is_set():
        return np.empty((0, channels), dtype=np.float32)
    try:
        import sounddevice as sd
    except ImportError as exc:
        raise RuntimeError("sounddevice is not installed") from exc
    frames = int(seconds * sample_rate)
    data = sd.rec(frames, samplerate=sample_rate, channels=channels, dtype="float32")
    sd.wait()
    if stop_event and stop_event.is_set():
        return np.empty((0, channels), dtype=np.float32)
    return np.asarray(data, dtype=np.float32)
