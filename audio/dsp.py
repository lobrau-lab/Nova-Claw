"""Dependency-light, pure audio DSP helpers."""

from __future__ import annotations

from collections import deque
from typing import Iterable

import numpy as np


def to_stereo(audio: np.ndarray) -> np.ndarray:
    data = np.asarray(audio, dtype=np.float32)
    if data.ndim == 1:
        return np.column_stack((data, data))
    if data.ndim == 2 and data.shape[1] == 1:
        return np.repeat(data, 2, axis=1)
    if data.ndim == 2 and data.shape[1] == 2:
        return data
    raise ValueError("audio must be mono or stereo")


def rms(audio: np.ndarray) -> float:
    data = np.asarray(audio, dtype=np.float32)
    if data.size == 0:
        return 0.0
    return float(np.sqrt(np.mean(np.square(data), dtype=np.float64)))


def peak(audio: np.ndarray) -> float:
    data = np.asarray(audio, dtype=np.float32)
    return float(np.max(np.abs(data))) if data.size else 0.0


def soft_limiter(audio: np.ndarray, threshold: float = 0.95) -> np.ndarray:
    if not 0 < threshold <= 1:
        raise ValueError("threshold must be in (0, 1]")
    data = np.asarray(audio, dtype=np.float32)
    return (np.tanh(data / threshold) * threshold).astype(np.float32)


class RingDelay:
    """Bounded, thread-agnostic sample delay."""

    def __init__(self, delay_samples: int, channels: int = 2):
        if delay_samples < 0 or channels < 1:
            raise ValueError("delay and channels must be positive")
        self._buffer = deque(
            [np.zeros(channels, dtype=np.float32) for _ in range(delay_samples)],
            maxlen=max(1, delay_samples),
        )
        self.channels = channels

    def push_pop(self, frame: Iterable[float]) -> np.ndarray:
        value = np.asarray(tuple(frame), dtype=np.float32)
        if value.shape != (self.channels,):
            raise ValueError(f"frame must have shape ({self.channels},)")
        if not self._buffer:
            return value.copy()
        delayed = self._buffer.popleft()
        self._buffer.append(value.copy())
        return delayed
