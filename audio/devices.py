"""Lazy sounddevice access; importing Nova-Claw never opens audio devices."""

from __future__ import annotations


def list_devices() -> list[dict]:
    try:
        import sounddevice as sd
    except ImportError as exc:
        raise RuntimeError("sounddevice is not installed") from exc
    return [dict(item) for item in sd.query_devices()]
