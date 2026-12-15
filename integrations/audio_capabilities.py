"""Capability adapters over the shared audio core."""

from __future__ import annotations

from typing import Any, Dict

from audio.capture import record
from audio.devices import list_devices
from audio.dsp import peak, rms
from core.capabilities import CapabilityRegistry, CapabilitySpec
from core.tool_contracts import HealthResult, ToolContext, ToolResult


class DeviceListAdapter:
    def healthcheck(self) -> HealthResult:
        try:
            list_devices()
            return HealthResult(True, "audio device query available")
        except Exception as exc:
            return HealthResult(False, str(exc))

    def execute(self, args: Dict[str, Any], context: ToolContext) -> ToolResult:
        return ToolResult(True, value=list_devices(), capability="audio.list_devices")


class CaptureAdapter:
    def healthcheck(self) -> HealthResult:
        try:
            list_devices()
            return HealthResult(True, "audio capture available")
        except Exception as exc:
            return HealthResult(False, str(exc))

    def execute(self, args: Dict[str, Any], context: ToolContext) -> ToolResult:
        sample_rate = args.get("sample_rate", 16_000)
        channels = args.get("channels", 1)
        data = record(args["seconds"], sample_rate, channels)
        return ToolResult(
            True,
            value={"frames": int(len(data)), "channels": channels, "rms": rms(data), "peak": peak(data)},
            capability="audio.capture",
        )


def register_audio_capabilities(registry: CapabilityRegistry) -> None:
    registry.register(
        CapabilitySpec(
            "audio.list_devices",
            "List available audio devices without opening a stream.",
            {"type": "object", "properties": {}, "additionalProperties": False},
            {"type": "array"},
            "read",
            dependencies=("sounddevice",),
            timeout_seconds=5,
        ),
        DeviceListAdapter(),
    )
    registry.register(
        CapabilitySpec(
            "audio.capture",
            "Record audio after explicit approval.",
            {
                "type": "object",
                "properties": {
                    "seconds": {"type": "number", "minimum": 0.1, "maximum": 300},
                    "sample_rate": {"type": "integer", "minimum": 8000, "maximum": 192000},
                    "channels": {"type": "integer", "minimum": 1, "maximum": 2},
                },
                "required": ["seconds"],
                "additionalProperties": False,
            },
            {"type": "object"},
            "write",
            dependencies=("sounddevice",),
            timeout_seconds=300,
        ),
        CaptureAdapter(),
    )
