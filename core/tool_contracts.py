"""Small, side-effect-aware contracts for Nova-Claw capabilities."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Protocol


RISK_TIERS = {"read", "write", "external", "destructive", "privileged"}


@dataclass(frozen=True)
class HealthResult:
    ok: bool
    detail: str = ""


@dataclass(frozen=True)
class ToolResult:
    ok: bool
    value: Any = None
    error: str = ""
    capability: str = ""
    trace: Dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ToolContext:
    platform: str
    approve: Callable[[str, str], bool] | None = None
    metadata: Dict[str, Any] = field(default_factory=dict)


class CapabilityAdapter(Protocol):
    def healthcheck(self) -> HealthResult: ...

    def execute(self, args: Dict[str, Any], context: ToolContext) -> ToolResult: ...
