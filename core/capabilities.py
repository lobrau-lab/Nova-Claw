"""Validated registry for explicitly approved Nova-Claw capabilities."""

from __future__ import annotations

import importlib.util
import platform as platform_module
import time
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutureTimeoutError
from dataclasses import dataclass
from typing import Any, Dict, Iterable, Optional

from core.tool_contracts import HealthResult, ToolContext, ToolResult, RISK_TIERS


class CapabilityError(ValueError):
    pass


@dataclass(frozen=True)
class CapabilitySpec:
    name: str
    description: str
    input_schema: Dict[str, Any]
    output_schema: Dict[str, Any]
    risk_tier: str
    platforms: tuple[str, ...] = ("darwin", "linux", "win32")
    dependencies: tuple[str, ...] = ()
    timeout_seconds: float = 30
    enabled: bool = True


@dataclass(frozen=True)
class RegisteredCapability:
    spec: CapabilitySpec
    adapter: Any


class CapabilityRegistry:
    def __init__(self) -> None:
        self._items: Dict[str, RegisteredCapability] = {}

    def register(self, spec: CapabilitySpec, adapter: Any) -> None:
        self._validate_spec(spec)
        if not callable(getattr(adapter, "execute", None)) or not callable(getattr(adapter, "healthcheck", None)):
            raise CapabilityError(f"{spec.name}: adapter must provide execute() and healthcheck()")
        if spec.name in self._items:
            raise CapabilityError(f"duplicate capability: {spec.name}")
        self._items[spec.name] = RegisteredCapability(spec, adapter)

    def get(self, name: str) -> Optional[RegisteredCapability]:
        return self._items.get(name)

    def list_specs(self) -> list[CapabilitySpec]:
        return [item.spec for item in self._items.values()]

    def healthcheck(self, name: str) -> HealthResult:
        item = self._items.get(name)
        if item is None:
            return HealthResult(False, f"unknown capability: {name}")
        if not item.spec.enabled:
            return HealthResult(False, "capability disabled")
        if platform_module.system().lower() not in {p.lower() for p in item.spec.platforms}:
            return HealthResult(False, f"unsupported platform: {platform_module.system()}")
        missing = [dep for dep in item.spec.dependencies if importlib.util.find_spec(dep) is None]
        if missing:
            return HealthResult(False, f"missing dependencies: {', '.join(missing)}")
        result = item.adapter.healthcheck()
        return result if isinstance(result, HealthResult) else HealthResult(bool(result), str(result))

    def execute(self, name: str, args: Dict[str, Any], context: ToolContext | None = None) -> ToolResult:
        item = self._items.get(name)
        if item is None:
            return ToolResult(False, error=f"unknown capability: {name}", capability=name)
        context = context or ToolContext(platform=platform_module.system().lower())
        if item.spec.risk_tier != "read":
            if context.approve is None or not context.approve(name, f"risk tier: {item.spec.risk_tier}"):
                return ToolResult(False, error="approval required", capability=name)
        health = self.healthcheck(name)
        if not health.ok:
            return ToolResult(False, error=health.detail, capability=name)
        error = self._validate_args(item.spec.input_schema, args)
        if error:
            return ToolResult(False, error=error, capability=name)
        started = time.monotonic()
        executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix=f"nova-cap-{name.replace('.', '-')}")
        try:
            future = executor.submit(item.adapter.execute, args, context)
            result = future.result(timeout=item.spec.timeout_seconds)
            if not isinstance(result, ToolResult):
                result = ToolResult(True, value=result, capability=name)
            return ToolResult(
                result.ok,
                result.value,
                result.error,
                name,
                {**result.trace, "duration_ms": round((time.monotonic() - started) * 1000, 2)},
            )
        except FutureTimeoutError:
            return ToolResult(False, error=f"capability timed out after {item.spec.timeout_seconds}s", capability=name)
        except Exception as exc:
            return ToolResult(False, error=f"{type(exc).__name__}: {exc}", capability=name)
        finally:
            # Do not wait here: a misbehaving adapter must not block the caller.
            executor.shutdown(wait=False, cancel_futures=True)

    @staticmethod
    def _validate_spec(spec: CapabilitySpec) -> None:
        if not spec.name or not isinstance(spec.name, str):
            raise CapabilityError("capability name must be non-empty")
        if spec.risk_tier not in RISK_TIERS:
            raise CapabilityError(f"{spec.name}: invalid risk tier")
        if spec.risk_tier != "read" and spec.risk_tier not in {"write", "external", "destructive", "privileged"}:
            raise CapabilityError(f"{spec.name}: invalid approval tier")
        if spec.timeout_seconds <= 0:
            raise CapabilityError(f"{spec.name}: timeout must be positive")
        if not isinstance(spec.input_schema, dict) or not isinstance(spec.output_schema, dict):
            raise CapabilityError(f"{spec.name}: schemas must be objects")

    @staticmethod
    def _validate_args(schema: Dict[str, Any], args: Dict[str, Any]) -> str | None:
        if not isinstance(args, dict):
            return "arguments must be an object"
        required = schema.get("required", [])
        missing = [key for key in required if key not in args]
        if missing:
            return f"missing required argument(s): {', '.join(missing)}"
        properties = schema.get("properties", {})
        if schema.get("additionalProperties") is False:
            unknown = [key for key in args if key not in properties]
            if unknown:
                return f"unknown argument(s): {', '.join(unknown)}"
        for key, value in args.items():
            definition = properties.get(key, {})
            expected = definition.get("type")
            valid = {
                "string": isinstance(value, str),
                "integer": isinstance(value, int) and not isinstance(value, bool),
                "number": isinstance(value, (int, float)) and not isinstance(value, bool),
                "boolean": isinstance(value, bool),
                "object": isinstance(value, dict),
            }.get(expected, True)
            if not valid:
                return f"argument '{key}' must be {expected}"
            if "minimum" in definition and value < definition["minimum"]:
                return f"argument '{key}' must be at least {definition['minimum']}"
            if "maximum" in definition and value > definition["maximum"]:
                return f"argument '{key}' must be at most {definition['maximum']}"
            if "enum" in definition and value not in definition["enum"]:
                return f"argument '{key}' must be one of: {', '.join(map(str, definition['enum']))}"
        return None
