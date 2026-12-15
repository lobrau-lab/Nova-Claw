"""Explicit capability registration; never auto-imports arbitrary user scripts."""

from __future__ import annotations

from core.capabilities import CapabilityRegistry


def build_capability_registry() -> CapabilityRegistry:
    registry = CapabilityRegistry()
    from integrations.pure_generators import register_pure_generators
    from integrations.inspections import register_inspection_capabilities
    from integrations.audio_capabilities import register_audio_capabilities
    register_pure_generators(registry)
    register_inspection_capabilities(registry)
    register_audio_capabilities(registry)
    return registry
