"""Deterministic task-to-model routing policy."""

from __future__ import annotations

from typing import Dict, Any

import config


def classify_task(text: str) -> str:
    low = (text or "").lower()
    if any(word in low for word in ("architect", "debug", "diagnose", "root cause", "compare", "reason deeply", "why does")):
        return "deep_reasoning"
    if any(word in low for word in ("json schema", "structured output", "api contract", "tool call", "workflow automation")):
        return "structured_tools"
    if any(word in low for word in ("low memory", "memory pressure", "swap")):
        return "low_memory"
    return "general_coding"


def route_model(text: str, metrics: Dict[str, Any] | None = None) -> Dict[str, str]:
    task_type = classify_task(text)
    available = float((metrics or {}).get("avail_ram_mb", config.MAX_SAFE_RAM_MB))
    if task_type == "low_memory" or available < config.RESERVE_RAM_MB + 12000:
        model = "qwen2.5"
    elif task_type == "deep_reasoning":
        model = "deepseek"
    elif task_type == "structured_tools":
        model = "gpt-oss"
    else:
        model = "qwen3.5"
    return {"task_type": task_type, "model": model}
