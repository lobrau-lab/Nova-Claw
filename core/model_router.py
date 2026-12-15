"""Deterministic task-to-model routing policy and secondary hot-swap loader."""

from __future__ import annotations

import re
from typing import Any, Dict, Iterable, List, Optional

import config

_CODE_EXT_RE = re.compile(r"\b[\w./-]+\.(?:py|js|ts|tsx|jsx|rs|go|cpp|c|h|sh|zsh|json|yaml|yml|toml|sql|md)\b", re.I)
_TRACEBACK_RE = re.compile(r"(?:traceback|syntaxerror|typeerror|valueerror|runtimeerror|exception|stack trace|line \d+)", re.I)
_CODING_KEYWORDS = (
    "architect", "debug", "diagnose", "root cause", "refactor", "implement",
    "function", "class ", "script", "compile", "unittest", "pytest", "test ",
    "bash", "terminal", "git ", "sql", "json schema", "api contract",
    "tool call", "patch", "bug", "error", "fix ", "code", "module",
)
_SHORT_FOLLOWUP_RE = re.compile(r"^(?:fix it|why|run it|try again|next|continue|do it|go ahead|yes|ok)\b", re.I)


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
        model = "evr-local"
    elif task_type == "deep_reasoning":
        model = "gemma4-26b"
    elif task_type == "structured_tools":
        model = "gpt-oss"
    else:
        model = "gemma4"
    return {"task_type": task_type, "model": model}


def prima_route(
    text: str,
    history: Optional[List[Dict[str, Any]]] = None,
    active_files: Optional[Iterable[str]] = None,
    tool_results: Optional[Iterable[str]] = None,
    latency_budget: Optional[float] = None,
) -> Dict[str, Any]:
    """Side-effect-free Prima Router cascade: CODING vs CONVERSATION."""
    raw = text or ""
    low = raw.strip().lower()
    task_type = classify_task(raw)

    if not low:
        return {"target": "CONVERSATION", "route_reason": "empty_input", "confidence": 0.5, "task_type": task_type}
    if "```" in raw:
        return {"target": "CODING", "route_reason": "fenced_code_block", "confidence": 0.98, "task_type": task_type}
    if _TRACEBACK_RE.search(raw):
        return {"target": "CODING", "route_reason": "error_or_traceback", "confidence": 0.95, "task_type": task_type}
    if _CODE_EXT_RE.search(raw):
        return {"target": "CODING", "route_reason": "code_file_reference", "confidence": 0.92, "task_type": task_type}
    if active_files and any(str(f).strip() for f in active_files):
        return {"target": "CODING", "route_reason": "active_files_present", "confidence": 0.90, "task_type": task_type}
    if tool_results and any("error" in str(r).lower() or "traceback" in str(r).lower() for r in tool_results):
        return {"target": "CODING", "route_reason": "tool_error_context", "confidence": 0.90, "task_type": task_type}
    if any(kw in low for kw in _CODING_KEYWORDS):
        return {"target": "CODING", "route_reason": f"coding_keyword:{task_type}", "confidence": 0.88, "task_type": task_type}
    if history and _SHORT_FOLLOWUP_RE.match(low):
        last_text = " ".join(str(m.get("content", "")) for m in history[-2:]).lower()
        if "```" in last_text or any(kw in last_text for kw in _CODING_KEYWORDS) or _CODE_EXT_RE.search(last_text):
            return {"target": "CODING", "route_reason": "history_coding_continuity", "confidence": 0.78, "task_type": task_type}
    if latency_budget is not None and latency_budget < 0.5:
        return {"target": "CONVERSATION", "route_reason": "low_latency_budget", "confidence": 0.75, "task_type": task_type}
    return {"target": "CONVERSATION", "route_reason": "default_conversation", "confidence": 0.80, "task_type": task_type}


def hot_swap_select(
    decision: Dict[str, Any],
    available_models: Optional[Iterable[str]] = None,
    health: Optional[Dict[str, Any]] = None,
    metrics: Optional[Dict[str, Any]] = None,
    latency_budget: Optional[float] = None,
) -> Dict[str, Any]:
    """Secondary hot-swap loader: picks healthiest runnable specialist for a Prima decision."""
    target = str(decision.get("target", "CONVERSATION")).upper()
    task_type = str(decision.get("task_type", "general_coding"))

    if target == "CODING":
        if task_type == "deep_reasoning":
            candidates = ["gemma4-26b", "gpt-oss", "gemma4", "evr-local"]
        elif task_type == "structured_tools":
            candidates = ["gpt-oss", "gemma4-26b", "gemma4", "evr-local"]
        else:
            candidates = ["gemma4-26b", "gemma4", "gpt-oss", "evr-local"]
    else:
        candidates = ["gemma4", "evr-local", "gpt-oss", "gemma4-26b"]

    if latency_budget is not None and latency_budget < 1.0 and "gemma4" in candidates:
        candidates = ["gemma4"] + [c for c in candidates if c != "gemma4"]

    avail_set = {str(m).strip().lower() for m in available_models} if available_models is not None else None
    avail_ram = float((metrics or {}).get("avail_ram_mb", config.MAX_SAFE_RAM_MB))

    def _is_healthy(key: str) -> bool:
        if not health:
            return True
        val = health.get(key)
        if val is None:
            repo = str(config.MODEL_CATALOG.get(key, {}).get("repo_id", ""))
            val = health.get(repo)
        if isinstance(val, dict):
            return bool(val.get("ok", True))
        return True if val is None else bool(val)

    def _is_available(key: str) -> bool:
        if avail_set is None:
            return True
        entry = config.MODEL_CATALOG.get(key, {})
        names = {key.lower(), str(entry.get("repo_id", "")).lower(), str(entry.get("omlx_id", "")).lower()}
        return bool(names & avail_set)

    def _fits_ram(key: str) -> bool:
        req = float(config.MODEL_CATALOG.get(key, {}).get("required_memory_mb", 0))
        return req == 0 or avail_ram >= req + config.RESERVE_RAM_MB

    selected = None
    fallback_used = False
    for idx, key in enumerate(candidates):
        if _is_available(key) and _is_healthy(key) and _fits_ram(key):
            selected = key
            fallback_used = idx > 0
            break

    if selected is None:
        for key in candidates:
            if _is_available(key) and _is_healthy(key):
                selected = key
                fallback_used = True
                break

    if selected is None:
        selected = candidates[-1]
        fallback_used = True

    return {
        "model": selected,
        "target": target,
        "task_type": task_type,
        "route_reason": decision.get("route_reason", ""),
        "confidence": decision.get("confidence", 0.0),
        "fallback_used": fallback_used,
        "health_checked": health is not None,
    }
