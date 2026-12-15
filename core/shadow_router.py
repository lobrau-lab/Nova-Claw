"""Shadow comparison between legacy and candidate deterministic routing."""

from __future__ import annotations

import hashlib
import time
from typing import Any, Callable, Dict


def compare_routes(
    prompt: str,
    legacy: Callable[[str], Dict[str, Any]],
    candidate: Callable[[str], Dict[str, Any]],
) -> Dict[str, Any]:
    request_hash = hashlib.sha256(prompt.encode("utf-8")).hexdigest()[:16]
    started = time.monotonic()
    legacy_result = legacy(prompt)
    legacy_ms = round((time.monotonic() - started) * 1000, 2)
    started = time.monotonic()
    candidate_result = candidate(prompt)
    candidate_ms = round((time.monotonic() - started) * 1000, 2)
    legacy_key = (legacy_result.get("matched"), legacy_result.get("rule_id"), legacy_result.get("response"))
    candidate_key = (candidate_result.get("matched"), candidate_result.get("rule_id"), candidate_result.get("response"))
    return {
        "request_hash": request_hash,
        "legacy_decision": legacy_result,
        "candidate_decision": candidate_result,
        "agreement": legacy_key == candidate_key,
        "legacy_latency_ms": legacy_ms,
        "candidate_latency_ms": candidate_ms,
    }
