"""
core/nl_settings_router.py — Zero-LLM natural-language settings cascade for Nova-Claw & evrd.

Handles imperative natural-language tuning without waking any LLM:
  - Nova-Claw local settings: temperature, max_tokens, context window, thinking mode,
    auto-tune, session logging, and "show my settings".
  - evr-universe (evrd) server settings via loopback GET/POST /v1/settings:
    residency_budget_mb, cache_enabled, cache_ttl_seconds, cache_promote_hits,
    fastpath_enabled, and "show server settings".

Strictly guarded so questions/coding discussions (e.g. "how does temperature work?")
never mutate settings and fall through cleanly to the LLM.
"""
from __future__ import annotations

import json
import os
import re
import urllib.error
import urllib.request
from typing import Any, Dict, Optional

import config

# Guard: never hijack coding / explanatory questions
_BLOCK_PREFIXES = (
    "how ", "why ", "explain ", "write ", "implement ", "create ", "debug ",
    "fix ", "compare ", "tell me about ", "can you explain ",
)

_SHOW_LOCAL_RE = re.compile(
    r"^(?:show|list|display|what are)\s+(?:my\s+|current\s+)?(?:nova(?:-claw)?\s+)?settings\??$"
)
_SHOW_SERVER_RE = re.compile(
    r"^(?:show|list|display|what are)\s+(?:the\s+|current\s+)?(?:evr(?:d)?|server)\s+settings\??$"
)

# Nova-Claw local settings patterns
_TEMP_RE = re.compile(
    r"^(?:set|change|make|update)\s+(?:my\s+|the\s+)?(?:temperature|temp)\s+(?:to\s+)?([0-9]+(?:\.[0-9]+)?)$"
)
_MAX_TOKENS_RE = re.compile(
    r"^(?:set|change|make|update)\s+(?:my\s+|the\s+)?max[\s_-]*tokens\s+(?:to\s+)?([0-9]+)$"
)
_CONTEXT_RE = re.compile(
    r"^(?:set|change|make|update)\s+(?:my\s+|the\s+)?(?:context|ctx)(?:\s+(?:window|length|size))?\s+(?:to\s+)?([0-9]+)(k)?$"
)
_TOGGLE_LOCAL_RE = re.compile(
    r"^(enable|disable|turn\s+on|turn\s+off|set)\s+(?:my\s+|the\s+)?"
    r"(thinking|reasoning|auto[\s_-]*tune|session[\s_-]*log(?:ging)?)"
    r"(?:\s+(?:mode\s+)?(on|off|true|false))?$"
)

# evr-universe (evrd) server settings patterns
_RESIDENCY_RE = re.compile(
    r"^(?:set|change|update)\s+(?:the\s+)?(?:evr(?:d)?\s+|server\s+)?(?:residency|memory)\s+budget\s+(?:to\s+)?([0-9]+(?:\.[0-9]+)?)\s*(gb|mb)?$"
)
_CACHE_TTL_RE = re.compile(
    r"^(?:set|change|update)\s+(?:the\s+)?(?:evr(?:d)?\s+|server\s+)?cache\s+ttl\s+(?:to\s+)?([0-9]+)\s*(s|sec|secs|seconds|m|min|mins|minutes|h|hr|hrs|hours)?$"
)
_PROMOTE_HITS_RE = re.compile(
    r"^(?:set|change|update)\s+(?:the\s+)?(?:evr(?:d)?\s+|server\s+)?(?:cache\s+)?promote(?:[\s_-]*(?:hits|threshold))?\s+(?:to\s+)?([0-9]+)$"
)
_TOGGLE_SERVER_RE = re.compile(
    r"^(enable|disable|turn\s+on|turn\s+off|set)\s+(?:the\s+)?(?:evr(?:d)?\s+|server\s+)"
    r"(cache|fastpath|fast[\s_-]*path)"
    r"(?:\s+(on|off|true|false))?$"
)


def _parse_toggle(verb: str, tail: Optional[str]) -> Optional[bool]:
    v = verb.strip().lower()
    t = (tail or "").strip().lower()
    if v in ("enable", "turn on"):
        return True
    if v in ("disable", "turn off"):
        return False
    if v == "set" and t in ("on", "true"):
        return True
    if v == "set" and t in ("off", "false"):
        return False
    return None


class NaturalLanguageSettingsRouter:
    """Zero-LLM deterministic settings cascade for Nova-Claw + evr-universe."""

    def __init__(self, evrd_base_url: Optional[str] = None, timeout: float = 2.0) -> None:
        self.evrd_base_url = (evrd_base_url or os.environ.get("EVR_BASE_URL", "http://127.0.0.1:8080")).rstrip("/")
        self.timeout = timeout

    def _call_evrd_settings(self, patch: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        url = f"{self.evrd_base_url}/v1/settings"
        headers: Dict[str, str] = {}
        token = os.environ.get("EVR_API_KEY") or os.environ.get("EVR_AUTH_TOKEN") or os.environ.get("OPENAI_API_KEY") or ""
        if token.strip():
            headers["Authorization"] = f"Bearer {token.strip()}"
        if patch is None:
            req = urllib.request.Request(url, headers=headers, method="GET")
        else:
            headers["Content-Type"] = "application/json"
            req = urllib.request.Request(
                url,
                data=json.dumps(patch).encode("utf-8"),
                headers=headers,
                method="POST",
            )
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def evaluate(self, user_text: str, assistant: Any = None) -> Optional[Dict[str, Any]]:
        raw = (user_text or "").strip()
        if not raw or len(raw) > 140 or "\n" in raw or "```" in raw:
            return None
        low = re.sub(r"\s+", " ", raw.lower()).strip(" .!")
        if any(low.startswith(p) for p in _BLOCK_PREFIXES):
            return None

        # 1. Show Nova-Claw local settings
        if _SHOW_LOCAL_RE.match(low):
            temp = getattr(config, "DEFAULT_TEMPERATURE", 0.2)
            max_tok = getattr(config, "MAX_TOKENS", 2048)
            ctx_len = getattr(config, "CONTEXT_WINDOW", 16384)
            thinking = getattr(config, "ENABLE_THINKING", False)
            auto_tune = getattr(config, "AUTO_TUNE", True)
            sess_log = getattr(config, "SESSION_LOG_ENABLED", True)
            return {
                "matched": True,
                "rule_id": "nl_settings_show_local",
                "reply": (
                    "**Nova-Claw Settings (0-token):**\n"
                    f"- temperature: `{temp}`\n"
                    f"- max_tokens: `{max_tok}`\n"
                    f"- context_window: `{ctx_len}`\n"
                    f"- thinking: `{thinking}`\n"
                    f"- auto_tune: `{auto_tune}`\n"
                    f"- session_logging: `{sess_log}`"
                ),
            }

        # 2. Show evrd server settings
        if _SHOW_SERVER_RE.match(low):
            try:
                s = self._call_evrd_settings()
                return {
                    "matched": True,
                    "rule_id": "nl_settings_show_server",
                    "reply": (
                        "**EVR Server Settings (`/v1/settings`):**\n"
                        f"- residency_budget_mb: `{s.get('residency_budget_mb')} MB`\n"
                        f"- cache_enabled: `{s.get('cache_enabled')}` (TTL `{s.get('cache_ttl_seconds')}s`)\n"
                        f"- cache_promote_hits: `{s.get('cache_promote_hits')}`\n"
                        f"- fastpath_enabled: `{s.get('fastpath_enabled')}` (`{s.get('promoted_rules', 0)}` promoted rules)"
                    ),
                }
            except Exception as exc:
                return {
                    "matched": True,
                    "rule_id": "nl_settings_show_server_err",
                    "reply": f"Could not reach evrd `/v1/settings` at `{self.evrd_base_url}`: {exc}",
                }

        # 3. Nova-Claw local mutations
        m = _TEMP_RE.match(low)
        if m:
            val = float(m.group(1))
            if not (0.0 <= val <= 2.0):
                return {"matched": True, "rule_id": "nl_settings_temp_invalid", "reply": "Temperature must be between `0.0` and `2.0`."}
            config.DEFAULT_TEMPERATURE = val
            if assistant is not None and hasattr(assistant, "temperature"):
                assistant.temperature = val
            return {"matched": True, "rule_id": "nl_settings_temp", "reply": f"Updated Nova-Claw `temperature` → `{val}`."}

        m = _MAX_TOKENS_RE.match(low)
        if m:
            val = int(m.group(1))
            if not (64 <= val <= 16384):
                return {"matched": True, "rule_id": "nl_settings_max_tokens_invalid", "reply": "`max_tokens` must be between `64` and `16384`."}
            config.MAX_TOKENS = val
            if assistant is not None and hasattr(assistant, "max_tokens"):
                assistant.max_tokens = val
            return {"matched": True, "rule_id": "nl_settings_max_tokens", "reply": f"Updated Nova-Claw `max_tokens` → `{val}`."}

        m = _CONTEXT_RE.match(low)
        if m:
            val = int(m.group(1)) * (1024 if m.group(2) else 1)
            if not (1024 <= val <= 131072):
                return {"matched": True, "rule_id": "nl_settings_ctx_invalid", "reply": "`context_window` must be between `1024` and `131072`."}
            config.CONTEXT_WINDOW = val
            return {"matched": True, "rule_id": "nl_settings_ctx", "reply": f"Updated Nova-Claw `context_window` → `{val}`."}

        m = _TOGGLE_LOCAL_RE.match(low)
        if m:
            state = _parse_toggle(m.group(1), m.group(3))
            if state is not None:
                key = m.group(2).replace("-", "_").replace(" ", "_")
                if key in ("thinking", "reasoning"):
                    config.ENABLE_THINKING = state
                    return {"matched": True, "rule_id": "nl_settings_thinking", "reply": f"Updated Nova-Claw `thinking` → `{'ON' if state else 'OFF'}`."}
                if key == "auto_tune":
                    config.AUTO_TUNE = state
                    return {"matched": True, "rule_id": "nl_settings_auto_tune", "reply": f"Updated Nova-Claw `auto_tune` → `{'ON' if state else 'OFF'}`."}
                if key.startswith("session_log"):
                    config.SESSION_LOG_ENABLED = state
                    return {"matched": True, "rule_id": "nl_settings_session_log", "reply": f"Updated Nova-Claw `session_logging` → `{'ON' if state else 'OFF'}`."}

        # 4. evr-universe (evrd) live server mutations
        patch: Optional[Dict[str, Any]] = None
        rule_id = ""
        m = _RESIDENCY_RE.match(low)
        if m:
            num = float(m.group(1))
            unit = (m.group(2) or "mb").lower()
            mb = int(round(num * 1024)) if unit == "gb" else int(round(num))
            patch = {"residency_budget_mb": mb}
            rule_id = "nl_settings_evrd_residency"
        else:
            m = _CACHE_TTL_RE.match(low)
            if m:
                val = int(m.group(1))
                unit = (m.group(2) or "s").lower()
                if unit.startswith("m"):
                    val *= 60
                elif unit.startswith("h"):
                    val *= 3600
                patch = {"cache_ttl_seconds": val}
                rule_id = "nl_settings_evrd_cache_ttl"
            else:
                m = _PROMOTE_HITS_RE.match(low)
                if m:
                    patch = {"cache_promote_hits": int(m.group(1))}
                    rule_id = "nl_settings_evrd_promote_hits"
                else:
                    m = _TOGGLE_SERVER_RE.match(low)
                    if m:
                        state = _parse_toggle(m.group(1), m.group(3))
                        if state is not None:
                            target = m.group(2).replace("-", "").replace("_", "").replace(" ", "")
                            if target == "cache":
                                patch = {"cache_enabled": state}
                                rule_id = "nl_settings_evrd_cache_toggle"
                            elif target == "fastpath":
                                patch = {"fastpath_enabled": state}
                                rule_id = "nl_settings_evrd_fastpath_toggle"

        if patch is not None:
            try:
                updated = self._call_evrd_settings(patch)
                return {
                    "matched": True,
                    "rule_id": rule_id,
                    "reply": f"Updated evrd `/v1/settings` with `{json.dumps(patch)}` → residency `{updated.get('residency_budget_mb')} MB`, cache `{updated.get('cache_enabled')}` (TTL `{updated.get('cache_ttl_seconds')}s`, promote `{updated.get('cache_promote_hits')}` hits), fastpath `{updated.get('fastpath_enabled')}`.",
                }
            except urllib.error.HTTPError as exc:
                body = exc.read().decode("utf-8", errors="replace")
                return {"matched": True, "rule_id": rule_id + "_err", "reply": f"evrd rejected settings update (HTTP {exc.code}): {body}"}
            except Exception as exc:
                return {"matched": True, "rule_id": rule_id + "_err", "reply": f"Could not update evrd `/v1/settings` at `{self.evrd_base_url}`: {exc}"}

        return None
