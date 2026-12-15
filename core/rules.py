"""Validation and normalization for persisted Nova-Claw decision rules."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Iterable, List


ALLOWED_ACTIONS = {
    "static_response",
    "route_model",
    "run_capability",
    "ask_clarification",
    "fail_closed",
}
ALLOWED_RISK_TIERS = {"read", "write", "external", "destructive", "privileged"}
ALLOWED_MATCHERS = {"exact_phrase", "word", "regex", "prefix", "category"}


class RuleValidationError(ValueError):
    """Raised when a rule cannot be safely evaluated."""

    def __init__(self, message: str, *, rule_id: str | None = None, field: str | None = None):
        self.rule_id = rule_id
        self.field = field
        location = []
        if rule_id:
            location.append(f"rule_id={rule_id!r}")
        if field:
            location.append(f"field={field!r}")
        prefix = f" ({', '.join(location)})" if location else ""
        super().__init__(f"{message}{prefix}")


def _require(condition: bool, message: str, *, rule_id: str | None = None, field: str | None = None) -> None:
    if not condition:
        raise RuleValidationError(message, rule_id=rule_id, field=field)


def validate_rule(rule: Any) -> Dict[str, Any]:
    _require(isinstance(rule, dict), "rule must be an object")
    rule_id = rule.get("rule_id")
    _require(isinstance(rule_id, str) and bool(rule_id.strip()), "rule_id must be a non-empty string", field="rule_id")
    _require(isinstance(rule.get("version"), int) and rule["version"] >= 1, "version must be a positive integer", rule_id=rule_id, field="version")
    _require(isinstance(rule.get("enabled"), bool), "enabled must be boolean", rule_id=rule_id, field="enabled")
    _require(isinstance(rule.get("priority"), int), "priority must be integer", rule_id=rule_id, field="priority")
    _require(isinstance(rule.get("category"), str) and bool(rule["category"].strip()), "category must be non-empty", rule_id=rule_id, field="category")
    _require(isinstance(rule.get("conditions"), list), "conditions must be a list", rule_id=rule_id, field="conditions")
    for index, condition in enumerate(rule["conditions"]):
        field = f"conditions[{index}]"
        _require(isinstance(condition, dict), "condition must be an object", rule_id=rule_id, field=field)
        matcher = condition.get("matcher")
        _require(matcher in ALLOWED_MATCHERS, f"unknown matcher {matcher!r}", rule_id=rule_id, field=field)
        value = condition.get("value")
        _require(isinstance(value, str) and bool(value.strip()), "condition value must be non-empty", rule_id=rule_id, field=field)
    action = rule.get("action")
    _require(isinstance(action, dict), "action must be an object", rule_id=rule_id, field="action")
    _require(action.get("type") in ALLOWED_ACTIONS, f"unknown action type {action.get('type')!r}", rule_id=rule_id, field="action.type")
    _require(isinstance(action.get("parameters", {}), dict), "action parameters must be an object", rule_id=rule_id, field="action.parameters")
    risk_tier = rule.get("risk_tier")
    _require(risk_tier in ALLOWED_RISK_TIERS, f"unknown risk tier {risk_tier!r}", rule_id=rule_id, field="risk_tier")
    _require(isinstance(rule.get("requires_approval"), bool), "requires_approval must be boolean", rule_id=rule_id, field="requires_approval")
    _require(risk_tier == "read" or rule["requires_approval"], "non-read rules must require approval", rule_id=rule_id, field="requires_approval")
    _require(isinstance(rule.get("explanation"), str) and bool(rule["explanation"].strip()), "explanation must be non-empty", rule_id=rule_id, field="explanation")
    return rule


def validate_rule_set(rules: Iterable[Any]) -> List[Dict[str, Any]]:
    if not isinstance(rules, list):
        rules = list(rules)
    validated: List[Dict[str, Any]] = []
    seen = set()
    for rule in rules:
        item = validate_rule(rule)
        rule_id = item["rule_id"]
        if rule_id in seen:
            raise RuleValidationError("duplicate rule_id", rule_id=rule_id, field="rule_id")
        seen.add(rule_id)
        validated.append(item)
    return sorted(validated, key=lambda item: (-item["priority"], item["rule_id"]))


def legacy_rule_to_schema(rule: Dict[str, Any]) -> Dict[str, Any]:
    """Convert the original keyword/static-decision format to the safe schema."""
    decision = rule.get("static_decision", {})
    keywords = rule.get("keywords", [])
    return {
        "rule_id": rule.get("rule_id", ""),
        "version": 1,
        "enabled": True,
        "priority": int(rule.get("priority", 0)),
        "category": rule.get("category", "general"),
        "conditions": [{"matcher": "exact_phrase", "value": str(keyword)} for keyword in keywords],
        "action": {
            "type": "static_response",
            "parameters": {
                "value": decision.get("value"),
                "standard": decision.get("standard", "Locked Rule"),
                "response": decision.get("explanation", rule.get("description", "")),
            },
        },
        "risk_tier": "read",
        "requires_approval": False,
        "explanation": decision.get("explanation", rule.get("description", "")),
        # Kept for callers that display the existing rule format.
        "keywords": list(keywords),
        "static_decision": decision,
    }
