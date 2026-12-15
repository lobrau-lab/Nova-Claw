import json
import tempfile
import unittest
from pathlib import Path

from core.rules import RuleValidationError, validate_rule, validate_rule_set


class RuleValidationTests(unittest.TestCase):
    def make_rule(self, **overrides):
        rule = {
            "rule_id": "test.rule",
            "version": 1,
            "enabled": True,
            "priority": 10,
            "category": "test",
            "conditions": [{"matcher": "word", "value": "hello"}],
            "action": {"type": "static_response", "parameters": {}},
            "risk_tier": "read",
            "requires_approval": False,
            "explanation": "test rule",
        }
        rule.update(overrides)
        return rule

    def test_valid_rule(self):
        self.assertEqual(validate_rule(self.make_rule())["rule_id"], "test.rule")

    def test_rejects_unknown_action(self):
        with self.assertRaises(RuleValidationError):
            validate_rule(self.make_rule(action={"type": "execute_python", "parameters": {}}))

    def test_rejects_non_read_without_approval(self):
        with self.assertRaises(RuleValidationError):
            validate_rule(self.make_rule(risk_tier="write"))

    def test_rejects_duplicate_ids(self):
        with self.assertRaises(RuleValidationError):
            validate_rule_set([self.make_rule(), self.make_rule()])

    def test_orders_by_priority_then_id(self):
        low = self.make_rule(rule_id="b", priority=1)
        high = self.make_rule(rule_id="a", priority=2)
        self.assertEqual([r["rule_id"] for r in validate_rule_set([low, high])], ["a", "b"])

    def test_persisted_json_must_be_an_array(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "rules.json"
            path.write_text(json.dumps({"bad": True}))
            with self.assertRaises(RuleValidationError):
                from core.static_router import StaticDecisionRouter
                StaticDecisionRouter(path)
