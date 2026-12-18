#!/usr/bin/env python3
"""
Nova-Claw Consolidated Decision-Tree Evolution Engine (core/dtevolve.py)
------------------------------------------------------------------------
Consolidates versioned JSON decision trees, Kleene 3-valued predicate evaluation,
hard risk/suppression_risk approval gates, diff/rollback snapshots, and regression
replay INSIDE Nova-Claw's existing routing layer (no 7th standalone router, no new repo).

Invariants (per UAI_SPEC.md):
  - Nodes are data only (`branch`, `action`, `stub`); no arbitrary code in trees.
  - Kleene 3-valued logic: missing/None facts evaluate to UNKNOWN (None), routing
    risky guards to `review` rather than silent `else` fallthrough.
  - Hard approval floor: `risk == "high"`, `suppression_risk == "high"`, or
    `reversible == False` ALWAYS require operator approval (never auto-merged).
  - Wildcard target bypass rejected: concrete non-wildcard target required for
    capability-gated approvals (`*` in concrete target -> rejected/review).
  - Versioned `vNNN.json` snapshots + append-only `history.log` + `diff` + `rollback`.
  - Regression `replay()` verifies no drift after any tree evolution.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import time
import urllib.request
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Literal, Optional, Tuple


# ---------------------------------------------------------------------------
# Kleene 3-Valued Logic & Predicate Evaluation
# ---------------------------------------------------------------------------

def k_not(a: Optional[bool]) -> Optional[bool]:
    return None if a is None else (not a)


def k_and(a: Optional[bool], b: Optional[bool]) -> Optional[bool]:
    if a is False or b is False:
        return False
    if a is None or b is None:
        return None
    return True


def k_or(a: Optional[bool], b: Optional[bool]) -> Optional[bool]:
    if a is True or b is True:
        return True
    if a is None or b is None:
        return None
    return False


def resolve_dotted(ctx: Dict[str, Any], path: str) -> Any:
    cur: Any = ctx
    for part in path.split("."):
        if isinstance(cur, dict) and part in cur:
            cur = cur[part]
        else:
            return None
    return cur


def eval_when_kleene(when: Optional[Dict[str, Any]], ctx: Dict[str, Any]) -> Optional[bool]:
    """Evaluate a predicate under Kleene 3-valued logic (True / False / None=UNKNOWN)."""
    if when is None or when == {}:
        return True
    if "all" in when:
        acc: Optional[bool] = True
        for sub in when["all"]:
            acc = k_and(acc, eval_when_kleene(sub, ctx))
        return acc
    if "any" in when:
        acc = False
        for sub in when["any"]:
            acc = k_or(acc, eval_when_kleene(sub, ctx))
        return acc
    if "not" in when:
        return k_not(eval_when_kleene(when["not"], ctx))

    fld = when.get("field")
    op = when.get("op")
    rhs = when.get("value")
    if not fld or not op:
        raise ValueError(f"invalid predicate: {when!r}")

    lhs = resolve_dotted(ctx, fld)
    if op == "exists":
        return lhs is not None
    if op == "is_null":
        return lhs is None
    if lhs is None:
        return None  # Missing evidence stays UNKNOWN (never coerced to False)

    if op == "==":
        return lhs == rhs
    if op == "!=":
        return lhs != rhs
    if op == "<":
        return lhs < rhs
    if op == "<=":
        return lhs <= rhs
    if op == ">":
        return lhs > rhs
    if op == ">=":
        return lhs >= rhs
    if op == "in":
        return lhs in rhs if rhs is not None else None
    if op == "contains":
        return rhs in lhs
    if op == "startswith":
        return isinstance(lhs, str) and lhs.startswith(str(rhs))
    if op == "regex":
        return isinstance(lhs, str) and re.search(str(rhs), lhs) is not None
    raise ValueError(f"unsupported predicate op: {op!r}")


# ---------------------------------------------------------------------------
# Node & Tree Schema
# ---------------------------------------------------------------------------

VALID_KINDS = {"branch", "action", "stub"}
VALID_RISK = {"low", "medium", "high"}
VALID_SUPPRESSION_RISK = {"none", "low", "medium", "high"}


@dataclass
class Node:
    id: str
    kind: str
    label: str = ""
    branches: Optional[List[Dict[str, Any]]] = None
    default: Optional[str] = None
    action: Optional[Dict[str, Any]] = None
    stub: Optional[Dict[str, Any]] = None
    confidence: float = 1.0
    stats: Dict[str, Any] = field(default_factory=lambda: {"hits": 0, "accepts": 0, "overrides": 0})
    meta: Dict[str, Any] = field(default_factory=lambda: {"created_by": "human", "version": 1})

    def validate(self) -> "Node":
        if self.kind not in VALID_KINDS:
            raise ValueError(f"node {self.id}: invalid kind {self.kind!r}")
        if self.kind == "branch" and not self.branches and self.default is None:
            raise ValueError(f"node {self.id}: branch requires branches or default")
        if self.kind == "action":
            if not self.action or "tool" not in self.action:
                raise ValueError(f"node {self.id}: action requires tool")
            if self.action.get("risk", "medium") not in VALID_RISK:
                raise ValueError(f"node {self.id}: invalid risk")
            if self.action.get("suppression_risk", "none") not in VALID_SUPPRESSION_RISK:
                raise ValueError(f"node {self.id}: invalid suppression_risk")
        if self.kind == "stub" and not self.stub:
            raise ValueError(f"node {self.id}: stub requires stub block")
        return self

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        for k in ("branches", "default", "action", "stub"):
            if d.get(k) is None:
                d.pop(k, None)
        return d

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "Node":
        return cls(**{k: d[k] for k in d if k in cls.__dataclass_fields__})


@dataclass
class Tree:
    root: str
    nodes: Dict[str, Node]
    version: int = 1
    owner_scope: str = "local:tk:ops"
    history: List[Dict[str, Any]] = field(default_factory=list)

    def add_node(self, node: Node) -> str:
        node.validate()
        self.nodes[node.id] = node
        return node.id

    def validate(self) -> "Tree":
        if self.root not in self.nodes:
            raise ValueError(f"root {self.root!r} missing")
        for n in self.nodes.values():
            n.validate()
        for n in self.nodes.values():
            if n.kind == "branch":
                targets = [b["goto"] for b in (n.branches or [])]
                if n.default:
                    targets.append(n.default)
                for t in targets:
                    if t not in self.nodes:
                        raise ValueError(f"node {n.id} references missing node {t!r}")
        return self

    def to_dict(self) -> Dict[str, Any]:
        return {
            "version": self.version,
            "owner_scope": self.owner_scope,
            "root": self.root,
            "nodes": {k: v.to_dict() for k, v in self.nodes.items()},
            "history": self.history,
        }

    def bundle_cas(self) -> str:
        payload = {"root": self.root, "owner_scope": self.owner_scope, "nodes": {k: v.to_dict() for k, v in sorted(self.nodes.items())}}
        raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(raw).hexdigest()

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "Tree":
        return cls(
            root=d["root"],
            nodes={k: Node.from_dict(v) for k, v in d["nodes"].items()},
            version=d.get("version", 1),
            owner_scope=d.get("owner_scope", "local:tk:ops"),
            history=d.get("history", []),
        )


# ---------------------------------------------------------------------------
# Deterministic Traversal (Kleene UNKNOWN -> review, never silent fallthrough)
# ---------------------------------------------------------------------------

@dataclass
class Trace:
    path: List[Dict[str, Any]] = field(default_factory=list)
    actions: List[Dict[str, Any]] = field(default_factory=list)
    outcome: Literal["ok", "gap", "review", "max_steps"] = "ok"
    stub_id: Optional[str] = None
    reason: str = ""


def traverse(tree: Tree, context: Dict[str, Any], max_steps: int = 64) -> Trace:
    trace = Trace()
    nid: Optional[str] = tree.root
    seen = set()

    for _ in range(max_steps):
        if nid is None or nid in seen or nid not in tree.nodes:
            trace.outcome = "max_steps"
            return trace
        seen.add(nid)
        node = tree.nodes[nid]
        node.stats["hits"] = int(node.stats.get("hits", 0)) + 1

        if node.kind == "stub":
            trace.path.append({"node_id": nid, "kind": "stub"})
            trace.outcome = "gap"
            trace.stub_id = nid
            trace.reason = str((node.stub or {}).get("reason", "stub reached"))
            return trace

        if node.kind == "branch":
            saw_unknown = False
            for br in node.branches or []:
                val = eval_when_kleene(br.get("when"), context)
                if val is True:
                    trace.path.append({"node_id": nid, "kind": "branch", "matched": br.get("when")})
                    nid = br["goto"]
                    break
                if val is None:
                    saw_unknown = True
            else:
                if saw_unknown:
                    trace.path.append({"node_id": nid, "kind": "branch", "matched": "UNKNOWN"})
                    trace.outcome = "review"
                    trace.reason = "predicate evaluated to UNKNOWN (missing evidence); fail-closed to review"
                    return trace
                if node.default is not None:
                    trace.path.append({"node_id": nid, "kind": "branch", "matched": "default"})
                    nid = node.default
                    continue
                trace.outcome = "gap"
                trace.stub_id = nid
                trace.reason = "no branch matched and no default"
                return trace
            continue

        if node.kind == "action":
            act = dict(node.action or {})
            trace.path.append({"node_id": nid, "kind": "action"})
            trace.actions.append({"node_id": nid, **act})
            trace.outcome = "ok"
            return trace

    trace.outcome = "max_steps"
    return trace


# ---------------------------------------------------------------------------
# Proposal, Risk Gate (with suppression_risk & wildcard target guard), & Store
# ---------------------------------------------------------------------------

@dataclass
class Proposal:
    rationale: str
    risk: str
    reversible: bool
    nodes: List[Dict[str, Any]]
    wires: List[Dict[str, Any]]
    suppression_risk: str = "none"
    target: Optional[str] = None


@dataclass
class Policy:
    auto_approve_risk: str = "low"
    allowed_tools: Optional[set] = None

    def gate(self, proposal: Proposal, *, operator_token: Optional[str] = None) -> Literal["auto_approve", "require_approval", "reject"]:
        if not proposal.nodes and not proposal.wires:
            return "reject"
        # Reject wildcard concrete target bypasses (UAI_SPEC §3)
        if proposal.target is not None and ("*" in proposal.target or not proposal.target.strip()):
            return "reject"
        # Hard approval floor: high risk, high suppression_risk, or irreversible NEVER auto-merge
        if proposal.risk == "high" or proposal.suppression_risk == "high" or not proposal.reversible:
            return "require_approval"
        if self.allowed_tools is not None:
            for n in proposal.nodes:
                if n.get("kind") == "action" and n.get("action", {}).get("tool") not in self.allowed_tools:
                    return "reject"
        order = {"low": 0, "medium": 1, "high": 2}
        if order.get(proposal.risk, 2) <= order.get(self.auto_approve_risk, 0):
            return "auto_approve"
        return "require_approval"


def apply_proposal(tree: Tree, proposal: Proposal) -> Tree:
    for n in proposal.nodes:
        node = Node.from_dict(n)
        tree.add_node(node)
    for w in proposal.wires:
        src_id = w.get("from")
        if src_id not in tree.nodes:
            continue
        if "rewire_to" in w:
            for node in tree.nodes.values():
                if node.kind == "branch":
                    if node.default == src_id:
                        node.default = w["rewire_to"]
                    for br in node.branches or []:
                        if br.get("goto") == src_id:
                            br["goto"] = w["rewire_to"]
    tree.validate()
    return tree


class TreeStore:
    """Versioned vNNN.json persistence with diff and rollback."""

    def __init__(self, root: Path | str) -> None:
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def _current(self) -> Path:
        return self.root / "current.json"

    def _ver(self, n: int) -> Path:
        return self.root / f"v{n:03d}.json"

    def save(self, tree: Tree, reason: str = "update", actor: str = "system") -> Tree:
        tree.version += 1
        entry = {"version": tree.version, "ts": time.time(), "reason": reason, "actor": actor, "bundle_cas": tree.bundle_cas()}
        tree.history.append(entry)
        tree.validate()
        data = json.dumps(tree.to_dict(), indent=2)
        self._current().write_text(data, encoding="utf-8")
        self._ver(tree.version).write_text(data, encoding="utf-8")
        with (self.root / "history.log").open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(entry) + "\n")
        return tree

    def load(self) -> Tree:
        return Tree.from_dict(json.loads(self._current().read_text(encoding="utf-8")))

    def load_version(self, n: int) -> Tree:
        return Tree.from_dict(json.loads(self._ver(n).read_text(encoding="utf-8")))

    def versions(self) -> List[int]:
        out = []
        for p in self.root.glob("v*.json"):
            try:
                out.append(int(p.stem[1:]))
            except ValueError:
                pass
        return sorted(out)

    def diff(self, a: int, b: int) -> Dict[str, Any]:
        ta, tb = self.load_version(a), self.load_version(b)
        added = sorted(set(tb.nodes) - set(ta.nodes))
        removed = sorted(set(ta.nodes) - set(tb.nodes))
        changed = []
        for nid in sorted(set(ta.nodes) & set(tb.nodes)):
            da, db = ta.nodes[nid].to_dict(), tb.nodes[nid].to_dict()
            da.pop("stats", None)
            db.pop("stats", None)
            if da != db:
                changed.append(nid)
        return {"a": a, "b": b, "added": added, "removed": removed, "changed": changed}

    def rollback(self, to_version: int, actor: str = "operator") -> Tree:
        target = self.load_version(to_version)
        cur = self.versions()[-1] if self.versions() else 0
        target.version = cur
        return self.save(target, reason=f"rollback to v{to_version}", actor=actor)


def replay(tree: Tree, records: List[Dict[str, Any]]) -> Dict[str, Any]:
    passed = 0
    results = []
    for i, rec in enumerate(records):
        tr = traverse(tree, rec["context"])
        actual_tools = [a.get("tool") for a in tr.actions]
        ok = tr.outcome == rec.get("expected_outcome", "ok")
        if "expected_tools" in rec and actual_tools != rec["expected_tools"]:
            ok = False
        if ok:
            passed += 1
        results.append({"index": i, "ok": ok, "outcome": tr.outcome, "tools": actual_tools})
    return {"total": len(records), "passed": passed, "failed": len(records) - passed, "results": results}
