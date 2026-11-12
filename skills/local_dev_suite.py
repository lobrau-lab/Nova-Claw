#!/usr/bin/env python3
"""Trusted local-development helpers for Nova-Claw."""

from __future__ import annotations

import json
import re
import shutil
import sqlite3
import subprocess
from pathlib import Path
from typing import Any, Callable, Dict, Optional

import config
from core.harness import get_harness_profile
from core.workspace import validate_workspace_path
from skills.registry import Skill, SkillRegistry


def inspect_sqlite_database(path: str, query: str = "SELECT name FROM sqlite_master WHERE type='table' ORDER BY name", limit: int = 20) -> str:
    target = validate_workspace_path(Path(path).expanduser(), operation="read")
    if not target.is_file() or not query.lstrip().lower().startswith(("select", "pragma", "explain")):
        return "Error: database must be a file and query must be read-only SQL."
    try:
        with sqlite3.connect(f"file:{target}?mode=ro", uri=True) as conn:
            conn.row_factory = sqlite3.Row
            rows = [dict(row) for row in conn.execute(query).fetchmany(max(1, min(limit, 100)))]
        return json.dumps(rows, indent=2, default=str)
    except (OSError, sqlite3.Error) as exc:
        return f"Error inspecting database: {exc}"


def diagnose_ci(path: str = ".") -> str:
    root = validate_workspace_path(Path(path).expanduser(), operation="read")
    workflow_dir = root / ".github" / "workflows"
    workflows = []
    if workflow_dir.is_dir():
        workflows = [p.name for p in sorted(workflow_dir.iterdir()) if p.suffix in {".yml", ".yaml"}]
    return json.dumps({
        "root": str(root),
        "workflow_files": workflows,
        "has_pyproject": (root / "pyproject.toml").is_file(),
        "has_requirements": (root / "requirements.txt").is_file(),
        "has_tests": any(root.glob("test_*.py")),
    }, indent=2)


def scaffold_project(path: str, kind: str = "python") -> str:
    root = validate_workspace_path(Path(path).expanduser(), operation="write")
    if kind != "python":
        return "Error: only the python scaffold is currently supported."
    if root.exists() and any(root.iterdir()):
        return f"Error: scaffold target is not empty: {root}"
    root.mkdir(parents=True, exist_ok=True)
    (root / "src").mkdir()
    (root / "tests").mkdir()
    (root / "README.md").write_text(f"# {root.name}\n\nNova-Claw Python project.\n", encoding="utf-8")
    (root / "src" / "__init__.py").write_text("", encoding="utf-8")
    (root / "tests" / "test_smoke.py").write_text("def test_smoke():\n    assert True\n", encoding="utf-8")
    return f"Created Python project scaffold at {root}"


def generate_test_stub(target: str) -> str:
    source = validate_workspace_path(Path(target).expanduser(), operation="read")
    if not source.is_file() or source.suffix != ".py":
        return "Error: target must be an existing Python file."
    test_path = source.parent / f"test_{source.stem}.py"
    if test_path.exists():
        return f"Error: test file already exists: {test_path}"
    test_path.write_text(
        f"import {source.stem}\n\n\ndef test_{source.stem}_imports():\n    assert {source.stem}\n",
        encoding="utf-8",
    )
    return f"Created test stub at {test_path}"


def benchmark_models() -> str:
    rows = []
    for name, entry in config.MODEL_CATALOG.items():
        profile = get_harness_profile(entry["repo_id"])
        rows.append({
            "name": name,
            "variant": entry.get("variant", name),
            "repo_id": entry["repo_id"],
            "family": profile.family,
            "temperature": profile.temperature,
            "kv_cache_slots": profile.kv_cache_slots,
            "recommended": name == "qwen3.5",
        })
    return json.dumps({"preferred": "qwen3.5", "models": rows}, indent=2)


def github_operation(
    action: str,
    repo: str = "",
    number: str = "",
    title: str = "",
    body: str = "",
    approval: Optional[Callable[[str, str], bool]] = None,
) -> str:
    if not shutil.which("gh"):
        return "Error: GitHub CLI (gh) is not installed."
    if repo and not re.fullmatch(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", repo):
        return "Error: repo must use OWNER/NAME format."
    read_actions = {"repo_view", "issue_list", "pr_list", "pr_view"}
    write_actions = {"issue_create", "pr_create"}
    if action not in read_actions | write_actions:
        return "Error: unsupported GitHub action."
    if action in write_actions and (approval is None or not approval(f"github:{action}", f"{repo} {title}")):
        return "Error: GitHub write requires interactive approval."
    target = ["repo", "view", repo] if action == "repo_view" else ["issue", "list"] if action == "issue_list" else ["pr", "list"] if action == "pr_list" else ["pr", "view", number] if action == "pr_view" else ["issue", "create", "--title", title, "--body", body] if action == "issue_create" else ["pr", "create", "--title", title, "--body", body]
    if repo:
        target.extend(["--repo", repo])
    try:
        result = subprocess.run(["gh", *target], capture_output=True, text=True, timeout=30, check=False)
        return (result.stdout or result.stderr).strip() or "GitHub operation completed."
    except OSError as exc:
        return f"Error running gh: {exc}"


def register_local_dev_skills(registry: SkillRegistry, approval: Optional[Callable[[str, str], bool]] = None) -> None:
    registry.register(Skill("inspect_database", "Inspect a SQLite database with read-only SQL.", {
        "type": "object", "properties": {"path": {"type": "string"}, "query": {"type": "string"}, "limit": {"type": "integer", "minimum": 1, "maximum": 100}}, "required": ["path"], "additionalProperties": False,
    }, inspect_sqlite_database))
    registry.register(Skill("diagnose_ci", "Inspect local CI workflow and project test configuration.", {
        "type": "object", "properties": {"path": {"type": "string"}}, "additionalProperties": False,
    }, diagnose_ci))
    registry.register(Skill("scaffold_project", "Create a minimal empty Python project scaffold inside an approved workspace.", {
        "type": "object", "properties": {"path": {"type": "string"}, "kind": {"type": "string", "enum": ["python"]}}, "required": ["path"], "additionalProperties": False,
    }, scaffold_project))
    registry.register(Skill("generate_test_stub", "Create a minimal test stub for an existing Python module.", {
        "type": "object", "properties": {"target": {"type": "string"}}, "required": ["target"], "additionalProperties": False,
    }, generate_test_stub))
    registry.register(Skill("benchmark_models", "Report configured model variants and the preferred capable model.", {"type": "object", "properties": {}, "additionalProperties": False}, benchmark_models))
    registry.register(Skill("github_operation", "Run an approved read-only or explicitly approved GitHub CLI operation.", {
        "type": "object", "properties": {"action": {"type": "string"}, "repo": {"type": "string"}, "number": {"type": "string"}, "title": {"type": "string"}, "body": {"type": "string"}}, "required": ["action"], "additionalProperties": False,
    }, lambda **kwargs: github_operation(approval=approval, **kwargs)))
