#!/usr/bin/env python3
"""
core/self_improve.py — Closed-loop self-inspection and test-gated self-patching.

Validates any self-edit inside `config.APP_DIR` by:
1. Promoting a `CandidateDelta` through `ArbiterStore` (when Supervisor is active).
2. Applying the exact string replacement.
3. Running the targeted `unittest` modules.
4. Automatically restoring the original file and rolling back the Arbiter epoch on failure.
"""
from __future__ import annotations

import os
import subprocess
import sys
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import config
from core.arbiter import ArbiterStore, CandidateDelta, EffectIntent
from core.residency import diagnose_evr_generation


def self_inspect(*, arbiter: Optional[ArbiterStore] = None) -> Dict[str, Any]:
    """Return a structured summary of Nova-Claw's codebase, tests, Arbiter state, and EVR health."""
    root = _repo_root()
    py_files = [
        str(p.relative_to(root))
        for p in sorted(root.rglob("*.py"))
        if "venv" not in p.parts and "__pycache__" not in p.parts
    ]
    test_files = [f for f in py_files if Path(f).name.startswith("test_")]
    return {
        "app_dir": str(root),
        "model": config.DEFAULT_MODEL,
        "backend": config.MODEL_BACKEND,
        "python_modules": len(py_files),
        "test_modules": len(test_files),
        "evr": None if os.getenv("NOVA_SKIP_EVR_DIAGNOSTIC") == "1" else diagnose_evr_generation(),
        "arbiter_metrics": arbiter.get_metrics() if arbiter is not None else None,
    }


def self_patch_with_gate(
    relative_path: str,
    old_string: str,
    new_string: str,
    *,
    test_modules: Sequence[str] = ("test_config_import",),
    arbiter: Optional[ArbiterStore] = None,
    timeout: float = 60.0,
) -> Dict[str, Any]:
    """Apply an exact edit inside the repository, run `unittest`, and rollback automatically if tests fail."""
    root = _repo_root().resolve()
    target = (root / relative_path).resolve()
    if root not in target.parents and target != root:
        raise PermissionError(f"self_patch target escapes the repository: {relative_path}")
    if not target.is_file():
        raise FileNotFoundError(f"self_patch target not found: {target}")

    original = target.read_text(encoding="utf-8")
    count = original.count(old_string)
    if count != 1:
        raise ValueError(f"old_string must match uniquely in {relative_path} (found {count} matches)")

    pre_epoch: Optional[int] = None
    outbox_id: Optional[int] = None
    worker_id = f"self-patch-{uuid.uuid4().hex[:6]}"
    if arbiter is not None:
        base_epoch, cur_state = arbiter.get_state()
        pre_epoch = base_epoch
        cand_id = f"self-patch-{uuid.uuid4().hex[:8]}"
        promo = arbiter.promote_candidate(
            CandidateDelta(
                candidate_id=cand_id,
                base_epoch=base_epoch,
                new_state={**cur_state, "last_self_patch": relative_path},
                intents=(
                    EffectIntent(
                        effect_type="self_patch",
                        payload={"path": relative_path, "tests": list(test_modules)},
                        idempotent=False,
                        target_resource=relative_path,
                        initiator="self_improve",
                    ),
                ),
            ),
            invariant_fn=lambda _cur, c: (bool(c.new_state.get("last_self_patch")), "empty_target"),
        )
        if promo.status != "PROMOTED":
            return {"status": "REJECTED", "reason": f"{promo.status}: {promo.reason}", "rolled_back": False}
        claimed = arbiter.claim_outbox_effects(worker_id, limit=5)
        row = next((r for r in claimed if r["id"] in promo.outbox_ids), None)
        outbox_id = int(row["id"]) if row else None

    target.write_text(original.replace(old_string, new_string, 1), encoding="utf-8")
    cmd = [sys.executable, "-m", "unittest", *list(test_modules)]
    try:
        proc = subprocess.run(cmd, cwd=str(root), capture_output=True, text=True, timeout=timeout)
        passed = proc.returncode == 0
        output = (proc.stdout or proc.stderr or "").strip()[-800:]
    except Exception as exc:
        passed = False
        output = str(exc)

    if not passed:
        target.write_text(original, encoding="utf-8")
        if arbiter is not None and pre_epoch is not None:
            if outbox_id is not None:
                arbiter.complete_outbox_effect(outbox_id, worker_id, success=False, error=output, error_class="TestFailure")
            arbiter.rollback_to_epoch(pre_epoch)
        return {
            "status": "ROLLED_BACK",
            "path": relative_path,
            "tests": list(test_modules),
            "rolled_back": True,
            "output": output,
        }

    if arbiter is not None and outbox_id is not None:
        arbiter.complete_outbox_effect(outbox_id, worker_id, success=True, result={"path": relative_path})
    return {
        "status": "PROMOTED",
        "path": relative_path,
        "tests": list(test_modules),
        "rolled_back": False,
        "output": output,
    }


def _repo_root() -> Path:
    return Path(__file__).resolve().parent.parent


def record_experience(action: str, outcome: str, *, success: bool, detail: str = "") -> Path:
    """Append a structured outcome entry to the Hermes-style experience ledger (quarantined from weights)."""
    import json
    import time

    ledger = config.APP_DIR / "experience_ledger.jsonl"
    ledger.parent.mkdir(parents=True, exist_ok=True)
    row = {
        "ts": time.time(),
        "action": action,
        "outcome": outcome,
        "success": bool(success),
        "detail": detail[:600],
    }
    with ledger.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    return ledger


def run_janitor(*, max_age_hours: float = 24.0) -> Dict[str, Any]:
    """Safely clear Python caches and stale temp staging files without touching active models or weights."""
    import shutil
    import time

    removed = 0
    freed_bytes = 0
    cutoff = time.time() - max_age_hours * 3600.0

    evr_root = Path(os.getenv("NOVA_EVR_ROOT", str(_repo_root().parent / "evr-universe"))).expanduser()
    for root in (_repo_root(), evr_root):
        if not root.is_dir():
            continue
        for cache_dir in list(root.rglob("__pycache__")) + list(root.rglob(".pytest_cache")):
            if "venv" in cache_dir.parts:
                continue
            try:
                size = sum(f.stat().st_size for f in cache_dir.rglob("*") if f.is_file())
                shutil.rmtree(cache_dir, ignore_errors=True)
                removed += 1
                freed_bytes += size
            except OSError:
                continue

    for item in Path("/tmp").glob("nova_*"):
        try:
            if item.stat().st_mtime < cutoff:
                if item.is_dir():
                    size = sum(f.stat().st_size for f in item.rglob("*") if f.is_file())
                    shutil.rmtree(item, ignore_errors=True)
                else:
                    size = item.stat().st_size
                    item.unlink(missing_ok=True)
                removed += 1
                freed_bytes += size
        except OSError:
            continue

    return {
        "status": "OK",
        "removed_entries": removed,
        "freed_mb": round(freed_bytes / (1024 * 1024), 2),
    }


def run_solo_level() -> Dict[str, Any]:
    """Self-analysis audit: runs unit tests, checks evrd/ACE Studio/ledger, and writes improvement report."""
    import json
    import time
    import urllib.request

    root = _repo_root()
    test_cmd = [sys.executable, "-m", "unittest", "test_command_policy", "test_tool_contracts", "test_nova"]
    proc = subprocess.run(test_cmd, cwd=str(root), capture_output=True, text=True, timeout=120)
    tests_ok = proc.returncode == 0

    evrd_ok = False
    try:
        tok_file = Path.home() / ".evr" / "auth_token"
        headers = {"Authorization": f"Bearer {tok_file.read_text().strip()}"} if tok_file.is_file() else {}
        req = urllib.request.Request(f"{config.OMLX_URL}/v1/models", headers=headers, method="GET")
        with urllib.request.urlopen(req, timeout=3) as resp:
            evrd_ok = resp.status == 200
    except Exception:
        evrd_ok = False

    ace_mcp_ok = Path("/Applications/ACE Studio.app/Contents/Helpers/ace-mcp-server").exists()
    ace_cli_ok = Path("/Applications/ACE Studio.app/Contents/Helpers/acestudio-cli").exists()

    recommendations: List[Dict[str, Any]] = []
    if not tests_ok:
        recommendations.append({"id": "fix_tests", "action": "manual_review", "detail": (proc.stderr or proc.stdout)[-400:]})
    if not evrd_ok:
        recommendations.append({"id": "start_evrd", "action": "check_evrd", "detail": f"evrd not reachable at {config.OMLX_URL}"})
    if not ace_mcp_ok or not ace_cli_ok:
        recommendations.append({"id": "check_ace", "action": "check_ace", "detail": "ACE Studio helper binary missing"})
    if not recommendations:
        recommendations.append({"id": "healthy", "action": "noop", "detail": "All core checks passed."})

    report = {
        "generated_at": time.time(),
        "tests_ok": tests_ok,
        "evrd_ok": evrd_ok,
        "ace_mcp_ok": ace_mcp_ok,
        "ace_cli_ok": ace_cli_ok,
        "recommendations": recommendations,
    }
    json_path = config.APP_DIR / "solo_level_report.json"
    json_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    md_path = config.ensure_desktop_storage_dir() / "solo_level_report.md"
    md_lines = [
        "# Nova-Claw Solo-Level Report",
        f"- Tests OK: `{tests_ok}`",
        f"- evrd (`{config.OMLX_URL}`): `{evrd_ok}`",
        f"- ACE Studio MCP / CLI: `{ace_mcp_ok}` / `{ace_cli_ok}`",
        "",
        "## Recommendations",
        *[f"- **{r['id']}** (`{r['action']}`): {r['detail']}" for r in recommendations],
    ]
    md_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    record_experience("solo_level", "completed", success=tests_ok, detail=str(json_path))
    return {**report, "report_json": str(json_path), "report_md": str(md_path)}


def run_update_from_report() -> Dict[str, Any]:
    """Execute safe queued recommendations from the latest /solo-level report."""
    import json

    json_path = config.APP_DIR / "solo_level_report.json"
    if not json_path.is_file():
        return {"status": "NO_REPORT", "detail": "Run /solo-level first to generate a report."}
    report = json.loads(json_path.read_text(encoding="utf-8"))
    applied: List[str] = []
    skipped: List[str] = []
    for rec in report.get("recommendations", []):
        action = rec.get("action")
        if action == "self_patch" and rec.get("path") and rec.get("old_string") and rec.get("new_string"):
            res = self_patch_with_gate(rec["path"], rec["old_string"], rec["new_string"])
            applied.append(f"{rec['id']}: {res['status']}")
        elif action == "noop":
            applied.append("healthy: no patches needed")
        else:
            skipped.append(f"{rec.get('id')}: {rec.get('detail')}")
    return {"status": "OK", "applied": applied, "skipped": skipped}


def run_github_sync(*, message: str = "chore: solo-level verified update") -> Dict[str, Any]:
    """Run unit tests, then stage/commit/push Nova-Claw changes to origin main (never force-pushing)."""
    root = _repo_root()
    test_proc = subprocess.run(
        [sys.executable, "-m", "unittest", "test_command_policy", "test_tool_contracts", "test_nova"],
        cwd=str(root),
        capture_output=True,
        text=True,
        timeout=120,
    )
    if test_proc.returncode != 0:
        return {"status": "ABORTED_TEST_FAILURE", "detail": (test_proc.stderr or test_proc.stdout)[-500:]}

    status = subprocess.run(["git", "status", "--porcelain"], cwd=str(root), capture_output=True, text=True, timeout=15)
    if status.stdout.strip():
        subprocess.run(["git", "add", "-A"], cwd=str(root), check=False, timeout=15)
        subprocess.run(["git", "commit", "-m", message], cwd=str(root), capture_output=True, text=True, timeout=30)

    push = subprocess.run(["git", "push", "origin", "main"], cwd=str(root), capture_output=True, text=True, timeout=60)
    return {
        "status": "PUSHED" if push.returncode == 0 else "PUSH_FAILED",
        "stdout": push.stdout.strip(),
        "stderr": push.stderr.strip(),
    }
