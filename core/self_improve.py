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

import subprocess
import sys
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import config
from core.arbiter import ArbiterStore, CandidateDelta, EffectIntent


def self_inspect(*, arbiter: Optional[ArbiterStore] = None) -> Dict[str, Any]:
    """Return a structured summary of Nova-Claw's codebase, tests, and Arbiter state."""
    root = Path(config.APP_DIR).resolve()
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
    """Apply an exact edit inside `APP_DIR`, run `unittest`, and rollback automatically if tests fail."""
    root = Path(config.APP_DIR).resolve()
    target = (root / relative_path).resolve()
    if root not in target.parents and target != root:
        raise PermissionError(f"self_patch target escapes APP_DIR: {relative_path}")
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
