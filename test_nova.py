#!/usr/bin/env python3
"""
Nova-Claw - Comprehensive Acceptance & Unit Test Suite
Validates all 10 core invariants and capabilities on Apple Silicon architecture.
"""

import sys
import os
import time
import json
import shutil
import tempfile
from pathlib import Path
from unittest.mock import patch

# Add project root to sys.path
sys.path.insert(0, str(Path(__file__).parent))

import config
from core.telemetry import get_system_metrics
from core.throttling import calculate_asymptotic_delay, UnifiedMemoryGovernor
from core.lease import ResourceLease
from core.classifier import classify_failure, CLASS_WORKSPACE_VIOLATION, CLASS_COMMAND_NOT_FOUND
from core.repair import select_repair_strategy
from core.runner import ExecutionGovernor, WorkspaceViolationError
from core.job_store import JobStore
from memory.db import MemoryStore
from skills.registry import SkillRegistry, Skill
from skills.author import SkillAuthor
from tools.web_search import should_search_online
from tools.system import clean_system_caches, get_system_health
from control.macos_bridge import ComputerController
from training.dataset import DatasetBuilder
from training.trainer import ModelTrainer
from core.harness import get_harness_profile
from benchmarks.harness_benchmark import run_benchmark

def run_test(name, fn):
    print(f"▶ RUNNING {name}...", end=" ")
    try:
        fn()
        print("\033[1;32m✔ PASS\033[0m")
        return True
    except Exception as e:
        print(f"\033[1;31m✖ FAIL\033[0m\n  Error: {e}")
        import traceback
        traceback.print_exc()
        return False


def temporary_workspace():
    return tempfile.TemporaryDirectory(dir=Path(__file__).parent)


def test_telemetry_and_memory():
    metrics = get_system_metrics()
    assert "total_ram_mb" in metrics
    assert "used_ram_mb" in metrics
    assert "avail_ram_mb" in metrics
    assert metrics["total_ram_mb"] > 0

def test_asymptotic_backpressure():
    # Test near-empty (headroom ~0.9)
    delay, headroom = calculate_asymptotic_delay(3000, 30000, base_delay=0.05)
    assert round(headroom, 2) == 0.90
    assert delay < 0.1

    # Test near-boundary (headroom ~0.01)
    delay_tight, headroom_tight = calculate_asymptotic_delay(29700, 30000, base_delay=0.05)
    assert round(headroom_tight, 2) == 0.01
    assert delay_tight >= 4.5  # Scales asymptotically toward infinity

def test_atomic_resource_lease():
    lease1 = ResourceLease(resource_name="test_metal", owner="worker_1", timeout=1.0)
    assert lease1.acquire(blocking=False)

    # Secondary lease must fail non-blocking
    lease2 = ResourceLease(resource_name="test_metal", owner="worker_2", timeout=0.1)
    assert not lease2.acquire(blocking=False)

    lease1.release()
    assert lease2.acquire(blocking=True)
    lease2.release()

def test_deterministic_classifier():
    c1 = classify_failure(exit_code=127, stderr="/bin/bash: nonexistent_cmd: command not found")
    assert c1 == CLASS_COMMAND_NOT_FOUND

    c2 = classify_failure(exit_code=1, stderr="WorkspaceViolationError: Path outside approved workspace")
    assert c2 == CLASS_WORKSPACE_VIOLATION

def test_execution_governor_boundaries():
    with temporary_workspace() as tmp:
        root = Path(tmp)
        with patch.object(config, "WORKSPACE_ROOTS", [root]):
            gov = ExecutionGovernor(job_store=JobStore(root / "jobs.db"))
            # Illegal path outside workspace roots
            res = gov.run(command="echo hello", working_directory="/System/Library")
            assert res.status == "BLOCKED"
            assert res.failure_class == CLASS_WORKSPACE_VIOLATION

            # Legal execution inside approved root
            res_ok = gov.run(command="echo 'Nova-Claw Active'", working_directory=str(root))
            assert res_ok.success()
            assert "Nova-Claw Active" in res_ok.stdout
            stored = gov.store.get_job(res_ok.job_id)
            assert stored is not None and stored["status"] == "COMPLETE"

def test_memory_retention_and_traces():
    with temporary_workspace() as tmp:
        store = MemoryStore(Path(tmp) / "memory.db")
        m_id = store.add_memory("User prefers dark mode and Python 3.12", category="preference", importance=8.0)
        assert m_id > 0

        results = store.search_memories("prefers dark mode")
        assert len(results) > 0
        assert "dark mode" in results[0]["content"]

        t_id = store.record_trace(prompt="open safari", completion="Opened Safari", tool_name="computer_control", success=True)
        assert t_id > 0

def test_autonomous_skill_creation():
    with temporary_workspace() as tmp:
        skills_dir = Path(tmp) / "skills"
        skills_dir.mkdir()
        with patch.object(config, "SKILLS_DIR", skills_dir):
            reg = SkillRegistry(skills_dir=skills_dir)
            author = SkillAuthor(registry=reg, store=MemoryStore(Path(tmp) / "memory.db"), allow_install=True)

            res = author.generate_and_install_skill(
                name="unit_converter",
                description="Converts kilometers to miles",
                parameters={
                    "type": "object",
                    "properties": {"km": {"type": "number"}},
                    "required": ["km"]
                },
                implementation_code="km_val = kwargs.get('km', 0)\nreturn f'{km_val} km = {km_val * 0.621371:.2f} miles'"
            )
            assert res["success"]
            assert "unit_converter" in [d["function"]["name"] for d in reg.list_definitions()]
            ans = reg.execute("unit_converter", {"km": 10})
            assert "6.21 miles" in ans

def test_computer_controller_and_system():
    ctrl = ComputerController()
    with patch("control.macos_bridge.run_applescript", return_value=(True, "")):
        res = ctrl.set_system_volume(40)
        assert "Volume set" in res

        notif = ctrl.show_notification("Nova Test", "System operational")
        assert "Notification" in notif

    health = get_system_health()
    assert "unified_ram_used_mb" in health
    assert "disk_free_gb" in health

def test_training_pipeline():
    with tempfile.TemporaryDirectory() as tmp:
        builder = DatasetBuilder(store=MemoryStore(Path(tmp) / "memory.db"))
        tmp_data = Path(tmp) / "training" / "test_train.jsonl"
        count = builder.export_chatml_jsonl(tmp_data)
        assert count >= 0
        assert tmp_data.exists()

def test_agent_coding_tools_and_parser():
    from voice.assistant import NovaVoiceAssistant
    with temporary_workspace() as tmp:
        root = Path(tmp)
        with patch.object(config, "DB_PATH", root / "memory.db"), \
                patch.object(config, "INDEX_DB_PATH", root / "index.db"), \
                patch.object(config, "WORKSPACE_ROOTS", [root]), \
                patch("core.job_store.DEFAULT_JOB_DB_PATH", root / "jobs.db"):
            assistant = NovaVoiceAssistant()
            # Registered tools are indexed with provenance for retrieval
            assert "read_file" in assistant.registry.execute("search_index", {"query": "read_file", "index": "tools"})
            # Nested JSON tool call extraction
            nested = '{"tool": "create_new_skill", "arguments": {"name": "x", "parameters": {"type": "object"}}}'
            calls = assistant.residency._extract_tool_calls(nested)
            assert len(calls) == 1 and calls[0]["function"]["arguments"]["parameters"]["type"] == "object"

            # Workspace file write, read, edit, grep
            tmp_file = root / "nova_tool_test.txt"
            assert "Wrote" in assistant.registry.execute("write_file", {"path": str(tmp_file), "content": "alpha\nbeta\n"})
            assert "1: alpha" in assistant.registry.execute("read_file", {"path": str(tmp_file)})
            assert "Updated" in assistant.registry.execute("edit_file", {"path": str(tmp_file), "old_string": "beta", "new_string": "gamma"})
            assert "gamma" in assistant.registry.execute("grep_content", {"pattern": "gamma", "path": str(tmp_file)})

def test_harness_boundary_and_profiles():
    assert get_harness_profile("gemma-31b").family == "gemma"
    assert get_harness_profile("unknown-model").family == "default"
    result = run_benchmark()
    assert result["passed"] == result["total"], result

def test_edit_failures_are_recoverable_and_safe():
    from voice.assistant import NovaVoiceAssistant
    with temporary_workspace() as tmp:
        root = Path(tmp)
        with patch.object(config, "DB_PATH", root / "memory.db"), \
                patch.object(config, "INDEX_DB_PATH", root / "index.db"), \
                patch.object(config, "WORKSPACE_ROOTS", [root]), \
                patch("core.job_store.DEFAULT_JOB_DB_PATH", root / "jobs.db"):
            assistant = NovaVoiceAssistant()
            outside = Path("/etc/hosts")
            denied = assistant.registry.execute("read_file", {"path": str(outside)})
            assert denied.startswith("Error executing tool 'read_file'")
            target = root / "nova_edit_test.txt"
            target.write_text("alpha\nbeta\n", encoding="utf-8")
            failed = assistant.registry.execute("edit_file", {
                "path": str(target), "old_string": "missing", "new_string": "x"
            })
            assert "re-read the file" in failed
            duplicate = assistant.registry.execute("edit_file", {
                "path": str(target), "old_string": "a", "new_string": "x"
            })
            assert "not unique" in duplicate

if __name__ == "__main__":
    tests = [
        ("Telemetry & System Metrics", test_telemetry_and_memory),
        ("Asymptotic Memory Throttling", test_asymptotic_backpressure),
        ("Atomic Resource Leasing", test_atomic_resource_lease),
        ("Deterministic Failure Classifier", test_deterministic_classifier),
        ("Execution Governor & Workspace Boundaries", test_execution_governor_boundaries),
        ("Memory Retention & Trace Logging", test_memory_retention_and_traces),
        ("Autonomous Skill & Plugin Creation", test_autonomous_skill_creation),
        ("Computer Control & System Maintenance", test_computer_controller_and_system),
        ("Training Dataset Pipeline", test_training_pipeline),
        ("Agent Coding Tools & Nested Tool Parser", test_agent_coding_tools_and_parser),
        ("Harness Boundary & Model Profiles", test_harness_boundary_and_profiles),
        ("Recoverable Edits & Read Safety", test_edit_failures_are_recoverable_and_safe),
    ]

    all_ok = True
    print("\n=======================================================")
    print(" 🐺 RUNNING NOVA-CLAW TEST SUITE (APPLE SILICON M5)")
    print("=======================================================")
    for name, fn in tests:
        if not run_test(name, fn):
            all_ok = False

    print("=======================================================")
    if all_ok:
        print(f"\033[1;32m★★★ ALL {len(tests)} ACCEPTANCE TESTS PASSED CLEANLY ★★★\033[0m\n")
        sys.exit(0)
    else:
        print("\033[1;31m✗ SOME TESTS FAILED\033[0m\n")
        sys.exit(1)
