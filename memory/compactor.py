#!/usr/bin/env python3
"""
Nova-Claw - Continuous Knowledge Compactor & Thematic Synthesizer
Monitors workspaces, digests documents, and synthesizes cross-file knowledge
under strict asymptotic memory backpressure.
"""

import argparse
import hashlib
import os
import sys
import time
from pathlib import Path
from typing import Optional

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config
from core.residency import ModelResidencyManager
from core.throttling import UnifiedMemoryGovernor
from core.workspace import WorkspaceViolationError, validate_workspace_path
from memory.db import MemoryStore


def hash_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()


class ContinuousCompactor:
    def __init__(self, instruction: Optional[str] = None):
        self.store = MemoryStore()
        self.governor = UnifiedMemoryGovernor()
        self.residency = ModelResidencyManager()
        self.instruction = (
            instruction if instruction is not None else os.getenv("NOVA_COMPACTOR_INSTRUCTION", "")
        ).strip()
        self.running = False

    def compact_single_file(self, path: Path) -> Optional[str]:
        if not path.is_file() or path.stat().st_size > 5 * 1024 * 1024:
            return None

        # Apply backpressure before heavy work
        self.governor.throttle()

        current_hash = hash_file(path)
        with self.store.get_connection() as conn:
            row = conn.execute(
                "SELECT file_hash FROM file_compaction WHERE file_path = ?",
                (str(path),)
            ).fetchone()
            if row and row["file_hash"] == current_hash:
                return None  # Already up to date

        # Read text content
        try:
            with open(path, "r", encoding="utf-8", errors="ignore") as f:
                content = f.read(8000)
        except Exception:
            return None

        inst = getattr(self, "instruction", "")
        if inst:
            prompt = f"{inst}\n\nFile '{path.name}':\n\n{content}"
        else:
            prompt = f"Analyze file '{path.name}' and provide a dense 3-point technical summary of its purpose, logic, and exports:\n\n{content}"

        summary = ""
        try:
            resp = self.residency.chat([{"role": "user", "content": prompt}])
            summary = resp.get("message", {}).get("content", "").strip()
        except Exception:
            # Fallback extraction if model busy
            summary = f"File {path.name} ({path.stat().st_size} bytes). Suffix: {path.suffix}"

        timestamp = time.time()
        with self.store.get_connection() as conn:
            conn.execute(
                """INSERT OR REPLACE INTO file_compaction (file_path, file_hash, file_type, summary, timestamp)
                   VALUES (?, ?, ?, ?, ?)""",
                (str(path), current_hash, path.suffix, summary, timestamp)
            )
            conn.execute(
                "INSERT INTO memories (timestamp, category, content, importance) VALUES (?, ?, ?, ?)",
                (timestamp, "file_knowledge", f"[{path.name}] {summary}", 6.0)
            )
        return summary

    def run_sweep(self) -> int:
        compacted = 0
        for configured_root in config.COMPACTOR_ROOTS:
            try:
                root_path = validate_workspace_path(configured_root, operation="scan")
            except WorkspaceViolationError:
                continue
            if not root_path.is_dir() or root_path == Path("/tmp").resolve():
                continue
            for root, dirs, files in os.walk(root_path):
                # Prune noisy directories
                dirs[:] = [d for d in dirs if d not in (".git", "node_modules", ".venv", "venv", "__pycache__", ".deepclaw")]
                for fname in files:
                    if fname.endswith((".py", ".go", ".js", ".ts", ".md", ".json", ".txt", ".sh", ".toml", ".yaml")):
                        full_path = Path(root) / fname
                        try:
                            full_path = full_path.resolve()
                            full_path.relative_to(root_path)
                        except (OSError, ValueError):
                            continue
                        try:
                            if self.compact_single_file(full_path):
                                compacted += 1
                        except Exception:
                            pass
        return compacted

    def synthesize_round(self) -> Optional[str]:
        with self.store.get_connection() as conn:
            rows = conn.execute(
                "SELECT file_path, summary FROM file_compaction ORDER BY RANDOM() LIMIT 6"
            ).fetchall()

        if len(rows) < 2:
            return None

        items = "\n".join([f"- {Path(r['file_path']).name}: {r['summary']}" for r in rows])
        inst = getattr(self, "instruction", "")
        if inst:
            prompt = f"{inst}\n\nSynthesize a cohesive style guide and actionable writing instructions from these summaries:\n{items}"
            topic = "Creative Style Synthesis"
        else:
            prompt = f"Synthesize these system files into an architectural insight:\n{items}"
            topic = "System Architecture"
        try:
            try:
                resp = self.residency.chat([{"role": "user", "content": prompt}], max_tokens=2048)
            except TypeError:
                resp = self.residency.chat([{"role": "user", "content": prompt}])
            synthesis = resp.get("message", {}).get("content", "").strip()
            sources = ", ".join([Path(r["file_path"]).name for r in rows])
            with self.store.get_connection() as conn:
                conn.execute(
                    "INSERT INTO thematic_synthesis (topic, synthesis, sources, timestamp) VALUES (?, ?, ?, ?)",
                    (topic, synthesis, sources, time.time())
                )
            return synthesis
        except Exception:
            return None


def main() -> None:
    parser = argparse.ArgumentParser(description="Nova-Claw Continuous Compactor Loop")
    parser.add_argument("--interval", type=int, default=60, help="Seconds between sweep rounds")
    parser.add_argument("--once", action="store_true", help="Run one sweep + synthesis round and exit")
    parser.add_argument("--instruction", type=str, default=None, help="Custom summarization/synthesis instruction")
    args = parser.parse_args()

    compactor = ContinuousCompactor(instruction=args.instruction)
    print(f"ContinuousCompactor started (backend={compactor.residency.backend}, model={compactor.residency.model_name}, roots={len(config.COMPACTOR_ROOTS)})", flush=True)
    while True:
        count = compactor.run_sweep()
        synthesis = compactor.synthesize_round()
        print(f"[compactor] compacted={count} synthesis={'yes' if synthesis else 'none'}", flush=True)
        if synthesis:
            print(synthesis, flush=True)
        if args.once:
            break
        time.sleep(max(1, args.interval))


if __name__ == "__main__":
    main()
