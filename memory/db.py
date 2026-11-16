#!/usr/bin/env python3
"""
Nova-Claw - SQLite WAL Memory Retention Engine
Persistent episodic, thematic, file compaction, and training trace registry.
"""

import sqlite3
import time
from pathlib import Path
from typing import List, Dict, Any, Optional
import config

SCHEMA = """
CREATE TABLE IF NOT EXISTS memories (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    timestamp REAL,
    category TEXT,
    content TEXT,
    importance REAL DEFAULT 5.0
);

CREATE TABLE IF NOT EXISTS file_compaction (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    file_path TEXT UNIQUE,
    file_hash TEXT,
    file_type TEXT,
    summary TEXT,
    timestamp REAL
);

CREATE TABLE IF NOT EXISTS thematic_synthesis (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    topic TEXT,
    synthesis TEXT,
    sources TEXT,
    timestamp REAL
);

CREATE TABLE IF NOT EXISTS training_traces (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    prompt TEXT,
    completion TEXT,
    tool_name TEXT,
    tool_args TEXT,
    tool_result TEXT,
    success INTEGER,
    score REAL DEFAULT 1.0,
    timestamp REAL
);

CREATE TABLE IF NOT EXISTS skills_ledger (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT UNIQUE,
    description TEXT,
    code TEXT,
    enabled INTEGER DEFAULT 1,
    created_at REAL
);

CREATE INDEX IF NOT EXISTS idx_memories_ts ON memories(timestamp);
CREATE INDEX IF NOT EXISTS idx_compaction_path ON file_compaction(file_path);
CREATE INDEX IF NOT EXISTS idx_training_success ON training_traces(success);

CREATE TABLE IF NOT EXISTS harness_traces (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    tool_name TEXT,
    valid INTEGER,
    success INTEGER,
    duration_ms REAL,
    error TEXT,
    timestamp REAL
);

CREATE INDEX IF NOT EXISTS idx_harness_trace_tool ON harness_traces(tool_name);
"""


class _ClosingConnection(sqlite3.Connection):
    def __exit__(self, exc_type, exc_value, traceback):
        try:
            return super().__exit__(exc_type, exc_value, traceback)
        finally:
            self.close()


class MemoryStore:
    def __init__(self, db_path: Optional[Path] = None, writer: Optional[Any] = None):
        self.db_path = db_path or config.DB_PATH
        self._writer = writer
        self.init_db()

    def _active_writer(self) -> Optional[Any]:
        if self._writer is not None:
            return self._writer
        try:
            from core.supervisor import get_active_supervisor
            sup = get_active_supervisor()
            if sup is not None and Path(self.db_path).expanduser().resolve() == Path(config.DB_PATH).expanduser().resolve():
                return sup.writer
        except Exception:
            pass
        return None

    def get_connection(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=30.0, factory=_ClosingConnection)
        try:
            conn.execute("PRAGMA journal_mode = WAL;")
            conn.execute("PRAGMA busy_timeout = 5000;")
            conn.execute("PRAGMA foreign_keys = ON;")
            conn.execute("PRAGMA synchronous = NORMAL;")
        except Exception:
            pass
        conn.row_factory = sqlite3.Row
        return conn

    def init_db(self) -> None:
        Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        with self.get_connection() as conn:
            conn.executescript(SCHEMA)

    def add_memory(self, content: str, category: str = "general", importance: float = 5.0) -> int:
        ts = time.time()
        writer = self._active_writer()
        if writer is not None:
            return int(writer.submit_write(
                lambda conn: conn.execute(
                    "INSERT INTO memories (timestamp, category, content, importance) VALUES (?, ?, ?, ?)",
                    (ts, category, content, importance),
                ).lastrowid
            ))
        with self.get_connection() as conn:
            cur = conn.execute(
                "INSERT INTO memories (timestamp, category, content, importance) VALUES (?, ?, ?, ?)",
                (ts, category, content, importance)
            )
            return cur.lastrowid

    def search_memories(self, query: str, limit: int = 5) -> List[Dict[str, Any]]:
        words = query.lower().split()
        if not words:
            return []
        like_clauses = " AND ".join(["LOWER(content) LIKE ?" for _ in words])
        params = [f"%{w}%" for w in words] + [limit]
        with self.get_connection() as conn:
            cur = conn.execute(
                f"SELECT * FROM memories WHERE {like_clauses} ORDER BY importance DESC, timestamp DESC LIMIT ?",
                params
            )
            return [dict(r) for r in cur.fetchall()]

    def record_trace(self, prompt: str, completion: str, tool_name: str = "", tool_args: str = "", tool_result: str = "", success: bool = True) -> int:
        ts = time.time()
        params = (prompt, completion, tool_name, tool_args, tool_result, 1 if success else 0, 1.0 if success else 0.0, ts)
        sql = """INSERT INTO training_traces 
                   (prompt, completion, tool_name, tool_args, tool_result, success, score, timestamp)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?)"""
        writer = self._active_writer()
        if writer is not None:
            return int(writer.submit_write(lambda conn: conn.execute(sql, params).lastrowid))
        with self.get_connection() as conn:
            cur = conn.execute(sql, params)
            return cur.lastrowid

    def get_successful_traces(self, limit: int = 1000) -> List[Dict[str, Any]]:
        with self.get_connection() as conn:
            cur = conn.execute(
                "SELECT * FROM training_traces WHERE success = 1 ORDER BY timestamp DESC LIMIT ?",
                (limit,)
            )
            return [dict(r) for r in cur.fetchall()]

    def record_harness_trace(self, event: Dict[str, Any]) -> int:
        ts = time.time()
        params = (
            event.get("tool", ""),
            int(bool(event.get("valid"))),
            int(bool(event.get("success"))),
            event.get("duration_ms", 0.0),
            event.get("error", ""),
            ts,
        )
        sql = """INSERT INTO harness_traces
                   (tool_name, valid, success, duration_ms, error, timestamp)
                   VALUES (?, ?, ?, ?, ?, ?)"""
        writer = self._active_writer()
        if writer is not None:
            return int(writer.submit_write(lambda conn: conn.execute(sql, params).lastrowid))
        with self.get_connection() as conn:
            cur = conn.execute(sql, params)
            return cur.lastrowid
