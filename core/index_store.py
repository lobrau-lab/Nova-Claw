#!/usr/bin/env python3
"""Local SQLite FTS indexes for knowledge, tools, memory, and policies."""

from __future__ import annotations

import json
import sqlite3
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import config


class _ClosingConnection(sqlite3.Connection):
    def __exit__(self, exc_type, exc_value, traceback):
        try:
            return super().__exit__(exc_type, exc_value, traceback)
        finally:
            self.close()


class IndexStore:
    INDEXES = ("knowledge", "tools", "memory", "policy")

    def __init__(self, db_path: Optional[Path] = None):
        self.db_path = Path(db_path or config.INDEX_DB_PATH).expanduser()
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.fts_available = True
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=30.0, factory=_ClosingConnection)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA busy_timeout = 5000;")
        conn.execute("PRAGMA foreign_keys = ON;")
        conn.execute("PRAGMA synchronous = NORMAL;")
        return conn

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.executescript("""
                CREATE TABLE IF NOT EXISTS knowledge (
                    id INTEGER PRIMARY KEY, source TEXT, title TEXT, category TEXT,
                    text TEXT, metadata_json TEXT, created_at REAL
                );
                CREATE TABLE IF NOT EXISTS tools (
                    id INTEGER PRIMARY KEY, name TEXT UNIQUE, description TEXT,
                    parameters_json TEXT, provenance TEXT, created_at REAL
                );
                CREATE TABLE IF NOT EXISTS memory (
                    id INTEGER PRIMARY KEY, source TEXT, category TEXT, text TEXT,
                    metadata_json TEXT, created_at REAL
                );
                CREATE TABLE IF NOT EXISTS policy (
                    id INTEGER PRIMARY KEY, source TEXT, scope TEXT, text TEXT,
                    metadata_json TEXT, created_at REAL
                );
            """)
            for name, columns in {
                "knowledge": "title, text, category, source",
                "tools": "name, description, parameters_json, provenance",
                "memory": "source, text, category",
                "policy": "source, text, scope",
            }.items():
                try:
                    conn.execute(f"CREATE VIRTUAL TABLE IF NOT EXISTS {name}_fts USING fts5({columns})")
                except sqlite3.OperationalError:
                    self.fts_available = False

    @staticmethod
    def _match_query(query: str) -> str:
        return " AND ".join('"' + part.replace('"', '""') + '"' for part in query.split() if part.strip())

    def index_knowledge(self, source: str, title: str, category: str, text: str, metadata: Optional[Dict[str, Any]] = None) -> None:
        with self._connect() as conn:
            stale = [row["id"] for row in conn.execute("SELECT id FROM knowledge WHERE source=?", (source,))]
            for row_id in stale:
                if self.fts_available:
                    conn.execute("DELETE FROM knowledge_fts WHERE rowid=?", (row_id,))
            conn.execute("DELETE FROM knowledge WHERE source=?", (source,))
            cur = conn.execute(
                "INSERT INTO knowledge(source,title,category,text,metadata_json,created_at) VALUES(?,?,?,?,?,?)",
                (source, title, category, text, json.dumps(metadata or {}), time.time()),
            )
            if self.fts_available:
                conn.execute("INSERT INTO knowledge_fts(rowid,title,text,category,source) VALUES(?,?,?,?,?)", (cur.lastrowid, title, text, category, source))

    def index_tool(self, name: str, description: str, parameters: Dict[str, Any], provenance: str = "runtime") -> None:
        with self._connect() as conn:
            conn.execute("INSERT OR REPLACE INTO tools(name,description,parameters_json,provenance,created_at) VALUES(?,?,?,?,?)", (name, description, json.dumps(parameters), provenance, time.time()))
            if self.fts_available:
                row = conn.execute("SELECT id FROM tools WHERE name=?", (name,)).fetchone()
                conn.execute("DELETE FROM tools_fts WHERE rowid=?", (row["id"],))
                conn.execute("INSERT INTO tools_fts(rowid,name,description,parameters_json,provenance) VALUES(?,?,?,?,?)", (row["id"], name, description, json.dumps(parameters), provenance))

    def index_memory(self, source: str, text: str, category: str = "conversation", metadata: Optional[Dict[str, Any]] = None) -> None:
        with self._connect() as conn:
            cur = conn.execute("INSERT INTO memory(source,category,text,metadata_json,created_at) VALUES(?,?,?,?,?)", (source, category, text, json.dumps(metadata or {}), time.time()))
            if self.fts_available:
                conn.execute("INSERT INTO memory_fts(rowid,source,text,category) VALUES(?,?,?,?)", (cur.lastrowid, source, text, category))

    def index_policy(self, source: str, text: str, scope: str = "global", metadata: Optional[Dict[str, Any]] = None) -> None:
        with self._connect() as conn:
            cur = conn.execute("INSERT INTO policy(source,scope,text,metadata_json,created_at) VALUES(?,?,?,?,?)", (source, scope, text, json.dumps(metadata or {}), time.time()))
            if self.fts_available:
                conn.execute("INSERT INTO policy_fts(rowid,source,text,scope) VALUES(?,?,?,?)", (cur.lastrowid, source, text, scope))

    def search(self, query: str, index: str = "knowledge", category: Optional[str] = None, limit: int = 8) -> List[Dict[str, Any]]:
        if index not in self.INDEXES:
            raise ValueError(f"unknown index: {index}")
        if not (query or "").strip():
            return []
        limit = max(1, min(int(limit), 50))
        with self._connect() as conn:
            if self.fts_available and self._match_query(query):
                rows = self._fts_search(conn, index, self._match_query(query), category, limit)
            else:
                rows = self._like_search(conn, index, query, category, limit)
        return [dict(row) for row in rows]

    def _fts_search(self, conn, index: str, query: str, category: Optional[str], limit: int):
        filter_sql = " AND f.category = ?" if index in {"knowledge", "memory"} and category else " AND f.scope = ?" if index == "policy" and category else ""
        params = [query] + ([category] if filter_sql else []) + [limit]
        # bm25 is negative (lower is better); created_at breaks ties in favour of fresh records.
        return conn.execute(
            f"SELECT f.*, b.*, bm25({index}_fts) AS score FROM {index}_fts f "
            f"JOIN {index} b ON b.id = f.rowid WHERE {index}_fts MATCH ?{filter_sql} "
            f"ORDER BY score, b.created_at DESC LIMIT ?",
            params,
        ).fetchall()

    def _like_search(self, conn, index: str, query: str, category: Optional[str], limit: int):
        table = index
        text_column = "text" if index != "tools" else "description"
        category_column = "category" if index in {"knowledge", "memory"} else "scope" if index == "policy" else None
        clauses = [f"LOWER({text_column}) LIKE ?"]
        params: List[Any] = [f"%{query.lower()}%"]
        if category and category_column:
            clauses.append(f"{category_column} = ?")
            params.append(category)
        params.append(limit)
        return conn.execute(f"SELECT * FROM {table} WHERE {' AND '.join(clauses)} ORDER BY created_at DESC LIMIT ?", params).fetchall()

    def assemble_context(self, query: str, indexes: Iterable[str] = INDEXES, category: Optional[str] = None, max_chars: int = 6000) -> str:
        parts = []
        for index in indexes:
            for row in self.search(query, index=index, category=category, limit=8):
                source = row.get("source") or row.get("name", "unknown")
                text = row.get("text") or row.get("description", "")
                parts.append(f"[{index}:{source}] {text}")
        return "\n\n".join(parts)[:max_chars]
