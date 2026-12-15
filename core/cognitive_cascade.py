#!/usr/bin/env python3
"""
core/cognitive_cascade.py — Self-Growing Trajectory Cascade & On-Demand Lexicon for Nova-Claw.

Design principles (adapted from deepclaw_cognitive_cascade.py):
1. WAL-mode SQLite persistence (~/.deepclaw/trajectory.db) that grows as Nova-Claw is used:
   - Records verified (prompt -> response, model, intent, tools_used) interactions.
   - Synthesizes recurring workflow clusters into procedural cascade nodes.
   - Provides safe, sub-millisecond 0-token exact recall ONLY for settled, non-tool,
     non-temporal Q&A (never hijacks live coding, file, or time-sensitive turns).
2. On-demand lexical translation (~/.deepclaw/lexicon.db if initialized):
   - Exposed strictly as an explicit tool (`cognitive_cascade`), NEVER auto-injected
     into every LLM prompt (avoiding WordNet polysemy noise and KV-cache churn).
3. Bounded storage (LRU cap on interactions and transition logs) so growth stays fast.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
import sqlite3
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

BASE_DIR = Path.home() / ".deepclaw"
LEXICON_DB = BASE_DIR / "lexicon.db"
TRAJECTORY_DB = BASE_DIR / "trajectory.db"

MAX_INTERACTIONS = 5000
MAX_TRANSITION_LOG = 2000

STOP_WORDS = frozenset({
    "a", "an", "the", "and", "or", "but", "if", "then", "else", "when",
    "at", "by", "for", "with", "about", "against", "between", "into",
    "through", "during", "before", "after", "above", "below", "to", "from",
    "up", "down", "in", "out", "on", "off", "over", "under", "again",
    "further", "once", "here", "there", "where", "why", "how", "all",
    "any", "both", "each", "few", "more", "most", "other", "some", "such",
    "no", "nor", "not", "only", "own", "same", "so", "than", "too", "very",
    "can", "will", "just", "should", "now", "i", "me", "my", "we", "our",
    "you", "your", "it", "its", "they", "them", "their", "this", "that",
    "these", "those", "am", "is", "are", "was", "were", "be", "been", "being",
    "have", "has", "had", "do", "does", "did", "could", "would", "might",
})

# Prompts containing temporal/stateful cues must never be served from exact recall cache.
_TEMPORAL_OR_STATEFUL_CUES = frozenset({
    "now", "today", "tomorrow", "yesterday", "current", "currently", "latest",
    "recent", "time", "date", "weather", "price", "news", "status", "git",
    "diff", "file", "files", "folder", "dir", "directory", "run", "edit",
    "write", "delete", "create", "fix", "patch", "test", "open", "close",
    "search", "check", "inspect", "list", "sync", "obsidian", "vault",
})

# Domain overrides take priority over generic WordNet senses.
DOMAIN_OVERRIDES: Dict[Tuple[str, str], str] = {
    ("inference", "n"): "execution of a trained neural model to compute output tokens from input context",
    ("prompt", "n"): "structured input sequence passed to a language model to condition generation",
    ("model", "n"): "parameterized neural network weights executed by a local runtime",
    ("skill", "n"): "encapsulated, callable tool capability registered in an agent harness",
    ("cascade", "n"): "ordered sequence of conditional nodes where each resolution triggers the next tier",
    ("quantize", "v"): "compress model weights or KV-cache tensors to lower bit-width precision",
    ("drift", "n"): "progressive deviation of model outputs from explicit architectural constraints",
    ("mac", "n"): "Apple Silicon macOS workstation or laptop running local Metal/MLX inference",
    ("local", "a"): "executing directly on the user's own hardware without external cloud APIs",
    ("route", "v"): "dispatch a request to the appropriate model, runtime, or deterministic handler",
}


def _normalize_query(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").strip().lower()).rstrip("?.! ")


def _query_hash(text: str) -> str:
    return hashlib.sha256(_normalize_query(text).encode("utf-8")).hexdigest()[:24]


def _extract_tokens(text: str) -> List[str]:
    return sorted(set(re.findall(r"[a-z0-9_.-]{3,}", (text or "").lower())) - STOP_WORDS)


def _is_cacheable_qa(user_text: str, tools_used: Sequence[str]) -> bool:
    if tools_used:
        return False
    norm = _normalize_query(user_text)
    if len(norm) < 6 or len(norm) > 240:
        return False
    words = set(re.findall(r"[a-z0-9]+", norm))
    if words & _TEMPORAL_OR_STATEFUL_CUES:
        return False
    if re.search(r"(https?://|~/|/\w|\.\w{1,5}\b)", user_text):
        return False
    return True


class CognitiveCascade:
    """Self-growing WAL SQLite interaction/trajectory store + on-demand lexicon."""

    def __init__(
        self,
        trajectory_db: Optional[Path] = None,
        lexicon_db: Optional[Path] = None,
    ) -> None:
        self.trajectory_db = Path(trajectory_db or TRAJECTORY_DB)
        self.lexicon_db = Path(lexicon_db or LEXICON_DB)
        self.trajectory_db.parent.mkdir(parents=True, exist_ok=True)
        self._init_trajectory_db()

    def _connect(self, db_path: Path) -> sqlite3.Connection:
        conn = sqlite3.connect(str(db_path), timeout=10.0)
        conn.execute("PRAGMA journal_mode = WAL;")
        conn.execute("PRAGMA busy_timeout = 5000;")
        conn.execute("PRAGMA synchronous = NORMAL;")
        conn.row_factory = sqlite3.Row
        return conn

    def _init_trajectory_db(self) -> None:
        conn = self._connect(self.trajectory_db)
        try:
            conn.executescript("""
                CREATE TABLE IF NOT EXISTS cascade_nodes (
                    node_id TEXT PRIMARY KEY,
                    parent_id TEXT,
                    triggers_json TEXT NOT NULL,
                    target_node TEXT NOT NULL,
                    runtime TEXT NOT NULL,
                    allowed_models_json TEXT NOT NULL,
                    predicted_action TEXT NOT NULL,
                    hit_count INTEGER DEFAULT 1
                );
                CREATE TABLE IF NOT EXISTS transition_log (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    ts REAL NOT NULL,
                    matched_node_id TEXT NOT NULL,
                    tokens_json TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS interactions (
                    query_hash TEXT PRIMARY KEY,
                    user_text TEXT NOT NULL,
                    response_text TEXT NOT NULL,
                    model_name TEXT NOT NULL DEFAULT '',
                    intent TEXT NOT NULL DEFAULT '',
                    tools_json TEXT NOT NULL DEFAULT '[]',
                    cacheable INTEGER NOT NULL DEFAULT 0,
                    hit_count INTEGER NOT NULL DEFAULT 1,
                    created_ts REAL NOT NULL,
                    updated_ts REAL NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_interactions_updated ON interactions(updated_ts);
            """)
            seeds = [
                (
                    "root_local_sovereignty",
                    None,
                    json.dumps(["local", "inference", "private", "hardware", "home", "offline", "evr"]),
                    "M5-MacBook-Air-32GB",
                    "EVR Universal Server (evrd / MLX)",
                    json.dumps(["evr-qwen", "evr-local", "gemma-4-e4b"]),
                    "Route to local EVR Universal Server with zero external telemetry",
                    5,
                ),
                (
                    "m5_mlx_nova_harness",
                    "root_local_sovereignty",
                    json.dumps(["mac", "m5", "mlx", "evrd", "skill", "tool", "claw", "nova", "metal"]),
                    "M5-MacBook-Air-32GB",
                    "MLX / Metal / evrd",
                    json.dumps(["evr-qwen", "evr-local"]),
                    "Use tiered tool selection and EVR KV-cached local inference",
                    4,
                ),
            ]
            conn.executemany(
                """
                INSERT OR IGNORE INTO cascade_nodes
                (node_id, parent_id, triggers_json, target_node, runtime, allowed_models_json, predicted_action, hit_count)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                seeds,
            )
            conn.commit()
        finally:
            conn.close()

    def recall_exact(self, user_text: str) -> Optional[Dict[str, Any]]:
        """Return a 0-token cached answer for settled, non-tool, non-temporal Q&A."""
        if os.environ.get("NOVA_CASCADE_FAST_RECALL", "1").strip().lower() in ("0", "false", "no", "off"):
            return None
        if not _is_cacheable_qa(user_text, []):
            return None
        qhash = _query_hash(user_text)
        conn = self._connect(self.trajectory_db)
        try:
            row = conn.execute(
                """
                SELECT query_hash, user_text, response_text, model_name, hit_count
                FROM interactions
                WHERE query_hash = ? AND cacheable = 1
                """,
                (qhash,),
            ).fetchone()
            if not row:
                return None
            conn.execute(
                "UPDATE interactions SET hit_count = hit_count + 1, updated_ts = ? WHERE query_hash = ?",
                (time.time(), qhash),
            )
            conn.commit()
            return {
                "response": row["response_text"],
                "model_name": row["model_name"],
                "hit_count": int(row["hit_count"]) + 1,
                "source": "cognitive_cascade",
            }
        finally:
            conn.close()

    def route(self, text: str, *, log_transition: bool = False) -> Dict[str, Any]:
        """Evaluate trajectory cascade nodes and optionally log + synthesize recurring clusters."""
        tokens = _extract_tokens(text)
        token_set = set(tokens)
        now = time.time()
        conn = self._connect(self.trajectory_db)
        try:
            nodes = conn.execute(
                "SELECT node_id, parent_id, triggers_json, target_node, runtime, allowed_models_json, predicted_action, hit_count FROM cascade_nodes"
            ).fetchall()
            matched_chain: List[Dict[str, Any]] = []
            for row in nodes:
                triggers = set(json.loads(row["triggers_json"]))
                overlap = sorted(token_set & triggers)
                if overlap:
                    score = round(len(overlap) * math.log1p(int(row["hit_count"])), 3)
                    matched_chain.append({
                        "node_id": row["node_id"],
                        "parent_id": row["parent_id"],
                        "matched_triggers": overlap,
                        "confidence_score": score,
                        "target_node": row["target_node"],
                        "runtime": row["runtime"],
                        "allowed_models": json.loads(row["allowed_models_json"]),
                        "predicted_next_action": row["predicted_action"],
                    })
                    if log_transition:
                        conn.execute(
                            "UPDATE cascade_nodes SET hit_count = hit_count + 1 WHERE node_id = ?",
                            (row["node_id"],),
                        )
                        conn.execute(
                            "INSERT INTO transition_log (ts, matched_node_id, tokens_json) VALUES (?, ?, ?)",
                            (now, row["node_id"], json.dumps(tokens[:12])),
                        )

            if log_transition:
                if not matched_chain and tokens:
                    conn.execute(
                        "INSERT INTO transition_log (ts, matched_node_id, tokens_json) VALUES (?, ?, ?)",
                        (now, "unmatched", json.dumps(tokens[:12])),
                    )
                self._synthesize_procedural_child(conn, tokens)
                conn.execute(
                    "DELETE FROM transition_log WHERE id NOT IN (SELECT id FROM transition_log ORDER BY id DESC LIMIT ?)",
                    (MAX_TRANSITION_LOG,),
                )
                conn.commit()

            matched_chain.sort(key=lambda x: x["confidence_score"], reverse=True)
            return {
                "active_cascade_path": matched_chain,
                "top_prediction": (
                    matched_chain[0]["predicted_next_action"]
                    if matched_chain
                    else "Default local EVR Universal Server inference"
                ),
            }
        finally:
            conn.close()

    def record_interaction(
        self,
        user_text: str,
        response_text: str,
        *,
        model_name: str = "",
        intent: str = "",
        tools_used: Optional[Sequence[str]] = None,
        success: bool = True,
    ) -> Dict[str, Any]:
        """Record a completed turn so Nova-Claw's trajectory & recall store grows with use."""
        if not success or not (user_text or "").strip() or not (response_text or "").strip():
            return {"recorded": False}
        tools_list = [str(t) for t in (tools_used or [])]
        cacheable = 1 if _is_cacheable_qa(user_text, tools_list) else 0
        qhash = _query_hash(user_text)
        now = time.time()
        conn = self._connect(self.trajectory_db)
        try:
            conn.execute(
                """
                INSERT INTO interactions
                    (query_hash, user_text, response_text, model_name, intent, tools_json, cacheable, hit_count, created_ts, updated_ts)
                VALUES (?, ?, ?, ?, ?, ?, ?, 1, ?, ?)
                ON CONFLICT(query_hash) DO UPDATE SET
                    response_text = excluded.response_text,
                    model_name = excluded.model_name,
                    intent = excluded.intent,
                    tools_json = excluded.tools_json,
                    cacheable = excluded.cacheable,
                    hit_count = interactions.hit_count + 1,
                    updated_ts = excluded.updated_ts
                """,
                (
                    qhash,
                    user_text.strip(),
                    response_text.strip()[:8000],
                    str(model_name or ""),
                    str(intent or ""),
                    json.dumps(tools_list),
                    cacheable,
                    now,
                    now,
                ),
            )
            conn.execute(
                """
                DELETE FROM interactions WHERE query_hash NOT IN (
                    SELECT query_hash FROM interactions ORDER BY updated_ts DESC LIMIT ?
                )
                """,
                (MAX_INTERACTIONS,),
            )
            conn.commit()
        finally:
            conn.close()

        traj = self.route(user_text, log_transition=True)
        return {
            "recorded": True,
            "query_hash": qhash,
            "cacheable": bool(cacheable),
            "top_prediction": traj["top_prediction"],
        }

    @staticmethod
    def _synthesize_procedural_child(conn: sqlite3.Connection, current_tokens: List[str]) -> None:
        if len(current_tokens) < 2:
            return
        recent = conn.execute(
            "SELECT tokens_json FROM transition_log ORDER BY id DESC LIMIT 12"
        ).fetchall()
        if len(recent) < 3:
            return
        co_counts: Dict[str, int] = {}
        for row in recent:
            for tok in json.loads(row["tokens_json"]):
                if tok in current_tokens:
                    co_counts[tok] = co_counts.get(tok, 0) + 1
        recurring = sorted(t for t, c in co_counts.items() if c >= 3)
        if len(recurring) >= 2:
            new_id = f"proc_{'_'.join(recurring[:3])}"
            conn.execute(
                """
                INSERT OR IGNORE INTO cascade_nodes
                (node_id, parent_id, triggers_json, target_node, runtime, allowed_models_json, predicted_action, hit_count)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    new_id,
                    "root_local_sovereignty",
                    json.dumps(recurring[:6]),
                    "M5-MacBook-Air-32GB",
                    "EVR Universal Server (evrd / MLX)",
                    json.dumps(["evr-qwen", "evr-local"]),
                    f"Learned recurring workflow cluster: {', '.join(recurring[:4])}",
                    3,
                ),
            )

    def translate(self, text: str, mode: str = "cognitive_gloss", max_gloss_words: int = 160) -> Dict[str, Any]:
        """On-demand lexical expansion using domain overrides + ~/.deepclaw/lexicon.db (if present)."""
        lex_conn = self._connect(self.lexicon_db) if self.lexicon_db.exists() else None
        try:
            chunks = (text or "").split(" ")
            inline_out: List[str] = []
            gloss_items: List[str] = []
            gloss_words = 0

            for chunk in chunks:
                m = re.match(r"^([^\w]*)([\w'-]+)([^\w]*)$", chunk)
                if not m:
                    if chunk:
                        inline_out.append(chunk)
                    continue
                prefix, core, suffix = m.groups()
                low = core.lower()
                if mode == "cognitive_gloss" and low in STOP_WORDS:
                    inline_out.append(chunk)
                    continue

                defn = self._lookup_word(lex_conn, low)
                if defn:
                    inline_out.append(f"{prefix}[{defn}]{suffix}")
                    wlen = len(defn.split())
                    if low not in STOP_WORDS and (gloss_words + wlen) <= max_gloss_words:
                        gloss_items.append(f"- {core}: {defn}")
                        gloss_words += wlen
                else:
                    inline_out.append(chunk)

            return {
                "mode": mode,
                "lexicon_db_present": self.lexicon_db.exists(),
                "literal_inline_text": " ".join(inline_out),
                "cognitive_gloss_prompt": (
                    "### LEXICAL SEMANTIC GLOSS\n"
                    + "\n".join(gloss_items)
                    + "\n\n### USER INPUT\n"
                    + text
                ),
            }
        finally:
            if lex_conn is not None:
                lex_conn.close()

    @staticmethod
    def _lookup_word(lex_conn: Optional[sqlite3.Connection], word: str) -> Optional[str]:
        for pos in ("n", "v", "a", "r"):
            if (word, pos) in DOMAIN_OVERRIDES:
                return DOMAIN_OVERRIDES[(word, pos)]
        if lex_conn is None:
            return None
        try:
            row = lex_conn.execute(
                "SELECT definition FROM definitions WHERE lemma = ? LIMIT 1",
                (word,),
            ).fetchone()
            return str(row["definition"]) if row else None
        except Exception:
            return None

    def stats(self) -> Dict[str, Any]:
        conn = self._connect(self.trajectory_db)
        try:
            interactions = int(conn.execute("SELECT COUNT(*) FROM interactions").fetchone()[0])
            cacheable = int(conn.execute("SELECT COUNT(*) FROM interactions WHERE cacheable = 1").fetchone()[0])
            total_hits = int(conn.execute("SELECT COALESCE(SUM(hit_count), 0) FROM interactions").fetchone()[0])
            nodes = int(conn.execute("SELECT COUNT(*) FROM cascade_nodes").fetchone()[0])
            learned_nodes = int(
                conn.execute("SELECT COUNT(*) FROM cascade_nodes WHERE node_id LIKE 'proc_%'").fetchone()[0]
            )
        finally:
            conn.close()

        lex_rows = 0
        if self.lexicon_db.exists():
            lconn = self._connect(self.lexicon_db)
            try:
                lex_rows = int(lconn.execute("SELECT COUNT(*) FROM definitions").fetchone()[0])
            except Exception:
                lex_rows = 0
            finally:
                lconn.close()

        return {
            "trajectory_db": str(self.trajectory_db),
            "interactions_stored": interactions,
            "cacheable_qa": cacheable,
            "total_interaction_hits": total_hits,
            "cascade_nodes": nodes,
            "learned_procedural_nodes": learned_nodes,
            "lexicon_db_present": self.lexicon_db.exists(),
            "lexicon_rows": lex_rows,
            "trajectory_db_kb": round(self.trajectory_db.stat().st_size / 1024.0, 1) if self.trajectory_db.exists() else 0.0,
        }
