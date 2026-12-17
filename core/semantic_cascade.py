#!/usr/bin/env python3
"""
core/semantic_cascade.py — Four-Tier CPU-Only Semantic Memoization Cascade for Nova-Claw.

Architecture:
    input
      -> Tier 0: Exact cache        sha256(normalize(input)) -> answer   O(1), <5ms
      -> Tier 2: Rule/intent lib    keyword + promoted high-hit templates
                                    (deterministic; evaluated BEFORE fuzzy match)
      -> Tier 1: Semantic cache     embed(input) -> nearest case if sim >= tau
                                    (with polarity/intent-conflict + scope-drift abstention)
      -> Tier 3: Real LLM           fallback (EVR MLX / callable)
      -> Retain: SQLite WAL write-back with bounded growth:
                 64-bit SimHash alias merge + CNN prototype compression
                 + hard cap K via Efraimidis-Spirakis weighted reservoir sampling.

Explicit non-claims:
    This layer does NOT understand language or generalize to novel inputs.
    It pattern-matches, memoizes settled answers, and abstains below threshold.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import random
import re
import sqlite3
import time
import uuid
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

try:
    import numpy as np  # type: ignore
except Exception:
    np = None  # pragma: no cover

_WS_RE = re.compile(r"\s+")
_PUNCT_RE = re.compile(r"[^\w\s]")

# Polarity / action-antonym pairs that must NEVER cross-match in Tier 1 semantic cache.
_ANTONYM_PAIRS: Tuple[Tuple[str, str], ...] = (
    ("enable", "disable"),
    ("start", "stop"),
    ("allow", "deny"),
    ("allow", "block"),
    ("add", "remove"),
    ("create", "delete"),
    ("install", "uninstall"),
    ("open", "close"),
    ("lock", "unlock"),
    ("encrypt", "decrypt"),
    ("increase", "decrease"),
    ("turn on", "turn off"),
    ("always", "never"),
)
_NEGATION_WORDS = frozenset({"not", "no", "never", "dont", "don't", "cant", "can't", "without", "disable", "disabled"})

# Filler/stopword deltas that are safe to ignore in Tier 1 scope-drift abstention.
_FILLER_WORDS = frozenset({
    "the", "a", "an", "please", "really", "exactly", "now", "just",
    "actually", "basically", "kindly", "maybe",
})

# Queries containing temporal/stateful/tool cues must abstain from memoization.
_STATEFUL_CUES = frozenset({
    "now", "today", "tomorrow", "yesterday", "current", "currently", "latest",
    "recent", "time", "date", "weather", "price", "news", "status", "git",
    "diff", "file", "files", "folder", "dir", "directory", "run", "edit",
    "write", "delete", "create", "fix", "patch", "test", "open", "close",
    "search", "check", "inspect", "list", "sync", "obsidian", "vault",
})


def normalize_text(text: str) -> str:
    t = (text or "").lower().strip()
    t = _PUNCT_RE.sub(" ", t)
    t = _WS_RE.sub(" ", t)
    return t.strip()


def norm_sha256(text: str) -> str:
    return hashlib.sha256(normalize_text(text).encode("utf-8")).hexdigest()


def is_memoizable_query(text: str, tools_used: Sequence[str] = ()) -> bool:
    if tools_used:
        return False
    norm = normalize_text(text)
    if len(norm) < 6 or len(norm) > 280:
        return False
    words = set(norm.split())
    if words & _STATEFUL_CUES:
        return False
    if re.search(r"(https?://|~/|/\w|\.[A-Za-z]{1,5}\b)", text or ""):
        return False
    return True


def _has_scope_drift(tokens_a: Sequence[str], tokens_b: Sequence[str]) -> bool:
    """True when close variants differ on any content word or number (ingress vs egress, 30 vs 80)."""
    for w in set(tokens_a) ^ set(tokens_b):
        if w.isdigit() or (len(w) > 2 and w not in _FILLER_WORDS):
            return True
    return False


def has_intent_conflict(query_a: str, query_b: str) -> bool:
    """Reject semantically close but polarity-inverted pairs (e.g. enable vs disable VPN)."""
    na = normalize_text(query_a)
    nb = normalize_text(query_b)
    wa = set(na.split())
    wb = set(nb.split())

    # Asymmetric negation guard
    if bool(wa & _NEGATION_WORDS) != bool(wb & _NEGATION_WORDS):
        return True

    # Antonym pair guard
    for left, right in _ANTONYM_PAIRS:
        a_has_l = (left in na) if " " in left else (left in wa)
        a_has_r = (right in na) if " " in right else (right in wa)
        b_has_l = (left in nb) if " " in left else (left in wb)
        b_has_r = (right in nb) if " " in right else (right in wb)
        if (a_has_l and b_has_r and not a_has_r and not b_has_l) or (
            a_has_r and b_has_l and not a_has_l and not b_has_r
        ):
            return True
    return False


# ---------------------------------------------------------------------------
# CPU-only Embedders (zero GPU, zero training)
# ---------------------------------------------------------------------------

class BaseEmbedder:
    version: str = "base"
    dim: int = 256

    def encode_one(self, text: str) -> List[float]:
        raise NotImplementedError


class FastHashEmbedder(BaseEmbedder):
    """Deterministic, zero-download CPU embedder (unigrams + bigrams + char 3-grams).

    Runs in <0.5ms per query with stdlib-only math (no GPU, no external weights).
    """

    version = "fast-hash-v1"

    def __init__(self, dim: int = 256) -> None:
        self.dim = dim

    def encode_one(self, text: str) -> List[float]:
        vec = [0.0] * self.dim
        norm = normalize_text(text)
        words = norm.split()
        for w in words:
            h = int(hashlib.md5(w.encode("utf-8")).hexdigest(), 16)
            vec[h % self.dim] += 1.0
            vec[(h >> 8) % self.dim] += 0.5
            if len(w) >= 4:
                for i in range(len(w) - 2):
                    tg = w[i:i + 3]
                    th = int(hashlib.md5(tg.encode("utf-8")).hexdigest(), 16)
                    vec[th % self.dim] += 0.25
        for i in range(len(words) - 1):
            bg = f"{words[i]} {words[i + 1]}"
            h = int(hashlib.md5(bg.encode("utf-8")).hexdigest(), 16)
            vec[(h >> 16) % self.dim] += 0.7
        norm_val = math.sqrt(sum(v * v for v in vec))
        if norm_val > 0.0:
            inv = 1.0 / norm_val
            vec = [v * inv for v in vec]
        return vec


class MiniLMEmbedder(BaseEmbedder):
    """Optional production CPU embedder: sentence-transformers all-MiniLM-L6-v2 (~5ms/query)."""

    version = "all-MiniLM-L6-v2-v1"
    dim = 384

    def __init__(self, model_name: str = "all-MiniLM-L6-v2") -> None:
        from sentence_transformers import SentenceTransformer  # type: ignore

        self.model = SentenceTransformer(model_name, device="cpu")

    def encode_one(self, text: str) -> List[float]:
        arr = self.model.encode([text], normalize_embeddings=True, convert_to_numpy=True)[0]
        return [float(x) for x in arr.tolist()]


class EvrAneEmbedder(BaseEmbedder):
    """Calls evrd POST /v1/embeddings (model=evr/ane-embed) running on M5 Apple Neural Engine.

    Falls back automatically to FastHashEmbedder if evrd or evr/ane-embed is unreachable.
    """

    version = "evr-ane-embed-v1"
    dim = 384

    def __init__(
        self,
        model: str = "evr/ane-embed",
        base_url: Optional[str] = None,
        timeout: float = 2.0,
    ) -> None:
        self.model = model
        self.base_url = (base_url or os.environ.get("EVR_BASE_URL", "http://127.0.0.1:8080")).rstrip("/")
        self.timeout = timeout
        self._fallback = FastHashEmbedder(dim=256)

    def encode_one(self, text: str) -> List[float]:
        import urllib.request

        payload = json.dumps({"model": self.model, "input": [text]}).encode("utf-8")
        req = urllib.request.Request(
            f"{self.base_url}/v1/embeddings",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                if resp.status == 200:
                    body = json.loads(resp.read().decode("utf-8"))
                    items = body.get("data") or []
                    if items and isinstance(items[0], dict) and items[0].get("embedding"):
                        vec = [float(x) for x in items[0]["embedding"]]
                        self.dim = len(vec)
                        return vec
        except Exception:
            pass
        return self._fallback.encode_one(text)


def create_default_embedder() -> BaseEmbedder:
    embed_model = os.environ.get("NOVA_EMBED_MODEL", "").strip()
    pref = os.environ.get("NOVA_CASCADE_EMBEDDER", "hash").strip().lower()
    if embed_model or pref in ("evr-ane", "ane"):
        return EvrAneEmbedder(model=embed_model or "evr/ane-embed")
    if pref == "minilm":
        try:
            return MiniLMEmbedder()
        except Exception:
            pass
    return FastHashEmbedder(dim=256)


# ---------------------------------------------------------------------------
# Canonical Semantic Hashing (64-bit Random-Hyperplane SimHash)
# ---------------------------------------------------------------------------

class SimHasher:
    """Deterministic 64-bit locality-preserving random-hyperplane SimHash."""

    def __init__(self, dim: int, num_bits: int = 64, seed: int = 42) -> None:
        self.dim = dim
        self.num_bits = num_bits
        rng = random.Random(seed)
        self.planes: List[List[float]] = [
            [rng.gauss(0.0, 1.0) for _ in range(dim)] for _ in range(num_bits)
        ]

    def hash_vec(self, vec: Sequence[float]) -> str:
        sig = 0
        for plane in self.planes:
            proj = sum(p * v for p, v in zip(plane, vec))
            sig = (sig << 1) | (1 if proj >= 0.0 else 0)
        return f"{sig:016x}"


class PQCanonicalHasher:
    """Cold-start Random Product Quantizer (M subspaces x K centroids -> M-byte hex code)."""

    def __init__(self, dim: int, subspaces: int = 8, centroids: int = 16, seed: int = 1337) -> None:
        if dim % subspaces != 0:
            raise ValueError(f"dim ({dim}) must be divisible by subspaces ({subspaces})")
        self.dim = dim
        self.subspaces = subspaces
        self.sub_dim = dim // subspaces
        self.centroids = centroids
        rng = random.Random(seed)
        self.codebooks: List[List[List[float]]] = []
        for _ in range(subspaces):
            cb = []
            for _ in range(centroids):
                v = [rng.gauss(0.0, 1.0) for _ in range(self.sub_dim)]
                n = math.sqrt(sum(x * x for x in v)) or 1.0
                cb.append([x / n for x in v])
            self.codebooks.append(cb)

    def hash_vec(self, vec: Sequence[float]) -> str:
        codes: List[int] = []
        for m in range(self.subspaces):
            sub = vec[m * self.sub_dim:(m + 1) * self.sub_dim]
            best_idx = 0
            best_dist = float("inf")
            for idx, centroid in enumerate(self.codebooks[m]):
                d = sum((a - b) ** 2 for a, b in zip(sub, centroid))
                if d < best_dist:
                    best_dist = d
                    best_idx = idx
            codes.append(best_idx)
        return "".join(f"{c:02x}" for c in codes)


SOURCE_PRIORITY: Dict[str, int] = {"human": 3, "rule": 2, "llm": 1}


def _dot(a: Sequence[float], b: Sequence[float]) -> float:
    return float(sum(x * y for x, y in zip(a, b)))


def _jaccard(tokens_a: Sequence[str], tokens_b: Sequence[str]) -> float:
    sa, sb = set(tokens_a), set(tokens_b)
    union = sa | sb
    return (len(sa & sb) / len(union)) if union else 0.0


# ---------------------------------------------------------------------------
# Case Record & Bounded Retention
# ---------------------------------------------------------------------------

@dataclass
class CaseRecord:
    id: str
    raw_input: str
    normalized_input: str
    embedding: List[float]
    canonical_hash: str
    intent_label: Optional[str]
    answer: str
    source: str  # llm | rule | human
    embedder_version: str
    hit_count: int = 1
    cost_saved: float = 0.0
    created_at: float = field(default_factory=time.time)
    aliases: List[str] = field(default_factory=list)
    alternatives: List[Dict[str, Any]] = field(default_factory=list)
    u_orig: float = field(default_factory=random.random)

    def reservoir_key(self) -> float:
        """Efraimidis-Spirakis weighted reservoir key: u^(1/w). High-hit cases survive."""
        weight = max(1.0, 1.0 + float(self.hit_count) + (2.0 if self.source == "human" else 0.0))
        u = min(max(self.u_orig, 1e-12), 1.0)
        return u ** (1.0 / weight)


def _default_db_path() -> Path:
    env_p = os.environ.get("NOVA_SEMANTIC_CASCADE_DB", "").strip()
    if env_p:
        return Path(env_p).expanduser().resolve()
    return (Path.home() / ".nova-claw" / "semantic_cascade.db").resolve()


class SemanticMemoizationCascade:
    """Four-tier bounded semantic memoization cascade with SQLite WAL persistence."""

    def __init__(
        self,
        embedder: Optional[BaseEmbedder] = None,
        llm_fn: Optional[Callable[[str], str]] = None,
        *,
        max_cases_k: int = 5000,
        tau: float = 0.85,
        vote_threshold: float = 0.60,
        top_k: int = 5,
        hasher_mode: str = "simhash",
        compress_radius: float = 0.93,
        compress_at_fraction: float = 0.85,
        llm_ttl_seconds: float = 7 * 86400.0,
        db_path: Optional[Path] = None,
        verifier: Optional[Callable[[str, str], bool]] = None,
    ) -> None:
        self.embedder = embedder or create_default_embedder()
        self.llm_fn = llm_fn
        self.K = max(1, int(max_cases_k))
        self.tau = float(tau)
        self.vote_threshold = float(vote_threshold)
        self.top_k = max(1, int(top_k))
        self.compress_radius = float(compress_radius)
        self.compress_at_fraction = float(compress_at_fraction)
        self.llm_ttl_seconds = float(llm_ttl_seconds)
        self.verifier = verifier
        self.db_path = Path(db_path) if db_path is not None else _default_db_path()
        if str(self.db_path) != ":memory:":
            self.db_path.parent.mkdir(parents=True, exist_ok=True)

        self.hasher = (
            PQCanonicalHasher(dim=self.embedder.dim)
            if hasher_mode == "pq"
            else SimHasher(dim=self.embedder.dim, num_bits=64, seed=42)
        )
        self.cases: Dict[str, CaseRecord] = {}
        self.exact_index: Dict[str, str] = {}  # sha256(norm) -> case_id
        self.hash_index: Dict[str, str] = {}   # canonical_simhash -> case_id
        self.rules: Dict[str, Tuple[List[str], Callable[[str], Optional[str]]]] = {}
        self._promoted_ids: set[str] = set()

        self.stats_data: Dict[str, Any] = {
            "tier_hits": {0: 0, 1: 0, 2: 0, 3: 0},
            "llm_calls": 0,
            "tier1_sims": [],
            "precision_samples": [],
            "latencies_ms": [],
            "conflicts_blocked": 0,
        }

        self._conn = self._open_db()
        self._init_schema()
        self._load_all()

    def _open_db(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=10.0, check_same_thread=False)
        if str(self.db_path) != ":memory:":
            conn.execute("PRAGMA journal_mode = WAL;")
            conn.execute("PRAGMA synchronous = NORMAL;")
            conn.execute("PRAGMA busy_timeout = 5000;")
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self) -> None:
        self._conn.executescript("""
            CREATE TABLE IF NOT EXISTS meta (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS cases (
                id TEXT PRIMARY KEY,
                raw_input TEXT NOT NULL,
                normalized_input TEXT NOT NULL,
                embedding_json TEXT NOT NULL,
                canonical_hash TEXT NOT NULL,
                intent_label TEXT,
                answer TEXT NOT NULL,
                source TEXT NOT NULL,
                embedder_version TEXT NOT NULL,
                hit_count INTEGER NOT NULL DEFAULT 1,
                cost_saved REAL NOT NULL DEFAULT 0.0,
                created_at REAL NOT NULL,
                aliases_json TEXT NOT NULL DEFAULT '[]',
                alternatives_json TEXT NOT NULL DEFAULT '[]',
                u_orig REAL NOT NULL
            );
        """)
        cols = {r["name"] for r in self._conn.execute("PRAGMA table_info(cases)").fetchall()}
        if "alternatives_json" not in cols:
            self._conn.execute("ALTER TABLE cases ADD COLUMN alternatives_json TEXT NOT NULL DEFAULT '[]'")
        self._conn.commit()

    def _load_all(self) -> None:
        row = self._conn.execute("SELECT value FROM meta WHERE key = 'embedder_version'").fetchone()
        if row and row["value"] != self.embedder.version:
            # Embedder swapped: cleanly invalidate vector index rather than serving stale space.
            self._conn.execute("DELETE FROM cases")
            self._conn.execute(
                "INSERT OR REPLACE INTO meta (key, value) VALUES ('embedder_version', ?)",
                (self.embedder.version,),
            )
            self._conn.commit()
            return
        self._conn.execute(
            "INSERT OR REPLACE INTO meta (key, value) VALUES ('embedder_version', ?)",
            (self.embedder.version,),
        )
        self._conn.commit()

        now = time.time()
        rows = self._conn.execute("SELECT * FROM cases").fetchall()
        for r in rows:
            if r["embedder_version"] != self.embedder.version:
                continue
            if r["source"] == "llm" and self.llm_ttl_seconds > 0 and (now - float(r["created_at"])) > self.llm_ttl_seconds:
                continue
            case = CaseRecord(
                id=str(r["id"]),
                raw_input=str(r["raw_input"]),
                normalized_input=str(r["normalized_input"]),
                embedding=json.loads(r["embedding_json"]),
                canonical_hash=str(r["canonical_hash"]),
                intent_label=r["intent_label"],
                answer=str(r["answer"]),
                source=str(r["source"]),
                embedder_version=str(r["embedder_version"]),
                hit_count=int(r["hit_count"]),
                cost_saved=float(r["cost_saved"]),
                created_at=float(r["created_at"]),
                aliases=json.loads(r["aliases_json"] or "[]"),
                alternatives=json.loads(r["alternatives_json"] or "[]"),
                u_orig=float(r["u_orig"]),
            )
            self.cases[case.id] = case
            self._index_case(case)

    def _persist_case(self, case: CaseRecord) -> None:
        self._conn.execute(
            """
            INSERT OR REPLACE INTO cases
            (id, raw_input, normalized_input, embedding_json, canonical_hash, intent_label,
             answer, source, embedder_version, hit_count, cost_saved, created_at, aliases_json, alternatives_json, u_orig)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                case.id,
                case.raw_input,
                case.normalized_input,
                json.dumps(case.embedding),
                case.canonical_hash,
                case.intent_label,
                case.answer,
                case.source,
                case.embedder_version,
                case.hit_count,
                case.cost_saved,
                case.created_at,
                json.dumps(case.aliases),
                json.dumps(case.alternatives),
                case.u_orig,
            ),
        )
        self._conn.commit()

    def _delete_case_db(self, cid: str) -> None:
        self._conn.execute("DELETE FROM cases WHERE id = ?", (cid,))
        self._conn.commit()

    def _index_case(self, case: CaseRecord) -> None:
        self.hash_index[case.canonical_hash] = case.id
        self.exact_index[norm_sha256(case.raw_input)] = case.id
        for alias in case.aliases:
            self.exact_index[norm_sha256(alias)] = case.id

    def _unindex_case(self, case: CaseRecord) -> None:
        if self.hash_index.get(case.canonical_hash) == case.id:
            del self.hash_index[case.canonical_hash]
        for key in [case.raw_input, *case.aliases]:
            h = norm_sha256(key)
            if self.exact_index.get(h) == case.id:
                del self.exact_index[h]

    def _is_expired(self, case: CaseRecord) -> bool:
        if case.source != "llm" or self.llm_ttl_seconds <= 0:
            return False
        return (time.time() - case.created_at) > self.llm_ttl_seconds

    def _nearest(self, emb: Sequence[float]) -> Tuple[Optional[str], float]:
        best_id: Optional[str] = None
        best_sim = -1.0
        for cid, case in self.cases.items():
            if self._is_expired(case):
                continue
            sim = _dot(emb, case.embedding)
            if sim > best_sim:
                best_sim = sim
                best_id = cid
        return best_id, best_sim

    def _match_rule(self, query: str) -> Optional[str]:
        q = (query or "").lower()
        for _intent, (keywords, fn) in self.rules.items():
            if any(kw in q for kw in keywords):
                try:
                    ans = fn(query)
                    if ans is not None:
                        return ans
                except Exception:
                    continue
        return None

    def register_rule(self, intent: str, keywords: List[str], fn: Callable[[str], Optional[str]]) -> None:
        self.rules[intent] = ([k.lower() for k in keywords], fn)

    def lookup(self, query: str, *, enforce_memoizable: bool = False) -> Optional[Dict[str, Any]]:
        """Check Tiers 0, 1, and 2 without invoking an LLM. Returns None on miss/abstain."""
        t0 = time.perf_counter()
        if enforce_memoizable and not is_memoizable_query(query):
            return None

        norm = normalize_text(query)
        if not norm:
            return None

        # Tier 0: Exact normalized hash cache (O(1))
        h = norm_sha256(query)
        cid = self.exact_index.get(h)
        if cid is not None and cid in self.cases:
            case = self.cases[cid]
            if not self._is_expired(case):
                case.hit_count += 1
                case.cost_saved += 0.01
                self._persist_case(case)
                return self._record_hit(0, case.answer, 1.0, case.id, t0)

        # Tier 2 (recorded): Rule / intent library FIRST (deterministic rules beat fuzzy semantic cache)
        rule_ans = self._match_rule(query)
        if rule_ans is not None:
            return self._record_hit(2, rule_ans, 1.0, "tier2:rule", t0)

        # Tier 1 (recorded): Semantic top-k weighted vote (hybrid cosine + Jaccard, source priority, polarity guard)
        emb = self.embedder.encode_one(query)
        vote = self._semantic_vote(query, norm, emb)
        if vote is not None:
            winner_ans, best_sim, winner_case, _margin = vote
            winner_case.hit_count += 1
            winner_case.cost_saved += 0.01
            self._persist_case(winner_case)
            self.stats_data["tier1_sims"].append(best_sim)
            if len(self.stats_data["tier1_sims"]) > 1000:
                self.stats_data["tier1_sims"] = self.stats_data["tier1_sims"][-1000:]
            if self.verifier is not None:
                self.stats_data["precision_samples"].append(1 if self.verifier(query, winner_ans) else 0)
            return self._record_hit(1, winner_ans, best_sim, winner_case.id, t0)

        return None

    def _semantic_vote(
        self,
        query: str,
        norm: str,
        emb: Sequence[float],
    ) -> Optional[Tuple[str, float, CaseRecord, float]]:
        q_tokens = norm.split()
        candidates: List[Tuple[CaseRecord, float, float]] = []
        for case in self.cases.values():
            if self._is_expired(case):
                continue
            cos_sim = _dot(emb, case.embedding)
            jac = _jaccard(q_tokens, case.normalized_input.split())
            hybrid = 0.7 * cos_sim + 0.3 * jac
            score = max(cos_sim, hybrid)
            if score < self.tau:
                continue
            if has_intent_conflict(query, case.raw_input):
                self.stats_data["conflicts_blocked"] += 1
                continue
            if _has_scope_drift(q_tokens, case.normalized_input.split()):
                self.stats_data["conflicts_blocked"] += 1
                continue
            weight = score * (1.0 + case.hit_count) * SOURCE_PRIORITY.get(case.source, 1)
            candidates.append((case, score, weight))
        if not candidates:
            return None
        candidates.sort(key=lambda item: -item[2])
        top = candidates[: self.top_k]
        answer_weight: Dict[str, float] = defaultdict(float)
        answer_best: Dict[str, Tuple[float, CaseRecord]] = {}
        for case, score, weight in top:
            answer_weight[case.answer] += weight
            if case.answer not in answer_best or score > answer_best[case.answer][0]:
                answer_best[case.answer] = (score, case)
        total_w = sum(answer_weight.values())
        if total_w <= 0.0:
            return None
        winner_ans, winner_w = max(answer_weight.items(), key=lambda kv: kv[1])
        margin = winner_w / total_w
        if margin < self.vote_threshold:
            return None
        best_sim, winner_case = answer_best[winner_ans]
        return winner_ans, best_sim, winner_case, margin

    def answer(self, query: str, allow_llm: bool = True) -> Dict[str, Any]:
        """Full 4-tier cascade: Tier 0 -> Rules -> Semantic Weighted Vote -> Tier 3 (LLM) -> Retain."""
        t0 = time.perf_counter()
        hit = self.lookup(query, enforce_memoizable=False)
        if hit is not None:
            return hit

        if not allow_llm or self.llm_fn is None:
            return self._record_hit(3, None, 0.0, None, t0)

        ans = self.llm_fn(query)
        self.stats_data["llm_calls"] += 1
        case = self.retain(query, ans, source="llm")
        return self._record_hit(3, ans, 1.0, case.id if case else None, t0)

    def retain(
        self,
        raw_input: str,
        answer_text: str,
        *,
        source: str = "llm",
        intent: Optional[str] = None,
        enforce_memoizable: bool = False,
        tools_used: Sequence[str] = (),
    ) -> Optional[CaseRecord]:
        """Write a case back with source-priority override, dispute logging, SimHash/PQ alias merge, and cap K."""
        if enforce_memoizable and not is_memoizable_query(raw_input, tools_used=tools_used):
            return None
        norm = normalize_text(raw_input)
        clean_ans = (answer_text or "").strip()[:8000]
        if not norm or not clean_ans:
            return None

        h = norm_sha256(raw_input)
        if h in self.exact_index and self.exact_index[h] in self.cases:
            existing = self.cases[self.exact_index[h]]
            if existing.answer != clean_ans:
                if SOURCE_PRIORITY.get(source, 1) > SOURCE_PRIORITY.get(existing.source, 1):
                    existing.alternatives.append({
                        "answer": existing.answer,
                        "source": existing.source,
                        "hits": existing.hit_count,
                        "replaced_at": time.time(),
                    })
                    existing.answer = clean_ans
                    existing.source = source
                    existing.intent_label = intent or existing.intent_label
                    existing.created_at = time.time()
                else:
                    existing.alternatives.append({
                        "answer": clean_ans,
                        "source": source,
                        "hits": 1,
                        "recorded_at": time.time(),
                    })
            existing.hit_count += 1
            self._persist_case(existing)
            return existing

        emb = self.embedder.encode_one(raw_input)
        canonical = self.hasher.hash_vec(emb)

        # Canonical hash collision -> merge ONLY when answers match & no polarity conflict
        if canonical in self.hash_index and self.hash_index[canonical] in self.cases:
            existing = self.cases[self.hash_index[canonical]]
            if not has_intent_conflict(raw_input, existing.raw_input) and existing.answer == clean_ans:
                if raw_input != existing.raw_input and raw_input not in existing.aliases:
                    existing.aliases.append(raw_input)
                existing.hit_count += 1
                self.exact_index[h] = existing.id
                self._persist_case(existing)
                return existing

        case = CaseRecord(
            id=str(uuid.uuid4()),
            raw_input=raw_input.strip(),
            normalized_input=norm,
            embedding=emb,
            canonical_hash=canonical,
            intent_label=intent,
            answer=answer_text.strip()[:8000],
            source=source,
            embedder_version=self.embedder.version,
        )
        self.cases[case.id] = case
        self._index_case(case)
        self._persist_case(case)
        self._evict_if_needed()
        self._maybe_compress()
        return case

    def teach(self, input_text: str, answer_text: str, intent: Optional[str] = None) -> Optional[CaseRecord]:
        """Insert or overwrite a human-verified case (mitigates cache poisoning & cold start)."""
        return self.retain(input_text, answer_text, source="human", intent=intent, enforce_memoizable=False)

    def purge(self, query_or_id: str) -> int:
        """Remove a poisoned case by case ID or normalized query text."""
        target = (query_or_id or "").strip()
        if not target:
            return 0
        if target in self.cases:
            case = self.cases.pop(target)
            self._unindex_case(case)
            self._delete_case_db(case.id)
            return 1
        h = norm_sha256(target)
        cid = self.exact_index.get(h)
        if cid and cid in self.cases:
            case = self.cases.pop(cid)
            self._unindex_case(case)
            self._delete_case_db(case.id)
            return 1
        return 0

    def mark_false_positive(self, query_or_id: str) -> int:
        """Record a verified precision miss and purge the offending case."""
        removed = self.purge(query_or_id)
        if removed:
            self.stats_data["precision_samples"].append(0)
        return removed

    def _evict_if_needed(self) -> None:
        while len(self.cases) > self.K:
            victim = min(self.cases.values(), key=lambda c: c.reservoir_key())
            self._unindex_case(victim)
            del self.cases[victim.id]
            self._delete_case_db(victim.id)

    def _maybe_compress(self) -> None:
        if len(self.cases) >= max(4, int(self.K * self.compress_at_fraction)):
            self.compress()

    def compress(self, radius: Optional[float] = None) -> int:
        """Condensed-Nearest-Neighbor prototype compression.

        Groups strictly by identical answer so distinct answers are NEVER merged.
        Collapses redundant query clusters (>= radius) into the highest-hit prototype.
        """
        rad = self.compress_radius if radius is None else float(radius)
        by_answer: Dict[str, List[CaseRecord]] = defaultdict(list)
        for case in self.cases.values():
            by_answer[case.answer].append(case)

        kept: Dict[str, CaseRecord] = {}
        removed_ids: List[str] = []
        for _ans, group in by_answer.items():
            clusters: List[Tuple[CaseRecord, List[CaseRecord]]] = []
            for case in group:
                placed = False
                for rep, members in clusters:
                    if _dot(rep.embedding, case.embedding) >= rad:
                        members.append(case)
                        placed = True
                        break
                if not placed:
                    clusters.append((case, [case]))
            for _rep, members in clusters:
                best = max(members, key=lambda c: c.hit_count)
                best.hit_count = sum(c.hit_count for c in members)
                best.cost_saved = sum(c.cost_saved for c in members)
                aliases = set(best.aliases)
                for m in members:
                    if m.id != best.id:
                        removed_ids.append(m.id)
                        if m.raw_input != best.raw_input:
                            aliases.add(m.raw_input)
                        aliases.update(m.aliases)
                best.aliases = sorted(aliases)
                kept[best.id] = best

        for rid in removed_ids:
            self._delete_case_db(rid)
        self.cases = kept
        self.hash_index.clear()
        self.exact_index.clear()
        for case in self.cases.values():
            self._index_case(case)
            self._persist_case(case)
        return len(self.cases)

    def promote_high_hit_cases(self, min_hits: int = 10) -> int:
        promoted = 0
        for case in list(self.cases.values()):
            if case.hit_count >= min_hits and case.id not in self._promoted_ids:
                ans = case.answer
                norm_target = case.normalized_input
                self.register_rule(
                    f"promoted:{case.id}",
                    [norm_target],
                    lambda q, _a=ans, _n=norm_target: _a if normalize_text(q) == _n else None,
                )
                self._promoted_ids.add(case.id)
                promoted += 1
        return promoted

    def _record_hit(
        self,
        tier: int,
        answer: Optional[str],
        confidence: float,
        source_case_id: Optional[str],
        t0: float,
    ) -> Dict[str, Any]:
        lat_ms = (time.perf_counter() - t0) * 1000.0
        self.stats_data["tier_hits"][tier] += 1
        self.stats_data["latencies_ms"].append(lat_ms)
        if len(self.stats_data["latencies_ms"]) > 1000:
            self.stats_data["latencies_ms"] = self.stats_data["latencies_ms"][-1000:]
        return {
            "answer": answer,
            "tier_hit": tier,
            "confidence": round(float(confidence), 4),
            "source_case_id": source_case_id,
            "latency_ms": round(lat_ms, 3),
        }

    def stats(self) -> Dict[str, Any]:
        tier_hits = dict(self.stats_data["tier_hits"])
        total = sum(tier_hits.values())
        hit_rate_by_tier = {f"tier{t}": round(c / total, 4) if total else 0.0 for t, c in tier_hits.items()}
        llm_saved = tier_hits[0] + tier_hits[1] + tier_hits[2]
        ps = self.stats_data["precision_samples"]
        lats = self.stats_data["latencies_ms"]
        return {
            "embedder_version": self.embedder.version,
            "db_path": str(self.db_path),
            "tau": self.tau,
            "max_cases_k": self.K,
            "case_count": len(self.cases),
            "total_queries": total,
            "hit_rate_by_tier": hit_rate_by_tier,
            "llm_calls_saved": llm_saved,
            "conflicts_blocked": self.stats_data["conflicts_blocked"],
            "hit_precision": round(sum(ps) / len(ps), 4) if ps else None,
            "avg_latency_ms": round(sum(lats) / len(lats), 3) if lats else 0.0,
        }

    def handle_command(self, raw_args: str) -> str:
        args = (raw_args or "").strip()
        if not args or args.lower() in ("help", "-h", "--help"):
            return (
                "Semantic Memoization Cascade (`/cascade`):\n"
                "  /cascade stats                  — Show tier hit rates, case count, precision, latency\n"
                "  /cascade teach <query> = <ans>  — Store a human-verified answer (overrides LLM cache)\n"
                "  /cascade compress               — Run Condensed Nearest Neighbor prototype compression\n"
                "  /cascade purge <query_or_id>    — Evict a poisoned case from the cache"
            )
        parts = args.split(None, 1)
        head = parts[0].lower()
        rest = parts[1].strip() if len(parts) > 1 else ""
        if head == "stats":
            return json.dumps(self.stats(), indent=2)
        if head == "compress":
            before = len(self.cases)
            after = self.compress()
            return f"Compressed semantic case base: {before} -> {after} prototypes (distinct answers preserved)."
        if head == "purge":
            if not rest:
                return "Usage: /cascade purge <query_or_case_id>"
            removed = self.purge(rest)
            return f"Purged {removed} case(s)." if removed else "No matching case found."
        if head == "teach":
            if "=" not in rest:
                return "Usage: /cascade teach <query> = <answer>"
            q, a = rest.split("=", 1)
            rec = self.teach(q.strip(), a.strip())
            return f"Taught case {rec.id[:8]} for '{rec.raw_input}'." if rec else "Error: invalid input or answer."
        return "Unknown /cascade subcommand. Run `/cascade help`."

    def close(self) -> None:
        try:
            self._conn.close()
        except Exception:
            pass
