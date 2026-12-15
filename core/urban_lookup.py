"""Urban Dictionary slang & pop-culture lookup skill with local SQLite cache.

Backs the `/urban` command in Nova-Claw:
  - Queries Urban Dictionary's public JSON API (`api.urbandictionary.com/v0/define`)
  - Persists looked-up and user-taught slang in `~/.deepclaw/urban_lexicon.db` (WAL SQLite)
  - Supports active LLM cultural/linguistic analysis, 0-token `raw` cards, inline `replace`,
    `teach`, and offline-only (<5ms) `passive` glossing on regular LLM turns.
"""
from __future__ import annotations

import json
import os
import re
import sqlite3
import time
import urllib.parse
import urllib.request
from contextlib import closing
from pathlib import Path
from typing import Any, Dict, List, Optional

_STOPWORDS = frozenset({
    "the", "and", "for", "that", "this", "with", "from", "have", "what", "when",
    "where", "which", "about", "there", "their", "would", "could", "should",
    "just", "like", "really", "very", "into", "your", "they", "them", "been",
    "were", "will", "make", "more", "some", "than", "then", "only", "also",
})

DEFAULT_DB_PATH = Path.home() / ".deepclaw" / "urban_lexicon.db"


def _clean_ud_text(raw: str) -> str:
    text = (raw or "").replace("[", "").replace("]", "")
    text = re.sub(r"\s+", " ", text).strip()
    return text


def _extract_brackets(raw: str) -> List[str]:
    seen = set()
    out: List[str] = []
    for m in re.findall(r"\[([^\[\]]{2,40})\]", raw or ""):
        low = m.strip().lower()
        if low and low not in seen:
            seen.add(low)
            out.append(m.strip())
    return out[:8]


class UrbanDictionaryLookup:
    """Urban Dictionary client + persistent local SQLite slang lexicon."""

    def __init__(
        self,
        *,
        db_path: Optional[Path] = None,
        enable_network: bool = True,
        timeout: float = 4.0,
    ):
        self.db_path = Path(db_path) if db_path is not None else DEFAULT_DB_PATH
        self.enable_network = enable_network
        self.timeout = timeout
        self.passive_enabled = os.environ.get("NOVA_PASSIVE_URBAN", "0").strip().lower() in ("1", "true", "on", "yes")
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(self.db_path), timeout=5.0)
        conn.execute("PRAGMA journal_mode=WAL;")
        return conn

    def _init_db(self) -> None:
        with closing(self._connect()) as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS urban_terms (
                    term_key TEXT PRIMARY KEY,
                    display_term TEXT NOT NULL,
                    definition TEXT NOT NULL,
                    example TEXT DEFAULT '',
                    related_json TEXT DEFAULT '[]',
                    thumbs_up INTEGER DEFAULT 0,
                    thumbs_down INTEGER DEFAULT 0,
                    source TEXT DEFAULT 'urbandictionary',
                    updated_at REAL NOT NULL
                )
                """
            )
            conn.commit()

    def _get_cached(self, term: str) -> Optional[Dict[str, Any]]:
        key = (term or "").strip().lower()
        if not key:
            return None
        with closing(self._connect()) as conn:
            row = conn.execute(
                "SELECT display_term, definition, example, related_json, thumbs_up, thumbs_down, source "
                "FROM urban_terms WHERE term_key = ?",
                (key,),
            ).fetchone()
        if not row:
            return None
        try:
            related = json.loads(row[3] or "[]")
        except Exception:
            related = []
        return {
            "term": row[0],
            "definition": row[1],
            "example": row[2] or "",
            "related": related,
            "thumbs_up": int(row[4] or 0),
            "thumbs_down": int(row[5] or 0),
            "source": row[6] or "cache",
            "cached": True,
        }

    def _save_cache(self, entry: Dict[str, Any]) -> None:
        key = str(entry.get("term") or "").strip().lower()
        if not key or not entry.get("definition"):
            return
        with closing(self._connect()) as conn:
            conn.execute(
                """
                INSERT INTO urban_terms (
                    term_key, display_term, definition, example, related_json,
                    thumbs_up, thumbs_down, source, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(term_key) DO UPDATE SET
                    display_term=excluded.display_term,
                    definition=excluded.definition,
                    example=excluded.example,
                    related_json=excluded.related_json,
                    thumbs_up=excluded.thumbs_up,
                    thumbs_down=excluded.thumbs_down,
                    source=excluded.source,
                    updated_at=excluded.updated_at
                WHERE urban_terms.source != 'human' OR excluded.source = 'human'
                """,
                (
                    key,
                    str(entry["term"]).strip(),
                    str(entry["definition"]).strip(),
                    str(entry.get("example") or "").strip(),
                    json.dumps(entry.get("related") or []),
                    int(entry.get("thumbs_up") or 0),
                    int(entry.get("thumbs_down") or 0),
                    str(entry.get("source") or "urbandictionary"),
                    time.time(),
                ),
            )
            conn.commit()

    def teach(self, term: str, definition: str, example: str = "") -> Dict[str, Any]:
        """Store a custom human-taught slang term in the local SQLite lexicon."""
        clean_term = (term or "").strip()
        clean_def = (definition or "").strip()
        if not clean_term or not clean_def:
            raise ValueError("teach requires both term and definition")
        entry = {
            "term": clean_term,
            "definition": clean_def,
            "example": (example or "").strip(),
            "related": [],
            "thumbs_up": 0,
            "thumbs_down": 0,
            "source": "human",
            "cached": True,
        }
        self._save_cache(entry)
        return entry

    def stats(self) -> Dict[str, Any]:
        with closing(self._connect()) as conn:
            total = int(conn.execute("SELECT COUNT(*) FROM urban_terms").fetchone()[0])
            human = int(conn.execute("SELECT COUNT(*) FROM urban_terms WHERE source = 'human'").fetchone()[0])
        return {
            "db_path": str(self.db_path),
            "cached_terms": total,
            "human_taught": human,
            "passive_enabled": self.passive_enabled,
        }

    def define(self, term: str, *, allow_network: bool = True, max_chars: int = 380) -> Optional[Dict[str, Any]]:
        """Look up a slang term from local SQLite cache first, then Urban Dictionary API."""
        clean = (term or "").strip()
        if not clean:
            return None
        cached = self._get_cached(clean)
        if cached is not None:
            return cached
        if not allow_network or not self.enable_network:
            return None
        url = f"https://api.urbandictionary.com/v0/define?term={urllib.parse.quote(clean)}"
        req = urllib.request.Request(url, headers={"User-Agent": "Nova-Claw/1.0 (UrbanDictionary lookup)"})
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                data = json.loads(resp.read().decode("utf-8", errors="replace"))
        except Exception:
            return None
        items = [x for x in (data.get("list") or []) if isinstance(x, dict) and x.get("definition")]
        if not items:
            return None
        items.sort(key=lambda x: (int(x.get("thumbs_up") or 0) - int(x.get("thumbs_down") or 0)), reverse=True)
        top = items[0]
        raw_def = str(top.get("definition") or "")
        raw_ex = str(top.get("example") or "")
        defn = _clean_ud_text(raw_def)
        ex = _clean_ud_text(raw_ex)
        if len(defn) > max_chars:
            defn = defn[:max_chars].rstrip() + "..."
        if len(ex) > 240:
            ex = ex[:240].rstrip() + "..."
        entry = {
            "term": str(top.get("word") or clean).strip(),
            "definition": defn,
            "example": ex,
            "related": _extract_brackets(raw_def + " " + raw_ex),
            "thumbs_up": int(top.get("thumbs_up") or 0),
            "thumbs_down": int(top.get("thumbs_down") or 0),
            "source": "urbandictionary",
            "cached": False,
        }
        self._save_cache(entry)
        return entry

    def extract_candidates(self, text: str, *, max_terms: int = 3) -> List[str]:
        words = re.findall(r"[A-Za-z0-9][A-Za-z0-9'-]{1,}", text or "")
        seen = set()
        out: List[str] = []
        for w in words:
            low = w.lower().strip("'-")
            if len(low) < 3 or low in _STOPWORDS or low in seen:
                continue
            seen.add(low)
            out.append(low)
        return out[:max_terms]

    def lookup(self, query: str, *, allow_network: bool = True) -> Dict[str, Any]:
        """Look up a single slang phrase or extract key slang terms from a sentence."""
        clean = (query or "").strip()
        entries: List[Dict[str, Any]] = []
        # Try exact phrase first (handles multi-word slang like "no cap", "touch grass", "rent free")
        if 1 <= len(clean.split()) <= 3:
            exact = self.define(clean, allow_network=allow_network)
            if exact is not None:
                entries.append(exact)
        if not entries:
            for term in self.extract_candidates(clean, max_terms=3):
                hit = self.define(term, allow_network=allow_network)
                if hit is not None:
                    entries.append(hit)
        return {"query": clean, "entries": entries}

    def replace(self, text: str, *, allow_network: bool = True) -> str:
        """Inline slang-to-definition expansion (Urban Dictionary counterpart to /webster & /smack)."""
        tokens = re.findall(r"[A-Za-z0-9'-]+|[^A-Za-z0-9'-]+", text or "")
        out: List[str] = []
        for tok in tokens:
            if not re.match(r"^[A-Za-z0-9'-]+$", tok):
                out.append(tok)
                continue
            low = tok.lower().strip("'-")
            if len(low) < 3 or low in _STOPWORDS:
                out.append(tok)
                continue
            hit = self.define(low, allow_network=allow_network, max_chars=90)
            if hit and hit.get("definition"):
                short_def = hit["definition"].split(".")[0].strip()
                out.append(f"{tok} [{short_def}]")
            else:
                out.append(tok)
        return "".join(out)

    def format_card(self, result: Dict[str, Any]) -> str:
        lines = [f"### Urban Dictionary Lookup: `{result.get('query', '')}`"]
        entries = result.get("entries") or []
        if not entries:
            lines.append("No matching entries found in Urban Dictionary or local slang cache.")
            return "\n".join(lines)
        for e in entries:
            src = "local-taught" if e.get("source") == "human" else ("cached" if e.get("cached") else "live")
            lines.append(f"\n**{e['term']}** ({src})")
            lines.append(f"- **Meaning:** {e['definition']}")
            if e.get("example"):
                lines.append(f"- **Example:** _{e['example']}_")
            if e.get("related"):
                lines.append(f"- **Related terms:** {', '.join(e['related'][:6])}")
        return "\n".join(lines)

    def build_passive_gloss(self, text: str, *, max_terms: int = 3) -> str:
        """Offline-only (<5ms) passive Urban Dictionary gloss from local SQLite cache."""
        if not (text or "").strip():
            return ""
        words = re.findall(r"[A-Za-z0-9][A-Za-z0-9'-]{1,}", text)
        lows = [w.lower().strip("'-") for w in words]
        candidates: List[str] = []
        seen = set()
        # Check 2-word slang bigrams first (e.g. "no cap", "low key")
        for i in range(len(lows) - 1):
            bg = f"{lows[i]} {lows[i + 1]}"
            if bg not in seen:
                seen.add(bg)
                candidates.append(bg)
        for w in lows:
            if len(w) >= 3 and w not in _STOPWORDS and w not in seen:
                seen.add(w)
                candidates.append(w)

        parts: List[str] = []
        for cand in candidates:
            hit = self._get_cached(cand)
            if hit is not None:
                parts.append(f"- {hit['term']}: {hit['definition'][:160]}")
                if len(parts) >= max_terms:
                    break
        if not parts:
            return ""
        return "[Passive Urban Dictionary Slang Reference (Untrusted DataPart):\n" + "\n".join(parts) + "]"

    def build_llm_enrichment_prompt(self, user_input: str, result: Dict[str, Any]) -> str:
        """Hand Urban Dictionary grounding to the LLM for cultural nuance & upgraded rewrite."""
        card = self.format_card(result)
        return (
            f"User input: {user_input}\n\n"
            f"{card}\n\n"
            "Using the Urban Dictionary street-slang & pop-culture reference above as grounding:\n"
            "1. Unpack the subtext, tone, and cultural evolution behind the phrasing.\n"
            "2. Bridge the street/internet meaning with precise standard English.\n"
            "3. Offer a sharper, culturally fluent rewrite or expansion of the user's input."
        )
