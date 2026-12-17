"""
core/lexical_cascade_router.py
Zero-LLM abstract-array decision router for Nova-Claw.

Layers:
  0. Locked static config / exact-match rules
  1. Explicit slash commands (/define, /dict, /thesaurus, /syn, /map, /smack, /dictcom, /wiki, /lookup)
  2. Guarded natural-language lexical & Wikipedia intents (blocks code/debug/live-temporal prompts)
  3. Per-word semantic decompression via SQLite -> macOS DictionaryServices -> optional open APIs
"""

from __future__ import annotations

import ctypes
import hashlib
import json
import re
import sqlite3
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional

# ---------------------------------------------------------------------------
# Constants & Guards
# ---------------------------------------------------------------------------

STOP_WORDS: frozenset[str] = frozenset(
    {
        "a", "an", "the", "and", "or", "but", "if", "then", "else", "when", "at",
        "by", "for", "with", "about", "against", "between", "into", "through",
        "during", "before", "after", "above", "below", "to", "from", "up", "down",
        "in", "out", "on", "off", "over", "under", "again", "further", "once",
        "is", "am", "are", "was", "were", "be", "been", "being", "have", "has",
        "had", "do", "does", "did", "of", "as", "it", "its", "this", "that",
        "these", "those", "he", "she", "they", "we", "you", "i", "me", "my",
        "our", "your", "their", "them", "not", "no", "nor", "so", "too", "very",
    }
)

# Blocks natural-language "define X" / "what is X" from hijacking engineering or live-web queries
CODE_ESCALATION_TERMS: frozenset[str] = frozenset(
    {
        "python", "rust", "swift", "golang", "zsh", "bash", "c++", "c#", "objective-c",
        "function", "variable", "class", "struct", "enum", "borrow", "checker",
        "compiler", "segfault", "traceback", "exception", "error", "bug", "debug",
        "fix", "refactor", "implement", "write", "script", "regex", "api", "endpoint",
        "sql", "docker", "cargo", "xcode", "mlx", "cuda", "ane", "coreml", "compare",
        "difference", "versus", "vs", "why", "how",
        # Live/temporal terms that should escalate to real-time web_search / LLM
        "weather", "forecast", "temperature", "today", "tonight", "tomorrow",
        "now", "current", "latest", "price", "stock", "score", "news",
    }
)

WORD_RE = re.compile(r"[A-Za-z][A-Za-z'-]*")
USER_AGENT = "NovaClaw-ZeroLLMRouter/1.0 (local-first macOS desktop assistant)"
K_CF_STRING_ENCODING_UTF8 = 0x08000100
DEFAULT_LEXICAL_DB_PATH = Path.home() / ".deepclaw" / "lexical_cascade.db"


def estimate_tokens(text: str) -> int:
    return max(1, len(text) // 4)


# ---------------------------------------------------------------------------
# macOS CoreServices / DictionaryServices Bridge (No GUI Launch)
# ---------------------------------------------------------------------------

class _CFRange(ctypes.Structure):
    _fields_ = [("location", ctypes.c_long), ("length", ctypes.c_long)]


class MacOSDictionaryBridge:
    """
    Queries individual macOS Dictionary.app bundles directly via DictionaryServices:
      - New Oxford American Dictionary (NOAD)
      - Oxford American Writer's Thesaurus (OAWT)
      - Apple Dictionary
      - Wikipedia
    Safe no-op on non-macOS hosts (returns None cleanly).
    """

    def __init__(self) -> None:
        self.available = False
        self._cf: Optional[ctypes.CDLL] = None
        self._ds: Optional[ctypes.CDLL] = None
        self._dict_map: dict[str, ctypes.c_void_p] = {}
        self._retained_set: Optional[ctypes.c_void_p] = None
        if sys.platform != "darwin":
            return
        self._init_frameworks()

    def _init_frameworks(self) -> None:
        try:
            cf = ctypes.CDLL("/System/Library/Frameworks/CoreFoundation.framework/CoreFoundation")
            try:
                ds = ctypes.CDLL(
                    "/System/Library/Frameworks/CoreServices.framework/Frameworks/"
                    "DictionaryServices.framework/DictionaryServices"
                )
            except OSError:
                ds = ctypes.CDLL("/System/Library/Frameworks/CoreServices.framework/CoreServices")

            cf.CFStringCreateWithCString.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_uint32]
            cf.CFStringCreateWithCString.restype = ctypes.c_void_p
            cf.CFStringGetLength.argtypes = [ctypes.c_void_p]
            cf.CFStringGetLength.restype = ctypes.c_long
            cf.CFStringGetMaximumSizeForEncoding.argtypes = [ctypes.c_long, ctypes.c_uint32]
            cf.CFStringGetMaximumSizeForEncoding.restype = ctypes.c_long
            cf.CFStringGetCString.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_long, ctypes.c_uint32]
            cf.CFStringGetCString.restype = ctypes.c_bool
            cf.CFSetGetCount.argtypes = [ctypes.c_void_p]
            cf.CFSetGetCount.restype = ctypes.c_long
            cf.CFSetGetValues.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p)]
            cf.CFSetGetValues.restype = None
            cf.CFRelease.argtypes = [ctypes.c_void_p]
            cf.CFRelease.restype = None

            ds.DCSCopyTextDefinition.argtypes = [ctypes.c_void_p, ctypes.c_void_p, _CFRange]
            ds.DCSCopyTextDefinition.restype = ctypes.c_void_p

            if hasattr(ds, "DCSCopyAvailableDictionaries") and hasattr(ds, "DCSDictionaryGetName"):
                ds.DCSCopyAvailableDictionaries.argtypes = []
                ds.DCSCopyAvailableDictionaries.restype = ctypes.c_void_p
                ds.DCSDictionaryGetName.argtypes = [ctypes.c_void_p]
                ds.DCSDictionaryGetName.restype = ctypes.c_void_p

                dset = ds.DCSCopyAvailableDictionaries()
                if dset:
                    self._retained_set = dset
                    count = cf.CFSetGetCount(dset)
                    if count > 0:
                        arr = (ctypes.c_void_p * count)()
                        cf.CFSetGetValues(dset, arr)
                        self._cf = cf
                        for i in range(count):
                            ref = arr[i]
                            if not ref:
                                continue
                            name_ref = ds.DCSDictionaryGetName(ref)
                            if name_ref:
                                name = self._cf_to_str(name_ref)
                                if name:
                                    self._dict_map[name.lower()] = ref

            self._cf = cf
            self._ds = ds
            self.available = True
        except Exception:
            self.available = False

    def close(self) -> None:
        if self._cf and self._retained_set:
            self._cf.CFRelease(self._retained_set)
            self._retained_set = None
            self._dict_map.clear()

    def _cf_to_str(self, cf_str: ctypes.c_void_p) -> Optional[str]:
        if not self._cf or not cf_str:
            return None
        length = self._cf.CFStringGetLength(cf_str)
        max_size = self._cf.CFStringGetMaximumSizeForEncoding(length, K_CF_STRING_ENCODING_UTF8) + 1
        buf = ctypes.create_string_buffer(max_size)
        ok = self._cf.CFStringGetCString(cf_str, buf, max_size, K_CF_STRING_ENCODING_UTF8)
        if not ok:
            return None
        return buf.value.decode("utf-8", errors="replace")

    def list_dictionaries(self) -> list[str]:
        return sorted(self._dict_map.keys())

    def _find_dict_ref(self, substrings: tuple[str, ...]) -> Optional[ctypes.c_void_p]:
        for name, ref in self._dict_map.items():
            if all(sub in name for sub in substrings):
                return ref
        return None

    def lookup(self, term: str, kind: str = "default") -> tuple[Optional[str], str]:
        """kind: 'noad' | 'thesaurus' | 'apple' | 'wikipedia' | 'default'"""
        if not self.available or not self._cf or not self._ds or not term.strip():
            return None, "unavailable"

        target_ref: Optional[ctypes.c_void_p] = None
        source_label = "macos_default_dict"

        if kind == "noad":
            target_ref = self._find_dict_ref(("oxford", "american", "dictionary"))
            source_label = "macos_noad"
        elif kind == "thesaurus":
            target_ref = self._find_dict_ref(("thesaurus",))
            source_label = "macos_oawt"
        elif kind == "apple":
            target_ref = self._find_dict_ref(("apple", "dictionary"))
            source_label = "macos_apple_dict"
        elif kind == "wikipedia":
            target_ref = self._find_dict_ref(("wikipedia",))
            source_label = "macos_wikipedia_dict"

        if kind != "default" and target_ref is None:
            return None, f"{source_label}_not_installed"

        cf_term = self._cf.CFStringCreateWithCString(
            None, term.strip().encode("utf-8"), K_CF_STRING_ENCODING_UTF8
        )
        if not cf_term:
            return None, "cf_alloc_failed"

        result_ref = None
        try:
            utf16_len = self._cf.CFStringGetLength(cf_term)
            result_ref = self._ds.DCSCopyTextDefinition(
                target_ref, cf_term, _CFRange(0, utf16_len)
            )
            if not result_ref:
                return None, "miss"
            text = self._cf_to_str(result_ref)
            if not text or not text.strip():
                return None, "miss"
            return text.strip(), source_label
        finally:
            if result_ref:
                self._cf.CFRelease(result_ref)
            self._cf.CFRelease(cf_term)

    @staticmethod
    def parse_thesaurus_synonyms(raw_entry: str, limit: int = 12) -> list[str]:
        """Extracts candidate synonym words from Oxford American Writer's Thesaurus raw text."""
        if not raw_entry:
            return []
        cleaned = re.sub(r"\|[^|]*\|", " ", raw_entry)
        cleaned = re.sub(r"\([^)]*\)", " ", cleaned)
        candidates: list[str] = []
        seen: set[str] = set()
        for chunk in re.split(r"[,;•·]", cleaned):
            phrase = re.sub(
                r"^(noun|verb|adjective|adverb|synonyms?|see also|related)\b[:\s]*",
                "",
                chunk.strip(),
                flags=re.I,
            )
            phrase = phrase.strip(" .:")
            if 2 <= len(phrase) <= 32 and re.fullmatch(r"[A-Za-z][A-Za-z -]*", phrase):
                low = phrase.lower()
                if low not in seen and low not in STOP_WORDS:
                    seen.add(low)
                    candidates.append(phrase)
                    if len(candidates) >= limit:
                        break
        return candidates


# ---------------------------------------------------------------------------
# SQLite Cache & Existing Cascade Integration
# ---------------------------------------------------------------------------

class LexicalStore:
    """
    Compatible with an existing deepclaw SQLite DB.
    Creates additive cache tables (zero mutation to existing tables).
    """

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(str(self.db_path))
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA journal_mode = WAL;")
        self.conn.execute("PRAGMA busy_timeout = 5000;")
        self._ensure_tables()

    def _ensure_tables(self) -> None:
        self.conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS zero_llm_lex_cache (
                word TEXT PRIMARY KEY,
                definition TEXT,
                synonyms_json TEXT,
                source TEXT,
                updated_at REAL
            );
            CREATE TABLE IF NOT EXISTS zero_llm_wiki_cache (
                normalized_title TEXT PRIMARY KEY,
                title TEXT,
                description TEXT,
                extract TEXT,
                page_url TEXT,
                fetched_at REAL
            );
            CREATE TABLE IF NOT EXISTS zero_llm_uniqueness_state (
                input_hash TEXT PRIMARY KEY,
                rotation_index INTEGER NOT NULL DEFAULT 0,
                updated_at REAL
            );
            """
        )
        self.conn.commit()

    def get_lex(self, word: str) -> Optional[dict[str, Any]]:
        row = self.conn.execute(
            "SELECT word, definition, synonyms_json, source FROM zero_llm_lex_cache WHERE word = ?",
            (word.lower(),),
        ).fetchone()
        if row:
            return {
                "word": row["word"],
                "definition": row["definition"],
                "synonyms": json.loads(row["synonyms_json"] or "[]"),
                "source": row["source"],
            }
        for table_sql in (
            "SELECT definition FROM dictionary WHERE lower(word) = ? LIMIT 1",
            "SELECT definition FROM entries WHERE lower(word) = ? LIMIT 1",
        ):
            try:
                hit = self.conn.execute(table_sql, (word.lower(),)).fetchone()
                if hit and hit[0]:
                    return {
                        "word": word.lower(),
                        "definition": str(hit[0]),
                        "synonyms": [],
                        "source": "existing_sqlite_dictionary",
                    }
            except sqlite3.OperationalError:
                continue
        return None

    def put_lex(self, word: str, definition: Optional[str], synonyms: list[str], source: str) -> None:
        self.conn.execute(
            """
            INSERT INTO zero_llm_lex_cache (word, definition, synonyms_json, source, updated_at)
            VALUES (?, ?, ?, ?, ?)
            ON CONFLICT(word) DO UPDATE SET
                definition = COALESCE(excluded.definition, zero_llm_lex_cache.definition),
                synonyms_json = CASE
                    WHEN excluded.synonyms_json != '[]' THEN excluded.synonyms_json
                    ELSE zero_llm_lex_cache.synonyms_json
                END,
                source = excluded.source,
                updated_at = excluded.updated_at
            """,
            (word.lower(), definition, json.dumps(synonyms), source, time.time()),
        )
        self.conn.commit()

    def get_wiki(self, title: str, ttl_seconds: int = 30 * 86400) -> Optional[dict[str, Any]]:
        row = self.conn.execute(
            "SELECT title, description, extract, page_url, fetched_at FROM zero_llm_wiki_cache WHERE normalized_title = ?",
            (title.strip().lower(),),
        ).fetchone()
        if not row:
            return None
        if (time.time() - float(row["fetched_at"])) > ttl_seconds:
            return None
        return {
            "title": row["title"],
            "description": row["description"],
            "extract": row["extract"],
            "page_url": row["page_url"],
            "source": "sqlite_wiki_cache",
        }

    def put_wiki(self, query_key: str, title: str, description: str, extract: str, page_url: str) -> None:
        self.conn.execute(
            """
            INSERT INTO zero_llm_wiki_cache (normalized_title, title, description, extract, page_url, fetched_at)
            VALUES (?, ?, ?, ?, ?, ?)
            ON CONFLICT(normalized_title) DO UPDATE SET
                title = excluded.title,
                description = excluded.description,
                extract = excluded.extract,
                page_url = excluded.page_url,
                fetched_at = excluded.fetched_at
            """,
            (query_key.strip().lower(), title, description, extract, page_url, time.time()),
        )
        self.conn.commit()

    def next_rotation(self, text: str) -> int:
        digest = hashlib.sha256(text.strip().lower().encode("utf-8")).hexdigest()
        row = self.conn.execute(
            "SELECT rotation_index FROM zero_llm_uniqueness_state WHERE input_hash = ?", (digest,)
        ).fetchone()
        idx = (int(row["rotation_index"]) + 1) if row else 0
        self.conn.execute(
            """
            INSERT INTO zero_llm_uniqueness_state (input_hash, rotation_index, updated_at)
            VALUES (?, ?, ?)
            ON CONFLICT(input_hash) DO UPDATE SET
                rotation_index = excluded.rotation_index,
                updated_at = excluded.updated_at
            """,
            (digest, idx, time.time()),
        )
        self.conn.commit()
        return idx


# ---------------------------------------------------------------------------
# Opt-in Online Fallbacks (Free Dictionary API + Wikimedia REST/OpenSearch)
# ---------------------------------------------------------------------------

def _http_get_json(url: str, timeout: float = 4.0) -> Optional[Any]:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            if resp.status != 200:
                return None
            return json.loads(resp.read().decode("utf-8"))
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError):
        return None


def fetch_free_dictionary_api(word: str) -> Optional[dict[str, Any]]:
    encoded = urllib.parse.quote(word.strip().lower())
    data = _http_get_json(f"https://api.dictionaryapi.dev/api/v2/entries/en/{encoded}")
    if not isinstance(data, list) or not data:
        return None
    definitions: list[str] = []
    synonyms: list[str] = []
    for entry in data:
        for meaning in entry.get("meanings", []):
            pos = meaning.get("partOfSpeech", "")
            synonyms.extend(meaning.get("synonyms", []))
            for d in meaning.get("definitions", [])[:2]:
                text = d.get("definition")
                if text:
                    definitions.append(f"({pos}) {text}" if pos else text)
                synonyms.extend(d.get("synonyms", []))
    dedup_syn = list(dict.fromkeys(s for s in synonyms if s and s.lower() != word.lower()))[:15]
    return {
        "definition": " | ".join(definitions[:3]) if definitions else None,
        "synonyms": dedup_syn,
        "source": "free_dictionary_api",
    }


def fetch_wikipedia_summary(topic: str) -> dict[str, Any]:
    encoded_title = urllib.parse.quote(topic.strip().replace(" ", "_"))
    summary = _http_get_json(f"https://en.wikipedia.org/api/rest_v1/page/summary/{encoded_title}")
    if isinstance(summary, dict) and summary.get("type") == "standard" and summary.get("extract"):
        return {
            "status": "hit",
            "title": summary.get("title", topic),
            "description": summary.get("description", ""),
            "extract": summary["extract"],
            "page_url": summary.get("content_urls", {}).get("desktop", {}).get("page", ""),
            "source": "wikipedia_rest_api",
        }
    encoded_q = urllib.parse.quote(topic.strip())
    os_data = _http_get_json(
        f"https://en.wikipedia.org/w/api.php?action=opensearch&search={encoded_q}&limit=5&namespace=0&format=json"
    )
    if isinstance(os_data, list) and len(os_data) >= 4 and os_data[1]:
        candidates = [
            {"title": t, "description": d, "url": u}
            for t, d, u in zip(os_data[1], os_data[2], os_data[3])
        ]
        return {"status": "disambiguation", "candidates": candidates, "source": "wikipedia_opensearch"}
    return {"status": "miss", "source": "wikipedia_miss"}


# ---------------------------------------------------------------------------
# Abstract-Array Routing Engine ("If-Statement Disguised as an LLM")
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class DecisionRule:
    rule_id: str
    priority: int
    predicate: Callable[[str, str], Optional[str]]
    handler: Callable[[str, str], dict[str, Any]]
    description: str = ""


@dataclass
class LexicalCascadeRouter:
    db_path: str | Path = DEFAULT_LEXICAL_DB_PATH
    allow_online_fallback: bool = True
    static_rules: dict[str, str] = field(default_factory=dict)
    _store: LexicalStore = field(init=False)
    _mac: MacOSDictionaryBridge = field(init=False)
    _pipeline: list[DecisionRule] = field(init=False)

    def __post_init__(self) -> None:
        self._store = LexicalStore(self.db_path)
        self._mac = MacOSDictionaryBridge()
        self._pipeline = self._build_abstract_array()

    def close(self) -> None:
        self._mac.close()
        self._store.conn.close()

    # ----- Core Resolution Primitives -----

    def resolve_word(self, raw_word: str, *, allow_online: Optional[bool] = None) -> dict[str, Any]:
        word = raw_word.strip().lower()
        use_online = self.allow_online_fallback if allow_online is None else allow_online
        definition: Optional[str] = None
        synonyms: list[str] = []
        sources: list[str] = []

        cached = self._store.get_lex(word)
        if cached:
            definition = cached.get("definition")
            synonyms = list(cached.get("synonyms") or [])
            sources.append(cached["source"])

        if not definition:
            d_text, d_src = self._mac.lookup(word, kind="noad")
            if not d_text:
                d_text, d_src = self._mac.lookup(word, kind="apple")
            if d_text:
                definition = d_text
                sources.append(d_src)

        if not synonyms:
            t_text, t_src = self._mac.lookup(word, kind="thesaurus")
            if t_text:
                synonyms = self._mac.parse_thesaurus_synonyms(t_text)
                sources.append(t_src)

        if use_online and (not definition or not synonyms):
            api_hit = fetch_free_dictionary_api(word)
            if api_hit:
                if not definition and api_hit.get("definition"):
                    definition = api_hit["definition"]
                if not synonyms and api_hit.get("synonyms"):
                    synonyms = api_hit["synonyms"]
                sources.append(api_hit["source"])

        if definition or synonyms:
            self._store.put_lex(word, definition, synonyms, "+".join(sources) or "local")

        return {
            "word": word,
            "definition": definition,
            "alternatives": synonyms,
            "sources": sources,
            "links": {
                "macos_dict": f"dict://{urllib.parse.quote(word)}",
                "dictionary_com": f"https://www.dictionary.com/browse/{urllib.parse.quote(word)}",
                "thesaurus_com": f"https://www.thesaurus.com/browse/{urllib.parse.quote(word)}",
            },
        }

    def map_input_words(
        self,
        text: str,
        include_stopwords: bool = False,
        allow_online: bool = False,
    ) -> list[dict[str, Any]]:
        """Map content words locally (<10ms) by default; pass allow_online=True to hydrate misses."""
        tokens = WORD_RE.findall(text)
        mapped: list[dict[str, Any]] = []
        seen: set[str] = set()
        for tok in tokens:
            low = tok.lower()
            if not include_stopwords and low in STOP_WORDS:
                continue
            if low in seen:
                continue
            seen.add(low)
            mapped.append(self.resolve_word(low, allow_online=allow_online))
        return mapped

    def resolve_wiki(self, topic: str) -> dict[str, Any]:
        cached = self._store.get_wiki(topic)
        if cached:
            return {"status": "hit", **cached}

        mac_wiki, mac_src = self._mac.lookup(topic, kind="wikipedia")
        if mac_wiki and len(mac_wiki) >= 40:
            self._store.put_wiki(topic, topic, "macOS Dictionary Wikipedia", mac_wiki, "")
            return {"status": "hit", "title": topic, "extract": mac_wiki, "source": mac_src}

        if self.allow_online_fallback:
            hit = fetch_wikipedia_summary(topic)
            if hit["status"] == "hit":
                self._store.put_wiki(
                    topic, hit["title"], hit.get("description", ""), hit["extract"], hit.get("page_url", "")
                )
            return hit

        return {"status": "miss", "source": "offline_miss"}

    # ----- Guarded Predicate Helpers -----

    @staticmethod
    def _has_code_context(low: str) -> bool:
        if "```" in low:
            return True
        tokens = set(re.findall(r"[a-z0-9_#+-]+", low))
        return bool(tokens & CODE_ESCALATION_TERMS)

    @staticmethod
    def _prefix_match(prefixes: tuple[str, ...], guard_code: bool = False):
        def _pred(raw: str, low: str) -> Optional[str]:
            if guard_code and LexicalCascadeRouter._has_code_context(low):
                return None
            for p in prefixes:
                if low.startswith(p):
                    arg = raw[len(p):].strip(" ?.!\"'")
                    return arg or None
            return None
        return _pred

    # ----- Handlers -----

    def _handle_define(self, raw: str, arg: str) -> dict[str, Any]:
        if len(WORD_RE.findall(arg)) > 1:
            items = self.map_input_words(arg, allow_online=False)
            return {"type": "word_map", "query": arg, "entries": items}
        entry = self.resolve_word(arg)
        return {"type": "definition", **entry}

    def _handle_thesaurus(self, raw: str, arg: str) -> dict[str, Any]:
        entry = self.resolve_word(arg)
        return {
            "type": "thesaurus",
            "word": entry["word"],
            "alternatives": entry["alternatives"],
            "sources": entry["sources"],
            "links": entry["links"],
        }

    def _handle_map(self, raw: str, arg: str) -> dict[str, Any]:
        include_stop = "--all" in arg
        allow_online = "--online" in arg and self.allow_online_fallback
        cleaned = arg.replace("--all", "").replace("--online", "").strip()
        return {
            "type": "semantic_map",
            "input": cleaned,
            "include_stopwords": include_stop,
            "entries": self.map_input_words(cleaned, include_stopwords=include_stop, allow_online=allow_online),
        }

    def _handle_smack(self, raw: str, arg: str) -> dict[str, Any]:
        rotation = self._store.next_rotation(arg)
        out_tokens: list[str] = []
        substitutions: list[dict[str, str]] = []
        for match in re.finditer(r"([A-Za-z][A-Za-z'-]*|[^A-Za-z]+)", arg):
            chunk = match.group(0)
            if not WORD_RE.fullmatch(chunk) or chunk.lower() in STOP_WORDS:
                out_tokens.append(chunk)
                continue
            info = self.resolve_word(chunk, allow_online=False)
            alts = info["alternatives"]
            if alts:
                replacement = alts[rotation % len(alts)]
                if chunk[0].isupper():
                    replacement = replacement.capitalize()
                out_tokens.append(replacement)
                substitutions.append({"original": chunk, "replaced_with": replacement})
            else:
                out_tokens.append(chunk)
        return {
            "type": "smack_rewrite",
            "rotation_index": rotation,
            "original": arg,
            "rewritten": "".join(out_tokens),
            "substitutions": substitutions,
        }

    def _handle_dictcom(self, raw: str, arg: str) -> dict[str, Any]:
        word = arg.strip().lower()
        q = urllib.parse.quote(word)
        return {
            "type": "external_links",
            "word": word,
            "dictionary_com": f"https://www.dictionary.com/browse/{q}",
            "thesaurus_com": f"https://www.thesaurus.com/browse/{q}",
            "macos_dict": f"dict://{q}",
            "note": "Dictionary.com blocks unauthenticated JSON scraping; direct links returned.",
        }

    def _handle_wiki(self, raw: str, arg: str) -> dict[str, Any]:
        return {"type": "wikipedia", "query": arg, **self.resolve_wiki(arg)}

    # ----- Abstract Array Definition -----

    def _build_abstract_array(self) -> list[DecisionRule]:
        rules = [
            DecisionRule(
                rule_id="slash_define",
                priority=10,
                predicate=self._prefix_match(("/define ", "/dict ")),
                handler=self._handle_define,
                description="Explicit dictionary definition command",
            ),
            DecisionRule(
                rule_id="slash_thesaurus",
                priority=11,
                predicate=self._prefix_match(("/thesaurus ", "/syn ")),
                handler=self._handle_thesaurus,
                description="Explicit thesaurus/synonym lookup command",
            ),
            DecisionRule(
                rule_id="slash_map",
                priority=12,
                predicate=self._prefix_match(("/map ",)),
                handler=self._handle_map,
                description="Full-input per-word definition and alternative mapping",
            ),
            DecisionRule(
                rule_id="slash_smack",
                priority=13,
                predicate=self._prefix_match(("/smack ",)),
                handler=self._handle_smack,
                description="Synonym-swapped rewrite with uniqueness rotation",
            ),
            DecisionRule(
                rule_id="slash_dictcom",
                priority=14,
                predicate=self._prefix_match(("/dictcom ",)),
                handler=self._handle_dictcom,
                description="Direct Dictionary.com, Thesaurus.com, and dict:// links",
            ),
            DecisionRule(
                rule_id="slash_wiki",
                priority=15,
                predicate=self._prefix_match(("/wiki ", "/lookup ")),
                handler=self._handle_wiki,
                description="Explicit zero-LLM Wikipedia lookup",
            ),
            DecisionRule(
                rule_id="nl_define",
                priority=20,
                predicate=self._prefix_match(
                    ("define ", "definition of ", "meaning of ", "what does "), guard_code=True
                ),
                handler=lambda raw, arg: self._handle_define(
                    raw, re.sub(r"\s+mean$", "", arg, flags=re.I).strip()
                ),
                description="Guarded natural-language definition trigger",
            ),
            DecisionRule(
                rule_id="nl_thesaurus",
                priority=21,
                predicate=self._prefix_match(
                    ("synonyms for ", "synonym for ", "alternatives to ", "other words for "),
                    guard_code=True,
                ),
                handler=self._handle_thesaurus,
                description="Guarded natural-language synonym trigger",
            ),
            DecisionRule(
                rule_id="nl_wiki",
                priority=22,
                predicate=self._prefix_match(
                    ("wikipedia ", "wiki ", "who is ", "who was ", "what is ", "what are "),
                    guard_code=True,
                ),
                handler=self._handle_wiki,
                description="Guarded natural-language Wikipedia trigger",
            ),
        ]
        return sorted(rules, key=lambda r: r.priority)

    # ----- Entry Point & Formatter -----

    def evaluate(self, user_prompt: str) -> dict[str, Any]:
        t0 = time.perf_counter()
        raw = (user_prompt or "").strip()
        low = raw.lower()

        if low in self.static_rules:
            resp = self.static_rules[low]
            return {
                "matched": True,
                "llm_invoked": False,
                "rule_id": "static_exact_match",
                "latency_ms": round((time.perf_counter() - t0) * 1000, 3),
                "tokens_saved": estimate_tokens(raw) + estimate_tokens(resp),
                "response": {"type": "static", "text": resp},
            }

        for rule in self._pipeline:
            arg = rule.predicate(raw, low)
            if arg is not None:
                result = rule.handler(raw, arg)
                serialized = json.dumps(result)
                return {
                    "matched": True,
                    "llm_invoked": False,
                    "rule_id": rule.rule_id,
                    "latency_ms": round((time.perf_counter() - t0) * 1000, 3),
                    "tokens_saved": estimate_tokens(raw) + estimate_tokens(serialized),
                    "response": result,
                }

        return {"matched": False, "llm_invoked": True, "rule_id": None, "response": None}

    @staticmethod
    def format_response(hit: dict[str, Any]) -> str:
        """Render a structured evaluate() hit as a concise Markdown card for Nova-Claw chat."""
        resp = hit.get("response") or {}
        rtype = resp.get("type")
        if rtype == "static":
            return str(resp.get("text") or "")
        if rtype == "definition":
            word = resp.get("word", "")
            defn = resp.get("definition") or "(no local definition found)"
            alts = resp.get("alternatives") or []
            lines = [f"**{word}**", defn]
            if alts:
                lines.append(f"Alternatives: {', '.join(alts[:8])}")
            return "\n".join(lines)
        if rtype == "thesaurus":
            word = resp.get("word", "")
            alts = resp.get("alternatives") or []
            return f"**Thesaurus — {word}:** {', '.join(alts) if alts else '(no synonyms cached/installed)'}"
        if rtype in ("semantic_map", "word_map"):
            entries = resp.get("entries") or []
            if not entries:
                return "No content words found to map."
            lines = []
            for e in entries:
                defn = (e.get("definition") or "n/a")[:140]
                alts = ", ".join((e.get("alternatives") or [])[:5]) or "n/a"
                lines.append(f"- **{e['word']}**: {defn} | *alts:* {alts}")
            return "\n".join(lines)
        if rtype == "smack_rewrite":
            return f"{resp.get('rewritten', '')} *(rotation #{resp.get('rotation_index', 0)})*"
        if rtype == "external_links":
            return (
                f"**{resp.get('word', '')}** links:\n"
                f"- Dictionary.com: {resp.get('dictionary_com')}\n"
                f"- Thesaurus.com: {resp.get('thesaurus_com')}\n"
                f"- macOS Dictionary: {resp.get('macos_dict')}"
            )
        if rtype == "wikipedia":
            status = resp.get("status")
            if status == "hit":
                title = resp.get("title") or resp.get("query")
                extract = resp.get("extract") or ""
                url = resp.get("page_url") or ""
                suffix = f"\n{url}" if url else ""
                return f"**Wikipedia — {title}**\n{extract}{suffix}"
            if status == "disambiguation":
                cands = resp.get("candidates") or []
                items = "\n".join(f"- **{c['title']}**: {c.get('description') or c.get('url', '')}" for c in cands[:5])
                return f"**Wikipedia disambiguation for `{resp.get('query')}`:**\n{items}"
            return f"No Wikipedia entry found for `{resp.get('query')}`."
        return json.dumps(resp, indent=2)


if __name__ == "__main__":
    db = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_LEXICAL_DB_PATH
    query = " ".join(sys.argv[2:]) if len(sys.argv) > 2 else "/map ephemeral deterministic cascade"
    router = LexicalCascadeRouter(db_path=db, allow_online_fallback=True)
    try:
        print("macOS dictionaries:", router._mac.list_dictionaries())
        print(json.dumps(router.evaluate(query), indent=2))
    finally:
        router.close()
