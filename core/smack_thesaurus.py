#!/usr/bin/env python3
"""
core/smack_thesaurus.py — Portable, self-growing /smack creative writing engine for Nova-Claw.

Adapted from the growable thesaurus + literal dictionary definition rewriter:
- Works 100% standalone (`python3 core/smack_thesaurus.py "The big happy dog ran fast."`)
  or inside Nova-Claw via `/smack ...` and the `smack_thesaurus` skill.
- Uses portable storage (`~/.nova-claw/smack/` or `NOVA_SMACK_DIR`), so fresh installs
  in any location work out of the box with zero hardcoded project paths.
- Lookup order:
    1. Persistent local `cache.json` / `synonyms.json` (grows permanently with use)
    2. Local offline `~/.deepclaw/lexicon.db` (if present, 0 network latency)
    3. Free Dictionary API (`api.dictionaryapi.dev`) with polite retry/backoff
"""
from __future__ import annotations

import json
import os
import random
import re
import sqlite3
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional

API_URL = "https://api.dictionaryapi.dev/api/v2/entries/en/{word}"
TOKEN_RE = re.compile(r"[A-Za-z']+|[^A-Za-z']+")

DEFAULT_SYNONYMS: Dict[str, List[str]] = {
    "happy": ["joyful", "cheerful", "elated", "glad"],
    "sad": ["melancholy", "sorrowful", "dejected", "gloomy"],
    "big": ["enormous", "vast", "immense", "colossal"],
    "small": ["tiny", "minute", "compact", "petite"],
    "fast": ["swift", "rapid", "brisk", "fleet"],
    "slow": ["sluggish", "leisurely", "plodding", "unhurried"],
    "good": ["excellent", "superb", "fine", "admirable"],
    "bad": ["awful", "dreadful", "poor", "terrible"],
    "said": ["stated", "declared", "remarked", "uttered"],
    "make": ["create", "produce", "construct", "fashion"],
    "get": ["obtain", "acquire", "secure", "procure"],
    "go": ["proceed", "depart", "advance", "travel"],
    "see": ["observe", "notice", "behold", "perceive"],
    "think": ["ponder", "contemplate", "reflect", "consider"],
    "want": ["desire", "wish", "crave", "seek"],
    "need": ["require", "demand", "necessitate", "lack"],
    "love": ["adore", "cherish", "revere", "treasure"],
    "hate": ["detest", "loathe", "abhor", "despise"],
    "angry": ["furious", "irate", "enraged", "incensed"],
    "smart": ["clever", "intelligent", "astute", "sharp"],
    "hard": ["difficult", "arduous", "tough", "demanding"],
    "easy": ["simple", "effortless", "straightforward", "uncomplicated"],
    "old": ["ancient", "aged", "antique", "venerable"],
    "new": ["modern", "fresh", "novel", "contemporary"],
    "pretty": ["beautiful", "lovely", "attractive", "gorgeous"],
    "funny": ["amusing", "humorous", "comical", "hilarious"],
    "tired": ["exhausted", "weary", "fatigued", "drained"],
    "quiet": ["silent", "hushed", "tranquil", "muted"],
    "loud": ["deafening", "boisterous", "thunderous", "blaring"],
    "rich": ["wealthy", "affluent", "prosperous", "well-off"],
    "poor": ["impoverished", "destitute", "needy", "penniless"],
    "run": ["sprint", "dash", "bolt", "race"],
    "ran": ["sprinted", "dashed", "bolted", "raced"],
    "walk": ["stroll", "stride", "wander", "amble"],
    "dark": ["shadowy", "dim", "murky", "obsidian"],
    "bright": ["radiant", "luminous", "vivid", "gleaming"],
    "strange": ["peculiar", "uncanny", "bizarre", "eerie"],
    "strong": ["mighty", "sturdy", "formidable", "potent"],
    "weak": ["frail", "feeble", "fragile", "delicate"],
    "cold": ["frigid", "icy", "glacial", "chilly"],
    "hot": ["scorching", "blazing", "searing", "sweltering"],
}


def _default_data_dir() -> Path:
    env_dir = os.environ.get("NOVA_SMACK_DIR", "").strip()
    if env_dir:
        return Path(env_dir).expanduser().resolve()
    return (Path.home() / ".nova-claw" / "smack").resolve()


def _default_lexicon_db() -> Path:
    return (Path.home() / ".deepclaw" / "lexicon.db").resolve()


def _match_case(original: str, replacement: str) -> str:
    if not replacement or replacement == original:
        return original
    if original.isupper() and len(original) > 1:
        return replacement.upper()
    if original[0].isupper():
        return replacement[0].upper() + replacement[1:]
    return replacement


class SmackThesaurus:
    """Self-growing thesaurus and literal-definition creative rewriter."""

    def __init__(
        self,
        data_dir: Optional[Path] = None,
        lexicon_db: Optional[Path] = None,
        allow_web_fallback: bool = True,
    ) -> None:
        self.data_dir = Path(data_dir) if data_dir is not None else _default_data_dir()
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.synonym_file = self.data_dir / "synonyms.json"
        self.cache_file = self.data_dir / "cache.json"
        self.lexicon_db = Path(lexicon_db) if lexicon_db is not None else _default_lexicon_db()
        self.allow_web_fallback = allow_web_fallback
        self._cache: Dict[str, Dict[str, Any]] = self._load_json(self.cache_file, {})
        self._synonyms: Dict[str, List[str]] = self._load_synonyms()

    @staticmethod
    def _load_json(path: Path, default: Any) -> Any:
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except (FileNotFoundError, json.JSONDecodeError, OSError):
            return default

    @staticmethod
    def _save_json(path: Path, data: Any) -> None:
        tmp = path.with_name(f"{path.name}.tmp.{os.getpid()}")
        tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(tmp, path)

    def _load_synonyms(self) -> Dict[str, List[str]]:
        stored = self._load_json(self.synonym_file, {})
        merged: Dict[str, List[str]] = {k: list(dict.fromkeys(v)) for k, v in DEFAULT_SYNONYMS.items()}
        if isinstance(stored, dict):
            for word, options in stored.items():
                if isinstance(options, list):
                    merged[word] = list(dict.fromkeys(merged.get(word, []) + [str(o) for o in options]))
        return merged

    def _lookup_local_lexicon(self, word: str) -> Optional[Dict[str, Any]]:
        if not self.lexicon_db.exists():
            return None
        try:
            conn = sqlite3.connect(str(self.lexicon_db), timeout=2.0)
            conn.row_factory = sqlite3.Row
            try:
                rows = conn.execute(
                    "SELECT pos, definition FROM definitions WHERE lemma = ? ORDER BY LENGTH(definition) ASC LIMIT 3",
                    (word,),
                ).fetchall()
                if not rows:
                    return None
                return {
                    "word": word,
                    "definition": str(rows[0]["definition"]),
                    "partOfSpeech": str(rows[0]["pos"]),
                    "synonyms": self._synonyms.get(word, []),
                    "source": "local:lexicon.db",
                }
            finally:
                conn.close()
        except Exception:
            return None

    @staticmethod
    def _extract_definition(payload: Any, word: str) -> Optional[Dict[str, Any]]:
        if not isinstance(payload, list):
            return None
        definitions: List[str] = []
        synonyms: set[str] = set()
        part_of_speech: Optional[str] = None
        for entry in payload:
            if not isinstance(entry, dict):
                continue
            for meaning in entry.get("meanings", []):
                if part_of_speech is None:
                    part_of_speech = meaning.get("partOfSpeech")
                for s in meaning.get("synonyms", []):
                    synonyms.add(str(s).lower())
                for d in meaning.get("definitions", []):
                    if d.get("definition"):
                        definitions.append(str(d["definition"]))
                    for s in d.get("synonyms", []):
                        synonyms.add(str(s).lower())
        if not definitions:
            return None
        return {
            "word": word,
            "definition": min(definitions, key=len),
            "partOfSpeech": part_of_speech,
            "synonyms": sorted(synonyms),
            "source": API_URL.format(word=urllib.parse.quote(word)),
        }

    def _fetch_definition(self, word: str, max_retries: int = 2) -> Optional[Dict[str, Any]]:
        if not self.allow_web_fallback:
            return None
        url = API_URL.format(word=urllib.parse.quote(word))
        req = urllib.request.Request(url, headers={"User-Agent": "nova-claw-smack/1.0"})
        for attempt in range(max_retries):
            try:
                with urllib.request.urlopen(req, timeout=8) as resp:
                    return self._extract_definition(json.load(resp), word)
            except urllib.error.HTTPError as exc:
                if exc.code == 404:
                    return None
                if exc.code in (429, 500, 502, 503) and attempt < max_retries - 1:
                    time.sleep(1.0 * (attempt + 1))
                    continue
                return None
            except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, OSError):
                if attempt < max_retries - 1:
                    time.sleep(1.0 * (attempt + 1))
                    continue
                return None
        return None

    def _grow_synonyms(self, word: str, candidates: List[str]) -> None:
        clean = [s for s in candidates if re.fullmatch(r"[a-z][a-z'-]*", s) and s != word]
        if not clean:
            return
        existing = self._synonyms.get(word, [])
        merged = list(dict.fromkeys(existing + clean))
        if merged != existing:
            self._synonyms[word] = merged
            self._save_json(self.synonym_file, self._synonyms)

    def lookup(self, word: str, *, learn: bool = True, retries: int = 2) -> Dict[str, Any]:
        w = (word or "").lower().strip()
        if not w:
            return {"word": "", "definition": None, "partOfSpeech": None, "synonyms": [], "source": None}
        if w in self._cache:
            return self._cache[w]

        # 1. Try local offline lexicon first for fast definition lookup.
        record = self._lookup_local_lexicon(w)
        # 2. If not found locally (or if we need synonyms via API), try Free Dictionary API.
        if record is None or (learn and not record.get("synonyms")):
            web_rec = self._fetch_definition(w, max_retries=retries)
            if web_rec is not None:
                record = web_rec

        if record is None:
            return {"word": w, "definition": None, "partOfSpeech": None, "synonyms": [], "source": None}

        if learn and record.get("synonyms"):
            self._grow_synonyms(w, list(record["synonyms"]))

        self._cache[w] = record
        self._save_json(self.cache_file, self._cache)
        return record

    def learn_word(self, word: str, definition: str, synonyms: Optional[List[str]] = None) -> Dict[str, Any]:
        w = (word or "").lower().strip()
        syns = sorted({s.lower().strip() for s in (synonyms or []) if s.strip()})
        record = {
            "word": w,
            "definition": (definition or "").strip(),
            "partOfSpeech": None,
            "synonyms": syns,
            "source": "user-supplied",
        }
        self._cache[w] = record
        self._save_json(self.cache_file, self._cache)
        if syns:
            self._grow_synonyms(w, syns)
        return record

    def rewrite(
        self,
        text: str,
        *,
        mode: str = "synonym",
        learn: bool = True,
        pace: float = 0.0,
        seed: Optional[int] = None,
    ) -> str:
        if mode not in ("synonym", "definition"):
            raise ValueError("mode must be 'synonym' or 'definition'")
        rng = random.Random(seed) if seed is not None else random
        # Bound synchronous web learning during bulk rewrites (was ~1.1s/word on a dead network).
        # shortcut: words past the budget/deadline stay unrewritten; upgrade to background fetch if users notice gaps
        deadline = time.monotonic() + 10.0
        net_budget = 5

        def _may_fetch(w: str) -> bool:
            nonlocal net_budget
            if w in self._cache or not self.allow_web_fallback:
                return True  # cached or offline-only lookups are cheap
            if net_budget <= 0 or time.monotonic() > deadline:
                return False
            net_budget -= 1
            return True

        out: List[str] = []
        for token in TOKEN_RE.findall(text or ""):
            if not re.fullmatch(r"[A-Za-z']+", token):
                out.append(token)
                continue
            w = token.lower()
            replacement = token
            if mode == "synonym":
                options = self._synonyms.get(w)
                if not options and learn and _may_fetch(w):
                    info = self.lookup(w, learn=learn, retries=1)
                    options = info.get("synonyms") or None
                if options:
                    replacement = rng.choice(options)
            else:
                if w not in self._cache and pace > 0 and self.allow_web_fallback and not self.lexicon_db.exists():
                    time.sleep(pace)
                if not _may_fetch(w):
                    out.append(token)
                    continue
                info = self.lookup(w, learn=learn, retries=1)
                replacement = info.get("definition") or token
            out.append(_match_case(token, replacement))
        return "".join(out)

    def stats(self) -> Dict[str, Any]:
        return {
            "data_dir": str(self.data_dir),
            "synonym_entries": len(self._synonyms),
            "cached_definitions": len(self._cache),
            "lexicon_db_present": self.lexicon_db.exists(),
            "web_fallback_enabled": self.allow_web_fallback,
        }

    def handle_command(self, raw_args: str) -> str:
        """Parse and execute a `/smack ...` command string."""
        args = (raw_args or "").strip()
        if not args or args.lower() in ("help", "-h", "--help"):
            return (
                "Smack Creative Rewriter (`/smack`):\n"
                "  /smack <text>                         — Synonymize text (random pick from growable thesaurus)\n"
                "  /smack def <text>                     — Replace words with literal dictionary definitions\n"
                "  /smack define <word>                  — Look up one word (definition, POS, synonyms)\n"
                "  /smack teach <word> = <def> [| s1,s2] — Teach a custom word & synonyms permanently\n"
                "  /smack stats                          — Show thesaurus/cache growth stats"
            )

        parts = args.split(None, 1)
        head = parts[0].lower()
        rest = parts[1].strip() if len(parts) > 1 else ""

        if head == "stats":
            return json.dumps(self.stats(), indent=2)
        if head in ("def", "definition", "gloss"):
            if not rest:
                return "Usage: /smack def <short text>"
            return self.rewrite(rest, mode="definition", learn=True)
        if head == "syn" or head == "synonym":
            if not rest:
                return "Usage: /smack syn <text>"
            return self.rewrite(rest, mode="synonym", learn=True)
        if head == "define":
            if not rest:
                return "Usage: /smack define <word>"
            return json.dumps(self.lookup(rest.split()[0], learn=True), indent=2)
        if head == "teach":
            if "=" not in rest:
                return "Usage: /smack teach <word> = <definition> [| syn1, syn2]"
            left, right = rest.split("=", 1)
            word = left.strip()
            if "|" in right:
                defn_part, syn_part = right.split("|", 1)
                syns = [s.strip() for s in syn_part.split(",") if s.strip()]
            else:
                defn_part, syns = right, []
            rec = self.learn_word(word, defn_part.strip(), syns)
            return f"Learned '{rec['word']}': {rec['definition']}" + (
                f" (synonyms: {', '.join(rec['synonyms'])})" if rec["synonyms"] else ""
            )

        return self.rewrite(args, mode="synonym", learn=True)


def main() -> int:
    engine = SmackThesaurus()
    if len(sys.argv) > 1:
        print(engine.handle_command(" ".join(sys.argv[1:])))
        return 0
    print(engine.handle_command("help"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
