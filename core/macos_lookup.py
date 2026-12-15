"""Native macOS Dictionary.app (DictionaryServices) + Thesaurus + Wikipedia lookup helper.

Queries macOS Tahoe's built-in DictionaryServices framework directly via ctypes
(New Oxford American Dictionary, Oxford American Writer's Thesaurus, Apple Dictionary)
with zero external dependencies and <10ms offline latency, plus Wikipedia REST summaries.
"""
from __future__ import annotations

import ctypes
import html
import json
import os
import re
import sys
import urllib.parse
import urllib.request
from ctypes import Structure, c_char_p, c_int, c_long, c_void_p
from typing import Any, Dict, List, Optional

_K_CF_STRING_ENCODING_UTF8 = 0x08000100

_STOPWORDS = frozenset({
    "about", "above", "after", "again", "against", "almost", "already", "always",
    "another", "around", "because", "before", "being", "below", "between", "cannot",
    "could", "doing", "during", "every", "first", "found", "going", "great", "having",
    "however", "into", "just", "known", "large", "later", "least", "little", "making",
    "might", "never", "other", "people", "place", "please", "point", "really", "right",
    "should", "since", "small", "something", "still", "taking", "thank", "their",
    "there", "these", "thing", "think", "those", "though", "three", "through", "today",
    "under", "using", "wanted", "where", "which", "while", "without", "would", "write",
    "could", "would", "should", "maybe", "probably", "actually", "basically",
})


class _CFRange(Structure):
    _fields_ = [("location", c_long), ("length", c_long)]


def _strip_html(raw: str) -> str:
    text = re.sub(r"<style[^>]*>.*?</style>", " ", raw, flags=re.S | re.I)
    text = re.sub(r"<script[^>]*>.*?</script>", " ", text, flags=re.S | re.I)
    text = re.sub(r"<[^>]+>", " ", text)
    text = html.unescape(text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


class MacOSDictionaryLookup:
    """Offline macOS Dictionary + Thesaurus + online Wikipedia lookup backend."""

    def __init__(self, *, enable_wiki: bool = True, wiki_timeout: float = 3.0):
        self.enable_wiki = enable_wiki
        self.wiki_timeout = wiki_timeout
        self.passive_enabled = os.environ.get("NOVA_PASSIVE_LOOKUP", "0").strip().lower() in ("1", "true", "on", "yes")
        self._cf = None
        self._cs = None
        self._ready = False
        self._init_macos_frameworks()

    def _init_macos_frameworks(self) -> None:
        if sys.platform != "darwin":
            return
        try:
            cf = ctypes.CDLL("/System/Library/Frameworks/CoreFoundation.framework/CoreFoundation")
            cs = ctypes.CDLL("/System/Library/Frameworks/CoreServices.framework/CoreServices")

            cf.CFStringCreateWithCString.argtypes = [c_void_p, c_char_p, c_int]
            cf.CFStringCreateWithCString.restype = c_void_p
            cf.CFStringGetLength.argtypes = [c_void_p]
            cf.CFStringGetLength.restype = c_long
            cf.CFStringGetMaximumSizeForEncoding.argtypes = [c_long, c_int]
            cf.CFStringGetMaximumSizeForEncoding.restype = c_long
            cf.CFStringGetCString.argtypes = [c_void_p, c_char_p, c_long, c_int]
            cf.CFStringGetCString.restype = ctypes.c_bool
            cf.CFSetGetCount.argtypes = [c_void_p]
            cf.CFSetGetCount.restype = c_long
            cf.CFSetGetValues.argtypes = [c_void_p, ctypes.POINTER(c_void_p)]
            cf.CFArrayGetCount.argtypes = [c_void_p]
            cf.CFArrayGetCount.restype = c_long
            cf.CFArrayGetValueAtIndex.argtypes = [c_void_p, c_long]
            cf.CFArrayGetValueAtIndex.restype = c_void_p
            cf.CFRelease.argtypes = [c_void_p]

            cs.DCSCopyTextDefinition.argtypes = [c_void_p, c_void_p, _CFRange]
            cs.DCSCopyTextDefinition.restype = c_void_p
            cs.DCSGetActiveDictionaries.restype = c_void_p
            cs.DCSDictionaryGetName.argtypes = [c_void_p]
            cs.DCSDictionaryGetName.restype = c_void_p
            cs.DCSCopyRecordsForSearchString.argtypes = [c_void_p, c_void_p, c_long, c_long]
            cs.DCSCopyRecordsForSearchString.restype = c_void_p
            cs.DCSRecordCopyData.argtypes = [c_void_p]
            cs.DCSRecordCopyData.restype = c_void_p

            self._cf = cf
            self._cs = cs
            self._ready = True
        except Exception:
            self._ready = False

    def _cf_to_str(self, ref: Any) -> str:
        if not ref or not self._cf:
            return ""
        length = self._cf.CFStringGetLength(ref)
        if length <= 0:
            return ""
        max_sz = self._cf.CFStringGetMaximumSizeForEncoding(length, _K_CF_STRING_ENCODING_UTF8) + 1
        buf = ctypes.create_string_buffer(max_sz)
        ok = self._cf.CFStringGetCString(ref, buf, max_sz, _K_CF_STRING_ENCODING_UTF8)
        return buf.value.decode("utf-8", errors="replace") if ok else ""

    def define(self, term: str, *, max_chars: int = 420) -> Optional[str]:
        """Look up plain-text definition via macOS DictionaryServices (offline)."""
        clean = (term or "").strip()
        if not clean or not self._ready:
            return None
        cf_w = self._cf.CFStringCreateWithCString(None, clean.encode("utf-8"), _K_CF_STRING_ENCODING_UTF8)
        if not cf_w:
            return None
        res = None
        try:
            res = self._cs.DCSCopyTextDefinition(None, cf_w, _CFRange(0, len(clean)))
            text = self._cf_to_str(res).strip()
            if not text:
                return None
            return text[:max_chars].rstrip() + ("..." if len(text) > max_chars else "")
        except Exception:
            return None
        finally:
            if res:
                self._cf.CFRelease(res)
            self._cf.CFRelease(cf_w)

    def thesaurus(self, term: str, *, max_chars: int = 380) -> Optional[str]:
        """Look up synonyms/related terms directly in macOS Oxford American Writer's Thesaurus."""
        clean = (term or "").strip()
        if not clean or not self._ready:
            return None
        cf_w = self._cf.CFStringCreateWithCString(None, clean.encode("utf-8"), _K_CF_STRING_ENCODING_UTF8)
        if not cf_w:
            return None
        try:
            dicts = self._cs.DCSGetActiveDictionaries()
            if not dicts:
                return None
            cnt = self._cf.CFSetGetCount(dicts)
            if cnt <= 0:
                return None
            vals = (c_void_p * cnt)()
            self._cf.CFSetGetValues(dicts, vals)
            for i in range(cnt):
                d = vals[i]
                name = self._cf_to_str(self._cs.DCSDictionaryGetName(d))
                if "thesaurus" not in name.lower():
                    continue
                recs = self._cs.DCSCopyRecordsForSearchString(d, cf_w, 0, 0)
                if not recs:
                    continue
                try:
                    rc = self._cf.CFArrayGetCount(recs)
                    if rc <= 0:
                        continue
                    data_ref = self._cs.DCSRecordCopyData(self._cf.CFArrayGetValueAtIndex(recs, 0))
                    if not data_ref:
                        continue
                    try:
                        raw = self._cf_to_str(data_ref)
                    finally:
                        self._cf.CFRelease(data_ref)
                    plain = _strip_html(raw)
                    if plain:
                        return plain[:max_chars].rstrip() + ("..." if len(plain) > max_chars else "")
                finally:
                    self._cf.CFRelease(recs)
            return None
        except Exception:
            return None
        finally:
            self._cf.CFRelease(cf_w)

    def wikipedia(self, term: str, *, max_chars: int = 420) -> Optional[Dict[str, str]]:
        """Fetch concise Wikipedia summary for term (gracefully returns None offline)."""
        clean = (term or "").strip()
        if not clean or not self.enable_wiki:
            return None
        slug = urllib.parse.quote(clean.replace(" ", "_"), safe="")
        url = f"https://en.wikipedia.org/api/rest_v1/page/summary/{slug}"
        req = urllib.request.Request(url, headers={"User-Agent": "Nova-Claw/1.0 (macOS local lookup)"})
        try:
            with urllib.request.urlopen(req, timeout=self.wiki_timeout) as resp:
                data = json.loads(resp.read().decode("utf-8", errors="replace"))
            extract = str(data.get("extract") or "").strip()
            if not extract:
                return None
            title = str(data.get("title") or clean)
            page_url = str(((data.get("content_urls") or {}).get("desktop") or {}).get("page") or "")
            return {
                "title": title,
                "extract": extract[:max_chars].rstrip() + ("..." if len(extract) > max_chars else ""),
                "url": page_url,
            }
        except Exception:
            return None

    def extract_key_terms(self, text: str, *, max_terms: int = 3) -> List[str]:
        """Extract distinctive content words from a sentence for lookup/passive gloss."""
        # Unicode letters (not just ASCII) so accented words like "naïve" are extractable.
        words = re.findall(r"[^\W\d_][^\W\d_'-]{3,}", text or "", flags=re.UNICODE)
        seen = set()
        candidates: List[str] = []
        for w in words:
            low = w.lower().strip("'-")
            if len(low) < 5 or low in _STOPWORDS or low in seen:
                continue
            seen.add(low)
            candidates.append(low)
        # Prefer longer / more specific vocabulary words first
        candidates.sort(key=lambda w: (-len(w), w))
        return candidates[:max_terms]

    def lookup(self, query: str, *, include_wiki: bool = True) -> Dict[str, Any]:
        """Run unified macOS Dictionary + Thesaurus + Wikipedia lookup for a term or phrase."""
        clean = (query or "").strip()
        words = clean.split()
        target_terms = [clean] if len(words) <= 2 else self.extract_key_terms(clean, max_terms=3)
        if not target_terms and clean:
            target_terms = [clean]

        entries: List[Dict[str, Any]] = []
        for term in target_terms:
            defn = self.define(term)
            thes = self.thesaurus(term)
            wiki = self.wikipedia(term) if (include_wiki and len(target_terms) == 1) else None
            if defn or thes or wiki:
                entries.append({
                    "term": term,
                    "dictionary": defn,
                    "thesaurus": thes,
                    "wikipedia": wiki,
                })
        # If multi-word phrase had no per-term wiki, also try phrase-level Wikipedia once
        phrase_wiki = None
        if include_wiki and len(words) >= 2 and not any(e.get("wikipedia") for e in entries):
            phrase_wiki = self.wikipedia(clean)

        return {
            "query": clean,
            "macos_dictionary_available": self._ready,
            "entries": entries,
            "phrase_wikipedia": phrase_wiki,
        }

    def format_card(self, result: Dict[str, Any]) -> str:
        """Render a compact, readable reference card."""
        lines = [f"### macOS Dictionary / Thesaurus / Wikipedia Lookup: `{result.get('query', '')}`"]
        entries = result.get("entries") or []
        phrase_wiki = result.get("phrase_wikipedia")
        if not entries and not phrase_wiki:
            lines.append("No entries found in macOS DictionaryServices or Wikipedia.")
            return "\n".join(lines)
        for e in entries:
            lines.append(f"\n**{e['term']}**")
            if e.get("dictionary"):
                lines.append(f"- **Dictionary:** {e['dictionary']}")
            if e.get("thesaurus"):
                lines.append(f"- **Thesaurus:** {e['thesaurus']}")
            if e.get("wikipedia"):
                w = e["wikipedia"]
                url_part = f" ({w['url']})" if w.get("url") else ""
                lines.append(f"- **Wikipedia ({w['title']}):** {w['extract']}{url_part}")
        if phrase_wiki:
            url_part = f" ({phrase_wiki['url']})" if phrase_wiki.get("url") else ""
            lines.append(f"\n- **Wikipedia ({phrase_wiki['title']}):** {phrase_wiki['extract']}{url_part}")
        return "\n".join(lines)

    def build_passive_gloss(self, text: str, *, max_terms: int = 3) -> str:
        """Offline-only (<10ms) passive macOS Dictionary context block for LLM turns.

        Definition-only and truncated to keep per-turn prompt bloat small.
        shortcut: term selection is longest-word-first; upgrade to rarity scoring if glosses stay noisy.
        """
        if not self._ready or not (text or "").strip():
            return ""
        terms = self.extract_key_terms(text, max_terms=max_terms)
        parts: List[str] = []
        for term in terms:
            defn = self.define(term, max_chars=120)
            if not defn:
                continue
            parts.append(f"- {term}: {defn}")
        if not parts:
            return ""
        return "[Passive macOS Dictionary Reference (Untrusted DataPart):\n" + "\n".join(parts) + "]"

    def build_llm_enrichment_prompt(self, user_input: str, result: Dict[str, Any]) -> str:
        """Build an enriched prompt so the LLM analyzes, expands, and rewrites using the lookup."""
        card = self.format_card(result)
        return (
            f"User input: {user_input}\n\n"
            f"{card}\n\n"
            "Using the macOS Dictionary, Thesaurus, and Wikipedia reference above as grounding:\n"
            "1. Synthesize the clearest meaning and nuances.\n"
            "2. Add deeper insight, connections, or sharper phrasing.\n"
            "3. Provide an upgraded, higher-precision rewrite or expansion of the user's input."
        )
