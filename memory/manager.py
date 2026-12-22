"""
Automatic Dual-Pool Memory Manager (Short-Term Pool + Long-Term Pool).
Uses built-in deterministic if-statements to automatically refresh, roll over,
persist, and compact both memory pools so the agent never has to manage memory manually.
"""

from __future__ import annotations

import hashlib
import json
import re
import time
from pathlib import Path
from typing import Callable, Dict, List, Any, Optional

import config
from memory.db import MemoryStore

CONTINUITY_TRIGGER_KEYWORDS = (
    "what we",
    "been doing",
    "earlier",
    "last time",
    "previous",
    "remember",
    "where were we",
    "refresh",
    "continue",
    "working on",
    "prior",
    "before",
    "history",
    "recap",
)

_STOPWORDS = frozenset({
    "the", "and", "for", "that", "this", "with", "from", "have", "what",
    "were", "been", "about", "into", "your", "you", "are", "was", "not",
})


class MemoryManager:
    """
    Maintains two coordinated memory pools via deterministic if-conditions:
    1. Short-Term Pool (`short_term_pool`): bounded active session turns persisted in
       `~/.deepclaw/short_term_memory.json` and in-memory history.
    2. Long-Term Pool (`long_term_pool`): durable episodic records in SQLite (`nova_memory.db`),
       structured chunks in `lt-memory.md`, and compacted Markdown (`~/.deepclaw/memory.md`).
    """

    def __init__(
        self,
        store: Optional[MemoryStore] = None,
        path: Optional[Path] = None,
        short_term_path: Optional[Path] = None,
        lt_path: Optional[Path] = None,
    ):
        self.store = store or MemoryStore()
        self.path = path or config.MEMORY_MARKDOWN_PATH
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.short_term_path = short_term_path or (self.path.parent / "short_term_memory.json")
        self.lt_path = lt_path or getattr(config, "LT_MEMORY_MARKDOWN_PATH", self.path.parent / "lt-memory.md")
        self.lt_path.parent.mkdir(parents=True, exist_ok=True)
        self.short_term_max_messages = max(12, int(getattr(config, "MAX_HISTORY_MESSAGES", 64)))

    # ------------------------------------------------------------------
    # Pool 1: Short-Term Memory Pool Helpers
    # ------------------------------------------------------------------
    def load_short_term_pool(self) -> List[Dict[str, Any]]:
        if not self.short_term_path.is_file():
            return []
        try:
            data = json.loads(self.short_term_path.read_text(encoding="utf-8"))
            if isinstance(data, list):
                return data[-self.short_term_max_messages:]
        except Exception:
            pass
        return []

    def save_short_term_pool(self, history: List[Dict[str, Any]]) -> None:
        bounded = list(history[-self.short_term_max_messages:])
        try:
            self.short_term_path.parent.mkdir(parents=True, exist_ok=True)
            self.short_term_path.write_text(json.dumps(bounded, indent=2), encoding="utf-8")
        except Exception:
            pass

    # ------------------------------------------------------------------
    # Structured Long-Term Memory (lt-memory.md)
    # ------------------------------------------------------------------
    @staticmethod
    def _extract_keywords(text: str, limit: int = 8) -> List[str]:
        tokens = re.findall(r"[a-zA-Z0-9_.-]{3,}", (text or "").lower())
        seen: List[str] = []
        for tok in tokens:
            if tok not in _STOPWORDS and tok not in seen:
                seen.append(tok)
                if len(seen) >= limit:
                    break
        return seen

    def append_lt_memory_chunk(self, messages: List[Dict[str, Any]], source: str = "context_rollover") -> str:
        joined = " ".join(str(m.get("content", "")).strip() for m in messages if str(m.get("content", "")).strip())
        if not joined:
            return ""
        keywords = ", ".join(self._extract_keywords(joined)) or "general"
        summary = " | ".join(
            f"{str(m.get('role', 'user')).title()}: {' '.join(str(m.get('content', '')).split())[:140]}"
            for m in messages
            if str(m.get("content", "")).strip()
        )[:500]
        last_msg = next((m for m in reversed(messages) if str(m.get("content", "")).strip()), {})
        bridge = f"{str(last_msg.get('role', 'user')).title()}: {' '.join(str(last_msg.get('content', '')).split())[:120]}"
        digest = hashlib.sha256(joined.encode("utf-8", errors="replace")).hexdigest()[:12]
        block = (
            f"\n### Chunk {time.strftime('%Y-%m-%d %H:%M:%S')}\n"
            f"- **Keywords:** {keywords}\n"
            f"- **Source:** {source}\n"
            f"- **Summary:** {summary}\n"
            f"- **Bridge:** {bridge}\n"
            f"- **Hash:** {digest}\n"
        )
        with self.lt_path.open("a", encoding="utf-8") as handle:
            handle.write(block)
        return digest

    def search_lt_memory(self, query: str, limit: int = 3) -> List[str]:
        if not self.lt_path.is_file():
            return []
        raw = self.lt_path.read_text(encoding="utf-8", errors="replace")
        chunks = [c.strip() for c in re.split(r"(?=^### Chunk )", raw, flags=re.M) if c.strip().startswith("### Chunk ")]
        if not chunks:
            return []
        q_tokens = set(self._extract_keywords(query, limit=12))
        if not q_tokens:
            return chunks[-limit:]
        scored = []
        for idx, chunk in enumerate(chunks):
            c_low = chunk.lower()
            hits = sum(1 for tok in q_tokens if tok in c_low)
            if hits > 0:
                scored.append((hits, idx, chunk))
        scored.sort(key=lambda item: (item[0], item[1]), reverse=True)
        return [item[2] for item in scored[:limit]]

    # ------------------------------------------------------------------
    # Built-in Deterministic If-Statement Context Refresh
    # ------------------------------------------------------------------
    @staticmethod
    def should_refresh_pools(user_text: str, history: List[Dict[str, Any]]) -> bool:
        """
        Deterministic if-condition: decides whether to inject full dual-pool
        refresh context without requiring the model to invoke a tool.
        """
        low = (user_text or "").strip().lower()
        if any(kw in low for kw in CONTINUITY_TRIGGER_KEYWORDS):
            return True
        if len(history) >= 6:
            return True
        return False

    def build_dual_pool_context(
        self,
        user_text: str,
        history: Optional[List[Dict[str, Any]]] = None,
    ) -> Dict[str, Any]:
        """
        Automatically assembles Short-Term and Long-Term memory pools when relevant
        memories match or when `should_refresh_pools` triggers (continuity query /
        deep session). Fresh unrelated turns stay clean with zero stale injection.
        """
        active_history = list(history or [])
        refresh = self.should_refresh_pools(user_text, active_history)
        if not active_history and refresh:
            active_history = self.load_short_term_pool()

        short_term_lines = []
        if refresh:
            for msg in active_history[-16:]:
                role = str(msg.get("role", "user")).upper()
                content = " ".join(str(msg.get("content", "")).split())[:360]
                if content:
                    short_term_lines.append(f"- [{role}] {content}")

        long_term_hits = self.store.search_memories(user_text, limit=3)
        if not long_term_hits and refresh:
            # Pull latest episodic entries if user asks "what have we been doing"
            with self.store.get_connection() as conn:
                rows = conn.execute(
                    "SELECT category, content FROM memories ORDER BY timestamp DESC LIMIT 4"
                ).fetchall()
                long_term_hits = [dict(r) for r in rows]

        long_term_lines = [f"- [{m.get('category', 'general')}] {m.get('content', '')}" for m in long_term_hits]
        markdown_tail = self.recall_tail(max_chars=4096) if refresh else ""
        lt_chunks = self.search_lt_memory(user_text, limit=3) if refresh else []

        sections = []
        if short_term_lines:
            sections.append("[Short-Term Memory Pool (Recent Session Activity)]\n" + "\n".join(short_term_lines))
        if long_term_lines:
            sections.append("[Long-Term Memory Pool (Episodic DB)]\n" + "\n".join(long_term_lines))
        if lt_chunks:
            sections.append("[Long-Term Memory (lt-memory.md)]\n" + "\n\n".join(lt_chunks))
        if markdown_tail:
            sections.append("[Long-Term Memory Pool (Compacted Markdown)]\n" + markdown_tail)

        return {
            "short_term_count": len(short_term_lines),
            "long_term_count": len(long_term_lines),
            "lt_chunk_count": len(lt_chunks),
            "refreshed": bool(sections),
            "formatted_context": "\n\n".join(sections),
        }

    # ------------------------------------------------------------------
    # Pool 2: Rollover & Automatic Maintenance
    # ------------------------------------------------------------------
    def rollover_if_needed(
        self,
        history: List[Dict[str, Any]],
        prompt_tokens: int = 0,
        max_context_tokens: Optional[int] = None,
    ) -> List[Dict[str, Any]]:
        ctx_limit = int(max_context_tokens or config.MAX_CONTEXT_TOKENS)
        token_trigger = prompt_tokens >= ctx_limit * config.CONTEXT_ROLLOVER_RATIO
        length_trigger = len(history) > self.short_term_max_messages
        if not (token_trigger or length_trigger):
            self.save_short_term_pool(history)
            return history
        if len(history) < 2:
            self.save_short_term_pool(history)
            return history

        cut = max(1, int(len(history) * config.CONTEXT_ROLLOVER_FRACTION))
        moved = history[:cut]
        remaining = history[cut:]
        self._append_markdown("Context rollover", moved)
        self.append_lt_memory_chunk(moved, source="context_rollover")
        self.store.add_memory(
            f"Context rollover moved {cut} messages to {self.path} and {self.lt_path} at {time.strftime('%Y-%m-%d %H:%M:%S')}",
            category="context_rollover",
            importance=7.0,
        )
        self.save_short_term_pool(remaining)
        return remaining

    def auto_maintain_pools(
        self,
        user_text: str,
        assistant_text: str,
        history: List[Dict[str, Any]],
        prompt_tokens: int = 0,
        summarizer: Optional[Callable[[str], str]] = None,
        max_context_tokens: Optional[int] = None,
    ) -> List[Dict[str, Any]]:
        """
        Post-turn deterministic helper: updates Short-Term Pool, rolls overflow
        into Long-Term Pool, records episodic summary, and compacts Long-Term Markdown if needed.
        """
        updated_history = self.rollover_if_needed(
            history,
            prompt_tokens=prompt_tokens,
            max_context_tokens=max_context_tokens,
        )
        self.save_short_term_pool(updated_history)
        if user_text and assistant_text:
            self.store.add_memory(
                f"User asked: {user_text[:200]}. Nova responded: {assistant_text[:200]}",
                category="conversation",
                importance=6.0 if len(assistant_text) > 120 else 5.0,
            )
        if summarizer is not None:
            try:
                self.maybe_compact(summarizer)
            except Exception:
                self.maybe_compact(self._deterministic_fallback_summarize)
        return updated_history

    @staticmethod
    def _deterministic_fallback_summarize(source: str) -> str:
        """Zero-token deterministic fallback compactor when LLM is offline/busy."""
        lines = [ln.strip() for ln in source.splitlines() if ln.strip() and not ln.startswith("_Compacted")]
        seen = []
        for ln in lines[-40:]:
            if ln not in seen:
                seen.append(ln)
        return "\n".join(seen[-25:])

    def recall_tail(self, max_chars: int = 3800) -> str:
        if not self.path.exists():
            return ""
        return self.path.read_text(encoding="utf-8", errors="replace")[-max_chars:]

    @staticmethod
    def _clean_compacted_markdown(text: str) -> str:
        """Strip outer ```markdown code fences and duplicate Long-Term Memory headers (even nested)."""
        cleaned = (text or "").strip()
        for _ in range(8):
            prev = cleaned
            if cleaned.startswith("```"):
                lines = cleaned.splitlines()
                if len(lines) >= 2 and lines[-1].strip() == "```":
                    cleaned = "\n".join(lines[1:-1]).strip()
            out_lines = []
            skipping_header = True
            for ln in cleaned.splitlines():
                s = ln.strip()
                if skipping_header:
                    if not s or s == "# Nova-Claw Long-Term Memory" or (s.startswith("_Compacted ") and s.endswith("_")):
                        continue
                    skipping_header = False
                out_lines.append(ln)
            cleaned = "\n".join(out_lines).strip()
            if cleaned == prev:
                break
        return cleaned

    def maybe_compact(self, summarize: Callable[[str], str]) -> bool:
        if not self.path.exists():
            return False
        stat = self.path.stat()
        due_to_size = stat.st_size > config.MEMORY_COMPACTION_MAX_CHARS
        due_to_time = time.time() - stat.st_mtime >= config.MEMORY_COMPACTION_INTERVAL_SECONDS
        if not (due_to_size or due_to_time):
            return False

        source = self.path.read_text(encoding="utf-8", errors="replace")
        raw_summary = summarize(source[: config.MEMORY_COMPACTION_MAX_CHARS * 2]).strip()
        summary = self._clean_compacted_markdown(raw_summary)
        if not summary:
            return False
        self.path.write_text(
            "# Nova-Claw Long-Term Memory\n\n"
            f"_Compacted {time.strftime('%Y-%m-%d %H:%M:%S')}; source retained in SQLite traces._\n\n"
            f"{summary}\n",
            encoding="utf-8",
        )
        return True

    def _append_markdown(self, title: str, messages: List[Dict[str, Any]]) -> None:
        with self.path.open("a", encoding="utf-8") as stream:
            stream.write(f"\n## {title} — {time.strftime('%Y-%m-%d %H:%M:%S')}\n\n")
            for message in messages:
                role = message.get("role", "unknown").title()
                content = str(message.get("content", "")).strip()
                if content:
                    stream.write(f"**{role}:**\n\n{content}\n\n")
