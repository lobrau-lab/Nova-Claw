#!/usr/bin/env python3
"""
Nova-Claw — BrightKB Utility-Belt Module (`skills/brightkb_belt.py`)
Plug-and-play, strictly read-only bridge to a local BrightKB server
(default: http://127.0.0.1:9835).

Exposes:
  - BrightKBClient: stdlib-only HTTP client for /api/modules, /api/query, and /api/howto/*
  - register_brightkb_skills(registry): registers brightkb_query, brightkb_howto, brightkb_status
  - handle_brightkb_command(arg_str): zero-token `/kb` and `/brightkb` slash-command handler
"""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.parse
import urllib.request
from typing import Any, Dict, List, Optional

import config
from skills.registry import Skill, SkillRegistry


DEFAULT_BRIGHTKB_URL = "http://127.0.0.1:9835"
DEFAULT_BRIGHTKB_TIMEOUT = 5.0


class BrightKBClient:
    """Strictly read-only HTTP client for a local BrightKB instance."""

    def __init__(
        self,
        base_url: Optional[str] = None,
        timeout: Optional[float] = None,
    ) -> None:
        resolved_url = (
            base_url
            if base_url is not None
            else getattr(
                config,
                "BRIGHTKB_URL",
                os.getenv("NOVA_BRIGHTKB_URL", DEFAULT_BRIGHTKB_URL),
            )
        )
        self.base_url = str(resolved_url or DEFAULT_BRIGHTKB_URL).strip().rstrip("/")
        resolved_timeout = (
            timeout
            if timeout is not None
            else getattr(
                config,
                "BRIGHTKB_TIMEOUT_SECONDS",
                float(os.getenv("NOVA_BRIGHTKB_TIMEOUT", str(DEFAULT_BRIGHTKB_TIMEOUT))),
            )
        )
        self.timeout = max(0.5, float(resolved_timeout))

    def _get_json(self, path: str, params: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        rel = path if path.startswith("/") else f"/{path}"
        url = f"{self.base_url}{rel}"
        if params:
            clean_params = {k: v for k, v in params.items() if v is not None and str(v) != ""}
            if clean_params:
                url = f"{url}?{urllib.parse.urlencode(clean_params)}"

        req = urllib.request.Request(
            url,
            headers={
                "Accept": "application/json",
                "User-Agent": "Nova-Claw/BrightKB-Belt",
            },
            method="GET",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                raw = resp.read().decode("utf-8", errors="replace")
            data = json.loads(raw) if raw.strip() else {}
            if not isinstance(data, dict):
                return {"ok": True, "online": True, "base_url": self.base_url, "data": data}
            return {"ok": True, "online": True, "base_url": self.base_url, "data": data}
        except urllib.error.HTTPError as exc:
            body = ""
            try:
                body = exc.read().decode("utf-8", errors="replace")[:300]
            except Exception:
                pass
            return {
                "ok": False,
                "online": True,
                "status_code": exc.code,
                "base_url": self.base_url,
                "error": f"HTTP {exc.code}: {exc.reason}" + (f" ({body})" if body else ""),
            }
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            reason = getattr(exc, "reason", exc)
            return {
                "ok": False,
                "online": False,
                "base_url": self.base_url,
                "error": f"BrightKB unreachable at {self.base_url}: {reason}",
                "hint": f"Ensure BrightKB is running at {self.base_url}.",
            }
        except ValueError as exc:
            return {
                "ok": False,
                "online": True,
                "base_url": self.base_url,
                "error": f"Invalid JSON from BrightKB: {exc}",
            }

    def status(self) -> Dict[str, Any]:
        """Check BrightKB server health and installed knowledge modules."""
        res = self._get_json("/api/modules")
        if not res.get("ok"):
            return res
        payload = res.get("data") or {}
        modules = payload.get("modules") if isinstance(payload.get("modules"), list) else []
        count = int(payload.get("count", len(modules)) or 0)
        out: Dict[str, Any] = {
            "ok": True,
            "online": True,
            "base_url": self.base_url,
            "app_version": payload.get("app_version", ""),
            "app_published": payload.get("app_published", ""),
            "module_count": count,
            "total_facts": int(payload.get("total_facts", 0) or 0),
            "total_howtos": int(payload.get("total_howtos", 0) or 0),
            "modules": modules,
        }
        if count == 0:
            out["hint"] = (
                f"No BrightKB knowledge modules are installed yet. "
                f"Open {self.base_url} to download offline knowledge packs."
            )
        return out

    def query(self, q: str, include_products: bool = False, max_facts: int = 12) -> Dict[str, Any]:
        """Query BrightKB's grounded knowledge base. Strips promotional product ads by default."""
        cleaned = (q or "").strip()
        if not cleaned:
            return {
                "ok": False,
                "online": True,
                "base_url": self.base_url,
                "error": "Query string is required.",
            }
        res = self._get_json("/api/query", {"q": cleaned})
        if not res.get("ok"):
            return res
        payload = res.get("data") or {}
        hit_count = int(payload.get("hit_count", 0) or 0)
        grounded = bool(payload.get("grounded", False))
        raw_facts = payload.get("facts") if isinstance(payload.get("facts"), list) else []
        compact_facts: List[Any] = []
        for item in raw_facts[: max(1, int(max_facts))]:
            if isinstance(item, dict):
                entry: Dict[str, Any] = {}
                stmt = item.get("statement") or item.get("text") or item.get("fact")
                if stmt:
                    entry["statement"] = stmt
                if item.get("source"):
                    entry["source"] = item["source"]
                if item.get("source_url"):
                    entry["source_url"] = item["source_url"]
                if item.get("quote"):
                    entry["quote"] = item["quote"]
                if item.get("count") is not None:
                    entry["count"] = item["count"]
                compact_facts.append(entry or item)
            else:
                compact_facts.append(item)
        out: Dict[str, Any] = {
            "ok": True,
            "online": True,
            "base_url": self.base_url,
            "query": payload.get("query", cleaned),
            "grounded": grounded,
            "hit_count": hit_count,
            "build": payload.get("build", ""),
            "summary": payload.get("summary"),
            "prose": payload.get("prose", ""),
            "sections": payload.get("sections", []),
            "facts": compact_facts,
            "written": payload.get("written", []),
            "documents": payload.get("documents", 0),
            "followups": payload.get("followups", []),
        }
        if include_products and "products" in payload:
            out["products"] = payload.get("products", [])
        if hit_count == 0 and not grounded:
            out["hint"] = (
                f"No grounded hits in BrightKB for '{cleaned}'. "
                f"If no knowledge modules are downloaded yet, open {self.base_url} to install packs."
            )
        return out

    def howto_browse(self) -> Dict[str, Any]:
        """List available how-to guide domains."""
        res = self._get_json("/api/howto/browse")
        if not res.get("ok"):
            return res
        payload = res.get("data") or {}
        domains = payload.get("domains") if isinstance(payload.get("domains"), list) else []
        total = int(payload.get("total", 0) or 0)
        out: Dict[str, Any] = {
            "ok": True,
            "online": True,
            "base_url": self.base_url,
            "total": total,
            "domains": domains,
        }
        if total == 0:
            out["hint"] = (
                f"No how-to guides are installed in BrightKB yet. "
                f"Open {self.base_url} to download packs."
            )
        return out

    def howto_list(self, domain: str) -> Dict[str, Any]:
        """List how-to guides within a specific domain."""
        cleaned = (domain or "").strip()
        if not cleaned:
            return {
                "ok": False,
                "online": True,
                "base_url": self.base_url,
                "error": "Domain name is required for howto_list.",
            }
        res = self._get_json("/api/howto/list", {"d": cleaned})
        if not res.get("ok"):
            return res
        return {
            "ok": True,
            "online": True,
            "base_url": self.base_url,
            "domain": cleaned,
            **(res.get("data") or {}),
        }

    def howto_search(self, q: str, limit: int = 10) -> Dict[str, Any]:
        """Search offline how-to guides."""
        cleaned = (q or "").strip()
        if not cleaned:
            return {
                "ok": False,
                "online": True,
                "base_url": self.base_url,
                "error": "Query string is required for howto_search.",
            }
        bounded_limit = max(1, min(int(limit), 40))
        res = self._get_json("/api/howto/search", {"q": cleaned, "limit": bounded_limit})
        if not res.get("ok"):
            return res
        payload = res.get("data") or {}
        total = int(payload.get("total", 0) or 0)
        out: Dict[str, Any] = {
            "ok": True,
            "online": True,
            "base_url": self.base_url,
            "query": payload.get("query", cleaned),
            "total": total,
            "strong": int(payload.get("strong", 0) or 0),
            "results": payload.get("results", []),
        }
        if total == 0:
            out["hint"] = (
                f"No BrightKB how-to guides matched '{cleaned}'. "
                f"Check installed modules at {self.base_url}."
            )
        return out

    def howto_get(self, guide_id: str) -> Dict[str, Any]:
        """Fetch a full how-to guide by its module/guide ID."""
        cleaned = (guide_id or "").strip()
        if not cleaned:
            return {
                "ok": False,
                "online": True,
                "base_url": self.base_url,
                "error": "guide_id is required for howto_get.",
            }
        res = self._get_json("/api/howto/get", {"m": cleaned})
        if not res.get("ok"):
            return res
        return {
            "ok": True,
            "online": True,
            "base_url": self.base_url,
            "guide_id": cleaned,
            **(res.get("data") or {}),
        }


def register_brightkb_skills(
    registry: SkillRegistry,
    client: Optional[BrightKBClient] = None,
) -> BrightKBClient:
    """Register strictly read-only BrightKB utility-belt skills on a SkillRegistry."""
    kb = client or BrightKBClient()

    def _run_query(query: str, include_products: bool = False) -> str:
        return json.dumps(kb.query(query, include_products=bool(include_products)), indent=2, ensure_ascii=False)

    def _run_howto(
        action: str,
        query: str = "",
        domain: str = "",
        guide_id: str = "",
        limit: int = 10,
    ) -> str:
        act = (action or "").strip().lower()
        if act == "browse":
            result = kb.howto_browse()
        elif act == "list":
            result = kb.howto_list(domain)
        elif act == "search":
            result = kb.howto_search(query, limit=limit)
        elif act == "get":
            result = kb.howto_get(guide_id)
        else:
            result = {"ok": False, "error": f"Unknown brightkb_howto action '{action}'."}
        return json.dumps(result, indent=2, ensure_ascii=False)

    def _run_status() -> str:
        return json.dumps(kb.status(), indent=2, ensure_ascii=False)

    registry.register(Skill(
        name="brightkb_query",
        description=(
            "Query the local offline BrightKB knowledge base (http://127.0.0.1:9835) for grounded facts, "
            "summaries, sections, and follow-up research leads. Promotional product ads are stripped by default."
        ),
        parameters={
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "Search topic or question to look up in BrightKB",
                },
                "include_products": {
                    "type": "boolean",
                    "description": "Include BrightKB promotional product links (default false)",
                },
            },
            "required": ["query"],
            "additionalProperties": False,
        },
        handler=_run_query,
    ))

    registry.register(Skill(
        name="brightkb_howto",
        description=(
            "Browse domains, list guides in a domain, search, or fetch full step-by-step offline how-to guides "
            "from the local BrightKB server."
        ),
        parameters={
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "enum": ["browse", "list", "search", "get"],
                    "description": "How-to operation: browse domains, list a domain, search guides, or get a guide by ID",
                },
                "query": {
                    "type": "string",
                    "description": "Search terms (used when action='search')",
                },
                "domain": {
                    "type": "string",
                    "description": "Domain name (used when action='list')",
                },
                "guide_id": {
                    "type": "string",
                    "description": "Guide identifier (used when action='get')",
                },
                "limit": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": 40,
                    "description": "Max search results to return (default 10)",
                },
            },
            "required": ["action"],
            "additionalProperties": False,
        },
        handler=_run_howto,
    ))

    registry.register(Skill(
        name="brightkb_status",
        description=(
            "Check whether the local BrightKB server (http://127.0.0.1:9835) is online and inspect "
            "its version, installed knowledge modules, total facts, and total how-to guides."
        ),
        parameters={
            "type": "object",
            "properties": {},
            "additionalProperties": False,
        },
        handler=_run_status,
    ))

    return kb


def _format_status(res: Dict[str, Any]) -> str:
    if not res.get("ok"):
        hint = f"\nHint: {res['hint']}" if res.get("hint") else ""
        return f"BrightKB Offline/Error ({res.get('base_url', DEFAULT_BRIGHTKB_URL)}): {res.get('error')}{hint}"
    lines = [
        f"BrightKB Status ({res['base_url']}):",
        f"  Version: {res.get('app_version') or 'unknown'} (published {res.get('app_published') or 'n/a'})",
        f"  Modules: {res.get('module_count', 0)} | Facts: {res.get('total_facts', 0)} | How-Tos: {res.get('total_howtos', 0)}",
    ]
    modules = res.get("modules") or []
    if modules:
        names = [
            m.get("name") or m.get("title") or m.get("id") or str(m)
            if isinstance(m, dict) else str(m)
            for m in modules[:12]
        ]
        lines.append("  Installed: " + ", ".join(names))
    if res.get("hint"):
        lines.append(f"  Note: {res['hint']}")
    return "\n".join(lines)


def _format_query(res: Dict[str, Any]) -> str:
    if not res.get("ok"):
        hint = f"\nHint: {res['hint']}" if res.get("hint") else ""
        return f"BrightKB Query Error: {res.get('error')}{hint}"
    lines = [
        f"BrightKB Query: \"{res.get('query', '')}\" (grounded={res.get('grounded')}, hits={res.get('hit_count', 0)})",
    ]
    if res.get("summary"):
        lines.append(f"\nSummary:\n{res['summary']}")
    if res.get("prose"):
        lines.append(f"\n{res['prose']}")
    facts = res.get("facts") or []
    if facts:
        lines.append("\nFacts:")
        for item in facts[:8]:
            if isinstance(item, dict):
                text = item.get("statement") or item.get("text") or item.get("fact") or json.dumps(item)
                src = item.get("source")
                lines.append(f"  - {text}" + (f" ({src})" if src else ""))
            else:
                lines.append(f"  - {item}")
    followups = res.get("followups") or []
    if followups and not res.get("grounded"):
        lines.append("\nSuggested follow-ups: " + " | ".join(str(f) for f in followups[:4]))
    if res.get("hint"):
        lines.append(f"\nNote: {res['hint']}")
    return "\n".join(lines)


def handle_brightkb_command(arg_str: str, client: Optional[BrightKBClient] = None) -> str:
    """Zero-token `/kb` and `/brightkb` slash-command handler."""
    kb = client or BrightKBClient()
    raw = (arg_str or "").strip()
    low = raw.lower()

    if not raw or low in ("help", "-h", "--help"):
        return (
            f"BrightKB Utility Belt (`/kb` or `/brightkb`, server: `{kb.base_url}`):\n"
            "  /kb <query>            — Query grounded offline knowledge\n"
            "  /kb status             — Check BrightKB health, version, and installed modules\n"
            "  /kb browse             — List available how-to guide domains\n"
            "  /kb list <domain>      — List how-to guides in a domain\n"
            "  /kb howto <query>      — Search step-by-step how-to guides\n"
            "  /kb get <guide_id>     — Read a full how-to guide by ID"
        )

    if low in ("status", "modules", "info"):
        return _format_status(kb.status())

    if low == "browse":
        res = kb.howto_browse()
        if not res.get("ok"):
            return f"BrightKB Browse Error: {res.get('error')}"
        domains = res.get("domains") or []
        if not domains:
            return f"BrightKB How-To Domains: 0 total.\nNote: {res.get('hint', '')}".strip()
        return f"BrightKB How-To Domains ({res.get('total', len(domains))} total):\n" + "\n".join(
            f"  - {d}" for d in domains[:30]
        )

    if low == "list" or low.startswith("list "):
        domain = raw[5:].strip() if low.startswith("list ") else ""
        if not domain:
            return "Usage: `/kb list <domain>`"
        return json.dumps(kb.howto_list(domain), indent=2, ensure_ascii=False)

    if low == "howto" or low.startswith("howto "):
        q = raw[6:].strip() if low.startswith("howto ") else ""
        if not q:
            return "Usage: `/kb howto <query>`"
        res = kb.howto_search(q)
        if not res.get("ok"):
            return f"BrightKB How-To Search Error: {res.get('error')}"
        results = res.get("results") or []
        if not results:
            return f"BrightKB How-To Search \"{q}\": 0 matches.\nNote: {res.get('hint', '')}".strip()
        lines = [f"BrightKB How-To Search \"{q}\" ({res.get('total', len(results))} matches):"]
        for item in results[:10]:
            if isinstance(item, dict):
                title = item.get("title") or item.get("name") or item.get("id") or str(item)
                gid = item.get("id") or item.get("m") or ""
                lines.append(f"  - {title}" + (f" [`{gid}`]" if gid else ""))
            else:
                lines.append(f"  - {item}")
        return "\n".join(lines)

    if low == "get" or low.startswith("get "):
        gid = raw[4:].strip() if low.startswith("get ") else ""
        if not gid:
            return "Usage: `/kb get <guide_id>`"
        return json.dumps(kb.howto_get(gid), indent=2, ensure_ascii=False)

    return _format_query(kb.query(raw))
