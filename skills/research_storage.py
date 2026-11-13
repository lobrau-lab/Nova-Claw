#!/usr/bin/env python3
"""Categorized, source-cited research report storage for Nova-Claw."""

from __future__ import annotations

import re
import time
from pathlib import Path
from typing import Any, Dict, List

import config
from core.index_store import IndexStore


def _slug(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", value.lower()).strip("-")[:80] or "uncategorized"


def _category_path(category: str) -> Path:
    root = config.RESEARCH_STORAGE_DIR.expanduser().resolve()
    target = (root / _slug(category)).resolve()
    target.relative_to(root)
    return target


def create_research_category(category: str, description: str = "") -> str:
    target = _category_path(category)
    target.mkdir(parents=True, exist_ok=True)
    summary = target / "SUMMARY.md"
    if not summary.exists():
        summary.write_text(
            f"# Research: {category.strip() or target.name}\n\n"
            f"{description.strip() or 'Research reports and source-backed findings.'}\n\n"
            "## Reports\n\n_No reports stored yet._\n",
            encoding="utf-8",
        )
    return f"Research category ready: {target}"


def save_research_report(
    category: str,
    title: str,
    abstract: str,
    findings: str,
    sources: List[Dict[str, Any]],
    limitations: str = "",
) -> str:
    if not sources:
        return "Error: at least one cited source is required."
    valid_sources = [s for s in sources if isinstance(s, dict) and str(s.get("url", "")).strip()]
    if not valid_sources:
        return "Error: every research report needs sources with URLs."
    if not re.search(r"\[\d+\]", findings):
        return "Error: findings must include inline citations such as [1]."
    target = _category_path(category)
    target.mkdir(parents=True, exist_ok=True)
    report_slug = _slug(title)
    report_path = target / f"{time.strftime('%Y%m%d')}-{report_slug}.md"
    if report_path.exists():
        report_path = target / f"{time.strftime('%Y%m%d-%H%M%S')}-{report_slug}.md"
    source_lines = []
    for index, source in enumerate(valid_sources, 1):
        label = str(source.get("title") or source["url"]).strip()
        accessed = str(source.get("accessed") or time.strftime("%Y-%m-%d"))
        source_lines.append(f"[{index}] {label} — {source['url']} (accessed {accessed})")
    report_path.write_text(
        f"# {title.strip()}\n\n"
        f"**Category:** {category}\n\n"
        f"## Abstract\n\n{abstract.strip()}\n\n"
        f"## Findings\n\n{findings.strip()}\n\n"
        f"## Limitations and uncertainty\n\n{limitations.strip() or 'Not specified.'}\n\n"
        f"## Sources\n\n" + "\n".join(source_lines) + "\n",
        encoding="utf-8",
    )
    IndexStore().index_knowledge(
        source=str(report_path),
        title=title,
        category=_slug(category),
        text=f"{abstract}\n{findings}\nSources: " + ", ".join(str(s["url"]) for s in valid_sources),
        metadata={"report": report_path.name, "sources": valid_sources},
    )
    _update_summary(target, title, abstract, report_path.name)
    return f"Saved research report: {report_path}"


def _update_summary(category_path: Path, title: str, abstract: str, filename: str) -> None:
    summary = category_path / "SUMMARY.md"
    if not summary.exists():
        summary.write_text(f"# Research: {category_path.name}\n\n## Reports\n", encoding="utf-8")
    text = summary.read_text(encoding="utf-8")
    text = text.replace("_No reports stored yet._\n", "")
    entry = f"- [{title}]({filename}) — {abstract.strip().replace(chr(10), ' ')[:300]}\n"
    if entry not in text:
        if not text.endswith("\n"):
            text += "\n"
        text += entry
    summary.write_text(text, encoding="utf-8")


def list_research_categories() -> str:
    root = config.RESEARCH_STORAGE_DIR.expanduser()
    if not root.is_dir():
        return "No research categories created yet."
    categories = sorted(p.name for p in root.iterdir() if p.is_dir())
    return "\n".join(categories) if categories else "No research categories created yet."
