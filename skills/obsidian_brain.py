#!/usr/bin/env python3
"""
skills/obsidian_brain.py — Hermes-style Obsidian "2nd Brain" plugin for Nova-Claw.

Discovers local Obsidian vaults, crawls `.md` notes recursively (skipping `.obsidian`,
`.trash`, `.git`), extracts YAML frontmatter, `#tags`, `[[wikilinks]]`, and headings,
and indexes them incrementally into `IndexStore` (`category="obsidian_note"`).
"""
from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import config
from core.index_store import IndexStore


_FRONTMATTER_RE = re.compile(r"^---\s*\n(.*?)\n---\s*\n?", re.DOTALL)
_WIKILINK_RE = re.compile(r"\[\[([^\]|#]+)(?:#[^\]|]+)?(?:\|[^\]]+)?\]\]")
_INLINE_TAG_RE = re.compile(r"(?<!\S)#([A-Za-z][A-Za-z0-9_/-]*)")
_HEADING_RE = re.compile(r"^\s{0,3}#{1,6}\s+(.+?)\s*$", re.MULTILINE)
_SKIP_DIRS = {".obsidian", ".trash", ".git", "node_modules", "__pycache__", "venv", ".venv"}


def discover_obsidian_vaults(
    search_roots: Optional[Sequence[Union[str, Path]]] = None,
    *,
    max_depth: int = 3,
) -> List[Path]:
    """Discover Obsidian vaults (directories containing `.obsidian/`) locally."""
    vaults: List[Path] = []
    seen: set[str] = set()

    def _add(p: Path) -> None:
        try:
            resolved = p.expanduser().resolve()
        except OSError:
            return
        if not resolved.is_dir():
            return
        key = str(resolved)
        if key not in seen and (resolved / ".obsidian").is_dir():
            seen.add(key)
            vaults.append(resolved)

    for configured in getattr(config, "OBSIDIAN_VAULTS", []):
        _add(Path(configured))

    roots = (
        [Path(r) for r in search_roots]
        if search_roots is not None
        else [
            Path.home() / "Obsidian",
            Path.home() / "Documents",
            config.DESKTOP_DIR,
            Path.home(),
        ]
    )

    for root in roots:
        try:
            root_resolved = root.expanduser().resolve()
        except OSError:
            continue
        if not root_resolved.is_dir():
            continue
        _add(root_resolved)
        base_depth = len(root_resolved.parts)
        for cur_root, dirs, _files in os.walk(root_resolved):
            cur_path = Path(cur_root)
            depth = len(cur_path.parts) - base_depth
            if (cur_path / ".obsidian").is_dir():
                _add(cur_path)
                dirs[:] = []
                continue
            if depth >= max_depth:
                dirs[:] = []
                continue
            dirs[:] = [
                d for d in dirs
                if not d.startswith(".") and d not in _SKIP_DIRS and d != "Library"
            ]
    return vaults


def _parse_frontmatter(text: str) -> Tuple[Dict[str, Any], str]:
    match = _FRONTMATTER_RE.match(text)
    if not match:
        return {}, text
    raw_yaml = match.group(1)
    body = text[match.end():]
    meta: Dict[str, Any] = {}
    current_list_key: Optional[str] = None
    for line in raw_yaml.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if stripped.startswith("- ") and current_list_key:
            meta.setdefault(current_list_key, [])
            if isinstance(meta[current_list_key], list):
                meta[current_list_key].append(stripped[2:].strip().strip("'\""))
            continue
        current_list_key = None
        if ":" in line:
            k, v = line.split(":", 1)
            key = k.strip()
            val = v.strip()
            if not val:
                meta[key] = []
                current_list_key = key
            elif val.startswith("[") and val.endswith("]"):
                items = [x.strip().strip("'\"") for x in val[1:-1].split(",") if x.strip()]
                meta[key] = items
            else:
                meta[key] = val.strip("'\"")
    return meta, body


def parse_obsidian_note(note_path: Path, vault_root: Path) -> Dict[str, Any]:
    """Parse a Markdown note in an Obsidian vault into structured metadata + clean text."""
    raw = note_path.read_text(encoding="utf-8", errors="replace")
    frontmatter, body = _parse_frontmatter(raw)
    headings = [h.strip() for h in _HEADING_RE.findall(body)]
    wikilinks = list(dict.fromkeys(w.strip() for w in _WIKILINK_RE.findall(body) if w.strip()))
    tags_fm = frontmatter.get("tags", [])
    if isinstance(tags_fm, str):
        tags_fm = [t.strip() for t in tags_fm.split(",") if t.strip()]
    inline_tags = [t.strip() for t in _INLINE_TAG_RE.findall(body)]
    all_tags = list(dict.fromkeys([*(tags_fm if isinstance(tags_fm, list) else []), *inline_tags]))

    rel_path = str(note_path.resolve().relative_to(vault_root.resolve()))
    title = str(frontmatter.get("title") or (headings[0] if headings else note_path.stem))
    return {
        "vault": str(vault_root.resolve()),
        "rel_path": rel_path,
        "source": f"obsidian://{vault_root.name}/{rel_path}",
        "title": title,
        "tags": all_tags,
        "wikilinks": wikilinks,
        "headings": headings[:20],
        "frontmatter": frontmatter,
        "mtime": note_path.stat().st_mtime,
        "text": body.strip(),
    }


def _existing_mtimes(index_store: IndexStore, vault_prefix: str) -> Dict[str, float]:
    out: Dict[str, float] = {}
    try:
        with index_store._connect() as conn:
            rows = conn.execute(
                "SELECT source, metadata_json FROM knowledge WHERE category='obsidian_note' AND source LIKE ?",
                (f"{vault_prefix}%",),
            ).fetchall()
        for row in rows:
            try:
                meta = json.loads(row["metadata_json"] or "{}")
                if "mtime" in meta:
                    out[row["source"]] = float(meta["mtime"])
            except Exception:
                continue
    except Exception:
        pass
    return out


def sync_obsidian_vault(
    vault_path: Union[str, Path],
    *,
    index_store: Optional[IndexStore] = None,
    force: bool = False,
) -> Dict[str, Any]:
    """Crawl all `.md` notes in `vault_path` and incrementally index them into `IndexStore`."""
    vault = Path(vault_path).expanduser().resolve()
    if not vault.is_dir():
        raise FileNotFoundError(f"Obsidian vault directory not found: {vault}")

    store = index_store or IndexStore()
    prefix = f"obsidian://{vault.name}/"
    known = {} if force else _existing_mtimes(store, prefix)

    indexed = 0
    skipped = 0
    total = 0
    for cur_root, dirs, files in os.walk(vault):
        dirs[:] = [d for d in dirs if d not in _SKIP_DIRS and not d.startswith(".")]
        for fname in sorted(files):
            if not fname.lower().endswith(".md"):
                continue
            fpath = Path(cur_root) / fname
            total += 1
            try:
                mtime = fpath.stat().st_mtime
            except OSError:
                continue
            rel = str(fpath.resolve().relative_to(vault))
            source = f"{prefix}{rel}"
            if not force and abs(known.get(source, -1.0) - mtime) < 1e-6:
                skipped += 1
                continue
            parsed = parse_obsidian_note(fpath, vault)
            store.index_knowledge(
                source=parsed["source"],
                title=parsed["title"],
                category="obsidian_note",
                text=parsed["text"] or parsed["title"],
                metadata={
                    "vault": parsed["vault"],
                    "rel_path": parsed["rel_path"],
                    "tags": parsed["tags"],
                    "wikilinks": parsed["wikilinks"],
                    "headings": parsed["headings"],
                    "mtime": parsed["mtime"],
                },
            )
            indexed += 1

    return {
        "vault": str(vault),
        "total_notes": total,
        "indexed": indexed,
        "skipped_unchanged": skipped,
    }


def search_obsidian_notes(
    query: str,
    *,
    index_store: Optional[IndexStore] = None,
    limit: int = 8,
) -> List[Dict[str, Any]]:
    store = index_store or IndexStore()
    return store.search(query=query, index="knowledge", category="obsidian_note", limit=limit)


def read_obsidian_note(vault_path: Union[str, Path], rel_path: str) -> Dict[str, Any]:
    vault = Path(vault_path).expanduser().resolve()
    target = (vault / rel_path).resolve()
    if vault not in target.parents and target != vault:
        raise PermissionError(f"Path escapes Obsidian vault boundary: {rel_path}")
    if not target.is_file():
        raise FileNotFoundError(f"Obsidian note not found: {target}")
    return parse_obsidian_note(target, vault)


def write_obsidian_note(
    vault_path: Union[str, Path],
    rel_path: str,
    content: str,
    *,
    append: bool = False,
    index_store: Optional[IndexStore] = None,
) -> Dict[str, Any]:
    vault = Path(vault_path).expanduser().resolve()
    if not rel_path.lower().endswith(".md"):
        rel_path = f"{rel_path}.md"
    target = (vault / rel_path).resolve()
    if vault not in target.parents:
        raise PermissionError(f"Path escapes Obsidian vault boundary: {rel_path}")
    target.parent.mkdir(parents=True, exist_ok=True)
    if append and target.exists():
        existing = target.read_text(encoding="utf-8", errors="replace")
        sep = "\n" if existing and not existing.endswith("\n") else ""
        target.write_text(f"{existing}{sep}{content}", encoding="utf-8")
    else:
        target.write_text(content, encoding="utf-8")

    parsed = parse_obsidian_note(target, vault)
    store = index_store or IndexStore()
    store.index_knowledge(
        source=parsed["source"],
        title=parsed["title"],
        category="obsidian_note",
        text=parsed["text"] or parsed["title"],
        metadata={
            "vault": parsed["vault"],
            "rel_path": parsed["rel_path"],
            "tags": parsed["tags"],
            "wikilinks": parsed["wikilinks"],
            "headings": parsed["headings"],
            "mtime": parsed["mtime"],
        },
    )
    return {"path": str(target), "source": parsed["source"], "title": parsed["title"]}
