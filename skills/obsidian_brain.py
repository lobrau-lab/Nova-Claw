#!/usr/bin/env python3
"""
skills/obsidian_brain.py — Hermes-style Obsidian "2nd Brain" plugin for Nova-Claw.

Discovers local Obsidian vaults, crawls `.md` notes recursively (skipping `.obsidian`,
`.trash`, `.git`), extracts YAML frontmatter, `#tags`, `[[wikilinks]]`, and headings,
and indexes them incrementally into `IndexStore` (`category="obsidian_note"`).
"""
from __future__ import annotations

import datetime
import json
import math
import os
import re
import xml.etree.ElementTree as ET
import zipfile
from collections import Counter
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
            Path.home() / "Library" / "Mobile Documents" / "iCloud~md~obsidian" / "Documents",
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


_WORD_NS = {
    "w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main",
    "r": "http://schemas.openxmlformats.org/officeDocument/2006/relationships",
}

_STOPWORDS = frozenset({
    "the", "and", "for", "that", "this", "with", "from", "have", "were", "been", "they", "their",
    "what", "when", "where", "which", "while", "about", "into", "over", "after", "before", "under",
    "above", "between", "through", "during", "without", "within", "there", "these", "those", "would",
    "could", "should", "might", "must", "shall", "will", "just", "more", "most", "some", "such",
    "only", "also", "very", "than", "then", "them", "they", "your", "ours", "hers", "his", "its",
    "you", "are", "was", "not", "but", "all", "any", "can", "had", "has", "did", "does", "done",
    "one", "two", "out", "use", "using", "used", "make", "made", "like", "know", "time", "year",
    "note", "notes", "http", "https", "www", "com",
})

_CATEGORY_SEEDS: Dict[str, Tuple[str, ...]] = {
    "Coding & Engineering": (
        "python", "swift", "golang", "rust", "bash", "zsh", "html", "css", "udon", "udonsharp",
        "unity", "vrchat", "shader", "metal", "kernel", "compiler", "code", "function", "class",
        "api", "git", "server", "database", "sqlite", "docker", "mlx", "evr", "algorithm", "debug",
    ),
    "Music & Audio": (
        "music", "chord", "scale", "melody", "harmony", "tempo", "bpm", "rhythm", "lyrics", "song",
        "verse", "chorus", "bridge", "mix", "mastering", "lufs", "eq", "synth", "guitar", "piano",
        "drum", "audio", "dsp", "daw", "logic", "reaper", "vocal", "octave", "mode", "interval",
    ),
    "Creative Writing & Stories": (
        "story", "chapter", "character", "protagonist", "villain", "plot", "scene", "dialogue",
        "novel", "script", "screenplay", "poem", "poetry", "fiction", "worldbuilding", "lore",
        "myth", "narrative", "draft", "essay", "prose", "metaphor", "theme", "arc",
    ),
    "Culture, Politics & Ideas": (
        "politics", "government", "policy", "history", "economy", "culture", "media", "society",
        "conspiracy", "philosophy", "law", "constitution", "geopolitics", "slang", "meme",
        "internet", "pop", "trend", "theory", "religion", "psychology", "power",
    ),
    "Personal & Reference": (
        "todo", "checklist", "journal", "diary", "meeting", "plan", "goal", "budget", "finance",
        "health", "recipe", "schedule", "glossary", "dictionary", "thesaurus", "reference",
    ),
}


def _clean_doc_text(text: str) -> str:
    text = text.replace("\u00a0", " ").replace("\u200b", "").replace("\ufeff", "")
    return text


def _heading_level(style_val: str) -> int:
    low = (style_val or "").strip().lower()
    if low == "title":
        return 1
    if low == "subtitle":
        return 2
    m = re.match(r"heading\s*([1-6])", low)
    if m:
        return int(m.group(1))
    return 0


def _extract_run_md(run_el: ET.Element) -> str:
    w = f"{{{_WORD_NS['w']}}}"
    parts: List[str] = []
    for child in run_el:
        tag = child.tag
        if tag == f"{w}t" and child.text:
            parts.append(child.text)
        elif tag == f"{w}tab":
            parts.append("    ")
        elif tag == f"{w}br":
            parts.append("\n")
    text = _clean_doc_text("".join(parts))
    if not text:
        return ""
    rpr = run_el.find("w:rPr", _WORD_NS)
    if rpr is None:
        return text
    is_bold = rpr.find("w:b", _WORD_NS) is not None and rpr.find("w:b", _WORD_NS).attrib.get(f"{w}val", "1") not in ("0", "false")
    is_italic = rpr.find("w:i", _WORD_NS) is not None and rpr.find("w:i", _WORD_NS).attrib.get(f"{w}val", "1") not in ("0", "false")
    rfonts = rpr.find("w:rFonts", _WORD_NS)
    font_name = (rfonts.attrib.get(f"{w}ascii", "") if rfonts is not None else "").lower()
    is_code = any(tok in font_name for tok in ("courier", "consolas", "menlo", "monaco", "mono"))
    stripped = text.strip()
    if not stripped:
        return text
    lead = text[: len(text) - len(text.lstrip())]
    trail = text[len(text.rstrip()):]
    if is_code and "\n" not in stripped:
        return f"{lead}`{stripped}`{trail}"
    if is_bold and is_italic:
        return f"{lead}***{stripped}***{trail}"
    if is_bold:
        return f"{lead}**{stripped}**{trail}"
    if is_italic:
        return f"{lead}*{stripped}*{trail}"
    return text


def _paragraph_to_md(p_el: ET.Element, rels: Dict[str, str]) -> str:
    w = f"{{{_WORD_NS['w']}}}"
    r = f"{{{_WORD_NS['r']}}}"
    ppr = p_el.find("w:pPr", _WORD_NS)
    style_val = ""
    list_depth: Optional[int] = None
    if ppr is not None:
        pstyle = ppr.find("w:pStyle", _WORD_NS)
        if pstyle is not None:
            style_val = pstyle.attrib.get(f"{w}val", "")
        numpr = ppr.find("w:numPr", _WORD_NS)
        if numpr is not None:
            ilvl = numpr.find("w:ilvl", _WORD_NS)
            try:
                list_depth = int(ilvl.attrib.get(f"{w}val", "0")) if ilvl is not None else 0
            except ValueError:
                list_depth = 0

    chunks: List[str] = []
    for child in p_el:
        if child.tag == f"{w}r":
            chunks.append(_extract_run_md(child))
        elif child.tag == f"{w}hyperlink":
            rid = child.attrib.get(f"{r}id", "")
            href = rels.get(rid, "")
            link_text = "".join(_extract_run_md(sub) for sub in child.findall("w:r", _WORD_NS)).strip()
            if href and link_text:
                chunks.append(f"[{link_text}]({href})")
            elif link_text:
                chunks.append(link_text)
    line = "".join(chunks).strip()
    if not line:
        return ""
    level = _heading_level(style_val)
    if level > 0:
        clean_heading = line.strip("*").strip()
        return f"{'#' * level} {clean_heading}"
    if list_depth is not None or "list" in style_val.lower():
        indent = "  " * max(0, list_depth or 0)
        return f"{indent}- {line}"
    return line


def _table_to_md(tbl_el: ET.Element, rels: Dict[str, str]) -> str:
    rows: List[List[str]] = []
    for tr in tbl_el.findall("w:tr", _WORD_NS):
        cells: List[str] = []
        for tc in tr.findall("w:tc", _WORD_NS):
            cell_parts = [_paragraph_to_md(p, rels) for p in tc.findall("w:p", _WORD_NS)]
            cell_text = " ".join(part for part in cell_parts if part).replace("|", "\\|")
            cells.append(cell_text)
        if cells:
            rows.append(cells)
    if not rows:
        return ""
    width = max(len(r) for r in rows)
    norm = [r + [""] * (width - len(r)) for r in rows]
    lines = [
        "| " + " | ".join(norm[0]) + " |",
        "| " + " | ".join(["---"] * width) + " |",
    ]
    for r in norm[1:]:
        lines.append("| " + " | ".join(r) + " |")
    return "\n".join(lines)


def docx_to_markdown(docx_path: Union[str, Path]) -> Tuple[str, str]:
    """Losslessly convert a .docx file (e.g. Google Docs export) to clean UTF-8 Markdown.

    Uses only Python stdlib (zipfile + ElementTree) so there are zero native/external
    formatting corruptions. Returns (title, markdown_body).
    """
    src = Path(docx_path).expanduser().resolve()
    if not src.is_file():
        raise FileNotFoundError(f".docx file not found: {src}")
    with zipfile.ZipFile(src, "r") as zf:
        if "word/document.xml" not in zf.namelist():
            raise ValueError(f"Invalid .docx archive (missing word/document.xml): {src}")
        doc_xml = zf.read("word/document.xml")
        rels: Dict[str, str] = {}
        if "word/_rels/document.xml.rels" in zf.namelist():
            rels_root = ET.fromstring(zf.read("word/_rels/document.xml.rels"))
            for rel in rels_root:
                rid = rel.attrib.get("Id")
                target = rel.attrib.get("Target")
                if rid and target and rel.attrib.get("TargetMode", "").lower() == "external":
                    rels[rid] = target

    root = ET.fromstring(doc_xml)
    body = root.find("w:body", _WORD_NS)
    if body is None:
        return src.stem, ""

    w = f"{{{_WORD_NS['w']}}}"
    blocks: List[str] = []
    for child in body:
        if child.tag == f"{w}p":
            md = _paragraph_to_md(child, rels)
            if md:
                blocks.append(md)
        elif child.tag == f"{w}tbl":
            tbl = _table_to_md(child, rels)
            if tbl:
                blocks.append(tbl)

    # Join list items tightly while keeping blank lines between paragraphs/headings/tables.
    out_lines: List[str] = []
    prev_is_list = False
    for blk in blocks:
        is_list = blk.lstrip().startswith("- ")
        if out_lines and not (prev_is_list and is_list):
            out_lines.append("")
        out_lines.append(blk)
        prev_is_list = is_list
    markdown = "\n".join(out_lines).strip() + "\n"
    first_heading = _HEADING_RE.search(markdown)
    title = first_heading.group(1).strip() if first_heading else src.stem
    return title, markdown


def import_docx_to_obsidian(
    source_path: Union[str, Path],
    vault_path: Union[str, Path],
    *,
    subfolder: str = "Imported",
    tags: Optional[Sequence[str]] = None,
    overwrite: bool = False,
    index_store: Optional[IndexStore] = None,
) -> Dict[str, Any]:
    """Import a single .docx file or a directory of .docx files cleanly into an Obsidian vault."""
    src = Path(source_path).expanduser().resolve()
    vault = Path(vault_path).expanduser().resolve()
    if not vault.is_dir():
        raise FileNotFoundError(f"Obsidian vault not found: {vault}")
    if src.is_file():
        files = [src]
    elif src.is_dir():
        files = sorted(p for p in src.rglob("*.docx") if not p.name.startswith("~$"))
    else:
        raise FileNotFoundError(f"Source path not found: {src}")

    imported: List[Dict[str, str]] = []
    skipped: List[str] = []
    errors: List[Dict[str, str]] = []
    tag_list = list(dict.fromkeys([*(tags or []), "imported", "docx"]))
    now_iso = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    for doc in files:
        safe_stem = re.sub(r"[^\w\s.-]", "_", doc.stem).strip() or "Untitled"
        rel = f"{subfolder.strip('/')}/{safe_stem}.md" if subfolder.strip("/") else f"{safe_stem}.md"
        dest = (vault / rel).resolve()
        if vault not in dest.parents:
            errors.append({"file": str(doc), "error": "destination escapes vault"})
            continue
        if dest.exists() and not overwrite:
            skipped.append(rel)
            continue
        try:
            title, body = docx_to_markdown(doc)
            safe_title = title.replace('"', "'")
            fm = (
                "---\n"
                f'title: "{safe_title}"\n'
                f'source_docx: "{doc.name}"\n'
                f"imported_at: {now_iso}\n"
                f"tags: [{', '.join(tag_list)}]\n"
                "---\n\n"
            )
            res = write_obsidian_note(vault, rel, fm + body, append=False, index_store=index_store)
            imported.append({"source": str(doc), "note": rel, "title": res["title"]})
        except Exception as exc:
            errors.append({"file": str(doc), "error": str(exc)})

    return {
        "vault": str(vault),
        "imported_count": len(imported),
        "skipped_existing": len(skipped),
        "error_count": len(errors),
        "imported": imported,
        "skipped": skipped,
        "errors": errors,
    }


_GENERIC_TAGS = frozenset({"imported", "docx", "obsidian", "note", "notes", "inbox"})


def _tokenize_note(note: Dict[str, Any]) -> Counter:
    meaningful_tags = [t for t in note.get("tags", []) if t.lower() not in _GENERIC_TAGS]
    weighted = (
        f"{note['title']} "
        + " ".join(note.get("headings", [])) + " "
        + " ".join(meaningful_tags) + " "
        + note.get("text", "")
    ).lower()
    tokens = re.findall(r"[a-z][a-z0-9_+#-]{2,}", weighted)
    return Counter(t for t in tokens if t not in _STOPWORDS)


def _categorize_note(note: Dict[str, Any], counts: Counter) -> str:
    fm_cat = note.get("frontmatter", {}).get("category")
    if isinstance(fm_cat, str) and fm_cat.strip():
        return fm_cat.strip()
    best_cat = ""
    best_score = 0
    for cat, seeds in _CATEGORY_SEEDS.items():
        score = sum(counts.get(seed, 0) for seed in seeds)
        if score > best_score:
            best_score = score
            best_cat = cat
    if best_score > 0:
        return best_cat
    # Fallback: use top folder name if inside a subfolder, else top keyword cluster.
    parts = Path(note["rel_path"]).parts
    if len(parts) > 1:
        return parts[0]
    top_terms = [w for w, _ in counts.most_common(1)]
    return f"Topic: {top_terms[0].title()}" if top_terms else "Uncategorized"


def analyze_obsidian_vault(
    vault_path: Union[str, Path],
    *,
    min_similarity: float = 0.18,
    max_links_per_note: int = 5,
    write_moc: bool = False,
    apply_links: bool = False,
    index_store: Optional[IndexStore] = None,
) -> Dict[str, Any]:
    """Crawl an Obsidian vault, group/categorize notes by content, and discover overlooked connections.

    Optionally writes `_Nova_Brain_Map.md` (Map of Content) and/or appends idempotent
    `## Related Notes` wikilinks to strongly related notes without modifying existing prose.
    """
    vault = Path(vault_path).expanduser().resolve()
    if not vault.is_dir():
        raise FileNotFoundError(f"Obsidian vault not found: {vault}")

    notes: List[Dict[str, Any]] = []
    for cur_root, dirs, files in os.walk(vault):
        dirs[:] = [d for d in dirs if d not in _SKIP_DIRS and not d.startswith(".")]
        for fname in sorted(files):
            if not fname.lower().endswith(".md") or fname == "_Nova_Brain_Map.md":
                continue
            fpath = Path(cur_root) / fname
            notes.append(parse_obsidian_note(fpath, vault))

    if not notes:
        return {"vault": str(vault), "total_notes": 0, "categories": {}, "suggested_links": []}

    term_counts = [_tokenize_note(n) for n in notes]
    df: Counter = Counter()
    for c in term_counts:
        for term in c:
            df[term] += 1
    n_docs = len(notes)

    vectors: List[Dict[str, float]] = []
    norms: List[float] = []
    for c in term_counts:
        vec: Dict[str, float] = {}
        sq = 0.0
        for term, cnt in c.items():
            tf = 1.0 + math.log(cnt)
            idf = math.log((n_docs + 1.0) / (df[term] + 1.0)) + 1.0
            w = tf * idf
            vec[term] = w
            sq += w * w
        vectors.append(vec)
        norms.append(math.sqrt(sq) or 1.0)

    categories: Dict[str, List[Dict[str, Any]]] = {}
    note_categories: List[str] = []
    for note, c in zip(notes, term_counts):
        cat = _categorize_note(note, c)
        note_categories.append(cat)
        categories.setdefault(cat, []).append({
            "rel_path": note["rel_path"],
            "title": note["title"],
            "tags": note["tags"],
            "wikilinks": note["wikilinks"],
        })

    # Discover overlooked connections (high TF-IDF cosine similarity without an existing wikilink).
    suggested_links: List[Dict[str, Any]] = []
    per_note_suggestions: Dict[int, List[Tuple[float, int, List[str]]]] = {}
    for i in range(n_docs):
        existing_i = {w.lower() for w in notes[i]["wikilinks"]}
        stem_i = Path(notes[i]["rel_path"]).stem.lower()
        title_i = notes[i]["title"].lower()
        for j in range(i + 1, n_docs):
            existing_j = {w.lower() for w in notes[j]["wikilinks"]}
            stem_j = Path(notes[j]["rel_path"]).stem.lower()
            title_j = notes[j]["title"].lower()
            already_linked = (
                stem_j in existing_i or title_j in existing_i
                or stem_i in existing_j or title_i in existing_j
            )
            if already_linked:
                continue
            shared = set(vectors[i].keys()) & set(vectors[j].keys())
            if not shared:
                continue
            dot = sum(vectors[i][t] * vectors[j][t] for t in shared)
            sim = dot / (norms[i] * norms[j])
            if sim < min_similarity:
                continue
            top_shared = sorted(shared, key=lambda t: vectors[i][t] * vectors[j][t], reverse=True)[:5]
            suggested_links.append({
                "note_a": notes[i]["rel_path"],
                "title_a": notes[i]["title"],
                "note_b": notes[j]["rel_path"],
                "title_b": notes[j]["title"],
                "similarity": round(sim, 4),
                "shared_concepts": top_shared,
                "cross_category": note_categories[i] != note_categories[j],
            })
            per_note_suggestions.setdefault(i, []).append((sim, j, top_shared))
            per_note_suggestions.setdefault(j, []).append((sim, i, top_shared))

    suggested_links.sort(key=lambda item: (-item["similarity"], item["note_a"], item["note_b"]))

    moc_path: Optional[str] = None
    if write_moc:
        lines = ["# Nova Brain Map (Auto-Generated)\n"]
        for cat in sorted(categories):
            lines.append(f"## {cat}")
            for item in sorted(categories[cat], key=lambda x: x["title"].lower()):
                stem = Path(item["rel_path"]).stem
                tag_str = " " + " ".join(f"#{t}" for t in item["tags"][:5]) if item["tags"] else ""
                lines.append(f"- [[{stem}|{item['title']}]]{tag_str}")
            lines.append("")
        if suggested_links:
            lines.append("## Overlooked Connections")
            for link in suggested_links[:30]:
                sa = Path(link["note_a"]).stem
                sb = Path(link["note_b"]).stem
                concepts = ", ".join(link["shared_concepts"])
                lines.append(f"- [[{sa}]] ↔ [[{sb}]] (`{link['similarity']:.2f}` · shared: {concepts})")
            lines.append("")
        res = write_obsidian_note(vault, "_Nova_Brain_Map.md", "\n".join(lines), append=False, index_store=index_store)
        moc_path = res["path"]

    linked_notes: List[str] = []
    if apply_links:
        for idx, cands in per_note_suggestions.items():
            cands.sort(key=lambda x: -x[0])
            top = cands[: max(1, int(max_links_per_note))]
            if not top:
                continue
            note_rel = notes[idx]["rel_path"]
            note_file = (vault / note_rel).resolve()
            raw = note_file.read_text(encoding="utf-8", errors="replace")
            add_lines: List[str] = []
            for sim, other_idx, shared_terms in top:
                other_stem = Path(notes[other_idx]["rel_path"]).stem
                if f"[[{other_stem}" in raw:
                    continue
                add_lines.append(f"- [[{other_stem}]] (shared: {', '.join(shared_terms[:3])})")
            if add_lines:
                block = "\n\n## Related Notes\n" + "\n".join(add_lines) + "\n"
                if "## Related Notes" in raw:
                    block = "\n" + "\n".join(add_lines) + "\n"
                write_obsidian_note(vault, note_rel, block, append=True, index_store=index_store)
                linked_notes.append(note_rel)

    return {
        "vault": str(vault),
        "total_notes": n_docs,
        "category_counts": {k: len(v) for k, v in sorted(categories.items())},
        "categories": categories,
        "suggested_links_count": len(suggested_links),
        "suggested_links": suggested_links[:50],
        "moc_path": moc_path,
        "linked_notes_updated": linked_notes,
    }


def synthesize_obsidian_ideas(
    vault_path: Union[str, Path],
    *,
    min_similarity: float = 0.14,
    max_ideas: int = 5,
    run_web_search: bool = False,
    write_notes: bool = False,
    subfolder: str = "Spawned Ideas",
    search_fn: Optional[Any] = None,
    index_store: Optional[IndexStore] = None,
) -> Dict[str, Any]:
    """Crawl an Obsidian vault, synthesize new ideas from overlooked/cross-category note pairs,
    optionally run web searches on the spawned ideas, and optionally write linked idea notes.
    """
    vault = Path(vault_path).expanduser().resolve()
    analysis = analyze_obsidian_vault(
        vault,
        min_similarity=min_similarity,
        write_moc=False,
        apply_links=False,
        index_store=index_store,
    )
    links = list(analysis.get("suggested_links", []))
    links.sort(key=lambda x: (not bool(x.get("cross_category")), -float(x.get("similarity", 0.0))))
    chosen = links[: max(1, int(max_ideas))]

    if run_web_search and search_fn is None:
        from tools.web_search import execute_web_search
        search_fn = execute_web_search

    ideas: List[Dict[str, Any]] = []
    created_notes: List[Dict[str, str]] = []
    now_iso = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    for idx, link in enumerate(chosen, 1):
        sa = Path(link["note_a"]).stem
        sb = Path(link["note_b"]).stem
        concepts = list(link.get("shared_concepts", []))
        concept_str = ", ".join(concepts) if concepts else "shared themes"
        idea_title = f"Bridge Idea - {link['title_a']} x {link['title_b']}"
        search_query = f"{link['title_a']} {link['title_b']} {' '.join(concepts[:3])}".strip()

        web_summary = ""
        if run_web_search and search_fn is not None:
            try:
                web_summary = str(search_fn(search_query))[:2000]
            except Exception as exc:
                web_summary = f"Web search error: {exc}"

        idea_entry: Dict[str, Any] = {
            "idea_title": idea_title,
            "note_a": link["note_a"],
            "note_b": link["note_b"],
            "similarity": link["similarity"],
            "cross_category": bool(link.get("cross_category")),
            "shared_concepts": concepts,
            "suggested_search_query": search_query,
            "web_research": web_summary,
        }

        if write_notes:
            safe_name = re.sub(r"[^\w\s.-]", "_", f"{idx:02d}_{sa}_x_{sb}").strip()[:96]
            rel_path = f"{subfolder.strip('/')}/{safe_name}.md" if subfolder.strip("/") else f"{safe_name}.md"
            md_lines = [
                "---",
                f'title: "{idea_title.replace(chr(34), chr(39))}"',
                f"created_at: {now_iso}",
                "tags: [spawned-idea, nova-synthesis]",
                "---",
                "",
                f"# {idea_title}",
                "",
                "## Connected Source Notes",
                f"- [[{sa}|{link['title_a']}]]",
                f"- [[{sb}|{link['title_b']}]]",
                "",
                f"**Similarity:** `{link['similarity']:.2f}` · **Shared Concepts:** {concept_str}",
                "",
                "## Research Prompt / Next Exploration",
                f"- Suggested web query: `{search_query}`",
                f"- Explore how concepts from [[{sa}]] can combine with [[{sb}]] around: {concept_str}.",
            ]
            if web_summary:
                md_lines.extend(["", "## Web Research Findings", "", web_summary])
            res = write_obsidian_note(vault, rel_path, "\n".join(md_lines) + "\n", append=False, index_store=index_store)
            idea_entry["created_note"] = rel_path
            created_notes.append({"rel_path": rel_path, "path": res["path"], "title": res["title"]})

        ideas.append(idea_entry)

    return {
        "vault": str(vault),
        "total_notes_scanned": analysis.get("total_notes", 0),
        "ideas_count": len(ideas),
        "ideas": ideas,
        "created_notes": created_notes,
    }
