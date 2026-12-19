"""Document loading and chunking.

Supports `.pdf`, `.md`/`.markdown`, and `.txt`. Chunking is recursive on paragraph
then sentence boundaries with a character budget and overlap, which keeps related
sentences together far better than a naive fixed-width split.
"""
from __future__ import annotations

import json
import re
import uuid
from pathlib import Path

from rag.types import Chunk

_PARA_SPLIT = re.compile(r"\n\s*\n")
_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+")

_MD_TITLE = re.compile(r"^\s*#\s+(.+?)\s*$", re.MULTILINE)
_MD_SOURCE = re.compile(r"^\s*[-*]\s*\*\*Source:\*\*\s*(.+?)\s*$", re.MULTILINE | re.IGNORECASE)
_MD_PUBLISHED = re.compile(r"^\s*[-*]\s*\*\*Published:\*\*\s*(.+?)\s*$", re.MULTILINE | re.IGNORECASE)
_MD_URL = re.compile(r"^\s*[-*]\s*\*\*URL:\*\*\s*(.+?)\s*$", re.MULTILINE | re.IGNORECASE)

SUPPORTED_SUFFIXES = {".pdf", ".md", ".markdown", ".txt", ".json"}


def extract_markdown_metadata(text: str) -> dict[str, str]:
    """Extract optional article metadata (title, publication, published, url) from markdown."""
    meta: dict[str, str] = {}
    if m := _MD_TITLE.search(text):
        meta["title"] = m.group(1).strip()
    if m := _MD_SOURCE.search(text):
        meta["publication"] = m.group(1).strip()
    if m := _MD_PUBLISHED.search(text):
        meta["published"] = m.group(1).strip()
    if m := _MD_URL.search(text):
        meta["url"] = m.group(1).strip()
    return meta


def _format_json_text(raw: str) -> str:
    try:
        obj = json.loads(raw)
    except Exception:
        return raw
    if isinstance(obj, list):
        sections: list[str] = []
        for idx, item in enumerate(obj):
            if isinstance(item, dict):
                title = item.get("title") or item.get("name") or item.get("id") or f"Item {idx + 1}"
                body = item.get("text") or item.get("content") or item.get("description")
                if body is not None:
                    sections.append(f"# {title}\n\n{body}")
                else:
                    sections.append(json.dumps(item, indent=2, ensure_ascii=False))
            else:
                sections.append(str(item))
        return "\n\n".join(sections)
    if isinstance(obj, dict):
        title = obj.get("title") or obj.get("name") or obj.get("id")
        body = obj.get("text") or obj.get("content") or obj.get("description")
        if body is not None:
            return f"# {title}\n\n{body}" if title else str(body)
        return json.dumps(obj, indent=2, ensure_ascii=False)
    return str(obj)


def load_text(path: str | Path) -> str:
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        from pypdf import PdfReader

        reader = PdfReader(str(path))
        return "\n\n".join((page.extract_text() or "") for page in reader.pages)
    if suffix == ".json":
        return _format_json_text(path.read_text(encoding="utf-8", errors="ignore"))
    if suffix in {".md", ".markdown", ".txt"}:
        return path.read_text(encoding="utf-8", errors="ignore")
    raise ValueError(f"Unsupported file type: {suffix}")


def _split_units(text: str) -> list[str]:
    """Break text into atomic units (paragraphs, falling back to sentences)."""
    units: list[str] = []
    for para in _PARA_SPLIT.split(text):
        para = para.strip()
        if not para:
            continue
        if len(para) <= 1200:
            units.append(para)
        else:
            units.extend(s.strip() for s in _SENT_SPLIT.split(para) if s.strip())
    return units


def chunk_text(
    text: str, source: str, chunk_size: int = 800, overlap: int = 120
) -> list[Chunk]:
    doc_meta = extract_markdown_metadata(text)
    units = _split_units(text)
    chunks: list[Chunk] = []
    buf: list[str] = []
    buf_len = 0
    idx = 0

    def flush() -> None:
        nonlocal buf, buf_len, idx
        if not buf:
            return
        body = "\n\n".join(buf).strip()
        if body:
            chunks.append(
                Chunk(
                    id=f"{Path(source).name}::{idx}::{uuid.uuid5(uuid.NAMESPACE_URL, body[:64]).hex[:8]}",
                    text=body,
                    source=source,
                    chunk_index=idx,
                    metadata=dict(doc_meta),
                )
            )
            idx += 1

    for unit in units:
        if buf_len + len(unit) > chunk_size and buf:
            flush()
            # carry overlap from the tail of the previous chunk
            if overlap > 0:
                tail = "\n\n".join(buf)[-overlap:]
                buf, buf_len = [tail], len(tail)
            else:
                buf, buf_len = [], 0
        buf.append(unit)
        buf_len += len(unit)
    flush()
    return chunks


def load_and_chunk(
    path: str | Path,
    chunk_size: int = 800,
    overlap: int = 120,
    source_override: str | None = None,
) -> list[Chunk]:
    text = load_text(path)
    return chunk_text(
        text,
        source=source_override or str(path),
        chunk_size=chunk_size,
        overlap=overlap,
    )
