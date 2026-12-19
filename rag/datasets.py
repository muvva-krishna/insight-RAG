"""Dataset catalog discovery and safe file selection for GraphRAG corpora."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from rag.chunking import extract_markdown_metadata
from rag.config import Settings, get_settings
from rag.graph import humanize_source_title
from rag.ingest import iter_documents


def _read_manifest(folder: Path) -> dict[str, Any]:
    manifest_path = folder / "manifest.json"
    if not manifest_path.exists():
        return {}
    try:
        data = json.loads(manifest_path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def _describe_files(folder: Path) -> list[dict[str, Any]]:
    files: list[dict[str, Any]] = []
    for p in iter_documents(folder):
        title = humanize_source_title(p.name)
        if p.suffix.lower() in {".md", ".markdown"}:
            try:
                meta = extract_markdown_metadata(p.read_text(encoding="utf-8", errors="ignore")[:1200])
                if meta.get("title"):
                    title = meta["title"]
            except Exception:
                pass
        files.append(
            {
                "name": p.name,
                "title": title,
                "size_bytes": p.stat().st_size,
            }
        )
    return files


def _build_entry(
    dataset_id: str,
    folder: Path,
    default_name: str,
    default_badge: str,
    default_desc: str,
    default_recommended: bool = False,
) -> dict[str, Any]:
    manifest = _read_manifest(folder)
    files = _describe_files(folder)
    queries = manifest.get("presets") or manifest.get("queries") or []
    return {
        "id": str(manifest.get("id") or dataset_id),
        "name": str(manifest.get("name") or default_name),
        "badge": str(manifest.get("badge") or default_badge),
        "recommended": bool(manifest.get("recommended", default_recommended)),
        "description": str(manifest.get("description") or manifest.get("dataset") or default_desc),
        "path": str(folder),
        "file_count": len(files),
        "files": files,
        "queries": queries if isinstance(queries, list) else [],
    }


def list_datasets(settings: Settings | None = None) -> list[dict[str, Any]]:
    """Discover curated datasets under `data/datasets/*` plus bundled `data/sample_docs`."""
    settings = settings or get_settings()
    entries: list[dict[str, Any]] = []

    datasets_root = Path("data/datasets")
    if datasets_root.exists() and datasets_root.is_dir():
        for child in sorted(datasets_root.iterdir()):
            if not child.is_dir():
                continue
            if not iter_documents(child):
                continue
            entries.append(
                _build_entry(
                    dataset_id=child.name,
                    folder=child,
                    default_name=humanize_source_title(child.name),
                    default_badge="Dataset",
                    default_desc=f"Multi-document corpus loaded from {child}.",
                )
            )

    sample_dir = Path(settings.sample_docs_path)
    if sample_dir.exists() and iter_documents(sample_dir):
        entries.append(
            _build_entry(
                dataset_id="kubernetes_arch",
                folder=sample_dir,
                default_name="Kubernetes Cluster & Networking",
                default_badge="K8s Docs",
                default_desc="10 official Kubernetes architecture, scheduling, DNS, Ingress, and NetworkPolicy docs.",
                default_recommended=False,
            )
        )
        # Ensure sample_docs always has stable ID & clean label even without manifest name
        if entries[-1]["id"] == "kubernetes_arch":
            entries[-1]["id"] = "kubernetes_arch"

    entries.sort(key=lambda e: (not e["recommended"], e["name"].lower()))
    return entries


def resolve_dataset_files(
    dataset_id: str,
    selected_files: list[str] | None = None,
    settings: Settings | None = None,
) -> tuple[dict[str, Any], list[Path]]:
    """Resolve dataset metadata and validated document paths (safe against path traversal)."""
    catalog = list_datasets(settings)
    dataset = next((d for d in catalog if d["id"] == dataset_id), None)
    if dataset is None:
        raise KeyError(f"Unknown dataset_id: {dataset_id}")

    folder = Path(dataset["path"])
    available = {p.name: p for p in iter_documents(folder)}
    if not selected_files:
        return dataset, [available[name] for name in sorted(available)]

    resolved: list[Path] = []
    for raw_name in selected_files:
        name = raw_name.strip()
        if not name or "/" in name or "\\" in name or ".." in name:
            raise ValueError(f"Invalid filename: {raw_name}")
        if name not in available:
            raise ValueError(f"File '{name}' is not in dataset '{dataset_id}'")
        resolved.append(available[name])
    if not resolved:
        raise ValueError("No files selected for ingestion.")
    return dataset, resolved
