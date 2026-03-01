from __future__ import annotations

import csv
from pathlib import Path


def load_manifest_map(manifest_path: Path) -> dict[str, dict]:
    manifest_map: dict[str, dict] = {}
    with open(manifest_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            sid = (row.get("source_id") or "").strip()
            if not sid:
                continue
            manifest_map[sid] = row
    return manifest_map


def format_reference_from_manifest(source_id: str, row: dict | None) -> str:
    if not row:
        return f"- {source_id}: [Missing in manifest]"

    title = (row.get("title") or "").strip()
    authors = (row.get("authors") or "").strip()
    year = (row.get("year") or "").strip()
    venue = (row.get("venue") or "").strip()
    url = (row.get("url_or_doi") or "").strip()

    parts = []
    if authors:
        parts.append(authors)
    if year:
        parts.append(f"({year})")
    if title:
        parts.append(f"“{title}”")
    if venue:
        parts.append(venue)

    head = " ".join(parts).strip() or source_id
    tail = f" {url}".rstrip() if url else ""
    return f"- {source_id}: {head}{tail}"

