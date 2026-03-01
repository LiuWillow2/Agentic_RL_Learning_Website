from __future__ import annotations

import json
from pathlib import Path


def load_chunk_map(chunks_jsonl_path: Path) -> dict[str, dict]:
    chunk_map: dict[str, dict] = {}
    if not chunks_jsonl_path.exists():
        return chunk_map

    with open(chunks_jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                chunk = json.loads(line)
            except Exception:
                continue
            cid = chunk.get("chunk_id")
            if cid:
                chunk_map[cid] = chunk
    return chunk_map


def snippet(text: str | None, max_chars: int = 360) -> str:
    if not text:
        return ""
    t = " ".join(text.split())
    if len(t) <= max_chars:
        return t
    return t[: max_chars - 1].rstrip() + "…"

