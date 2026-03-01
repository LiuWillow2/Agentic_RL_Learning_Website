from __future__ import annotations

import json
import secrets
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path


def threads_dir(base_dir: Path) -> Path:
    d = base_dir / "outputs" / "threads"
    d.mkdir(parents=True, exist_ok=True)
    return d


def new_thread_id() -> str:
    ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    rand = secrets.token_hex(3)
    return f"thread_{ts}_{rand}"


@dataclass(frozen=True)
class ThreadRecord:
    thread_id: str
    created_at: str
    query: str
    mode: str
    top_k: int
    retrieved: list[dict]
    answer: str
    citations_valid: list[dict]
    citations_invalid: list[dict]
    artifact_refs: list[str]
    export_refs: list[str]

    def to_dict(self) -> dict:
        return {
            "thread_id": self.thread_id,
            "created_at": self.created_at,
            "query": self.query,
            "mode": self.mode,
            "top_k": self.top_k,
            "retrieved": self.retrieved,
            "answer": self.answer,
            "citations_valid": self.citations_valid,
            "citations_invalid": self.citations_invalid,
            "artifact_refs": self.artifact_refs,
            "export_refs": self.export_refs,
        }


def save_thread(base_dir: Path, record: ThreadRecord) -> Path:
    out_path = threads_dir(base_dir) / f"{record.thread_id}.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(record.to_dict(), f, indent=2, ensure_ascii=False)
    return out_path


def list_thread_files(base_dir: Path) -> list[Path]:
    d = threads_dir(base_dir)
    files = sorted(d.glob("thread_*.json"), key=lambda p: p.stat().st_mtime, reverse=True)
    return files


def load_thread(path: Path) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()

