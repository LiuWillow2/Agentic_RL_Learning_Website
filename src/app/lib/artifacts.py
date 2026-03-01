from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from src.app.lib.chunkmap import snippet
from src.app.lib.manifest import format_reference_from_manifest
from src.eval.judges import ClaimExtractor, SupportJudge


def artifacts_dir(base_dir: Path) -> Path:
    d = base_dir / "outputs" / "artifacts"
    d.mkdir(parents=True, exist_ok=True)
    return d


@dataclass(frozen=True)
class EvidenceRow:
    claim: str
    evidence_snippet: str
    source_id: str
    chunk_id: str
    confidence: float
    notes: str


def _source_id_from_chunk_id(chunk_id: str) -> str:
    # chunk_id format: <source_id>_chunk_<NNN>
    if "_chunk_" not in chunk_id:
        return "unknown"
    return chunk_id.split("_chunk_", 1)[0]


def generate_evidence_table(
    *,
    question: str,
    answer: str,
    chunk_map: dict[str, dict],
    manifest_map: dict[str, dict],
    max_claims: int = 12,
    api_key: str | None = None,
) -> dict:
    claim_extractor = ClaimExtractor()
    support_judge = SupportJudge(api_key=api_key)

    claim_units = claim_extractor.extract(answer, chunk_map)
    truncated = False
    if max_claims and len(claim_units) > max_claims:
        claim_units = claim_units[:max_claims]
        truncated = True

    rows: list[EvidenceRow] = []
    for cu in claim_units:
        claim_text = (cu.get("claim_text") or "").strip()
        chunks_found = cu.get("chunks_found", [])
        for cf in chunks_found:
            chunk_id = cf.get("chunk_id") or ""
            source_id = _source_id_from_chunk_id(chunk_id)
            chunk_text = (chunk_map.get(chunk_id) or {}).get("text")
            judgment = support_judge.judge_single(
                question=question,
                claim_text=claim_text,
                chunk_text=chunk_text,
            )
            label = judgment.get("label", "NOT_SUPPORTED")
            conf = float(judgment.get("confidence", 0.0) or 0.0)
            rationale = judgment.get("rationale", "")
            notes = f"{label}: {rationale}".strip()

            rows.append(
                EvidenceRow(
                    claim=claim_text,
                    evidence_snippet=snippet(chunk_text, 380) if chunk_text else "",
                    source_id=source_id,
                    chunk_id=chunk_id,
                    confidence=round(conf, 3),
                    notes=notes,
                )
            )

    cited_sources: list[str] = []
    seen = set()
    for r in rows:
        if r.source_id not in seen:
            seen.add(r.source_id)
            cited_sources.append(r.source_id)

    references = [
        format_reference_from_manifest(sid, manifest_map.get(sid))
        for sid in cited_sources
    ]
    missing_in_manifest = [sid for sid in cited_sources if sid not in manifest_map]

    return {
        "schema": "evidence_table_v1",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "question": question,
        "num_rows": len(rows),
        "truncated": truncated,
        "rows": [r.__dict__ for r in rows],
        "references": references,
        "missing_in_manifest": missing_in_manifest,
    }


def save_evidence_table_artifact(
    base_dir: Path,
    artifact: dict,
    *,
    artifact_id: str | None = None,
) -> dict[str, str]:
    if artifact_id is None:
        artifact_id = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        artifact_id = f"evidence_table_{artifact_id}"

    out_dir = artifacts_dir(base_dir)
    json_path = out_dir / f"{artifact_id}.json"
    md_path = out_dir / f"{artifact_id}.md"

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(artifact, f, indent=2, ensure_ascii=False)

    md = render_evidence_table_markdown(artifact)
    with open(md_path, "w", encoding="utf-8") as f:
        f.write(md)

    return {
        "artifact_id": artifact_id,
        "json_path": str(json_path),
        "md_path": str(md_path),
    }


def render_evidence_table_markdown(artifact: dict) -> str:
    def esc(s: str) -> str:
        return (s or "").replace("|", "\\|").replace("\n", " ").strip()

    lines: list[str] = []
    lines.append("# Evidence Table")
    lines.append("")
    lines.append(f"**Question**: {artifact.get('question','')}")
    lines.append(f"**Created at**: {artifact.get('created_at','')}")
    lines.append("")

    lines.append("| Claim | Evidence snippet | Citation (source_id, chunk_id) | Confidence | Notes |")
    lines.append("|---|---|---:|---:|---|")

    for r in artifact.get("rows", []):
        claim = esc(r.get("claim", ""))
        ev = esc(r.get("evidence_snippet", ""))
        sid = esc(r.get("source_id", ""))
        cid = esc(r.get("chunk_id", ""))
        conf = r.get("confidence", "")
        notes = esc(r.get("notes", ""))
        lines.append(f"| {claim} | {ev} | ({sid}, {cid}) | {conf} | {notes} |")

    lines.append("")
    lines.append("## References")
    for ref in artifact.get("references", []):
        lines.append(ref)
    if artifact.get("missing_in_manifest"):
        lines.append("")
        lines.append("**Missing in manifest**: " + ", ".join(artifact["missing_in_manifest"]))

    lines.append("")
    return "\n".join(lines)

