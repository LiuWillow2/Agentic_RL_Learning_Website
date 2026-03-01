from __future__ import annotations

import csv
import io
from datetime import datetime, timezone
from pathlib import Path


def exports_dir(base_dir: Path) -> Path:
    d = base_dir / "outputs" / "exports"
    d.mkdir(parents=True, exist_ok=True)
    return d


def export_evidence_table_csv_bytes(artifact: dict) -> bytes:
    buf = io.StringIO()
    writer = csv.DictWriter(
        buf,
        fieldnames=[
            "claim",
            "evidence_snippet",
            "source_id",
            "chunk_id",
            "confidence",
            "notes",
        ],
    )
    writer.writeheader()
    for r in artifact.get("rows", []):
        writer.writerow(
            {
                "claim": r.get("claim", ""),
                "evidence_snippet": r.get("evidence_snippet", ""),
                "source_id": r.get("source_id", ""),
                "chunk_id": r.get("chunk_id", ""),
                "confidence": r.get("confidence", ""),
                "notes": r.get("notes", ""),
            }
        )
    return buf.getvalue().encode("utf-8")


def export_markdown_bytes(markdown_text: str) -> bytes:
    return (markdown_text or "").encode("utf-8")


def export_evidence_table_pdf_bytes(artifact: dict) -> bytes:
    """
    Paragraph-style PDF export (no table layout).
    Requires `fpdf2`.
    """
    try:
        from fpdf import FPDF  # type: ignore
    except Exception as e:
        raise RuntimeError(
            "PDF export requires `fpdf2`. Install it and retry."
        ) from e

    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.add_page()
    pdf.set_font("Helvetica", size=12)

    pdf.set_font("Helvetica", style="B", size=14)
    pdf.multi_cell(0, 8, "Evidence Table (Paragraph Export)")
    pdf.ln(2)

    pdf.set_font("Helvetica", size=11)
    pdf.multi_cell(0, 6, f"Question: {artifact.get('question','')}")
    pdf.multi_cell(0, 6, f"Created at: {artifact.get('created_at','')}")
    pdf.ln(2)

    rows = artifact.get("rows", [])
    for i, r in enumerate(rows, 1):
        claim = r.get("claim", "")
        ev = r.get("evidence_snippet", "")
        sid = r.get("source_id", "")
        cid = r.get("chunk_id", "")
        conf = r.get("confidence", "")
        notes = r.get("notes", "")

        pdf.set_font("Helvetica", style="B", size=12)
        pdf.multi_cell(0, 7, f"Claim {i}")
        pdf.set_font("Helvetica", size=11)
        pdf.multi_cell(0, 6, claim)
        pdf.multi_cell(0, 6, f"Citation: ({sid}, {cid})")
        pdf.multi_cell(0, 6, f"Confidence: {conf}")
        pdf.multi_cell(0, 6, f"Notes: {notes}")
        if ev:
            pdf.multi_cell(0, 6, "Evidence snippet:")
            pdf.multi_cell(0, 6, ev)
        pdf.ln(2)

    pdf.set_font("Helvetica", style="B", size=12)
    pdf.multi_cell(0, 7, "References")
    pdf.set_font("Helvetica", size=10)
    for ref in artifact.get("references", []):
        pdf.multi_cell(0, 5, ref.replace("\n", " "))

    return bytes(pdf.output(dest="S"))


def write_export_file(
    base_dir: Path,
    *,
    filename: str,
    content_bytes: bytes,
) -> Path:
    out_dir = exports_dir(base_dir)
    path = out_dir / filename
    with open(path, "wb") as f:
        f.write(content_bytes)
    return path


def default_export_basename(prefix: str) -> str:
    ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    return f"{prefix}_{ts}"

