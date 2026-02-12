import json
import os
import re
import csv
from pathlib import Path
from collections import Counter

import fitz


SECTION_PATTERNS = [
    r"^(?:\d+\.?\s+)?(abstract)$",
    r"^(?:\d+\.?\s+)?(introduction)$",
    r"^(?:\d+\.?\s+)?(related\s+work)$",
    r"^(?:\d+\.?\s+)?(background)$",
    r"^(?:\d+\.?\s+)?(preliminaries?)$",
    r"^(?:\d+\.?\s+)?(method(?:ology|s)?)$",
    r"^(?:\d+\.?\s+)?(approach)$",
    r"^(?:\d+\.?\s+)?((?:proposed\s+)?(?:framework|model|system|algorithm))$",
    r"^(?:\d+\.?\s+)?(experiment(?:s|al\s+(?:setup|results))?)$",
    r"^(?:\d+\.?\s+)?(evaluation)$",
    r"^(?:\d+\.?\s+)?(results?)$",
    r"^(?:\d+\.?\s+)?(analysis)$",
    r"^(?:\d+\.?\s+)?(discussion)$",
    r"^(?:\d+\.?\s+)?(limitation(?:s)?)$",
    r"^(?:\d+\.?\s+)?(conclusion(?:s)?)$",
    r"^(?:\d+\.?\s+)?(future\s+work)$",
    r"^(?:\d+\.?\s+)?(references?)$",
    r"^(?:\d+\.?\s+)?(appendi(?:x|ces))$",
    r"^(?:\d+\.?\s+)?(acknowledgment(?:s)?)$",
    r"^\d+(?:\.\d+)?\s+[A-Z][a-zA-Z\s\-:]+$",
]


def is_section_heading(text: str) -> bool:
    text = text.strip()
    if not text or len(text) > 120:
        return False
    for pattern in SECTION_PATTERNS:
        if re.match(pattern, text, re.IGNORECASE):
            return True
    return False


def extract_text_by_page(pdf_path: str) -> list[dict]:
    doc = fitz.open(pdf_path)
    pages = []
    for page_num in range(len(doc)):
        page = doc[page_num]
        text = page.get_text("text")
        if text.strip():
            pages.append({
                "page": page_num + 1,
                "text": text.strip()
            })
    doc.close()
    return pages


def detect_sections_from_pages(pages: list[dict]) -> list[dict]:
    sections = []
    current_section = "Untitled"
    current_lines = []
    current_page_start = 1

    for page_data in pages:
        page_num = page_data["page"]
        lines = page_data["text"].split("\n")

        for line in lines:
            stripped = line.strip()
            if not stripped:
                continue

            if is_section_heading(stripped):
                if current_lines:
                    section_text = "\n".join(current_lines)
                    if section_text.strip():
                        sections.append({
                            "section": current_section,
                            "text": section_text.strip(),
                            "page_start": current_page_start,
                            "page_end": page_num,
                        })
                current_section = stripped
                current_lines = []
                current_page_start = page_num
            else:
                current_lines.append(stripped)

    if current_lines:
        section_text = "\n".join(current_lines)
        if section_text.strip():
            sections.append({
                "section": current_section,
                "text": section_text.strip(),
                "page_start": current_page_start,
                "page_end": pages[-1]["page"] if pages else 1,
            })

    return sections


def parse_single_pdf(pdf_path: str, source_id: str) -> dict:
    pages = extract_text_by_page(pdf_path)
    sections = detect_sections_from_pages(pages)

    if len(sections) <= 1:
        full_text = "\n\n".join(p["text"] for p in pages)
        sections = [{
            "section": "Full Document",
            "text": full_text,
            "page_start": 1,
            "page_end": pages[-1]["page"] if pages else 1,
        }]

    total_chars = sum(len(s["text"]) for s in sections)

    return {
        "source_id": source_id,
        "num_pages": len(pages),
        "num_sections": len(sections),
        "total_chars": total_chars,
        "sections": sections,
    }


def load_manifest(manifest_path: str) -> list[dict]:
    sources = []
    with open(manifest_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            sources.append(row)
    return sources


def main():
    base_dir = Path(__file__).resolve().parent.parent.parent
    raw_dir = base_dir / "data" / "raw"
    processed_dir = base_dir / "data" / "processed"
    manifest_path = base_dir / "data" / "data_manifest.csv"

    processed_dir.mkdir(parents=True, exist_ok=True)

    sources = load_manifest(str(manifest_path))
    print(f"Loaded {len(sources)} sources from manifest")

    for source in sources:
        source_id = source["source_id"]
        pdf_path = base_dir / source["raw_path"]

        if not pdf_path.exists():
            print(f"[SKIP] {source_id}: PDF not found at {pdf_path}")
            continue

        print(f"[PARSE] {source_id} ...", end=" ")
        try:
            doc = parse_single_pdf(str(pdf_path), source_id)
            out_path = processed_dir / f"{source_id}.json"
            with open(out_path, "w", encoding="utf-8") as f:
                json.dump(doc, f, indent=2, ensure_ascii=False)
            print(f"OK ({doc['num_pages']} pages, {doc['num_sections']} sections, {doc['total_chars']:,} chars)")
        except Exception as e:
            print(f"FAIL ({e})")

    print("\nParsing complete. Processed files in:", processed_dir)


if __name__ == "__main__":
    main()
