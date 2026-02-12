import json
from pathlib import Path

import tiktoken


CHUNK_SIZE = 512
CHUNK_OVERLAP = 100
ENCODING_NAME = "cl100k_base"

SKIP_SECTIONS = {"references", "reference", "acknowledgments", "acknowledgment",
                 "acknowledgements", "acknowledgement"}


def get_tokenizer():
    return tiktoken.get_encoding(ENCODING_NAME)


def count_tokens(text: str, enc) -> int:
    return len(enc.encode(text))


def split_text_into_chunks(text: str, enc, chunk_size: int = CHUNK_SIZE,
                           overlap: int = CHUNK_OVERLAP) -> list[str]:
    tokens = enc.encode(text)
    if len(tokens) <= chunk_size:
        return [text]

    chunks = []
    start = 0
    while start < len(tokens):
        end = min(start + chunk_size, len(tokens))
        chunk_tokens = tokens[start:end]
        chunk_text = enc.decode(chunk_tokens)

        if end < len(tokens):
            last_period = max(
                chunk_text.rfind(". "),
                chunk_text.rfind("? "),
                chunk_text.rfind("! "),
                chunk_text.rfind(".\n"),
            )
            if last_period > len(chunk_text) * 0.5:
                chunk_text = chunk_text[:last_period + 1].strip()

        if chunk_text.strip():
            chunks.append(chunk_text.strip())

        start += chunk_size - overlap

    return chunks


def should_skip_section(section_name: str) -> bool:
    normalized = section_name.strip().lower()
    for skip in SKIP_SECTIONS:
        if skip in normalized:
            return True
    return False


def chunk_document(doc: dict, enc) -> list[dict]:
    source_id = doc["source_id"]
    chunks = []
    chunk_counter = 0

    for section in doc["sections"]:
        section_name = section["section"]

        if should_skip_section(section_name):
            continue

        text = section["text"]
        if not text.strip():
            continue

        text_chunks = split_text_into_chunks(text, enc)

        for chunk_text in text_chunks:
            chunk_counter += 1
            token_count = count_tokens(chunk_text, enc)
            chunk_id = f"{source_id}_chunk_{chunk_counter:03d}"

            chunks.append({
                "chunk_id": chunk_id,
                "source_id": source_id,
                "section": section_name,
                "page_start": section["page_start"],
                "page_end": section["page_end"],
                "text": chunk_text,
                "token_count": token_count,
            })

    return chunks


def main():
    base_dir = Path(__file__).resolve().parent.parent.parent
    processed_dir = base_dir / "data" / "processed"
    chunks_path = processed_dir / "chunks.jsonl"

    enc = get_tokenizer()

    json_files = sorted(processed_dir.glob("*.json"))
    if not json_files:
        print("No parsed JSON files found. Run parse.py first.")
        return

    all_chunks = []
    for json_path in json_files:
        if json_path.name == "chunks_metadata.json":
            continue
        with open(json_path, "r", encoding="utf-8") as f:
            doc = json.load(f)

        doc_chunks = chunk_document(doc, enc)
        all_chunks.extend(doc_chunks)
        print(f"[CHUNK] {doc['source_id']}: {len(doc_chunks)} chunks")

    with open(chunks_path, "w", encoding="utf-8") as f:
        for chunk in all_chunks:
            f.write(json.dumps(chunk, ensure_ascii=False) + "\n")

    total_tokens = sum(c["token_count"] for c in all_chunks)
    avg_tokens = total_tokens / len(all_chunks) if all_chunks else 0

    print(f"\nChunking complete:")
    print(f"  Total chunks:    {len(all_chunks)}")
    print(f"  Total tokens:    {total_tokens:,}")
    print(f"  Avg tokens/chunk: {avg_tokens:.0f}")
    print(f"  Chunk size:      {CHUNK_SIZE} tokens (overlap: {CHUNK_OVERLAP})")
    print(f"  Output:          {chunks_path}")


if __name__ == "__main__":
    main()
