import json
import pickle
import re
from pathlib import Path

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer
from rank_bm25 import BM25Okapi
from tqdm import tqdm


EMBED_MODEL_NAME = "all-MiniLM-L6-v2"
EMBED_DIM = 384
BATCH_SIZE = 64


def tokenize_for_bm25(text: str) -> list[str]:
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s\-]", " ", text)
    return [t for t in text.split() if len(t) > 1]


def load_chunks(chunks_path: str) -> list[dict]:
    chunks = []
    with open(chunks_path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                chunks.append(json.loads(line))
    return chunks


def build_faiss_index(chunks: list[dict], model: SentenceTransformer) -> tuple:
    print(f"Encoding {len(chunks)} chunks with {EMBED_MODEL_NAME}...")
    texts = [c["text"] for c in chunks]

    embeddings = model.encode(
        texts,
        batch_size=BATCH_SIZE,
        show_progress_bar=True,
        normalize_embeddings=True,
    )
    embeddings = np.array(embeddings, dtype=np.float32)

    index = faiss.IndexFlatIP(EMBED_DIM)
    index.add(embeddings)

    print(f"FAISS index built: {index.ntotal} vectors, dim={EMBED_DIM}")
    return index, embeddings


def build_bm25_index(chunks: list[dict]) -> BM25Okapi:
    print("Building BM25 index...")
    tokenized = [tokenize_for_bm25(c["text"]) for c in chunks]
    bm25 = BM25Okapi(tokenized)
    print(f"BM25 index built: {len(tokenized)} documents")
    return bm25


def main():
    base_dir = Path(__file__).resolve().parent.parent.parent
    chunks_path = base_dir / "data" / "processed" / "chunks.jsonl"
    index_dir = base_dir / "data" / "index"
    index_dir.mkdir(parents=True, exist_ok=True)

    if not chunks_path.exists():
        print("No chunks.jsonl found. Run chunk.py first.")
        return

    chunks = load_chunks(str(chunks_path))
    print(f"Loaded {len(chunks)} chunks")

    model = SentenceTransformer(EMBED_MODEL_NAME)
    faiss_index, embeddings = build_faiss_index(chunks, model)

    faiss.write_index(faiss_index, str(index_dir / "faiss.index"))
    print(f"Saved FAISS index to {index_dir / 'faiss.index'}")

    bm25 = build_bm25_index(chunks)

    with open(index_dir / "bm25.pkl", "wb") as f:
        pickle.dump(bm25, f)
    print(f"Saved BM25 index to {index_dir / 'bm25.pkl'}")

    chunk_ids = [c["chunk_id"] for c in chunks]
    with open(index_dir / "chunk_ids.json", "w") as f:
        json.dump(chunk_ids, f)
    print(f"Saved chunk ID mapping ({len(chunk_ids)} entries)")

    print("\nIndexing complete.")


if __name__ == "__main__":
    main()
