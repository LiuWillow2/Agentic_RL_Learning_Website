import json
import pickle
import re
from pathlib import Path

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer
from rank_bm25 import BM25Okapi


EMBED_MODEL_NAME = "all-MiniLM-L6-v2"
RRF_K = 60


def tokenize_for_bm25(text: str) -> list[str]:
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s\-]", " ", text)
    return [t for t in text.split() if len(t) > 1]


class Retriever:

    def __init__(self, base_dir: Path = None):
        if base_dir is None:
            base_dir = Path(__file__).resolve().parent.parent.parent

        index_dir = base_dir / "data" / "index"
        chunks_path = base_dir / "data" / "processed" / "chunks.jsonl"

        self.chunks = []
        with open(chunks_path, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    self.chunks.append(json.loads(line))

        self.chunk_map = {c["chunk_id"]: c for c in self.chunks}

        with open(index_dir / "chunk_ids.json", "r") as f:
            self.chunk_ids = json.load(f)

        self.faiss_index = faiss.read_index(str(index_dir / "faiss.index"))

        with open(index_dir / "bm25.pkl", "rb") as f:
            self.bm25: BM25Okapi = pickle.load(f)

        self.embed_model = SentenceTransformer(EMBED_MODEL_NAME)

    def _search_vector(self, query: str, top_k: int) -> list[tuple[str, float]]:
        query_emb = self.embed_model.encode(
            [query], normalize_embeddings=True
        ).astype(np.float32)

        scores, indices = self.faiss_index.search(query_emb, top_k)

        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx < 0 or idx >= len(self.chunk_ids):
                continue
            chunk_id = self.chunk_ids[idx]
            results.append((chunk_id, float(score)))
        return results

    def _search_bm25(self, query: str, top_k: int) -> list[tuple[str, float]]:
        query_tokens = tokenize_for_bm25(query)
        scores = self.bm25.get_scores(query_tokens)

        top_indices = np.argsort(scores)[::-1][:top_k]

        results = []
        for idx in top_indices:
            if scores[idx] <= 0:
                continue
            chunk_id = self.chunk_ids[idx]
            results.append((chunk_id, float(scores[idx])))
        return results

    def _reciprocal_rank_fusion(
        self,
        vector_results: list[tuple[str, float]],
        bm25_results: list[tuple[str, float]],
        k: int = RRF_K,
    ) -> list[tuple[str, float]]:
        rrf_scores = {}

        for rank, (chunk_id, _) in enumerate(vector_results, start=1):
            rrf_scores[chunk_id] = rrf_scores.get(chunk_id, 0) + 1.0 / (k + rank)

        for rank, (chunk_id, _) in enumerate(bm25_results, start=1):
            rrf_scores[chunk_id] = rrf_scores.get(chunk_id, 0) + 1.0 / (k + rank)

        sorted_results = sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True)
        return sorted_results

    def search(
        self,
        query: str,
        top_k: int = 10,
        mode: str = "hybrid",
    ) -> list[dict]:
        fetch_k = top_k * 3

        if mode == "vector":
            scored = self._search_vector(query, top_k)
        elif mode == "bm25":
            scored = self._search_bm25(query, top_k)
        elif mode == "hybrid":
            vector_results = self._search_vector(query, fetch_k)
            bm25_results = self._search_bm25(query, fetch_k)
            scored = self._reciprocal_rank_fusion(vector_results, bm25_results)
        else:
            raise ValueError(f"Unknown mode: {mode}. Use 'vector', 'bm25', or 'hybrid'.")

        results = []
        for rank, (chunk_id, score) in enumerate(scored[:top_k], start=1):
            chunk = self.chunk_map.get(chunk_id)
            if chunk is None:
                continue
            result = dict(chunk)
            result["retrieval_score"] = round(score, 6)
            result["retrieval_rank"] = rank
            results.append(result)

        return results
