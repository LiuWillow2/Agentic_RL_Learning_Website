import argparse
import json
import time
from datetime import datetime, timezone
from pathlib import Path

from src.rag.retrieve import Retriever
from src.rag.generate import Generator


class RAGPipeline:

    def __init__(self, base_dir: Path = None, api_key: str | None = None):
        if base_dir is None:
            base_dir = Path(__file__).resolve().parent.parent.parent
        self.base_dir = base_dir
        self.logs_dir = base_dir / "logs"
        self.logs_dir.mkdir(parents=True, exist_ok=True)

        print("Loading retriever...")
        self.retriever = Retriever(base_dir)
        print("Loading generator...")
        self.generator = Generator(base_dir=base_dir, api_key=api_key)
        print("Pipeline ready.\n")

    def run(
        self,
        query: str,
        query_id: str = None,
        top_k: int = 10,
        mode: str = "hybrid",
    ) -> dict:
        if query_id is None:
            query_id = f"q_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}"

        timestamp = datetime.now(timezone.utc).isoformat()

        t0 = time.time()
        retrieved_chunks = self.retriever.search(query, top_k=top_k, mode=mode)
        retrieval_ms = int((time.time() - t0) * 1000)

        t0 = time.time()
        gen_result = self.generator.generate(query, retrieved_chunks)
        generation_ms = int((time.time() - t0) * 1000)

        retrieved_chunk_ids = {c["chunk_id"] for c in retrieved_chunks}
        cited_chunks = self._extract_cited_chunks(gen_result["answer"])
        citation_valid = [cid in retrieved_chunk_ids for cid in cited_chunks]

        log_entry = {
            "query_id": query_id,
            "timestamp": timestamp,
            "query": query,
            "retrieval_mode": mode,
            "top_k": top_k,
            "prompt_version": gen_result["prompt_version"],
            "model": gen_result["model"],
            "retrieved_chunks": [
                {
                    "chunk_id": c["chunk_id"],
                    "source_id": c["source_id"],
                    "section": c["section"],
                    "retrieval_score": c["retrieval_score"],
                    "retrieval_rank": c["retrieval_rank"],
                }
                for c in retrieved_chunks
            ],
            "answer": gen_result["answer"],
            "cited_chunks": cited_chunks,
            "citation_valid": citation_valid,
            "all_citations_valid": all(citation_valid) if citation_valid else True,
            "usage": gen_result["usage"],
            "latency_ms": {
                "retrieval": retrieval_ms,
                "generation": generation_ms,
                "total": retrieval_ms + generation_ms,
            },
        }

        self._save_log(log_entry)

        return log_entry

    def _extract_cited_chunks(self, answer: str) -> list[str]:
        import re
        chunk_ids = []

        p1 = r"([a-z_]+_\d{4}_chunk_\d+)"
        for m in re.findall(p1, answer):
            if m not in chunk_ids:
                chunk_ids.append(m)

        p2 = r"source_id:\s*([a-z_]+_\d{4}),?\s*chunk_id:\s*(\d+)"
        for source_id, chunk_num in re.findall(p2, answer):
            reconstructed = f"{source_id}_chunk_{int(chunk_num):03d}"
            if reconstructed not in chunk_ids:
                chunk_ids.append(reconstructed)

        p3 = r"\(([a-z_]+_\d{4}),?\s*(?:chunk[_ ]?)(\d+)\)"
        for source_id, chunk_num in re.findall(p3, answer, re.IGNORECASE):
            reconstructed = f"{source_id}_chunk_{int(chunk_num):03d}"
            if reconstructed not in chunk_ids:
                chunk_ids.append(reconstructed)

        return chunk_ids

    def _save_log(self, log_entry: dict):
        log_file = self.logs_dir / "run_logs.jsonl"
        with open(log_file, "a", encoding="utf-8") as f:
            f.write(json.dumps(log_entry, ensure_ascii=False) + "\n")


def print_result(result: dict):
    print("=" * 70)
    print(f"Query: {result['query']}")
    print(f"Mode:  {result['retrieval_mode']} | Top-K: {result['top_k']}")
    print(f"Time:  {result['latency_ms']['total']}ms "
          f"(retrieval: {result['latency_ms']['retrieval']}ms, "
          f"generation: {result['latency_ms']['generation']}ms)")
    print("-" * 70)

    print("\n Retrieved chunks:")
    for c in result["retrieved_chunks"]:
        print(f"  [{c['retrieval_rank']}] {c['chunk_id']} "
              f"(section: {c['section']}, score: {c['retrieval_score']:.4f})")

    print(f"\n Answer:\n")
    print(result["answer"])

    print("\n" + "-" * 70)
    cited = result["cited_chunks"]
    valid = result["citation_valid"]
    if cited:
        print(f"Citations: {len(cited)} cited, "
              f"{sum(valid)}/{len(valid)} valid (resolve to retrieved chunks)")
    else:
        print("Citations: none extracted")
    print(f"Log saved to: logs/run_logs.jsonl")
    print("=" * 70)


def main():
    parser = argparse.ArgumentParser(description="RAG Pipeline — query → retrieve → generate → log")
    parser.add_argument("--query", "-q", required=True, help="The question to answer")
    parser.add_argument("--mode", "-m", default="hybrid",
                        choices=["vector", "bm25", "hybrid"],
                        help="Retrieval mode (default: hybrid)")
    parser.add_argument("--top-k", "-k", type=int, default=10,
                        help="Number of chunks to retrieve (default: 10)")
    parser.add_argument("--query-id", default=None,
                        help="Optional query ID for logging")
    args = parser.parse_args()

    pipeline = RAGPipeline()
    result = pipeline.run(
        query=args.query,
        query_id=args.query_id,
        top_k=args.top_k,
        mode=args.mode,
    )
    print_result(result)


if __name__ == "__main__":
    main()
