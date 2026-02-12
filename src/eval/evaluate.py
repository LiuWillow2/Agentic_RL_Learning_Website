import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from src.rag.pipeline import RAGPipeline
from src.eval.judges import (
    ClaimExtractor,
    SupportJudge,
    RelevanceJudge,
    RefusalJudge,
    format_context_for_judge,
)


def load_queries(queries_path: str) -> list[dict]:
    with open(queries_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return data["queries"]


def load_chunk_map(chunks_path: str) -> dict[str, dict]:
    chunk_map = {}
    with open(chunks_path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                chunk = json.loads(line)
                chunk_map[chunk["chunk_id"]] = chunk
    return chunk_map


def compute_citation_validity(result: dict) -> float:
    valid = result.get("citation_valid", [])
    if not valid:
        return 1.0
    return sum(valid) / len(valid)


def compute_source_recall(result: dict, expected_sources: list[str]) -> float:
    if not expected_sources:
        return 1.0
    retrieved_sources = {
        c["source_id"] for c in result.get("retrieved_chunks", [])
    }
    hits = sum(1 for s in expected_sources if s in retrieved_sources)
    return hits / len(expected_sources)


def check_keyword_refusal(answer: str) -> bool:
    refusal_phrases = [
        "insufficient evidence", "not covered", "no evidence",
        "not found", "does not contain", "not directly addressed",
        "not explicitly", "no direct evidence", "limited evidence",
        "corpus does not", "not present in",
    ]
    answer_lower = answer.lower()
    return any(phrase in answer_lower for phrase in refusal_phrases)


def compute_groundedness_metrics(judge_support_results: list[dict]) -> dict:
    if not judge_support_results:
        return {
            "groundedness": None,
            "citation_alignment_rate": None,
            "hallucination_rate": None,
            "num_claims": 0,
        }

    claim_scores = []
    for sr in judge_support_results:
        judgments = sr.get("judgments", [])
        if judgments:
            max_score = max(j["score"] for j in judgments)
            claim_scores.append(max_score)

    if not claim_scores:
        return {
            "groundedness": None,
            "citation_alignment_rate": None,
            "hallucination_rate": None,
            "num_claims": 0,
        }

    n = len(claim_scores)
    groundedness = sum(claim_scores) / n
    aligned = sum(1 for s in claim_scores if s > 0) / n
    hallucinated = sum(1 for s in claim_scores if s == 0.0) / n

    return {
        "groundedness": round(groundedness, 3),
        "citation_alignment_rate": round(aligned, 3),
        "hallucination_rate": round(hallucinated, 3),
        "num_claims": n,
    }


def run_evaluation(
    pipeline: RAGPipeline,
    queries: list[dict],
    mode: str,
    chunk_map: dict,
    claim_extractor: ClaimExtractor,
    support_judge: SupportJudge,
    relevance_judge: RelevanceJudge,
    refusal_judge: RefusalJudge,
) -> list[dict]:
    results = []

    for i, q in enumerate(queries, 1):
        query_id = f"{q['query_id']}_{mode}"
        print(f"  [{i}/{len(queries)}] {query_id}: {q['query'][:55]}...",
              flush=True)

        try:
            t0 = time.time()
            pipeline_result = pipeline.run(
                query=q["query"],
                query_id=query_id,
                top_k=10,
                mode=mode,
            )
            pipeline_ms = int((time.time() - t0) * 1000)

            context_text = format_context_for_judge(
                pipeline_result["retrieved_chunks"], chunk_map
            )

            claim_units = claim_extractor.extract(
                pipeline_result["answer"], chunk_map
            )
            num_claims = len(claim_units)
            print(f"    -> {num_claims} claim units extracted", flush=True)

            judge_support_results = []
            for ci, cu in enumerate(claim_units):
                judgments = support_judge.judge_claim_unit(
                    question=q["query"], claim_unit=cu
                )
                judge_support_results.append({
                    "claim_text": cu["claim_text"],
                    "citation_raw": cu["citation_raw"],
                    "chunk_ids": cu["chunk_ids_resolved"],
                    "judgments": judgments,
                })

            ground_metrics = compute_groundedness_metrics(judge_support_results)

            judge_relevance = relevance_judge.judge(
                question=q["query"],
                answer=pipeline_result["answer"],
                context_text=context_text,
            )

            judge_refusal = None
            if q["type"] == "edge_case":
                judge_refusal = refusal_judge.judge(
                    question=q["query"],
                    answer=pipeline_result["answer"],
                    context_text=context_text,
                )

            cit_validity = compute_citation_validity(pipeline_result)
            src_recall = compute_source_recall(
                pipeline_result, q.get("expected_sources", [])
            )
            kw_refusal = check_keyword_refusal(pipeline_result["answer"])

            eval_entry = {
                "query_id": q["query_id"],
                "query_type": q["type"],
                "sub_question": q["sub_question"],
                "question": q["query"],
                "retrieval_mode": mode,

                "retrieved_chunks": [
                    {
                        "chunk_id": c["chunk_id"],
                        "source_id": c["source_id"],
                        "section": c.get("section", ""),
                    }
                    for c in pipeline_result["retrieved_chunks"]
                ],
                "retrieved_sources": list({
                    c["source_id"]
                    for c in pipeline_result["retrieved_chunks"]
                }),
                "expected_sources": q.get("expected_sources", []),
                "answer": pipeline_result["answer"],

                "claim_units": [
                    {
                        "claim_text": cu["claim_text"],
                        "citation_raw": cu["citation_raw"],
                        "chunk_ids": cu["chunk_ids_resolved"],
                        "chunks_resolved": [
                            cf["resolved"] for cf in cu["chunks_found"]
                        ],
                    }
                    for cu in claim_units
                ],

                "judge_support": judge_support_results,
                "judge_relevance": judge_relevance,
                "judge_refusal": judge_refusal,

                "groundedness": ground_metrics["groundedness"],
                "citation_alignment_rate": ground_metrics[
                    "citation_alignment_rate"],
                "hallucination_rate": ground_metrics["hallucination_rate"],
                "num_claims": ground_metrics["num_claims"],
                "answer_relevance": judge_relevance.get(
                    "relevance_score", None),
                "refusal_correct": (
                    (judge_refusal["should_refuse"] == judge_refusal[
                        "did_refuse"])
                    if judge_refusal and judge_refusal.get(
                        "should_refuse") is not None
                    else None
                ),

                "source_recall": round(src_recall, 3),
                "citation_validity_structural": round(cit_validity, 3),
                "keyword_refusal": kw_refusal,

                "answer_length": len(pipeline_result["answer"]),
                "latency_ms": pipeline_result["latency_ms"]["total"],
            }

            g = ground_metrics["groundedness"]
            r = judge_relevance.get("relevance_score", "?")
            print(f"    -> groundedness={g}, relevance={r}/5, "
                  f"src_recall={src_recall:.2f}", flush=True)

            results.append(eval_entry)

        except Exception as e:
            print(f"    ERROR: {e}", flush=True)
            results.append({
                "query_id": q["query_id"],
                "query_type": q["type"],
                "retrieval_mode": mode,
                "error": str(e),
            })

    return results


def compute_summary(results: list[dict], mode: str) -> dict:
    valid = [r for r in results if "error" not in r]
    if not valid:
        return {"mode": mode, "error": "no valid results"}

    def safe_avg(values):
        filtered = [v for v in values if v is not None]
        return round(sum(filtered) / len(filtered), 3) if filtered else None

    avg_groundedness = safe_avg([r["groundedness"] for r in valid])
    avg_cit_align = safe_avg([r["citation_alignment_rate"] for r in valid])
    avg_halluc = safe_avg([r["hallucination_rate"] for r in valid])
    avg_relevance = safe_avg([r["answer_relevance"] for r in valid])

    edge = [r for r in valid if r["query_type"] == "edge_case"]
    refusal_vals = [r["refusal_correct"] for r in edge
                    if r["refusal_correct"] is not None]
    refusal_accuracy = (
        round(sum(refusal_vals) / len(refusal_vals), 3)
        if refusal_vals else None
    )

    avg_src_recall = safe_avg([r["source_recall"] for r in valid])
    avg_cit_validity = safe_avg(
        [r["citation_validity_structural"] for r in valid])
    avg_latency = safe_avg([r["latency_ms"] for r in valid])

    by_type = {}
    for qtype in ["direct", "synthesis", "edge_case"]:
        typed = [r for r in valid if r["query_type"] == qtype]
        if typed:
            by_type[qtype] = {
                "count": len(typed),
                "avg_groundedness": safe_avg(
                    [r["groundedness"] for r in typed]),
                "avg_citation_alignment_rate": safe_avg(
                    [r["citation_alignment_rate"] for r in typed]),
                "avg_hallucination_rate": safe_avg(
                    [r["hallucination_rate"] for r in typed]),
                "avg_relevance": safe_avg(
                    [r["answer_relevance"] for r in typed]),
                "avg_source_recall": safe_avg(
                    [r["source_recall"] for r in typed]),
            }

    return {
        "mode": mode,
        "total_queries": len(valid),
        "avg_groundedness": avg_groundedness,
        "avg_citation_alignment_rate": avg_cit_align,
        "avg_hallucination_rate": avg_halluc,
        "avg_answer_relevance": avg_relevance,
        "refusal_accuracy": refusal_accuracy,
        "avg_source_recall": avg_src_recall,
        "avg_citation_validity_structural": avg_cit_validity,
        "avg_latency_ms": avg_latency,
        "by_query_type": by_type,
    }


def print_summary(summary: dict):
    mode = summary["mode"]
    print(f"\n--- Summary ({mode}) ---", flush=True)
    print(f"  [PRIMARY — LLM Judge]", flush=True)
    print(f"  Groundedness:            "
          f"{summary.get('avg_groundedness', 'N/A')}", flush=True)
    print(f"  Citation Alignment Rate: "
          f"{summary.get('avg_citation_alignment_rate', 'N/A')}", flush=True)
    print(f"  Hallucination Rate:      "
          f"{summary.get('avg_hallucination_rate', 'N/A')}", flush=True)
    print(f"  Answer Relevance:        "
          f"{summary.get('avg_answer_relevance', 'N/A')}/5", flush=True)
    if summary.get("refusal_accuracy") is not None:
        print(f"  Refusal Accuracy:        "
              f"{summary['refusal_accuracy']}", flush=True)
    print(f"  [AUXILIARY — Programmatic]", flush=True)
    print(f"  Source Recall:            "
          f"{summary.get('avg_source_recall', 'N/A')}", flush=True)
    print(f"  Citation Validity (struct):"
          f" {summary.get('avg_citation_validity_structural', 'N/A')}",
          flush=True)
    print(f"  Avg Latency:             "
          f"{summary.get('avg_latency_ms', 'N/A')}ms", flush=True)


def print_comparison(all_summaries: dict, comparison: dict):
    print(f"\n{'='*72}", flush=True)
    print("COMPARISON: vector (baseline) vs hybrid (enhanced)", flush=True)
    print(f"{'='*72}", flush=True)

    metrics = [
        ("avg_groundedness", "Groundedness (primary)"),
        ("avg_citation_alignment_rate", "Citation Alignment Rate"),
        ("avg_hallucination_rate", "Hallucination Rate"),
        ("avg_answer_relevance", "Answer Relevance (/5)"),
        ("refusal_accuracy", "Refusal Accuracy"),
        ("avg_source_recall", "Source Recall (aux)"),
        ("avg_citation_validity_structural", "Citation Validity (aux)"),
    ]

    print(f"{'Metric':<32} {'Vector':>10} {'Hybrid':>10} {'Change':>10}",
          flush=True)
    print("-" * 64, flush=True)

    for key, label in metrics:
        v_val = all_summaries.get("vector", {}).get(key, None)
        h_val = all_summaries.get("hybrid", {}).get(key, None)
        change = comparison.get("improvement", {}).get(key, "")
        v_str = f"{v_val}" if v_val is not None else "N/A"
        h_str = f"{h_val}" if h_val is not None else "N/A"
        print(f"{label:<32} {v_str:>10} {h_str:>10} {change:>10}",
              flush=True)


def main():
    base_dir = Path(__file__).resolve().parent.parent.parent
    queries_path = base_dir / "src" / "eval" / "queries.json"
    chunks_path = base_dir / "data" / "processed" / "chunks.jsonl"
    output_dir = base_dir / "outputs"
    output_dir.mkdir(parents=True, exist_ok=True)

    queries = load_queries(str(queries_path))
    print(f"Loaded {len(queries)} evaluation queries", flush=True)

    chunk_map = load_chunk_map(str(chunks_path))
    print(f"Loaded {len(chunk_map)} chunks into chunk_map", flush=True)

    pipeline = RAGPipeline(base_dir)

    claim_extractor = ClaimExtractor()
    support_judge = SupportJudge()
    relevance_judge = RelevanceJudge()
    refusal_judge = RefusalJudge()
    print("All judges initialized.\n", flush=True)

    all_results = {}
    all_summaries = {}

    for mode in ["vector", "hybrid"]:
        print(f"\n{'='*60}", flush=True)
        print(f"Running evaluation: mode={mode}", flush=True)
        print(f"{'='*60}", flush=True)

        results = run_evaluation(
            pipeline=pipeline,
            queries=queries,
            mode=mode,
            chunk_map=chunk_map,
            claim_extractor=claim_extractor,
            support_judge=support_judge,
            relevance_judge=relevance_judge,
            refusal_judge=refusal_judge,
        )

        summary = compute_summary(results, mode)
        all_results[mode] = results
        all_summaries[mode] = summary

        print_summary(summary)

    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")

    for mode, results in all_results.items():
        out_path = output_dir / f"eval_results_{mode}_{timestamp}.json"
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2, ensure_ascii=False)
        print(f"\nSaved {mode} results to {out_path}", flush=True)

    comparison = {
        "timestamp": timestamp,
        "evaluation_version": "v2.0-llm-judge",
        "judge_model": "gpt-4o-mini",
        "summaries": all_summaries,
        "improvement": {},
    }

    if "vector" in all_summaries and "hybrid" in all_summaries:
        v = all_summaries["vector"]
        h = all_summaries["hybrid"]
        for metric in [
            "avg_groundedness", "avg_citation_alignment_rate",
            "avg_answer_relevance", "avg_source_recall",
        ]:
            v_val = v.get(metric)
            h_val = h.get(metric)
            if v_val and h_val and v_val > 0:
                improvement = ((h_val - v_val) / v_val) * 100
                comparison["improvement"][metric] = f"{improvement:+.1f}%"

        v_h = v.get("avg_hallucination_rate")
        h_h = h.get("avg_hallucination_rate")
        if v_h is not None and h_h is not None and v_h > 0:
            change = ((h_h - v_h) / v_h) * 100
            comparison["improvement"]["avg_hallucination_rate"] = (
                f"{change:+.1f}%"
            )

    summary_path = output_dir / f"eval_summary_{timestamp}.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(comparison, f, indent=2, ensure_ascii=False)
    print(f"\nSaved comparison summary to {summary_path}", flush=True)

    print_comparison(all_summaries, comparison)

    print(f"\nEvaluation complete. All results saved to {output_dir}/",
          flush=True)


if __name__ == "__main__":
    main()
