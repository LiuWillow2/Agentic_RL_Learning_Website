from __future__ import annotations

from dataclasses import dataclass

from src.eval.judges import ClaimExtractor, SupportJudge


@dataclass(frozen=True)
class EvidenceStrength:
    groundedness: float | None
    hallucination_rate: float | None
    citation_alignment_rate: float | None
    num_claims: int
    truncated: bool
    per_claim: list[dict]


def _compute_groundedness_metrics(judge_support_results: list[dict]) -> dict:
    if not judge_support_results:
        return {
            "groundedness": None,
            "citation_alignment_rate": None,
            "hallucination_rate": None,
            "num_claims": 0,
        }

    claim_scores: list[float] = []
    for sr in judge_support_results:
        judgments = sr.get("judgments", [])
        if judgments:
            try:
                max_score = max(float(j.get("score", 0.0)) for j in judgments)
            except Exception:
                max_score = 0.0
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


def assess_evidence_strength(
    *,
    question: str,
    answer: str,
    chunk_map: dict[str, dict],
    max_claims: int = 12,
    api_key: str | None = None,
) -> EvidenceStrength:
    """
    Judge-based evidence strength summary.
    Potentially slow/costly: calls LLM judge per claim.
    Never raises: errors become low scores with rationale.
    """
    claim_extractor = ClaimExtractor()
    support_judge = SupportJudge(api_key=api_key)

    claim_units = claim_extractor.extract(answer, chunk_map)
    truncated = False
    if max_claims and len(claim_units) > max_claims:
        claim_units = claim_units[:max_claims]
        truncated = True

    judge_support_results: list[dict] = []
    for cu in claim_units:
        judgments = support_judge.judge_claim_unit(question=question, claim_unit=cu)
        judge_support_results.append(
            {
                "claim_text": cu.get("claim_text", ""),
                "citation_raw": cu.get("citation_raw", ""),
                "chunk_ids": cu.get("chunk_ids_resolved", []),
                "judgments": judgments,
            }
        )

    metrics = _compute_groundedness_metrics(judge_support_results)
    return EvidenceStrength(
        groundedness=metrics["groundedness"],
        hallucination_rate=metrics["hallucination_rate"],
        citation_alignment_rate=metrics["citation_alignment_rate"],
        num_claims=metrics["num_claims"],
        truncated=truncated,
        per_claim=judge_support_results,
    )


def evidence_strength_label(
    strength: EvidenceStrength,
    *,
    groundedness_low: float = 0.5,
    hallucination_high: float = 0.3,
) -> tuple[str, str]:
    """
    Returns (label, reason).
    """
    g = strength.groundedness
    h = strength.hallucination_rate

    if g is None or h is None:
        return ("Unknown", "Judge produced no usable claim scores.")
    if g < groundedness_low or h > hallucination_high:
        return (
            "Low",
            f"groundedness={g} (<{groundedness_low}) or hallucination_rate={h} (>{hallucination_high})",
        )
    return ("OK", f"groundedness={g}, hallucination_rate={h}")


def suggested_next_steps(query: str) -> list[str]:
    q = (query or "").strip()
    if not q:
        return [
            "Rewrite the query with 1–2 specific technical terms from the corpus.",
            "Increase Top‑K to retrieve more evidence.",
        ]
    return [
        f"Add 1–2 specific keywords/algorithm names to the query: “{q} … <keyword>”.",
        "Increase Top‑K (e.g., 15–20) and rerun.",
        "Switch retrieval mode to `hybrid` (BM25+vector) if not already.",
        "If still weak, add new sources on the missing subtopic and rebuild the index.",
    ]

