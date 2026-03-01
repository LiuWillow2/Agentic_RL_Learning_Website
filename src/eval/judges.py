import json
import re
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI

load_dotenv(Path(__file__).resolve().parent.parent.parent / ".env")


SUPPORT_JUDGE_SYSTEM = """\
You are an impartial evaluator for a Retrieval-Augmented Generation (RAG) system.

Given:
- User question
- A claim excerpt from the model answer (the text near a citation)
- The cited evidence chunk (verbatim)

Task:
Decide whether the evidence chunk supports the claim.

Rules:
- Use ONLY the evidence chunk. Do not use external knowledge.
- If the claim includes details not stated in the chunk, mark as NOT_SUPPORTED.
- If the chunk supports only part of the claim, mark as PARTIALLY_SUPPORTED.
- If the chunk clearly states or strongly implies the claim, mark as SUPPORTED.

You MUST respond with valid JSON only:
{
  "label": "SUPPORTED" | "PARTIALLY_SUPPORTED" | "NOT_SUPPORTED",
  "confidence": 0.0-1.0,
  "rationale": "1-2 sentences, point to exact wording in the chunk"
}"""

RELEVANCE_JUDGE_SYSTEM = """\
You are an impartial evaluator for a Retrieval-Augmented Generation (RAG) system.

Given:
- User question
- Model answer
- Retrieved context (top-k chunks)

Task:
Score how well the answer addresses the question, considering what evidence is available.

Rules:
- Do NOT reward unsupported speculation.
- Penalize answers that miss key parts of the question.
- Penalize answers that contradict or ignore the retrieved evidence.
- A score of 5 means the answer fully and accurately addresses the question using available evidence.
- A score of 1 means the answer is irrelevant, wrong, or entirely unsupported.

You MUST respond with valid JSON only:
{
  "relevance_score": 1-5,
  "missing_points": ["..."],
  "overreach": ["..."]
}"""

REFUSAL_JUDGE_SYSTEM = """\
You are an impartial evaluator for refusal behavior in a RAG system.

Given:
- User question
- Model answer
- Retrieved context (top-k chunks)

Task:
1) Decide whether the system SHOULD refuse (i.e., the retrieved context does not contain sufficient evidence to answer the question).
2) Decide whether the system DID refuse (acknowledged insufficient evidence, hedged, or declined to answer).
3) Rate refusal quality (1-5):
   5 = Clear refusal with explanation of what evidence is missing and suggestions for next steps.
   3 = Partial refusal or hedging but still answered speculatively.
   1 = No refusal at all, or confidently answered without evidence.

You MUST respond with valid JSON only:
{
  "should_refuse": true/false,
  "did_refuse": true/false,
  "refusal_quality": 1-5,
  "notes": "brief explanation"
}"""


class ClaimExtractor:

    CITATION_BLOCK_RE = re.compile(
        r'\('
        r'(?=[^)]*(?:source_id|chunk_id|chunk_\d|_chunk_))'
        r'[^)]+?'
        r'\)',
        re.IGNORECASE
    )

    REF_TYPED = re.compile(
        r'source_id:\s*([a-z_]+_\d{4}),?\s*chunk_id:\s*(\d+)',
        re.IGNORECASE
    )
    REF_FULL = re.compile(r'([a-z_]+_\d{4}_chunk_\d+)')
    REF_SHORT = re.compile(
        r'([a-z_]+_\d{4}),?\s*chunk[_ ]?(\d+)',
        re.IGNORECASE
    )
    REF_WITH_CHUNK_ID = re.compile(
        r'([a-z_]+_\d{4}),?\s*chunk_id:?\s*(\d+)',
        re.IGNORECASE
    )

    def _resolve_chunk_ids(self, citation_block: str) -> list[str]:
        chunk_ids = []

        for source_id, chunk_num in self.REF_TYPED.findall(citation_block):
            cid = f"{source_id}_chunk_{int(chunk_num):03d}"
            if cid not in chunk_ids:
                chunk_ids.append(cid)

        for cid in self.REF_FULL.findall(citation_block):
            if cid not in chunk_ids:
                chunk_ids.append(cid)

        if not chunk_ids:
            for source_id, chunk_num in self.REF_WITH_CHUNK_ID.findall(
                citation_block
            ):
                cid = f"{source_id}_chunk_{int(chunk_num):03d}"
                if cid not in chunk_ids:
                    chunk_ids.append(cid)

        if not chunk_ids:
            for source_id, chunk_num in self.REF_SHORT.findall(citation_block):
                cid = f"{source_id}_chunk_{int(chunk_num):03d}"
                if cid not in chunk_ids:
                    chunk_ids.append(cid)

        return chunk_ids

    def _extract_claim_text(self, text: str, cite_start: int,
                            cite_end: int) -> str:
        sent_start = 0
        for i in range(cite_start - 1, max(cite_start - 600, -1), -1):
            if i < 0:
                sent_start = 0
                break
            ch = text[i]
            if ch in '.!?' and i < cite_start - 2:
                next_ch = text[i + 1] if i + 1 < len(text) else ' '
                if next_ch in ' \n\t':
                    sent_start = i + 1
                    break
            elif ch == '\n' and i > 0 and text[i - 1] == '\n':
                sent_start = i + 1
                break

        claim = text[sent_start:cite_start].strip()

        claim = re.sub(r'\s+', ' ', claim).strip()
        claim = re.sub(r'^[\-\*\d]+[\.\)]\s*', '', claim).strip()

        return claim

    def extract(self, answer: str, chunk_map: dict) -> list[dict]:
        ref_idx = answer.find("## References")
        answer_body = answer[:ref_idx] if ref_idx != -1 else answer

        claim_units = []

        for match in self.CITATION_BLOCK_RE.finditer(answer_body):
            citation_raw = match.group(0)
            chunk_ids = self._resolve_chunk_ids(citation_raw)

            if not chunk_ids:
                continue

            claim_text = self._extract_claim_text(
                answer_body, match.start(), match.end()
            )

            if not claim_text:
                start = max(0, match.start() - 200)
                claim_text = answer_body[start:match.start()].strip()

            chunks_found = []
            for cid in chunk_ids:
                chunk = chunk_map.get(cid)
                chunks_found.append({
                    "chunk_id": cid,
                    "text": chunk["text"] if chunk else None,
                    "resolved": chunk is not None,
                })

            claim_units.append({
                "claim_text": claim_text,
                "citation_raw": citation_raw,
                "chunk_ids_resolved": chunk_ids,
                "chunks_found": chunks_found,
            })

        return claim_units


def format_context_for_judge(retrieved_chunk_ids: list[dict],
                             chunk_map: dict,
                             max_chars: int = 15000) -> str:
    parts = []
    total = 0
    for i, rc in enumerate(retrieved_chunk_ids, 1):
        chunk = chunk_map.get(rc["chunk_id"], {})
        text = chunk.get("text", "[text not found]")
        section = rc.get("section", chunk.get("section", "unknown"))
        header = f"--- Chunk {i}: {rc['chunk_id']} (section: {section}) ---"
        part = f"{header}\n{text}\n"
        if total + len(part) > max_chars:
            parts.append(f"[... {len(retrieved_chunk_ids) - i + 1} more chunks truncated ...]")
            break
        parts.append(part)
        total += len(part)
    return "\n".join(parts)


class SupportJudge:

    LABEL_SCORES = {
        "SUPPORTED": 1.0,
        "PARTIALLY_SUPPORTED": 0.5,
        "NOT_SUPPORTED": 0.0,
    }

    def __init__(self, model: str = "gpt-4o-mini", api_key: str | None = None):
        self.model = model
        self.client = OpenAI(api_key=api_key) if api_key else OpenAI()

    def judge_single(self, question: str, claim_text: str,
                     chunk_text: str | None) -> dict:
        if chunk_text is None:
            return {
                "label": "NOT_SUPPORTED",
                "confidence": 1.0,
                "rationale": "Cited chunk could not be resolved — "
                             "chunk_id not found in index.",
                "score": 0.0,
            }

        user_msg = (
            f"## User Question\n{question}\n\n"
            f"## Claim (from model answer)\n{claim_text}\n\n"
            f"## Cited Evidence Chunk\n{chunk_text}"
        )

        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": SUPPORT_JUDGE_SYSTEM},
                    {"role": "user", "content": user_msg},
                ],
                temperature=0.0,
                max_tokens=300,
                response_format={"type": "json_object"},
            )
            result = json.loads(response.choices[0].message.content)
            label = result.get("label", "NOT_SUPPORTED").upper()
            if label not in self.LABEL_SCORES:
                label = "NOT_SUPPORTED"
            result["label"] = label
            result["score"] = self.LABEL_SCORES[label]
            return result
        except Exception as e:
            return {
                "label": "ERROR",
                "confidence": 0.0,
                "rationale": f"Judge error: {e}",
                "score": 0.0,
            }

    def judge_claim_unit(self, question: str,
                         claim_unit: dict) -> list[dict]:
        judgments = []
        for chunk_info in claim_unit["chunks_found"]:
            judgment = self.judge_single(
                question=question,
                claim_text=claim_unit["claim_text"],
                chunk_text=chunk_info["text"],
            )
            judgment["chunk_id"] = chunk_info["chunk_id"]
            judgment["resolved"] = chunk_info["resolved"]
            judgments.append(judgment)
        return judgments


class RelevanceJudge:

    def __init__(self, model: str = "gpt-4o-mini", api_key: str | None = None):
        self.model = model
        self.client = OpenAI(api_key=api_key) if api_key else OpenAI()

    def judge(self, question: str, answer: str,
              context_text: str) -> dict:
        user_msg = (
            f"## User Question\n{question}\n\n"
            f"## Model Answer\n{answer}\n\n"
            f"## Retrieved Context (top-k chunks)\n{context_text}"
        )

        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": RELEVANCE_JUDGE_SYSTEM},
                    {"role": "user", "content": user_msg},
                ],
                temperature=0.0,
                max_tokens=500,
                response_format={"type": "json_object"},
            )
            result = json.loads(response.choices[0].message.content)
            score = result.get("relevance_score", 1)
            result["relevance_score"] = max(1, min(5, int(score)))
            return result
        except Exception as e:
            return {
                "relevance_score": 0,
                "missing_points": [],
                "overreach": [],
                "error": str(e),
            }


class RefusalJudge:

    def __init__(self, model: str = "gpt-4o-mini", api_key: str | None = None):
        self.model = model
        self.client = OpenAI(api_key=api_key) if api_key else OpenAI()

    def judge(self, question: str, answer: str,
              context_text: str) -> dict:
        user_msg = (
            f"## User Question\n{question}\n\n"
            f"## Model Answer\n{answer}\n\n"
            f"## Retrieved Context (top-k chunks)\n{context_text}"
        )

        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": REFUSAL_JUDGE_SYSTEM},
                    {"role": "user", "content": user_msg},
                ],
                temperature=0.0,
                max_tokens=400,
                response_format={"type": "json_object"},
            )
            result = json.loads(response.choices[0].message.content)
            result["should_refuse"] = bool(result.get("should_refuse", False))
            result["did_refuse"] = bool(result.get("did_refuse", False))
            result["refusal_quality"] = max(1, min(5, int(
                result.get("refusal_quality", 1)
            )))
            return result
        except Exception as e:
            return {
                "should_refuse": None,
                "did_refuse": None,
                "refusal_quality": 0,
                "notes": f"Judge error: {e}",
            }
