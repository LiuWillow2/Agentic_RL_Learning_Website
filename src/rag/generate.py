import csv
import os
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI

load_dotenv(Path(__file__).resolve().parent.parent.parent / ".env")

SYSTEM_PROMPT = """You are a research assistant answering questions about Agentic Reinforcement Learning for LLM Agents. You have access to a curated academic corpus.

RULES — follow these strictly:
1. Answer ONLY based on the provided evidence chunks below. Do not use prior knowledge.
2. Every factual claim MUST include an inline citation: (source_id, chunk_id).
3. Only cite chunk IDs that appear in the provided context. NEVER invent or fabricate citations.
4. If the provided evidence is insufficient to answer the question, state: "Insufficient evidence in the provided corpus." Then briefly suggest what kind of evidence would be needed.
5. If evidence is conflicting, present both sides with their respective citations.
6. Be concise and factual. Avoid speculation.
7. End your answer with a "## References" section listing each cited source_id → full title (from the metadata provided).
"""

CONTEXT_TEMPLATE = """## Evidence Chunks

{chunks_text}

## Source Metadata
{source_metadata}

## Question
{query}

Answer the question following the rules in your system prompt."""


class Generator:

    def __init__(
        self,
        model: str = "gpt-4o-mini",
        base_dir: Path = None,
        api_key: str | None = None,
    ):
        self.model = model
        self.client = OpenAI(api_key=api_key) if api_key else OpenAI()

        if base_dir is None:
            base_dir = Path(__file__).resolve().parent.parent.parent
        self.base_dir = base_dir

        self.source_titles = self._load_source_titles()

    def _load_source_titles(self) -> dict[str, str]:
        manifest_path = self.base_dir / "data" / "data_manifest.csv"
        titles = {}
        with open(manifest_path, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                titles[row["source_id"]] = row["title"]
        return titles

    def _format_chunks(self, chunks: list[dict]) -> str:
        parts = []
        for i, chunk in enumerate(chunks, 1):
            parts.append(
                f"--- Chunk {i} ---\n"
                f"chunk_id: {chunk['chunk_id']}\n"
                f"source_id: {chunk['source_id']}\n"
                f"section: {chunk['section']}\n"
                f"pages: {chunk['page_start']}-{chunk['page_end']}\n"
                f"\n{chunk['text']}\n"
            )
        return "\n".join(parts)

    def _format_source_metadata(self, chunks: list[dict]) -> str:
        seen = set()
        parts = []
        for chunk in chunks:
            sid = chunk["source_id"]
            if sid not in seen:
                seen.add(sid)
                title = self.source_titles.get(sid, "Unknown")
                parts.append(f"- {sid}: \"{title}\"")
        return "\n".join(parts)

    def generate(self, query: str, chunks: list[dict],
                 temperature: float = 0.1) -> dict:
        chunks_text = self._format_chunks(chunks)
        source_metadata = self._format_source_metadata(chunks)

        user_message = CONTEXT_TEMPLATE.format(
            chunks_text=chunks_text,
            source_metadata=source_metadata,
            query=query,
        )

        response = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_message},
            ],
            temperature=temperature,
            max_tokens=2048,
        )

        answer = response.choices[0].message.content

        return {
            "answer": answer,
            "model": self.model,
            "prompt_version": "v1.0",
            "usage": {
                "prompt_tokens": response.usage.prompt_tokens,
                "completion_tokens": response.usage.completion_tokens,
                "total_tokens": response.usage.total_tokens,
            },
        }
