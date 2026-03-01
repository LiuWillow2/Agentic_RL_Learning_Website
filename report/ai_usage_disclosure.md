# AI Usage Disclosure

**Project:** Personal Research Portal — Agentic RL for LLM Agents  
**Phase:** Phase 2 (Research-Grade RAG)  
**Date:** February 2026

---

## Tools Used

| Tool | Version / Model | Purpose |
|------|----------------|---------|
| **Cursor IDE (Claude)** | Claude (Agent mode) | Code generation, architecture design, debugging |
| **OpenAI GPT-4o-mini** | gpt-4o-mini | RAG answer generation + LLM-as-Judge evaluation |

---

## Detailed Usage Log

### 1. Corpus Curation & Metadata

**Tool:** Cursor (Claude)  
**What I used it for:** Assisted in identifying relevant papers for the 20-source corpus on Agentic RL, drafting metadata fields (source_id, authors, venue, relevance notes) for `data_manifest.csv`, and generating the `download_papers.sh` script with URLs.  
**What I changed manually:** Reviewed and corrected all paper selections — removed 4 papers that were too RLHF-focused (InstructGPT, DPO, DeepSeek-R1, Let's Verify Step by Step) and replaced them with agentic RL papers (Search-R1, WebRL, DigiRL, ABC Benchmark). Verified all URLs, author lists, and venue information against arxiv/conference pages. Deleted PDFs and re-downloaded corrected versions manually.

### 2. Ingestion Pipeline (parse, chunk, index)

**Tool:** Cursor (Claude)  
**What I used it for:** Generated initial code for `src/ingest/parse.py` (PDF parsing with PyMuPDF, section detection), `src/ingest/chunk.py` (section-aware chunking with tiktoken), and `src/rag/index.py` (FAISS + BM25 index building).  
**What I changed manually:** Reviewed chunking parameters (512 tokens, 100 overlap) and section heading detection regex. Verified parsed output for several papers to ensure section boundaries were reasonable. Fixed pip/SSL installation issues during environment setup.

### 3. RAG Pipeline (retrieve, generate, pipeline)

**Tool:** Cursor (Claude)  
**What I used it for:** Generated `src/rag/retrieve.py` (hybrid retrieval with RRF), `src/rag/generate.py` (GPT-4o-mini generation with citation-enforcing system prompt), and `src/rag/pipeline.py` (end-to-end orchestration with logging).  
**What I changed manually:** Reviewed and refined the system prompt for citation format and refusal behavior. Tested pipeline end-to-end and iterated on citation extraction regex after observing the model used multiple citation formats.

### 4. Evaluation Set Design

**Tool:** Cursor (Claude)  
**What I used it for:** Assisted in drafting the 20 evaluation queries in `src/eval/queries.json` with expected sources and rationales.  
**What I changed manually:** Revised 6 queries after corpus changes (d05, d09, s05, e03, e04, e05) to align with the updated paper set. Verified that expected_sources mappings were correct for each query.

### 5. Evaluation Framework (evaluate, judges)

**Tool:** Cursor (Claude)  
**What I used it for:** Generated `src/eval/judges.py` (LLM-as-Judge: SupportJudge, RelevanceJudge, RefusalJudge with claim extraction) and `src/eval/evaluate.py` (evaluation loop integrating judges with programmatic metrics).  
**What I changed manually:** Designed the overall evaluation methodology (4-group metric framework, citation-window claim extraction approach, judge prompt templates). Identified and fixed a regex bug where the claim extractor missed `(source_id, chunk_id: NNN)` citation format — added Pattern D after analyzing 0-claim-unit failures. Ran evaluation twice after the fix.

### 6. Evaluation Report

**Tool:** Cursor (Claude)  
**What I used it for:** Assisted in structuring and drafting `report/phase2_evaluation_report.md` based on the evaluation results data.  
**What I changed manually:** Selected the 3 failure cases (e01, s05, d09) based on my analysis of the evaluation output. Reviewed all metric interpretations and root cause analyses for accuracy. Wrote the enhancement analysis and limitations sections reflecting my understanding of the system's behavior.

### 7. Project Configuration

**Tool:** Cursor (Claude)  
**What I used it for:** Generated `Makefile`, `README.md`, `requirements.txt`, `.env.example`, `.gitignore` (whitelist mode).  
**What I changed manually:** Verified dependency versions were correct. Adjusted .gitignore to include only submission-relevant files.

---

## Responsibility Statement

I am responsible for the correctness of all code, the accuracy of all citations and metadata, the validity of the evaluation methodology, and the interpretations presented in the evaluation report — regardless of AI tool involvement in drafting.
