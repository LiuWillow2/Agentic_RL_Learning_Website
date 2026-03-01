# Personal Research Portal — Phase 3: Research Portal Product

**Domain**: Agentic Reinforcement Learning (Agentic RL) for LLM Agents

## Phase 3 Quick Start (Portal)

```bash
pip install -r requirements.txt

cp .env.example .env

make build

make portal
```

The portal supports: search → ask (with citations) → evidence table artifact → export → threads/history → evaluation view.

## Phase 2 Quick Start (CLI RAG + Eval)

```bash
pip install -r requirements.txt

cp .env.example .env

make build

make query QUERY="What is GRPO, and how does it differ from PPO?"

make eval
```

Or run everything from scratch with one command:
```bash
make all
```

## Architecture

```
Query
  → Hybrid Retrieval (BM25 + FAISS vector search)
  → Reciprocal Rank Fusion (RRF) merging
  → Top-10 chunks with metadata
  → GPT-4o-mini generation with citation enforcement
  → Answer with inline (source_id, chunk_id) citations
  → JSONL log entry saved
```

## Corpus

20 papers on Agentic RL covering 5 sub-questions:
- **SQ1**: Agentic RL algorithms (tool-use, credit assignment)
- **SQ2**: Benchmarks & protocols (WebArena, SWE-bench, OSWorld)
- **SQ3**: Empirical findings (agent training in environments)
- **SQ4**: Safety & reliability (reward hacking, agent safety)
- **SQ5**: Evaluation critique (benchmark validity)

See `data/data_manifest.csv` for full metadata.

## Enhancement: Hybrid Retrieval

The baseline uses FAISS vector search only. The enhancement adds BM25 lexical search and merges results via Reciprocal Rank Fusion (RRF), improving recall on exact technical terms while maintaining semantic matching.

## Project Structure

```
assignment1/
├── README.md
├── requirements.txt
├── Makefile
├── .env.example
├── data/
│   ├── raw/                    # 20 downloaded PDFs
│   ├── processed/              # Parsed JSONs + chunks.jsonl
│   ├── index/                  # FAISS + BM25 index files
│   └── data_manifest.csv       # Source metadata (20 rows)
├── src/
│   ├── app/
│   │   ├── app.py               # Streamlit entrypoint (Phase 3 portal)
│   │   ├── pages/               # Threads + Evaluation pages
│   │   └── lib/                 # portal utilities (citations, threads, exports)
│   ├── ingest/
│   │   ├── parse.py            # PDF → structured text with sections
│   │   └── chunk.py            # Section-aware chunking (512 tokens, 100 overlap)
│   ├── rag/
│   │   ├── index.py            # Build FAISS + BM25 indices
│   │   ├── retrieve.py         # Hybrid retrieval with RRF
│   │   ├── generate.py         # GPT-4o-mini generation with citations
│   │   └── pipeline.py         # End-to-end pipeline + logging
│   └── eval/
│       ├── queries.json        # 20 evaluation queries
│       └── evaluate.py         # Run eval set + compute metrics
├── logs/                       # JSONL run logs
├── outputs/                    # eval results + generated artifacts/exports/threads
└── report/                     # Phase 1 & 2 evaluation report
```

## Trust Behavior

- Every answer cites `(source_id, chunk_id)` — citations are validated against retrieved chunks.
- If evidence is insufficient, the system says so explicitly.
- Conflicting evidence is presented with citations from both sides.
- No fabricated citations: the system prompt forbids it, and the pipeline validates.

## Evaluation

20 queries (10 direct, 5 synthesis, 5 edge-case) run in two modes:
- **vector** (baseline): FAISS cosine similarity only
- **hybrid** (enhanced): BM25 + FAISS with RRF

Metrics:
- **Citation Precision**: fraction of cited chunks that were actually retrieved
- **Source Recall**: fraction of expected sources present in retrieved chunks
- **Refusal Accuracy**: does the system refuse for out-of-scope edge cases?
