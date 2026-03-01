# AI Usage Disclosure (Required)

This project was developed with assistance from AI coding tools. I (the author) remain responsible for correctness, citations, and meeting all assignment requirements.

## Tools used
- **ChatGPT (coding)**: generated/refined Phase 3 implementation plan; scaffolded Streamlit portal files; drafted robust citation parsing logic; drafted thread/artifact/export modules; drafted evaluation viewer page; drafted README updates and this disclosure template.
- **OpenAI API (in-project runtime)**: used by `src/rag/generate.py` for answer generation and by `src/eval/judges.py` for LLM-as-judge evaluation and claim support judging.

## What AI assistance was used for (and what changed)
- **UI scaffolding (Streamlit)**: created `src/app/app.py` entrypoint and `src/app/pages/*` multipage layout; wired retrieval/answer display and safe panels.
- **Citation robustness**: implemented a fault-tolerant citation parser that never throws and separates valid vs invalid citations.
- **Threads/history**: implemented file-based thread saving/loading under `outputs/threads/` using compact records (chunk IDs + snippets) to control repo size.
- **Artifacts + export**: implemented evidence-table artifact generation (claim→evidence→judge confidence) and export to Markdown/CSV/PDF (PDF is paragraph-style).
- **Evaluation view**: implemented an evaluation page that loads the latest `outputs/eval_summary_*.json` by default, with an optional “run evaluation now” action.
- **Docs**: updated `README.md` and `Makefile` to provide a single-command portal run path (`make portal`).

## What was manually verified afterward
- **Portal entrypoint**: `streamlit run src/app/app.py` starts the app and shows the multipage navigation.
- **Imports**: `import src.*` works from Streamlit pages (repo root is added to `sys.path`).
- **Citations**:
  - the citations parser never crashes on malformed citation strings
  - invalid citations are surfaced separately from valid citations
  - valid citations resolve to chunk text when `data/processed/chunks.jsonl` exists
- **Threads**: saving creates `outputs/threads/thread_*.json` and loading displays evidence with fallback snippet.
- **Artifacts/exports**: evidence table saves to `outputs/artifacts/` and export writes to `outputs/exports/` (PDF requires `fpdf2`).
- **Evaluation**: evaluation page loads the latest summary/results and renders representative examples.

## Notes / limitations
- LLM-as-judge is slow and costs tokens; Phase 3 UI makes judge-based steps explicit (button-triggered) to keep the portal responsive.
- Evidence strength thresholds (e.g., groundedness < 0.5) are heuristics intended for MVP trust behavior.

