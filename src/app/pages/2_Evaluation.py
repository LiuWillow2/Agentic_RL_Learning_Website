from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import streamlit as st

# Bootstrap repo root for `import src.*`
REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.app.lib.cache import cached_chunk_map


BASE_DIR: Path = REPO_ROOT


def _latest_eval_summary(base_dir: Path) -> Path | None:
    outs = base_dir / "outputs"
    candidates = sorted(outs.glob("eval_summary_*.json"), key=lambda p: p.stat().st_mtime, reverse=True)
    return candidates[0] if candidates else None


def _read_json(path: Path) -> dict | list:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _timestamp_from_summary_filename(name: str) -> str | None:
    # eval_summary_YYYYmmdd_HHMMSS.json
    prefix = "eval_summary_"
    suffix = ".json"
    if not (name.startswith(prefix) and name.endswith(suffix)):
        return None
    return name[len(prefix) : -len(suffix)]


def _pick_rep_examples(results: list[dict]) -> dict[str, dict | None]:
    valid = [r for r in results if isinstance(r, dict) and "error" not in r]
    if not valid:
        return {"worst_groundedness": None, "highest_hallucination": None, "worst_refusal": None}

    def safe_min(items, key):
        vals = [x for x in items if x.get(key) is not None]
        return min(vals, key=lambda x: x.get(key)) if vals else None

    def safe_max(items, key):
        vals = [x for x in items if x.get(key) is not None]
        return max(vals, key=lambda x: x.get(key)) if vals else None

    worst_ground = safe_min(valid, "groundedness")
    highest_hallu = safe_max(valid, "hallucination_rate")

    refusal_candidates = []
    for r in valid:
        jr = r.get("judge_refusal") or {}
        if isinstance(jr, dict) and jr.get("refusal_quality") is not None:
            refusal_candidates.append(r)
    worst_refusal = safe_min(refusal_candidates, None) if False else None
    if refusal_candidates:
        worst_refusal = min(
            refusal_candidates,
            key=lambda x: (x.get("judge_refusal") or {}).get("refusal_quality", 999),
        )

    return {
        "worst_groundedness": worst_ground,
        "highest_hallucination": highest_hallu,
        "worst_refusal": worst_refusal,
    }


def _render_example(title: str, ex: dict | None, chunk_map: dict[str, dict]):
    st.subheader(title)
    if not ex:
        st.write("(not available)")
        return
    st.write(f"**query_id**: `{ex.get('query_id')}` | **type**: `{ex.get('query_type')}`")
    st.write(f"**question**: {ex.get('question')}")
    st.write(
        f"**groundedness**: {ex.get('groundedness')} | "
        f"**hallucination_rate**: {ex.get('hallucination_rate')} | "
        f"**relevance**: {ex.get('answer_relevance')}/5"
    )
    jr = ex.get("judge_refusal")
    if isinstance(jr, dict):
        st.write(
            f"**refusal_quality**: {jr.get('refusal_quality')} | "
            f"should_refuse={jr.get('should_refuse')} | did_refuse={jr.get('did_refuse')}"
        )
    with st.expander("Answer"):
        st.markdown(ex.get("answer", ""))
    with st.expander("Retrieved chunk IDs"):
        for c in ex.get("retrieved_chunks", []):
            st.write(f"- `{c.get('chunk_id')}` ({c.get('source_id')})")
    with st.expander("Open first 3 retrieved chunks"):
        for c in (ex.get("retrieved_chunks") or [])[:3]:
            cid = c.get("chunk_id")
            text = (chunk_map.get(cid) or {}).get("text")
            st.markdown(f"**{cid}**")
            st.write((text or "[text not found]")[:2000] + ("…" if text and len(text) > 2000 else ""))


def main():
    st.set_page_config(page_title="PRP — Evaluation", layout="wide")
    st.title("Evaluation")
    st.caption("Load latest eval results, or run evaluation (slow).")

    chunk_map = cached_chunk_map(BASE_DIR)

    colA, colB = st.columns([2, 1])
    with colA:
        summary_path = _latest_eval_summary(BASE_DIR)
        if not summary_path:
            st.warning("No `outputs/eval_summary_*.json` found yet. Run `make eval` first.")
            return
        st.write(f"Latest summary: `{summary_path.relative_to(BASE_DIR)}`")
    with colB:
        if st.button("Reload latest", type="secondary", use_container_width=True):
            st.cache_data.clear()
            st.cache_resource.clear()
            st.rerun()

    summary = _read_json(summary_path)
    ts = _timestamp_from_summary_filename(summary_path.name)
    if not ts:
        st.error("Could not parse timestamp from summary filename.")
        return

    vector_path = BASE_DIR / "outputs" / f"eval_results_vector_{ts}.json"
    hybrid_path = BASE_DIR / "outputs" / f"eval_results_hybrid_{ts}.json"

    st.subheader("Metrics summary (vector vs hybrid)")
    summaries = (summary or {}).get("summaries", {})
    v = summaries.get("vector", {})
    h = summaries.get("hybrid", {})

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Groundedness", h.get("avg_groundedness"), delta=(summary.get("improvement", {}) or {}).get("avg_groundedness"))
    m2.metric("Citation alignment", h.get("avg_citation_alignment_rate"))
    m3.metric("Hallucination rate", h.get("avg_hallucination_rate"), delta=(summary.get("improvement", {}) or {}).get("avg_hallucination_rate"))
    m4.metric("Answer relevance", h.get("avg_answer_relevance"))

    with st.expander("Full summary JSON"):
        st.json(summary)

    st.subheader("Representative examples (from hybrid run)")
    if not hybrid_path.exists():
        st.warning(f"Missing results file: `{hybrid_path.relative_to(BASE_DIR)}`")
        return
    hybrid_results = _read_json(hybrid_path)
    if not isinstance(hybrid_results, list):
        st.error("Hybrid results JSON is not a list.")
        return

    reps = _pick_rep_examples(hybrid_results)
    _render_example("Worst groundedness", reps.get("worst_groundedness"), chunk_map)
    _render_example("Highest hallucination rate", reps.get("highest_hallucination"), chunk_map)
    _render_example("Worst refusal quality", reps.get("worst_refusal"), chunk_map)

    st.divider()
    st.subheader("Run evaluation now (optional, slow)")
    st.caption("This may take minutes due to LLM-as-judge calls. Results will be written under `outputs/`.")

    if st.button("Run evaluation now", type="primary"):
        with st.spinner("Running `python -m src.eval.evaluate`…"):
            proc = subprocess.run(
                [sys.executable, "-m", "src.eval.evaluate"],
                cwd=str(BASE_DIR),
                capture_output=True,
                text=True,
            )
        st.write(f"Exit code: {proc.returncode}")
        with st.expander("stdout"):
            st.text(proc.stdout[-12000:] if proc.stdout else "")
        with st.expander("stderr"):
            st.text(proc.stderr[-12000:] if proc.stderr else "")
        st.info("If new outputs were written, click ‘Reload latest’.")


if __name__ == "__main__":
    main()

