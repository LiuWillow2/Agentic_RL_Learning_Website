from __future__ import annotations

import os
import sys
from pathlib import Path

import streamlit as st

# Streamlit does not guarantee repo root is on sys.path.
# Bootstrap `src.*` imports before importing any local modules.
REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.app.lib.cache import cached_chunk_map, cached_manifest_map
from src.app.lib.citations import parse_citations
from src.app.lib.chunkmap import snippet
from src.app.lib.cache import cached_pipeline, cached_retriever
from src.app.lib.artifacts import (
    generate_evidence_table,
    render_evidence_table_markdown,
    save_evidence_table_artifact,
)
from src.app.lib.export import (
    default_export_basename,
    export_evidence_table_csv_bytes,
    export_evidence_table_pdf_bytes,
    export_markdown_bytes,
    write_export_file,
)
from src.app.lib.trust import (
    assess_evidence_strength,
    evidence_strength_label,
    suggested_next_steps,
)
from src.app.lib.threads import ThreadRecord, new_thread_id, now_iso, save_thread


BASE_DIR: Path = REPO_ROOT


def main():
    st.set_page_config(
        page_title="Personal Research Portal (PRP)",
        layout="wide",
    )

    st.title("Personal Research Portal (PRP)")
    st.caption("Phase 3: question → evidence → artifact → export (with citations)")

    with st.sidebar:
        st.header("Query settings")
        mode = st.selectbox("Retrieval mode", ["hybrid", "vector", "bm25"], index=0)
        top_k = st.slider("Top‑K evidence chunks", min_value=3, max_value=20, value=10)
        st.divider()
        st.subheader("API key")
        api_key_input = st.text_input(
            "OpenAI API key (optional, not saved)",
            type="password",
            help="If your `.env` still contains the placeholder key, paste a real key here for this session.",
        ).strip()
        if api_key_input:
            os.environ["OPENAI_API_KEY"] = api_key_input
            st.caption("Using API key from sidebar input for this session.")
        else:
            current = os.environ.get("OPENAI_API_KEY", "")
            if not current or current == "your_openai_api_key":
                st.warning(
                    "No valid `OPENAI_API_KEY` detected. Edit `.env` (copied from `.env.example`) "
                    "or paste a key here to use Ask/Judges."
                )

    query = st.text_area(
        "Research question",
        placeholder="Ask a question about your corpus…",
        height=90,
    ).strip()

    col_a, col_b = st.columns(2)
    with col_a:
        do_search = st.button("Search evidence", type="secondary", use_container_width=True)
    with col_b:
        do_ask = st.button("Ask (RAG answer)", type="primary", use_container_width=True)

    st.divider()

    st.info(
        "UI scaffold is ready. Next steps will wire in citations, threads, artifacts, and evaluation.",
        icon="ℹ️",
    )

    manifest_map = cached_manifest_map(BASE_DIR)
    chunk_map = cached_chunk_map(BASE_DIR)
    retriever = cached_retriever(BASE_DIR)
    api_key_for_clients = api_key_input if api_key_input else None
    pipeline = cached_pipeline(BASE_DIR, api_key_for_clients)

    if (do_search or do_ask) and not query:
        st.warning("Please enter a question first.")
        return

    if do_search:
        with st.spinner("Retrieving evidence…"):
            retrieved = retriever.search(query, top_k=top_k, mode=mode)
        st.session_state["last_retrieved"] = retrieved
        st.session_state["last_query"] = query
        st.session_state["last_mode"] = mode
        st.session_state["last_top_k"] = int(top_k)
        st.subheader("Retrieved evidence")
        for c in retrieved:
            hdr = f"[{c.get('retrieval_rank','?')}] {c['chunk_id']} — {c.get('section','')}"
            with st.expander(hdr):
                st.write(f"**source_id**: `{c['source_id']}`")
                st.write(f"**score**: {c.get('retrieval_score')}")
                st.write(snippet(c.get("text"), 1200))

    if do_ask:
        try:
            with st.spinner("Running RAG pipeline…"):
                result = pipeline.run(query=query, top_k=top_k, mode=mode)
        except Exception as e:
            # Handle common API key issue gracefully for demo.
            msg = str(e)
            if "AuthenticationError" in msg or "invalid_api_key" in msg or "Incorrect API key" in msg:
                st.error(
                    "OpenAI authentication failed (invalid API key). "
                    "Update `OPENAI_API_KEY` in `.env` or paste a valid key in the sidebar."
                )
            else:
                st.error(f"Ask failed: {e}")
            return
        answer = result.get("answer", "")
        st.session_state["last_answer"] = answer
        st.session_state["last_query"] = query
        st.session_state["last_mode"] = mode
        st.session_state["last_top_k"] = int(top_k)

        # Retrieve full chunks for UI/threading (pipeline log stores compact fields only).
        with st.spinner("Loading evidence chunks for display…"):
            retrieved = retriever.search(query, top_k=top_k, mode=mode)
        st.session_state["last_retrieved"] = retrieved
        # Parse citations (tolerant) and keep both valid/invalid for trust + threads.
        parsed = parse_citations(answer, chunk_map=chunk_map, manifest_map=manifest_map)
        st.session_state["last_citations_parsed"] = parsed

    # Persistently render last Ask result so other buttons (judges/export)
    # don't “clear” the page on rerun.
    last_answer = st.session_state.get("last_answer")
    last_query = st.session_state.get("last_query")
    last_mode = st.session_state.get("last_mode")
    last_top_k = st.session_state.get("last_top_k")
    if last_answer:
        st.divider()
        st.subheader("Last answer (persisted)")
        if last_query:
            st.caption(f"query: {last_query} | mode={last_mode} | top_k={last_top_k}")
        st.markdown(last_answer)

        parsed = st.session_state.get("last_citations_parsed")
        if not parsed:
            parsed = parse_citations(last_answer, chunk_map=chunk_map, manifest_map=manifest_map)
            st.session_state["last_citations_parsed"] = parsed

        st.subheader("Citations (persisted)")
        c1, c2 = st.columns(2)
        with c1:
            st.markdown("**Valid citations (click to open)**")
            if not parsed["valid"]:
                st.write("(none)")
            for item in parsed["valid"]:
                label = item.chunk_id
                if not item.manifest_ok:
                    label += " (missing_manifest)"
                with st.expander(label):
                    ch = chunk_map.get(item.chunk_id, {})
                    st.write(f"**source_id**: `{item.source_id}`")
                    st.write(snippet(ch.get("text"), 2000) or "[chunk text not found]")
        with c2:
            st.markdown("**Invalid citations**")
            if not parsed["invalid"]:
                st.write("(none)")
            for item in parsed["invalid"]:
                st.write(f"- {item.reason}: `{item.citation_raw}`")

        st.divider()
        st.subheader("Artifact: Evidence Table")
        if st.button("Generate evidence table (judge-based, slow)", type="primary"):
            with st.spinner("Generating evidence table (LLM judge)…"):
                artifact = generate_evidence_table(
                    question=last_query or "",
                    answer=last_answer,
                    chunk_map=chunk_map,
                    manifest_map=manifest_map,
                    max_claims=12,
                    api_key=api_key_for_clients,
                )
            saved = save_evidence_table_artifact(BASE_DIR, artifact)
            st.session_state["last_artifact"] = artifact
            st.session_state["last_artifact_paths"] = saved
            st.success(
                f"Saved artifact: `{Path(saved['md_path']).relative_to(BASE_DIR)}` "
                f"and `{Path(saved['json_path']).relative_to(BASE_DIR)}`"
            )

        artifact = st.session_state.get("last_artifact")
        if artifact:
            st.markdown(render_evidence_table_markdown(artifact))

            st.subheader("Export")
            base = default_export_basename("evidence_table")

            md_bytes = export_markdown_bytes(render_evidence_table_markdown(artifact))
            csv_bytes = export_evidence_table_csv_bytes(artifact)

            cexp1, cexp2, cexp3 = st.columns(3)
            with cexp1:
                if st.download_button(
                    "Download Markdown",
                    data=md_bytes,
                    file_name=f"{base}.md",
                    mime="text/markdown",
                    use_container_width=True,
                ):
                    p = write_export_file(BASE_DIR, filename=f"{base}.md", content_bytes=md_bytes)
                    st.session_state.setdefault("last_exports", []).append(str(p))
            with cexp2:
                if st.download_button(
                    "Download CSV",
                    data=csv_bytes,
                    file_name=f"{base}.csv",
                    mime="text/csv",
                    use_container_width=True,
                ):
                    p = write_export_file(BASE_DIR, filename=f"{base}.csv", content_bytes=csv_bytes)
                    st.session_state.setdefault("last_exports", []).append(str(p))
            with cexp3:
                try:
                    pdf_bytes = export_evidence_table_pdf_bytes(artifact)
                    if st.download_button(
                        "Download PDF",
                        data=pdf_bytes,
                        file_name=f"{base}.pdf",
                        mime="application/pdf",
                        use_container_width=True,
                    ):
                        p = write_export_file(BASE_DIR, filename=f"{base}.pdf", content_bytes=pdf_bytes)
                        st.session_state.setdefault("last_exports", []).append(str(p))
                except Exception as e:
                    st.warning(f"PDF export unavailable: {e}")

        st.divider()
        if st.button("Save as thread", type="secondary"):
            retrieved = st.session_state.get("last_retrieved") or []
            retrieved_rows = []
            for c in retrieved:
                retrieved_rows.append(
                    {
                        "chunk_id": c.get("chunk_id"),
                        "source_id": c.get("source_id"),
                        "section": c.get("section"),
                        "retrieval_score": c.get("retrieval_score"),
                        "retrieval_rank": c.get("retrieval_rank"),
                        "snippet": snippet(c.get("text"), 420),
                    }
                )

            record = ThreadRecord(
                thread_id=new_thread_id(),
                created_at=now_iso(),
                query=last_query or "",
                mode=last_mode or "",
                top_k=int(last_top_k or 0),
                retrieved=retrieved_rows,
                answer=last_answer,
                citations_valid=[c.__dict__ for c in parsed["valid"]],
                citations_invalid=[c.__dict__ for c in parsed["invalid"]],
                artifact_refs=list(
                    (st.session_state.get("last_artifact_paths") or {}).values()
                )
                if st.session_state.get("last_artifact_paths")
                else [],
                export_refs=st.session_state.get("last_exports", []),
            )
            p = save_thread(BASE_DIR, record)
            st.success(f"Saved thread to `{p.relative_to(BASE_DIR)}`")

    with st.expander("Citations parser (debug / always-safe)"):
        sample = st.text_area(
            "Paste an answer here to test citation parsing",
            value=st.session_state.get("last_answer", ""),
            height=180,
        )
        parsed = parse_citations(sample, chunk_map=chunk_map, manifest_map=manifest_map)
        v = parsed["valid"]
        iv = parsed["invalid"]
        c1, c2 = st.columns(2)
        with c1:
            st.subheader("Valid citations")
            if not v:
                st.write("(none)")
            for item in v:
                label = f"{item.chunk_id}"
                if not item.resolved:
                    label += " (unresolved)"
                if not item.manifest_ok:
                    label += " (missing_manifest)"
                st.write(f"- {label}")
        with c2:
            st.subheader("Invalid citations")
            if not iv:
                st.write("(none)")
            for item in iv:
                st.write(f"- {item.reason}: `{item.citation_raw}`")

    with st.expander("Trust panel (judge-based evidence strength)"):
        st.caption(
            "This uses your existing LLM judge (SupportJudge). It may take time/cost tokens. "
            "It will never crash the UI; judge errors are handled."
        )
        st.caption("By default this assesses the last Ask answer shown above.")
        run_judge = st.button("Assess evidence strength (slow)", type="secondary")
        if run_judge:
            q_for_judge = query or st.session_state.get("last_query") or ""
            a_for_judge = (sample or "").strip() or (st.session_state.get("last_answer") or "")
            if not a_for_judge.strip() or not q_for_judge.strip():
                st.warning("Provide both a question and an answer (use Ask, or paste into the citations box) first.")
            else:
                with st.spinner("Judging claim support…"):
                    strength = assess_evidence_strength(
                        question=q_for_judge,
                        answer=a_for_judge,
                        chunk_map=chunk_map,
                        max_claims=12,
                        api_key=api_key_for_clients,
                    )
                st.session_state["last_strength"] = strength

        strength = st.session_state.get("last_strength")
        if strength:
            label, reason = evidence_strength_label(strength)
            st.subheader(f"Evidence strength: {label}")
            st.write(reason)
            st.write(
                f"- claims_scored: **{strength.num_claims}**"
                + (" (truncated)" if strength.truncated else "")
            )
            st.write(
                f"- groundedness: **{strength.groundedness}** | "
                f"hallucination_rate: **{strength.hallucination_rate}** | "
                f"citation_alignment_rate: **{strength.citation_alignment_rate}**"
            )
            if label != "OK":
                st.markdown("**Suggested next retrieval steps**")
                for s in suggested_next_steps(query):
                    st.write(f"- {s}")
        else:
            st.write("No evidence-strength assessment yet.")


if __name__ == "__main__":
    main()

