from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

# Bootstrap repo root for `import src.*`
REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.app.lib.cache import cached_chunk_map, cached_manifest_map
from src.app.lib.chunkmap import snippet
from src.app.lib.threads import list_thread_files, load_thread


BASE_DIR: Path = REPO_ROOT


def main():
    st.set_page_config(page_title="PRP — Threads", layout="wide")
    st.title("Threads (History)")
    st.caption("Saved research threads: query + evidence + answer + artifacts")

    manifest_map = cached_manifest_map(BASE_DIR)
    chunk_map = cached_chunk_map(BASE_DIR)

    files = list_thread_files(BASE_DIR)
    if not files:
        st.warning("No saved threads yet. Create one from the main Research page.")
        return

    options = {p.name: p for p in files}
    selected = st.selectbox("Select a thread", list(options.keys()))
    path = options[selected]
    data = load_thread(path)

    st.subheader("Thread")
    st.write(f"**thread_id**: `{data.get('thread_id')}`")
    st.write(f"**created_at**: {data.get('created_at')}")
    st.write(f"**mode**: `{data.get('mode')}` | **top_k**: {data.get('top_k')}")
    st.write(f"**query**: {data.get('query')}")

    st.subheader("Retrieved evidence (click to open)")
    for rc in data.get("retrieved", []):
        cid = rc.get("chunk_id", "")
        sid = rc.get("source_id", "")
        sec = rc.get("section", "")
        hdr = f"{cid} — {sec}"
        with st.expander(hdr):
            st.write(f"**source_id**: `{sid}`")
            man = manifest_map.get(sid)
            if man:
                st.write(f"**title**: {man.get('title')}")
                st.write(f"**url_or_doi**: {man.get('url_or_doi')}")
            else:
                st.warning(f"Missing manifest row for `{sid}`")

            full = chunk_map.get(cid, {}).get("text")
            if full:
                st.write(snippet(full, 2500))
            else:
                st.write(rc.get("snippet") or "[no text available]")

    st.subheader("Answer")
    st.markdown(data.get("answer", ""))

    st.subheader("Citations")
    col1, col2 = st.columns(2)
    with col1:
        st.markdown("**Valid citations**")
        for c in data.get("citations_valid", []):
            st.write(f"- `{c.get('chunk_id')}`")
    with col2:
        st.markdown("**Invalid citations**")
        for c in data.get("citations_invalid", []):
            st.write(f"- {c.get('reason')}: `{c.get('citation_raw')}`")


if __name__ == "__main__":
    main()

