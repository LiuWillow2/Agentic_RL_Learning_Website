from __future__ import annotations

from pathlib import Path

import streamlit as st

from src.app.lib.chunkmap import load_chunk_map
from src.app.lib.manifest import load_manifest_map
from src.rag.pipeline import RAGPipeline
from src.rag.retrieve import Retriever


@st.cache_data(show_spinner=False)
def cached_manifest_map(base_dir: Path) -> dict[str, dict]:
    manifest_path = base_dir / "data" / "data_manifest.csv"
    return load_manifest_map(manifest_path)


@st.cache_data(show_spinner=False)
def cached_chunk_map(base_dir: Path) -> dict[str, dict]:
    chunks_path = base_dir / "data" / "processed" / "chunks.jsonl"
    return load_chunk_map(chunks_path)


@st.cache_resource(show_spinner=False)
def cached_retriever(base_dir: Path) -> Retriever:
    return Retriever(base_dir)


@st.cache_resource(show_spinner=False)
def cached_pipeline(base_dir: Path, api_key: str | None) -> RAGPipeline:
    return RAGPipeline(base_dir, api_key=api_key)

