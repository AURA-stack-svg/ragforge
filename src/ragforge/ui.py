"""Streamlit demo: ask questions, switch backends and retrieval options, see citations.

uv run streamlit run src/ragforge/ui.py
"""

from __future__ import annotations

import os

import streamlit as st

from ragforge.llm import ClaudeLLM, FakeLLM, HFLocalLLM
from ragforge.pipeline import RAGPipeline
from ragforge.rerank import CrossEncoderReranker, OverlapReranker
from ragforge.retrieval import Index, get_embedder

st.set_page_config(page_title="RAGForge", page_icon="🔎", layout="wide")
st.title("RAGForge")
st.caption("Hybrid retrieval, cited answers, and your own fine-tuned model vs a frontier model.")

with st.sidebar:
    backend = st.selectbox(
        "Answer model", ["offline baseline", "Claude", "local SmolLM2 (base)", "local SmolLM2 + LoRA"]
    )
    adapter = st.text_input("LoRA adapter dir", "runs/sft-smollm2-135m")
    rerank = st.selectbox("Reranker", ["none", "overlap", "cross-encoder"])
    k = st.slider("Documents in context (k)", 1, 8, 4)
    index_dir = st.text_input("Index dir", os.environ.get("RAGFORGE_INDEX", ".index"))


@st.cache_resource
def load_index(path: str) -> Index:
    return Index.load(path, get_embedder("hashing"))


@st.cache_resource
def load_llm(name: str, adapter: str):
    if name == "Claude":
        return ClaudeLLM()
    if name == "local SmolLM2 (base)":
        return HFLocalLLM("HuggingFaceTB/SmolLM2-135M-Instruct")
    if name == "local SmolLM2 + LoRA":
        return HFLocalLLM("HuggingFaceTB/SmolLM2-135M-Instruct", adapter=adapter)
    return FakeLLM()


@st.cache_resource
def load_reranker(name: str):
    return {"overlap": OverlapReranker, "cross-encoder": CrossEncoderReranker}.get(name, lambda: None)()


question = st.text_input("Ask about the Lumen Analytics docs", "Can I get a refund on an annual plan?")
if st.button("Ask", type="primary") and question:
    pipe = RAGPipeline(load_index(index_dir), load_llm(backend, adapter), k=k, reranker=load_reranker(rerank))
    with st.spinner("Retrieving and answering..."):
        r = pipe.ask(question)
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Answerable", "yes" if r.answerable else "no")
    c2.metric("Confidence", r.confidence)
    c3.metric("Latency", f"{r.latency_ms} ms")
    c4.metric("Model", r.backend or ("guard (no LLM call)" if r.guarded else "-"))
    st.markdown(f"### Answer\n{r.answer}")
    if r.citations:
        st.markdown("**Cited sources**")
        for s in r.citations:
            st.markdown(f"- `[{s.index}]` **{s.source}** > {s.heading}")
    with st.expander("Retrieved context (what the model saw)"):
        for s in r.retrieved:
            st.markdown(f"**[{s.index}] {s.source} > {s.heading}** (score {s.score})\n\n> {s.snippet}...")
