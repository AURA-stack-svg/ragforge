"""Streamlit demo: ask questions, switch backends and retrieval options, see citations.

uv run streamlit run src/ragforge/ui.py
"""

from __future__ import annotations

import os

import streamlit as st

from ragforge.llm import ClaudeLLM, FakeLLM, HFLocalLLM
from ragforge.monitoring import FeedbackStore
from ragforge.pipeline import RAGPipeline
from ragforge.rerank import CrossEncoderReranker, OverlapReranker
from ragforge.retrieval import Index, get_embedder

st.set_page_config(page_title="RAGForge", page_icon="🔎", layout="wide")
st.title("RAGForge")
st.caption("Hybrid retrieval, cited answers, and your own fine-tuned model vs a frontier model.")

MODELS = {
    "Qwen2.5-0.5B + SFT (fine-tuned here, best: 89%)": (
        "Qwen/Qwen2.5-0.5B-Instruct",
        "runs/sft-qwen2.5-0.5b",
    ),
    "135M + SFT + DPO (fine-tuned here, free)": (
        "HuggingFaceTB/SmolLM2-135M-Instruct",
        "runs/sft-smollm2-135m,runs/dpo-smollm2-135m",
    ),
    "135M + SFT (fine-tuned here, free)": ("HuggingFaceTB/SmolLM2-135M-Instruct", "runs/sft-smollm2-135m"),
    "135M base, before fine-tuning (free)": ("HuggingFaceTB/SmolLM2-135M-Instruct", None),
    "Qwen2.5-1.5B (free, 11x bigger)": ("Qwen/Qwen2.5-1.5B-Instruct", None),
    "No model: copy the best passage": ("offline", None),
    "Claude (paid API, optional)": ("claude", None),
}

with st.sidebar:
    backend = st.selectbox("Answer model", list(MODELS))
    rerank = st.selectbox("Reranker", ["none", "overlap", "cross-encoder"])
    k = st.slider("Documents in context (k)", 1, 8, 4)
    index_dir = st.text_input("Index dir", os.environ.get("RAGFORGE_INDEX", ".index"))
    st.caption("Fine-tuned adapters are downloaded from the GitHub release on first use (19-35 MB each).")
    with st.expander("How it works"):
        st.markdown(
            "1. **Hybrid search** (BM25 + embeddings, fused with RRF) finds candidate passages.\n"
            "2. Optional **reranker** re-scores them.\n"
            "3. A **guard** answers *I don't know* without any model if nothing is relevant.\n"
            "4. The **model** must return JSON with an answer, citations and confidence; citations are checked "
            "against the passages it was actually shown.\n\n"
            "Switch models to see what fine-tuning changed."
        )


@st.cache_resource
def load_index(path: str) -> Index:
    return Index.load(path, get_embedder("hashing"))


@st.cache_resource(max_entries=1)  # one local model in memory at a time
def load_llm(name: str):
    base, adapter = MODELS[name]
    if base == "claude":
        return ClaudeLLM()
    if base == "offline":
        return FakeLLM()
    if adapter and not all(os.path.exists(a) for a in adapter.split(",")):
        from ragforge.models.hub import download

        with st.spinner("Downloading fine-tuned adapters from the GitHub release..."):
            download()
    return HFLocalLLM(base, adapter=adapter)


@st.cache_resource
def load_reranker(name: str):
    return {"overlap": OverlapReranker, "cross-encoder": CrossEncoderReranker}.get(name, lambda: None)()


question = st.text_input("Ask about the Lumen Analytics docs", "Can I get a refund on an annual plan?")
if st.button("Ask", type="primary") and question:
    pipe = RAGPipeline(load_index(index_dir), load_llm(backend), k=k, reranker=load_reranker(rerank))
    with st.spinner("Retrieving and answering..."):
        st.session_state["last"] = pipe.ask(question)
        st.session_state.pop("rated", None)

r = st.session_state.get("last")
if r:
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

    # Feedback: thumbs-down answers become candidate eval cases (`ragforge feedback promote`).
    if st.session_state.get("rated"):
        st.caption("Thanks, feedback saved.")
    else:
        st.caption("Was this answer helpful?")
        up, down, _ = st.columns([1, 1, 8])
        for col, label, helpful in ((up, "👍", True), (down, "👎", False)):
            if col.button(label):
                FeedbackStore(os.environ.get("RAGFORGE_FEEDBACK", "feedback/feedback.jsonl")).add(
                    r.question, r.answer, helpful, [c.source for c in (r.citations or r.retrieved)]
                )
                st.session_state["rated"] = True
                st.rerun()
