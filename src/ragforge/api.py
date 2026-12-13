"""HTTP API. Run with `ragforge serve` or `uvicorn ragforge.api:app`."""

from __future__ import annotations

import os
from functools import lru_cache

from fastapi import FastAPI, HTTPException
from fastapi import Response as HTTPResponse
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from pydantic import BaseModel, Field

from . import monitoring
from .llm import ClaudeLLM, FakeLLM, RefusalError
from .pipeline import RAGPipeline, Response
from .retrieval import Index, get_embedder

app = FastAPI(title="RAGForge", version="0.4.0")


class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=2000)
    k: int = Field(default=5, ge=1, le=20)


class FeedbackRequest(BaseModel):
    question: str = Field(min_length=3, max_length=2000)
    answer: str = Field(max_length=10000)
    helpful: bool
    sources: list[str] = []
    note: str = Field(default="", max_length=2000)


def _make_llm():
    """RAGFORGE_BACKEND = local (default, free) | offline | served | claude (paid)."""
    backend = (
        "offline"
        if os.environ.get("RAGFORGE_OFFLINE") == "1"
        else os.environ.get("RAGFORGE_BACKEND", "local")
    )
    if backend == "offline":
        return FakeLLM()
    if backend == "local":
        from .llm import HFLocalLLM

        return HFLocalLLM(
            os.environ.get("RAGFORGE_BASE", "HuggingFaceTB/SmolLM2-135M-Instruct"),
            adapter=os.environ.get("RAGFORGE_ADAPTER"),
        )
    if backend == "served":
        from .llm import OpenAICompatLLM

        return OpenAICompatLLM(
            os.environ.get("RAGFORGE_BASE_URL", "http://localhost:8000/v1"),
            os.environ.get("RAGFORGE_SERVED_MODEL", "ragforge"),
        )
    if backend == "claude":
        return ClaudeLLM(model=os.environ.get("RAGFORGE_MODEL", "claude-opus-5-5"))
    raise ValueError(f"unknown RAGFORGE_BACKEND={backend!r}")


@lru_cache(maxsize=1)
def get_pipeline() -> RAGPipeline:
    from .cache import SemanticCache

    embedder = get_embedder(os.environ.get("RAGFORGE_EMBEDDER", "hashing"))
    index = Index.load(os.environ.get("RAGFORGE_INDEX", ".index"), embedder)
    cache = SemanticCache(embedder) if os.environ.get("RAGFORGE_CACHE", "1") == "1" else None
    return RAGPipeline(index, _make_llm(), cache=cache)


@app.get("/health")
def health() -> dict:
    p = get_pipeline()
    return {
        "status": "ok",
        "chunks": len(p.index.chunks),
        "llm_calls": p.llm.usage.calls,
        "cost_usd": round(p.llm.usage.cost_usd, 4),
    }


@app.post("/ask", response_model=Response)
def ask(req: AskRequest) -> Response:
    p = get_pipeline()
    try:
        with monitoring.Timer() as t:
            r = p.ask(req.question, k=req.k)
    except RefusalError as e:
        raise HTTPException(status_code=422, detail=f"model declined: {e}") from e
    monitoring.observe(r, t.seconds)
    return r


@app.post("/feedback")
def feedback(req: FeedbackRequest) -> dict:
    """Thumbs up/down from users. Unhelpful answers become candidate eval cases (`ragforge feedback`)."""
    store = monitoring.FeedbackStore(os.environ.get("RAGFORGE_FEEDBACK", "feedback/feedback.jsonl"))
    return store.add(req.question, req.answer, req.helpful, req.sources, req.note)


@app.get("/metrics")
def metrics() -> HTTPResponse:
    """Prometheus scrape endpoint: traffic, latency, retrieval scores, drift rates, feedback."""
    return HTTPResponse(generate_latest(monitoring.REGISTRY), media_type=CONTENT_TYPE_LATEST)
