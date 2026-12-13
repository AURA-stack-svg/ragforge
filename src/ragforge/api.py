"""HTTP API. Run with `ragforge serve` or `uvicorn ragforge.api:app`."""

from __future__ import annotations

import os
from functools import lru_cache

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from .llm import ClaudeLLM, FakeLLM, RefusalError
from .pipeline import RAGPipeline, Response
from .retrieval import Index, get_embedder

app = FastAPI(title="RAGForge", version="0.1.0")


class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=2000)
    k: int = Field(default=5, ge=1, le=20)


@lru_cache(maxsize=1)
def get_pipeline() -> RAGPipeline:
    index = Index.load(
        os.environ.get("RAGFORGE_INDEX", ".index"),
        get_embedder(os.environ.get("RAGFORGE_EMBEDDER", "hashing")),
    )
    llm = (
        FakeLLM()
        if os.environ.get("RAGFORGE_OFFLINE") == "1"
        else ClaudeLLM(model=os.environ.get("RAGFORGE_MODEL", "claude-opus-5-5"))
    )
    return RAGPipeline(index, llm)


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
        return p.ask(req.question, k=req.k)
    except RefusalError as e:
        raise HTTPException(status_code=422, detail=f"model declined: {e}") from e
