"""Query transformation: the cheapest big win in advanced RAG.

- Multi-query: rewrite the question several ways and fuse the results (fixes
  vocabulary mismatch between how users ask and how docs are written).
- HyDE (Hypothetical Document Embeddings): have the LLM write a *fake answer*,
  then search with it. Answers look more like documents than questions do.
- Decomposition: split multi-hop questions ("compare X and Y") into sub-queries.
"""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field

from .llm import LLM
from .retrieval import Hit, Index

REWRITE_SYSTEM = """You improve search queries for a company knowledge base.
Return 2-3 alternative phrasings of the question using likely document vocabulary,
split it into sub-questions if it asks about several things, and write a short
hypothetical passage (2 sentences) that would answer it. Never answer from memory
in `queries`; they are search strings."""


class Rewrite(BaseModel):
    model_config = ConfigDict(extra="forbid")
    queries: list[str] = Field(description="2-3 alternative search queries.")
    sub_questions: list[str] = Field(description="Sub-questions if multi-part, else empty.")
    hypothetical_answer: str = Field(description="A plausible 2-sentence passage answering the question.")


def rewrite(llm: LLM, question: str) -> Rewrite:
    return llm.structured(REWRITE_SYSTEM, f"<question>{question}</question>", Rewrite)


def fused_search(
    index: Index, queries: list[str], k: int, candidates: int = 20, rrf_k: int = 60
) -> list[Hit]:
    """Search with every query and fuse with RRF (same trick as hybrid search)."""
    scores: dict[str, float] = {}
    best: dict[str, Hit] = {}
    for q in queries:
        for rank, h in enumerate(index.search(q, k=candidates)):
            scores[h.chunk.id] = scores.get(h.chunk.id, 0.0) + 1 / (rrf_k + rank + 1)
            if h.chunk.id not in best or h.cosine > best[h.chunk.id].cosine:
                best[h.chunk.id] = h
    top = sorted(scores, key=scores.get, reverse=True)[:k]
    return [best[i] for i in top]


def expand(llm: LLM | None, question: str) -> list[str]:
    if llm is None:
        return [question]
    r = rewrite(llm, question)
    return [question, *r.queries, *r.sub_questions, r.hypothetical_answer]
