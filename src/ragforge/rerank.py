"""Second-stage reranking.

Retrieval (bi-encoder + BM25) is fast but coarse: query and document are encoded
separately. A cross-encoder reads (query, passage) *together* and scores
relevance much more accurately, but it is too slow to run over a whole corpus.
So: retrieve ~20 candidates cheaply, then rerank them and keep the top k.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Protocol

from .retrieval import Hit, tokenize


class Reranker(Protocol):
    def rerank(self, query: str, hits: list[Hit], k: int) -> list[Hit]: ...


class CrossEncoderReranker:
    def __init__(self, model: str = "cross-encoder/ms-marco-MiniLM-L6-v2"):
        from sentence_transformers import CrossEncoder

        self.model = CrossEncoder(model)

    def rerank(self, query, hits, k):
        if not hits:
            return hits
        scores = self.model.predict([(query, h.chunk.embed_text) for h in hits])
        ranked = sorted(zip(hits, scores), key=lambda x: -float(x[1]))[:k]
        return [replace(h, score=float(s)) for h, s in ranked]


class OverlapReranker:
    """Dependency-free reranker (query-term coverage). Useful as a baseline and in tests."""

    def rerank(self, query, hits, k):
        q = set(tokenize(query))
        scored = [(h, len(q & set(tokenize(h.chunk.embed_text))) / max(len(q), 1) + h.score) for h in hits]
        return [replace(h, score=s) for h, s in sorted(scored, key=lambda x: -x[1])[:k]]
