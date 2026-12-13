"""Vector database backend (Qdrant).

`Index` does brute-force cosine search in NumPy, which is exact and fast up to
roughly 100k chunks. Past that you want an approximate nearest-neighbour index
(HNSW) with filtering, persistence and horizontal scaling: a vector database.

Qdrant runs three ways with the same client code:
    QdrantIndex(chunks, emb)                          # in-memory (tests, notebooks)
    QdrantIndex(chunks, emb, location="./qdrant")     # embedded, persisted to disk
    QdrantIndex(chunks, emb, url="http://localhost:6333")   # server (docker run qdrant/qdrant)
"""

from __future__ import annotations

import numpy as np

from .chunking import Chunk
from .retrieval import Embedder, Index


class QdrantIndex(Index):
    def __init__(
        self,
        chunks: list[Chunk],
        embedder: Embedder,
        vectors: np.ndarray | None = None,
        location: str = ":memory:",
        url: str | None = None,
        collection: str = "ragforge",
    ):
        from qdrant_client import QdrantClient, models

        super().__init__(chunks, embedder, vectors)
        self.collection = collection
        self.client = QdrantClient(url=url) if url else QdrantClient(location=location)
        if self.client.collection_exists(collection):
            self.client.delete_collection(collection)
        self.client.create_collection(
            collection,
            vectors_config=models.VectorParams(size=self.vectors.shape[1], distance=models.Distance.COSINE),
        )
        self.client.upsert(
            collection,
            points=[
                models.PointStruct(
                    id=i,
                    vector=self.vectors[i].tolist(),
                    payload={"source": c.source, "heading": c.heading, "chunk_id": c.id},
                )
                for i, c in enumerate(chunks)
            ],
        )

    def dense_scores(self, qvec: np.ndarray, candidates: int) -> np.ndarray:
        out = np.full(len(self.chunks), -1.0, dtype=np.float32)  # not retrieved => lowest cosine
        res = self.client.query_points(self.collection, query=qvec.tolist(), limit=candidates)
        for p in res.points:
            out[int(p.id)] = p.score
        return out

    def filter_sources(self, query: str, sources: list[str], k: int = 5) -> list[tuple[str, float]]:
        """Metadata filtering, one of the main reasons to use a vector DB."""
        from qdrant_client import models

        flt = models.Filter(must=[models.FieldCondition(key="source", match=models.MatchAny(any=sources))])
        res = self.client.query_points(
            self.collection, query=self.embedder.embed([query])[0].tolist(), query_filter=flt, limit=k
        )
        return [(self.chunks[int(p.id)].id, p.score) for p in res.points]
