"""Hybrid retrieval: BM25 (lexical) + dense vectors (semantic), fused with RRF.

Why hybrid? BM25 nails exact terms (error codes, plan names, SKUs); embeddings
catch paraphrases. Reciprocal Rank Fusion combines the two rankings without
having to calibrate their very different score scales.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Protocol

import numpy as np

from .chunking import Chunk

TOKEN = re.compile(r"[a-z0-9]+")
STOPWORDS = {
    "a",
    "an",
    "and",
    "are",
    "as",
    "at",
    "be",
    "by",
    "can",
    "do",
    "does",
    "for",
    "from",
    "how",
    "i",
    "if",
    "in",
    "is",
    "it",
    "of",
    "on",
    "or",
    "our",
    "the",
    "this",
    "to",
    "was",
    "what",
    "when",
    "where",
    "which",
    "who",
    "why",
    "will",
    "with",
    "you",
    "your",
}


def tokenize(text: str) -> list[str]:
    return [t for t in TOKEN.findall(text.lower()) if t not in STOPWORDS]


# ---------------------------------------------------------------- embeddings


class Embedder(Protocol):
    name: str

    def embed(self, texts: list[str]) -> np.ndarray: ...


class HashingEmbedder:
    """Dependency-free embedder: signed feature hashing of words + char trigrams.

    It is not a neural model, but it is deterministic, fast, and good enough to
    show why hybrid search beats BM25 alone on typos and word variants. Swap in
    `SentenceTransformerEmbedder` for real semantic similarity.
    """

    name = "hashing-512"

    def __init__(self, dim: int = 512):
        self.dim = dim

    def _features(self, text: str) -> list[str]:
        words = tokenize(text)
        grams = [w[i : i + 3] for w in words for i in range(max(len(w) - 2, 1))]
        return words + grams

    def embed(self, texts: list[str]) -> np.ndarray:
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for row, text in enumerate(texts):
            for feat in self._features(text):
                h = int.from_bytes(hashlib.blake2b(feat.encode(), digest_size=8).digest(), "little")
                out[row, h % self.dim] += 1.0 if (h >> 63) & 1 else -1.0
        norms = np.linalg.norm(out, axis=1, keepdims=True)
        return out / np.maximum(norms, 1e-9)


class SentenceTransformerEmbedder:
    """Real semantic embeddings (install with `pip install ragforge[local-embeddings]`)."""

    def __init__(self, model: str = "all-MiniLM-L6-v2"):
        from sentence_transformers import SentenceTransformer

        self.name = f"st-{model}"
        self._model = SentenceTransformer(model)

    def embed(self, texts: list[str]) -> np.ndarray:
        return np.asarray(self._model.encode(texts, normalize_embeddings=True), dtype=np.float32)


def get_embedder(name: str = "hashing") -> Embedder:
    if name == "hashing":
        return HashingEmbedder()
    if name.startswith("st:"):
        return SentenceTransformerEmbedder(name[3:])
    raise ValueError(f"unknown embedder {name!r} (use 'hashing' or 'st:<model>')")


# ---------------------------------------------------------------------- BM25


class BM25:
    def __init__(self, docs: list[list[str]], k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.docs = [Counter(d) for d in docs]
        self.lengths = [len(d) for d in docs]
        self.avgdl = (sum(self.lengths) / len(docs)) if docs else 0.0
        df: Counter = Counter()
        for d in self.docs:
            df.update(d.keys())
        n = len(docs)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}

    def scores(self, query: list[str]) -> np.ndarray:
        out = np.zeros(len(self.docs), dtype=np.float32)
        for i, (tf, dl) in enumerate(zip(self.docs, self.lengths)):
            s = 0.0
            for t in query:
                if t in tf:
                    f = tf[t]
                    s += (
                        self.idf[t]
                        * f
                        * (self.k1 + 1)
                        / (f + self.k1 * (1 - self.b + self.b * dl / self.avgdl))
                    )
            out[i] = s
        return out


# --------------------------------------------------------------------- index


@dataclass
class Hit:
    chunk: Chunk
    score: float  # fused RRF score
    bm25: float
    cosine: float


class Index:
    def __init__(self, chunks: list[Chunk], embedder: Embedder, vectors: np.ndarray | None = None):
        self.chunks = chunks
        self.embedder = embedder
        self.vectors = vectors if vectors is not None else embedder.embed([c.embed_text for c in chunks])
        self.bm25 = BM25([tokenize(c.embed_text) for c in chunks])

    def search(self, query: str, k: int = 5, candidates: int = 20, rrf_k: int = 60) -> list[Hit]:
        if not self.chunks:
            return []
        lexical = self.bm25.scores(tokenize(query))
        dense = self.dense_scores(self.embedder.embed([query])[0], candidates)
        fused: dict[int, float] = {}
        for ranking in (np.argsort(-lexical)[:candidates], np.argsort(-dense)[:candidates]):
            for rank, idx in enumerate(ranking):
                fused[int(idx)] = fused.get(int(idx), 0.0) + 1.0 / (rrf_k + rank + 1)
        best = sorted(fused, key=fused.get, reverse=True)[:k]
        return [Hit(self.chunks[i], fused[i], float(lexical[i]), float(dense[i])) for i in best]

    def dense_scores(self, qvec: np.ndarray, candidates: int) -> np.ndarray:
        """Cosine score for every chunk. Brute force is fine for ~100k chunks; see
        `vectordb.QdrantIndex` for an approximate-nearest-neighbour (HNSW) backend."""
        return self.vectors @ qvec

    # persistence -------------------------------------------------------------
    def save(self, path: str | Path) -> None:
        p = Path(path)
        p.mkdir(parents=True, exist_ok=True)
        meta = {"embedder": self.embedder.name, "chunks": [asdict(c) for c in self.chunks]}
        (p / "chunks.json").write_text(json.dumps(meta, indent=1))
        np.save(p / "vectors.npy", self.vectors)

    @classmethod
    def load(cls, path: str | Path, embedder: Embedder) -> Index:
        p = Path(path)
        meta = json.loads((p / "chunks.json").read_text())
        if meta["embedder"] != embedder.name:
            raise ValueError(f"index built with {meta['embedder']}, but {embedder.name} was given")
        chunks = [Chunk(**c) for c in meta["chunks"]]
        return cls(chunks, embedder, np.load(p / "vectors.npy"))
