"""Semantic cache: return a stored answer when a *similar enough* question was
already answered. Exact-match caches miss "how much is Growth?" vs "Growth plan
price?"; an embedding-similarity cache catches both.

Trade-off: the threshold. Too low and you serve wrong answers to different
questions; too high and you never hit. Tune it on real traffic + an eval set.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np

from .retrieval import Embedder


@dataclass
class SemanticCache:
    embedder: Embedder
    threshold: float = 0.92
    ttl_s: float = 3600.0
    max_items: int = 10_000
    _vecs: list[np.ndarray] = field(default_factory=list)
    _items: list[tuple[float, str, object]] = field(default_factory=list)  # (time, question, value)
    hits: int = 0
    misses: int = 0

    def get(self, question: str):
        now = time.time()
        if self._vecs:
            sims = np.stack(self._vecs) @ self.embedder.embed([question])[0]
            i = int(np.argmax(sims))
            if sims[i] >= self.threshold and now - self._items[i][0] < self.ttl_s:
                self.hits += 1
                return self._items[i][2]
        self.misses += 1
        return None

    def put(self, question: str, value) -> None:
        if len(self._items) >= self.max_items:
            self._vecs.pop(0)
            self._items.pop(0)
        self._vecs.append(self.embedder.embed([question])[0])
        self._items.append((time.time(), question, value))

    @property
    def hit_rate(self) -> float:
        total = self.hits + self.misses
        return self.hits / total if total else 0.0
