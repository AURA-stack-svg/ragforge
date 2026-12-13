"""Production monitoring: Prometheus metrics, drift signals and user feedback.

Metrics answer "is it up and fast?". Drift signals answer the harder question, "is it still
answering well?", without labels: if the share of questions the system refuses, or answers with
low confidence, or retrieves weak evidence for, moves away from what it was on the eval set, the
traffic or the documents have changed. Alert rules on these live in monitoring/alerts.yml.

Feedback closes the loop: a thumbs-down is stored with the question, answer and sources, and
`ragforge feedback promote` turns them into candidate eval cases, so every real failure becomes a
regression test once someone labels it.
"""

from __future__ import annotations

import json
import time
from collections import deque
from datetime import UTC, datetime
from pathlib import Path

from prometheus_client import CollectorRegistry, Counter, Gauge, Histogram

REGISTRY = CollectorRegistry()

REQUESTS = Counter("ragforge_requests_total", "Questions answered", ["backend", "outcome"], registry=REGISTRY)
LATENCY = Histogram(
    "ragforge_request_latency_seconds",
    "End-to-end answer latency",
    buckets=(0.01, 0.05, 0.1, 0.25, 0.5, 1, 2, 5, 10, 30),
    registry=REGISTRY,
)
TOP_SCORE = Histogram(
    "ragforge_retrieval_top_score",
    "Relevance score of the best retrieved chunk",
    buckets=(0.005, 0.01, 0.015, 0.02, 0.025, 0.03, 0.04, 0.05),
    registry=REGISTRY,
)
FEEDBACK = Counter("ragforge_feedback_total", "User feedback", ["helpful"], registry=REGISTRY)
# Rolling drift signals over the last WINDOW answers (a gauge each, so alert rules stay simple).
REFUSAL_RATE = Gauge("ragforge_refusal_rate", "Share of recent answers that were refusals", registry=REGISTRY)
LOW_CONF_RATE = Gauge(
    "ragforge_low_confidence_rate", "Share of recent answers with low confidence", registry=REGISTRY
)
CACHE_HIT_RATE = Gauge(
    "ragforge_cache_hit_rate", "Share of recent answers served from cache", registry=REGISTRY
)


class DriftWindow:
    """Rolling rates over the last `size` answers."""

    def __init__(self, size: int = 200):
        self.items: deque[tuple[bool, bool, bool]] = deque(maxlen=size)

    def add(self, refused: bool, low_conf: bool, cached: bool) -> dict[str, float]:
        self.items.append((refused, low_conf, cached))
        n = len(self.items)
        rates = {
            "refusal_rate": sum(r for r, _, _ in self.items) / n,
            "low_confidence_rate": sum(lc for _, lc, _ in self.items) / n,
            "cache_hit_rate": sum(c for _, _, c in self.items) / n,
        }
        REFUSAL_RATE.set(rates["refusal_rate"])
        LOW_CONF_RATE.set(rates["low_confidence_rate"])
        CACHE_HIT_RATE.set(rates["cache_hit_rate"])
        return rates


WINDOW = DriftWindow()


def observe(response, seconds: float) -> None:
    """Record one answered question (a pipeline.Response)."""
    outcome = "guarded" if response.guarded else ("answered" if response.answerable else "refused")
    REQUESTS.labels(backend=response.backend or "unknown", outcome=outcome).inc()
    LATENCY.observe(seconds)
    if response.retrieved:
        TOP_SCORE.observe(max(s.score for s in response.retrieved))
    WINDOW.add(not response.answerable, response.confidence == "low", response.cached)


class Timer:
    def __enter__(self):
        self.t = time.perf_counter()
        return self

    def __exit__(self, *exc):
        self.seconds = time.perf_counter() - self.t


# ------------------------------------------------------------------ feedback


class FeedbackStore:
    """Append-only JSONL of user feedback; one line per thumbs-up/down."""

    def __init__(self, path: str | Path = "feedback/feedback.jsonl"):
        self.path = Path(path)

    def add(self, question: str, answer: str, helpful: bool, sources: list[str], note: str = "") -> dict:
        row = {
            "ts": datetime.now(UTC).isoformat(timespec="seconds"),
            "question": question,
            "answer": answer,
            "helpful": helpful,
            "sources": sources,
            "note": note,
        }
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a") as f:
            f.write(json.dumps(row) + "\n")
        FEEDBACK.labels(helpful=str(helpful).lower()).inc()
        return row

    def all(self) -> list[dict]:
        if not self.path.exists():
            return []
        return [json.loads(line) for line in self.path.read_text().splitlines() if line.strip()]

    def promote(self, eval_path: str | Path, out: str | Path = "evals/candidates.jsonl") -> list[dict]:
        """Unhelpful answers -> candidate eval cases, skipping questions already in the eval set.

        Candidates still need a human to set the right `expected_sources` (or mark them unanswerable)
        before they are appended to the golden set: the model's own sources may be the bug.
        """
        known = {
            json.loads(line)["question"].strip().lower()
            for line in Path(eval_path).read_text().splitlines()
            if line.strip()
        }
        seen, rows = set(), []
        for fb in self.all():
            q = fb["question"].strip()
            if fb["helpful"] or q.lower() in known or q.lower() in seen:
                continue
            seen.add(q.lower())
            rows.append(
                {
                    "question": q,
                    "expected_sources": fb["sources"],
                    "needs_review": True,
                    "reported_answer": fb["answer"],
                    "note": fb["note"],
                }
            )
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        Path(out).write_text("".join(json.dumps(r) + "\n" for r in rows))
        return rows
