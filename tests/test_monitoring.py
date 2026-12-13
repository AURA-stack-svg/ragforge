"""Monitoring, feedback loop and load-test helpers (all offline)."""

import json
from pathlib import Path

from fastapi.testclient import TestClient

from ragforge.chunking import load_directory
from ragforge.loadtest import percentile
from ragforge.monitoring import DriftWindow, FeedbackStore
from ragforge.retrieval import HashingEmbedder, Index

ROOT = Path(__file__).resolve().parents[1]


def test_drift_window_rates_roll_over():
    w = DriftWindow(size=4)
    for refused in (True, True, False, False):
        rates = w.add(refused=refused, low_conf=refused, cached=False)
    assert rates["refusal_rate"] == 0.5
    for _ in range(4):  # the old refusals fall out of the window
        rates = w.add(refused=False, low_conf=False, cached=True)
    assert rates == {"refusal_rate": 0.0, "low_confidence_rate": 0.0, "cache_hit_rate": 1.0}


def test_feedback_promote_only_new_unhelpful_questions(tmp_path):
    golden = tmp_path / "golden.jsonl"
    golden.write_text(
        json.dumps({"question": "Is Lumen SOC 2 certified?", "expected_sources": ["security.md"]}) + "\n"
    )
    store = FeedbackStore(tmp_path / "fb.jsonl")
    store.add(
        "Is Lumen SOC 2 certified?", "No.", helpful=False, sources=["security.md"]
    )  # already an eval case
    store.add("How do I rotate API tokens?", "I don't know.", helpful=False, sources=["api.md"])
    store.add("How do I rotate API tokens?", "I don't know.", helpful=False, sources=["api.md"])  # duplicate
    store.add("How much is Growth?", "$199", helpful=True, sources=["pricing.md"])
    rows = store.promote(golden, tmp_path / "candidates.jsonl")
    assert [r["question"] for r in rows] == ["How do I rotate API tokens?"]
    assert rows[0]["needs_review"] is True


def test_percentile():
    xs = list(range(1, 101))
    assert percentile(xs, 50) in (50, 51) and percentile(xs, 95) in (95, 96) and percentile([], 95) == 0.0


def test_api_metrics_and_feedback(tmp_path, monkeypatch):
    Index(load_directory(ROOT / "data/docs"), HashingEmbedder()).save(tmp_path / "idx")
    monkeypatch.setenv("RAGFORGE_INDEX", str(tmp_path / "idx"))
    monkeypatch.setenv("RAGFORGE_OFFLINE", "1")
    monkeypatch.setenv("RAGFORGE_FEEDBACK", str(tmp_path / "fb.jsonl"))
    from ragforge import api

    api.get_pipeline.cache_clear()
    client = TestClient(api.app)
    client.post("/ask", json={"question": "Is Lumen SOC 2 certified?"})
    client.post("/ask", json={"question": "What is the weather in Paris today?"})
    fb = client.post(
        "/feedback", json={"question": "q?x", "answer": "a", "helpful": False, "sources": ["api.md"]}
    )
    assert fb.status_code == 200
    text = client.get("/metrics").text
    assert "ragforge_requests_total{backend=" in text
    assert "ragforge_request_latency_seconds_bucket" in text
    assert "ragforge_refusal_rate" in text
    assert 'ragforge_feedback_total{helpful="false"}' in text
    assert len(FeedbackStore(tmp_path / "fb.jsonl").all()) == 1
