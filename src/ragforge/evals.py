"""Eval harness: retrieval metrics, refusal accuracy, citation precision and
LLM-as-judge faithfulness. Produces a JSON + Markdown report and a pass/fail
verdict against thresholds so CI can block regressions.
"""

from __future__ import annotations

import json
import statistics
from dataclasses import dataclass
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

from .llm import LLM
from .pipeline import RAGPipeline, build_prompt

JUDGE_SYSTEM = """You grade answers produced by a retrieval-augmented system.
Judge only against the documents shown, not your own knowledge.
faithfulness: 5 = every claim is supported by the documents, 3 = mostly supported
with minor unsupported detail, 1 = contradicts or invents facts.
relevant: true if the answer addresses the question.
Write your reasoning before the scores."""


class Judgement(BaseModel):
    model_config = ConfigDict(extra="forbid")
    reasoning: str
    faithfulness: int = Field(description="1 to 5")
    relevant: bool


@dataclass
class Case:
    question: str
    expected_sources: list[str]
    answerable: bool = True


DEFAULT_THRESHOLDS = {
    "hit_rate": 0.85,
    "mrr": 0.6,
    "refusal_accuracy": 0.8,
    "citation_precision": 0.8,
    "faithfulness": 3.5,
}


def load_cases(path: str | Path) -> list[Case]:
    return [Case(**json.loads(line)) for line in Path(path).read_text().splitlines() if line.strip()]


def run_eval(
    pipeline: RAGPipeline, cases: list[Case], judge: LLM | None = None, thresholds: dict | None = None
) -> dict:
    thresholds = {**DEFAULT_THRESHOLDS, **(thresholds or {})}
    rows = []
    for case in cases:
        res = pipeline.ask(case.question)
        retrieved = [s.source for s in res.retrieved]
        row = {
            "question": case.question,
            "answer": res.answer,
            "expected_answerable": case.answerable,
            "predicted_answerable": res.answerable,
            "retrieved": retrieved,
            "cited": [s.source for s in res.citations],
        }
        if case.answerable:
            ranks = [i for i, s in enumerate(retrieved, 1) if s in case.expected_sources]
            row["hit"] = bool(ranks)
            row["rr"] = 1 / ranks[0] if ranks else 0.0
            if res.citations:
                row["citation_precision"] = sum(s in case.expected_sources for s in row["cited"]) / len(
                    row["cited"]
                )
            if judge is not None and res.answerable:
                hits = pipeline.index.search(case.question, k=pipeline.k)
                prompt = build_prompt(case.question, hits) + f"\n\n<answer>{res.answer}</answer>"
                j = judge.structured(JUDGE_SYSTEM, prompt, Judgement)
                row["faithfulness"], row["relevant"], row["judge_reasoning"] = (
                    j.faithfulness,
                    j.relevant,
                    j.reasoning,
                )
        rows.append(row)

    def mean(key, subset=rows):
        vals = [r[key] for r in subset if key in r]
        return round(statistics.fmean(vals), 3) if vals else None

    metrics = {
        "cases": len(rows),
        "hit_rate": mean("hit"),
        "mrr": mean("rr"),
        "refusal_accuracy": round(
            statistics.fmean(r["expected_answerable"] == r["predicted_answerable"] for r in rows), 3
        )
        if rows
        else None,
        "citation_precision": mean("citation_precision"),
        "faithfulness": mean("faithfulness"),
    }
    failures = {
        k: (metrics[k], t) for k, t in thresholds.items() if metrics.get(k) is not None and metrics[k] < t
    }
    return {
        "metrics": metrics,
        "thresholds": thresholds,
        "passed": not failures,
        "failures": failures,
        "rows": rows,
    }


def write_report(result: dict, out_dir: str | Path, usage=None) -> Path:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "eval.json").write_text(json.dumps(result, indent=2))
    lines = [
        "# RAGForge eval report",
        "",
        f"**Result:** {'PASS' if result['passed'] else 'FAIL'}",
        "",
        "| metric | value | threshold |",
        "|---|---|---|",
    ]
    for k, v in result["metrics"].items():
        lines.append(f"| {k} | {v} | {result['thresholds'].get(k, '')} |")
    if usage is not None:
        lines += [
            "",
            (
                f"LLM calls: {usage.calls}, tokens in/out: {usage.input_tokens}/{usage.output_tokens}, "
                f"est. cost: ${usage.cost_usd:.4f}"
            ),
        ]
    lines += ["", "## Misses", ""]
    for r in result["rows"]:
        if not r.get("hit", True) or r["expected_answerable"] != r["predicted_answerable"]:
            lines.append(
                f"- **{r['question']}** -> retrieved {r['retrieved'][:3]}, answerable={r['predicted_answerable']}"
            )
    path = out / "eval.md"
    path.write_text("\n".join(lines) + "\n")
    return path
