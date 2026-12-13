"""Benchmark several answer backends on the same eval set: quality, latency, cost.

This produces the table every model decision should be based on, e.g.:

| backend                 | refusal_acc | citation_prec | p50 ms | $/1k queries |
| claude-opus-5-5         | ...         | ...           | ...    | ...          |
| SmolLM2-135M (base)     | ...         | ...           | ...    | ~0 (self-hosted) |
| SmolLM2-135M + SFT      | ...         | ...           | ...    | ~0           |
| cascade(SFT -> Claude)  | ...         | ...           | ...    | ...          |
"""

from __future__ import annotations

import statistics
import time

from .evals import Case, run_eval
from .pipeline import RAGPipeline
from .retrieval import Index


def bench(
    index: Index,
    backends: dict[str, object],
    cases: list[Case],
    judge=None,
    k: int = 4,
    dump: dict | None = None,
) -> list[dict]:
    """backends maps a label to an LLM or a zero-arg factory. Factories are loaded one at a time and
    released afterwards, so several local models can be compared on an 8 GB laptop."""
    import gc

    rows = []
    for label, llm in backends.items():
        name = label
        if callable(llm) and not hasattr(llm, "structured"):  # a factory: label it by the model it builds
            llm = llm()
            name = getattr(llm, "name", label) if label != "offline" else "extractive-baseline"
        pipe = RAGPipeline(index, llm, k=k)
        latencies = []
        orig_ask = pipe.ask

        def timed(q, k=None, _orig=orig_ask, _lat=latencies):
            t = time.perf_counter()
            r = _orig(q, k)
            _lat.append((time.perf_counter() - t) * 1000)
            return r

        pipe.ask = timed
        result = run_eval(pipe, cases, judge)
        m = result["metrics"]
        usage = getattr(llm, "usage", None)
        cost = usage.cost_usd / len(cases) * 1000 if usage else 0.0
        row = {
            "backend": name,
            **{k2: m[k2] for k2 in ("refusal_accuracy", "citation_precision", "faithfulness")},
            "answer_accuracy": answer_accuracy(result["rows"]),
            "p50_ms": round(statistics.median(latencies)),
            "usd_per_1k": round(cost, 3),
        }
        if hasattr(llm, "escalation_rate"):
            row["escalation_rate"] = round(llm.escalation_rate, 3)
        rows.append(row)
        if dump is not None:
            dump[name] = [
                {
                    k2: r.get(k2)
                    for k2 in ("question", "answer", "expected_answerable", "predicted_answerable", "cited")
                }
                for r in result["rows"]
            ]
        del llm, pipe
        gc.collect()
    return rows


def answer_accuracy(rows: list[dict]) -> float:
    """Answerable questions: answered AND cited the right doc. Unanswerable: refused."""
    ok = []
    for r in rows:
        if r["expected_answerable"]:
            ok.append(r["predicted_answerable"] and r.get("citation_precision", 0) == 1.0)
        else:
            ok.append(not r["predicted_answerable"])
    return round(sum(ok) / len(ok), 3) if ok else 0.0


def to_markdown(rows: list[dict]) -> str:
    cols = list(rows[0])
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    lines += ["| " + " | ".join(str(r.get(c, "")) for c in cols) + " |" for r in rows]
    return "\n".join(lines)
