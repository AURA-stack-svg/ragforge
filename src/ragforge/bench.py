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
    on_row=None,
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
            "accuracy_95ci": "±{:.2f}".format(wilson_halfwidth(answer_accuracy(result["rows"]), len(cases))),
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
        if on_row:
            on_row(rows)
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


def wilson_halfwidth(p: float, n: int, z: float = 1.96) -> float:
    """Half-width of the 95% Wilson score interval for a proportion.

    With 17 questions a score of 0.65 is really "somewhere between ~0.41 and ~0.83"; with 105 it
    narrows to about ±0.09. Two backends whose intervals overlap heavily are not clearly different.
    """
    if n == 0:
        return 0.0
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5) / denom
    return round(max(centre + half - p, p - (centre - half)), 3)


def mcnemar_p(a_correct: list[bool], b_correct: list[bool]) -> tuple[int, int, float]:
    """Paired test for two models on the same questions (exact McNemar).

    Only questions where the two disagree carry information. Returns (b_wins, a_wins, p_value); a small p
    means the difference is unlikely to be luck. With ~100 questions, a 5-point gap is usually not enough.
    """
    import math

    b_wins = sum(1 for x, y in zip(a_correct, b_correct, strict=True) if y and not x)
    a_wins = sum(1 for x, y in zip(a_correct, b_correct, strict=True) if x and not y)
    n, k = a_wins + b_wins, min(a_wins, b_wins)
    p = min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2**n) if n else 1.0
    return b_wins, a_wins, round(p, 4)


def to_markdown(rows: list[dict]) -> str:
    cols = list(rows[0])
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    lines += ["| " + " | ".join(str(r.get(c, "")) for c in cols) + " |" for r in rows]
    return "\n".join(lines)
