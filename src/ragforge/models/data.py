"""Training data for fine-tuning a small model to be a RAGForge answerer.

Three datasets, three techniques:

1. **Synthetic data generation** (`synthesize`): a stronger *teacher* model (local Qwen2.5-1.5B by default, or Claude)
   reads each chunk and writes question/answer pairs. This is sequence-level
   distillation, the most common way companies make small models good at one task.
2. **SFT examples** (`build_sft`): chat-formatted (system, user = retrieved context +
   question, assistant = the JSON answer). Includes *unanswerable* examples where the
   right source is deliberately removed from the context, so the model learns to refuse.
3. **Preference pairs** (`build_preferences`): (prompt, chosen, rejected) for DPO. The
   rejected answers are realistic failure modes: no citation, wrong citation, a
   hallucinated answer when it should refuse, refusing when it should answer.

Leakage control: anything too similar to an eval question is dropped, otherwise
your eval numbers measure memorisation, not skill.
"""

from __future__ import annotations

import json
import random
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

from ..llm import LLM
from ..pipeline import SYSTEM_PROMPT, build_prompt
from ..retrieval import Index, tokenize

IDK = "I don't know based on the provided documents."


class QAPair(BaseModel):
    model_config = ConfigDict(extra="forbid")
    question: str
    answer: str = Field(description="Short answer, fully supported by the passage.")


class QAPairs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    pairs: list[QAPair]


SYNTH_SYSTEM = """You create training data for a question-answering model.
From the passage, write 3 diverse questions a customer might really ask, each with
a short answer fully supported by the passage. Vary phrasing (casual, formal, terse).
Never use facts that are not in the passage."""


def load_jsonl(path: str | Path) -> list[dict]:
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def write_jsonl(rows: list[dict], path: str | Path) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return p


def _jaccard(a: str, b: str) -> float:
    x, y = set(tokenize(a)), set(tokenize(b))
    return len(x & y) / max(len(x | y), 1)


def drop_leaks(rows: list[dict], eval_questions: list[str], threshold: float = 0.6) -> list[dict]:
    return [r for r in rows if all(_jaccard(r["question"], q) < threshold for q in eval_questions)]


def synthesize(index: Index, teacher: LLM, per_chunk: int = 3) -> list[dict]:
    """Teacher writes QA pairs per chunk (needs an API key; costs roughly $0.01 per chunk)."""
    rows = []
    for c in index.chunks:
        out = teacher.structured(
            SYNTH_SYSTEM, f'<passage source="{c.source}">{c.embed_text}</passage>', QAPairs
        )
        rows += [
            {"question": p.question, "answer": p.answer, "source": c.source} for p in out.pairs[:per_chunk]
        ]
    return rows


def _answer_json(answer: str, citations: list[int], answerable: bool, confidence: str) -> str:
    return json.dumps(
        {"answer": answer, "citations": citations, "confidence": confidence, "answerable": answerable}
    )


def _example(index: Index, row: dict, k: int, rng: random.Random, force_unanswerable: bool = False):
    """Returns (messages_without_answer, chosen_json, meta)."""
    hits = index.search(row["question"], k=k + 3)
    source = row.get("source") or ""
    if force_unanswerable or not source:
        hits = [h for h in hits if h.chunk.source != source][:k]  # remove the evidence
        prompt = build_prompt(row["question"], hits)
        return prompt, _answer_json(IDK, [], False, "low"), {"answerable": False, "hits": hits}
    hits = hits[:k]
    idx = next((i for i, h in enumerate(hits, 1) if h.chunk.source == source), None)
    if idx is None:  # retrieval missed: inject the best chunk from the right source at a random slot
        src_chunks = [c for c in index.chunks if c.source == source]
        best = max(src_chunks, key=lambda c: _jaccard(row["question"], c.embed_text))
        from ..retrieval import Hit

        idx = rng.randint(1, len(hits))
        hits[idx - 1] = Hit(best, 0.0, 0.0, 0.0)
    prompt = build_prompt(row["question"], hits)
    return (
        prompt,
        _answer_json(f"{row['answer']} [{idx}]", [idx], True, "high"),
        {"answerable": True, "idx": idx, "hits": hits},
    )


def build_sft(
    index: Index, rows: list[dict], k: int = 4, unanswerable_ratio: float = 0.25, seed: int = 0
) -> list[dict]:
    rng = random.Random(seed)

    def chat(prompt: str, answer: str) -> dict:
        return {
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
                {"role": "assistant", "content": answer},
            ]
        }

    out = []
    for row in rows:
        prompt, answer, _ = _example(index, row, k, rng)  # unanswerable automatically if no source
        out.append(chat(prompt, answer))
        if row.get("source") and rng.random() < unanswerable_ratio:
            prompt, answer, _ = _example(index, row, k, rng, force_unanswerable=True)
            out.append(chat(prompt, answer))
    rng.shuffle(out)
    return out


def build_preferences(index: Index, rows: list[dict], k: int = 4, seed: int = 0) -> list[dict]:
    rng = random.Random(seed)
    out = []
    for row in rows:
        prompt, chosen, meta = _example(index, row, k, rng)
        if meta["answerable"]:
            wrong = rng.choice([i for i in range(1, k + 1) if i != meta["idx"]] or [meta["idx"]])
            rejects = [
                _answer_json(row["answer"], [], True, "high"),  # no citation
                _answer_json(f"{row['answer']} [{wrong}]", [wrong], True, "high"),  # wrong citation
                _answer_json(IDK, [], False, "low"),  # refuses an answerable question
                f"Here is the answer: {chosen}",  # prose around the JSON: breaks the parser
                chosen[: len(chosen) // 2],  # cut off mid-way
            ]
        else:
            rejects = [_answer_json("Yes, Lumen supports that. [1]", [1], True, "high")]  # hallucination
        for rejected in rejects:
            out.append(
                {
                    "prompt": [
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "user", "content": prompt},
                    ],
                    "chosen": [{"role": "assistant", "content": chosen}],
                    "rejected": [{"role": "assistant", "content": rejected}],
                }
            )
    rng.shuffle(out)
    return out
