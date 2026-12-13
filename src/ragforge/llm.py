"""LLM layer: one tiny interface, a Claude implementation and an offline fake.

Everything above this file asks for *structured* output (a Pydantic model),
never free text. That is what makes answers checkable and evals cheap.
"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from typing import Protocol, TypeVar

from pydantic import BaseModel

T = TypeVar("T", bound=BaseModel)

DEFAULT_MODEL = "claude-opus-5-5"
JUDGE_MODEL = "claude-sonnet-5-5"
# USD per million tokens (input, output) - used for cost reporting only.
PRICES = {
    "claude-opus-5-5": (4.0, 20.0),
    "claude-sonnet-5-5": (2.0, 10.0),
    "claude-haiku-5-5": (0.10, 0.50),
}


@dataclass
class Usage:
    input_tokens: int = 0
    output_tokens: int = 0
    calls: int = 0
    latency_s: float = 0.0
    cost_usd: float = 0.0

    def add(self, model: str, inp: int, out: int, latency: float) -> None:
        pin, pout = PRICES.get(model, (0.0, 0.0))
        self.input_tokens += inp
        self.output_tokens += out
        self.calls += 1
        self.latency_s += latency
        self.cost_usd += inp / 1e6 * pin + out / 1e6 * pout


class RefusalError(RuntimeError):
    pass


class LLM(Protocol):
    usage: Usage

    def structured(self, system: str, prompt: str, schema: type[T]) -> T: ...


def strict_schema(schema: type[BaseModel]) -> dict:
    """Pydantic JSON schema, tightened for structured outputs (no extra keys)."""
    s = schema.model_json_schema()

    def tighten(node: dict) -> None:
        if node.get("type") == "object":
            node["additionalProperties"] = False
            node["required"] = list(node.get("properties", {}))
        for v in node.get("properties", {}).values():
            tighten(v)
        if isinstance(node.get("items"), dict):
            tighten(node["items"])
        for v in node.get("$defs", {}).values():
            tighten(v)

    tighten(s)
    return s


class ClaudeLLM:
    def __init__(self, model: str = DEFAULT_MODEL, effort: str = "medium", client=None):
        import anthropic

        self.model = model
        self.effort = effort
        self.client = client or anthropic.Anthropic()  # ANTHROPIC_API_KEY or `ant auth login`
        self.usage = Usage()

    def structured(self, system: str, prompt: str, schema: type[T]) -> T:
        start = time.perf_counter()
        response = self.client.beta.messages.create(
            model=self.model,
            max_tokens=16000,
            system=system,
            messages=[{"role": "user", "content": prompt}],
            output_config={
                "effort": self.effort,
                "format": {"type": "json_schema", "schema": strict_schema(schema)},
            },
            # If a safety classifier declines, the API retries on a fallback model
            # inside the same call instead of failing the request.
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",
        )
        self.usage.add(
            self.model,
            response.usage.input_tokens,
            response.usage.output_tokens,
            time.perf_counter() - start,
        )
        if response.stop_reason == "refusal":
            raise RefusalError(getattr(response.stop_details, "explanation", None) or "refused")
        if response.stop_reason == "max_tokens":
            raise RuntimeError("response truncated at max_tokens")
        text = next(b.text for b in response.content if b.type == "text")
        return schema.model_validate_json(text)


# ------------------------------------------------------------------ offline


WORD = re.compile(r"[a-z0-9]+")


def _overlap(a: str, b: str) -> float:
    wa, wb = set(WORD.findall(a.lower())), set(WORD.findall(b.lower()))
    return len(wa & wb) / max(len(wa), 1)


@dataclass
class FakeLLM:
    """Deterministic stand-in so tests and CI run without an API key or cost.

    It answers by extracting the best-matching sentence from the provided
    context, which is a useful *extractive baseline* to compare Claude against.
    """

    usage: Usage = field(default_factory=Usage)

    def structured(self, system: str, prompt: str, schema: type[T]) -> T:
        self.usage.calls += 1
        handler = getattr(self, f"_fake_{schema.__name__}", None)
        if handler is None:
            raise NotImplementedError(f"FakeLLM has no handler for {schema.__name__}")
        return handler(prompt, schema)

    @staticmethod
    def _docs(prompt: str) -> list[tuple[int, str]]:
        return [
            (int(m.group(1)), m.group(2))
            for m in re.finditer(r'<document index="(\d+)"[^>]*>(.*?)</document>', prompt, re.DOTALL)
        ]

    @staticmethod
    def _tag(prompt: str, tag: str) -> str:
        m = re.search(rf"<{tag}>(.*?)</{tag}>", prompt, re.DOTALL)
        return m.group(1).strip() if m else ""

    def _fake_RAGAnswer(self, prompt, schema):
        question = self._tag(prompt, "question")
        best = (0.0, None, "")
        for idx, text in self._docs(prompt):
            for sentence in re.split(r"(?<=[.!?])\s+", text.strip()):
                score = _overlap(question, sentence)
                if score > best[0]:
                    best = (score, idx, sentence)
        if best[1] is None or best[0] < 0.34:
            return schema(
                answer="I don't know based on the provided documents.",
                citations=[],
                confidence="low",
                answerable=False,
            )
        conf = "high" if best[0] > 0.6 else "medium"
        return schema(answer=f"{best[2]} [{best[1]}]", citations=[best[1]], confidence=conf, answerable=True)

    def _fake_Judgement(self, prompt, schema):
        answer = self._tag(prompt, "answer")
        context = " ".join(t for _, t in self._docs(prompt))
        support = _overlap(re.sub(r"\[\d+\]", "", answer), context)
        score = max(1, min(5, round(support * 5)))
        return schema(
            reasoning=f"{support:.0%} of answer words appear in the context.",
            faithfulness=score,
            relevant=support > 0.3,
        )
