"""LLM layer: one tiny interface, a Claude implementation and an offline fake.

Everything above this file asks for *structured* output (a Pydantic model),
never free text. That is what makes answers checkable and evals cheap.
"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from pathlib import Path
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
        self.name = model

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
    name: str = "extractive-baseline"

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

    def _fake_Rewrite(self, prompt, schema):
        q = self._tag(prompt, "question")
        return schema(queries=[q.lower().rstrip("?")], sub_questions=[], hypothetical_answer=q)

    def _fake_QAPairs(self, prompt, schema):
        passage = re.search(r"<passage[^>]*>(.*?)</passage>", prompt, re.DOTALL).group(1)
        sentences = [s for s in re.split(r"(?<=[.!?])\s+", passage) if len(s.split()) > 5][:3]
        pairs = [
            {
                "question": "What does the documentation say about " + " ".join(s.split()[:5]).lower() + "?",
                "answer": s,
            }
            for s in sentences
        ]
        return schema.model_validate({"pairs": pairs})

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


# ------------------------------------------------------------- open models


def _salvage(text: str, schema: type[T]) -> T:
    """Small models often wrap or break JSON. Try hard before giving up:
    1) parse the first {...} block, 2) fall back to a best-effort RAGAnswer."""
    import json

    m = re.search(r"\{.*\}", text, re.DOTALL)
    if m:
        try:
            return schema.model_validate(json.loads(m.group(0)))
        except Exception:  # noqa: BLE001, S110 - fall through to the heuristic parse below
            pass
    if schema.__name__ == "RAGAnswer":
        refused = "don't know" in text.lower() or not text.strip()
        cites = sorted({int(c) for c in re.findall(r"\[(\d+)\]", text)})
        return schema(
            answer=text.strip()[:600] or "I don't know based on the provided documents.",
            citations=cites,
            confidence="low",
            answerable=not refused,
        )
    raise ValueError(f"could not parse {schema.__name__} from model output: {text[:200]!r}")


class HFLocalLLM:
    """Run an open-weight model (optionally + a LoRA adapter) in-process with transformers.

    Good for evaluation and offline use. For serving traffic use vLLM/Ollama via
    `OpenAICompatLLM`, which batches requests and is 10-20x faster.
    """

    def __init__(
        self,
        base: str,
        adapter: str | None = None,
        device: str | None = None,
        max_new_tokens: int = 160,
        quantize_int8: bool = False,
    ):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch = torch
        self.device = device or (
            "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
        )
        # adapter may be a stack, merged in order: "runs/sft,runs/dpo" (DPO was trained on top of SFT)
        adapters = [a for a in (adapter or "").split(",") if a]
        self.tok = AutoTokenizer.from_pretrained(adapters[0] if adapters else base)
        # fp16 on GPU halves memory (a 1.5B model: ~3 GB instead of ~6 GB); fp32 on CPU for speed/accuracy
        half = self.device != "cpu" and not quantize_int8
        model = AutoModelForCausalLM.from_pretrained(base, dtype=torch.float16 if half else torch.float32)
        for ad in adapters:
            from peft import PeftModel

            model = PeftModel.from_pretrained(model, ad).merge_and_unload()
        if quantize_int8:
            from .models.quantize import int8_dynamic

            model, self.device = int8_dynamic(model), "cpu"
        self.model = model.to(self.device).eval()
        self.max_new_tokens = max_new_tokens
        self.name = f"{base.split('/')[-1]}{''.join('+' + Path(a).name for a in adapters)}{'-int8' if quantize_int8 else ''}"
        self.usage = Usage()

    def generate(self, system: str, prompt: str) -> str:
        msgs = [{"role": "system", "content": system}, {"role": "user", "content": prompt}]
        ids = self.tok.apply_chat_template(
            msgs, add_generation_prompt=True, return_tensors="pt", return_dict=True
        ).to(self.device)
        start = time.perf_counter()
        with self.torch.no_grad():
            out = self.model.generate(
                **ids, max_new_tokens=self.max_new_tokens, do_sample=False, pad_token_id=self.tok.eos_token_id
            )
        new = out[0, ids["input_ids"].shape[1] :]
        self.usage.add("local", ids["input_ids"].shape[1], len(new), time.perf_counter() - start)
        return self.tok.decode(new, skip_special_tokens=True)

    def structured(self, system: str, prompt: str, schema: type[T]) -> T:
        return _salvage(self.generate(system, prompt), schema)


class OpenAICompatLLM:
    """Talk to a self-hosted open model through the OpenAI-compatible HTTP API that
    vLLM, Ollama, llama.cpp-server, TGI and SGLang all expose.

        vllm serve ./runs/merged --max-model-len 4096          # GPU server
        ollama create ragforge -f runs/Modelfile && ollama serve   # laptop

    `response_format=json_schema` turns on *constrained decoding*: the server masks
    tokens that would break the schema, so even tiny models return valid JSON.
    """

    def __init__(
        self,
        base_url: str = "http://localhost:8000/v1",
        model: str = "ragforge",
        api_key: str = "not-needed",
        timeout: float = 120.0,
    ):
        import httpx

        self.http = httpx.Client(
            base_url=base_url, timeout=timeout, headers={"Authorization": f"Bearer {api_key}"}
        )
        self.model, self.name, self.usage = model, f"served:{model}", Usage()

    def structured(self, system: str, prompt: str, schema: type[T]) -> T:
        start = time.perf_counter()
        r = self.http.post(
            "/chat/completions",
            json={
                "model": self.model,
                "temperature": 0,
                "messages": [{"role": "system", "content": system}, {"role": "user", "content": prompt}],
                "response_format": {
                    "type": "json_schema",
                    "json_schema": {"name": schema.__name__, "schema": strict_schema(schema)},
                },
            },
        )
        r.raise_for_status()
        data = r.json()
        u = data.get("usage", {})
        self.usage.add(
            "local", u.get("prompt_tokens", 0), u.get("completion_tokens", 0), time.perf_counter() - start
        )
        return _salvage(data["choices"][0]["message"]["content"], schema)
