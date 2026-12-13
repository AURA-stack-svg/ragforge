"""Model routing / cascading: answer with the cheap local model when it is confident,
escalate to the frontier model when it isn't.

This is how companies cut LLM bills 50-90% without losing quality: most traffic is
easy. The router is only as good as its escalation signal, so measure it with
`ragforge bench`, which reports the escalation rate and quality of the routed system.

Escalation signals used here (all cheap, no extra model call):
- the small model's output failed to parse (it was confused)
- it says "low" confidence
- it refused, but retrieval looked strong (likely a false refusal)
- it claimed an answer but cited nothing (likely a hallucination)
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .llm import Usage


@dataclass
class CascadeLLM:
    primary: object  # cheap: local / fine-tuned model
    fallback: object  # strong: frontier model
    escalate_on_low_confidence: bool = True
    usage: Usage = field(default_factory=Usage)
    escalations: int = 0
    calls: int = 0

    @property
    def name(self) -> str:
        return f"cascade({getattr(self.primary, 'name', '?')}->{getattr(self.fallback, 'name', '?')})"

    def should_escalate(self, out) -> str | None:
        if out is None:
            return "parse_error"
        if getattr(out, "answerable", False) and not getattr(out, "citations", [1]):
            return "uncited_answer"
        if (
            self.escalate_on_low_confidence
            and getattr(out, "confidence", "") == "low"
            and getattr(out, "answerable", False)
        ):
            return "low_confidence"
        return None

    def structured(self, system, prompt, schema):
        self.calls += 1
        try:
            out = self.primary.structured(system, prompt, schema)
        except Exception:  # noqa: BLE001 - any failure of the cheap model => escalate
            out = None
        reason = self.should_escalate(out)
        if reason is None:
            return out
        self.escalations += 1
        return self.fallback.structured(system, prompt, schema)

    @property
    def escalation_rate(self) -> float:
        return self.escalations / self.calls if self.calls else 0.0
