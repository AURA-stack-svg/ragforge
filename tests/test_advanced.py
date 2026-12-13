"""Tests for advanced retrieval, routing, data building and the model-level code.

Fast tests run everywhere (CPU, tiny tensors). Tests marked `slow` download small
Hugging Face models; run them with `pytest -m slow`.
"""

import json
from pathlib import Path

import pytest
import torch

from ragforge.bench import answer_accuracy, bench
from ragforge.cache import SemanticCache
from ragforge.chunking import load_directory, read_pdf
from ragforge.evals import load_cases
from ragforge.llm import FakeLLM, OpenAICompatLLM, _salvage
from ragforge.models import gpt
from ragforge.models.data import build_preferences, build_sft, drop_leaks, load_jsonl
from ragforge.models.lora import LoRALinear, apply_lora, merge_all, trainable_report
from ragforge.models.quantize import Int8Linear, model_size_mb, quant_error, quantize_model_scratch
from ragforge.pipeline import RAGAnswer, RAGPipeline
from ragforge.query import fused_search
from ragforge.rerank import OverlapReranker
from ragforge.retrieval import HashingEmbedder, Index
from ragforge.router import CascadeLLM

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def index():
    return Index(load_directory(ROOT / "data/docs"), HashingEmbedder())


# ----------------------------------------------------------- retrieval stack


def test_qdrant_matches_numpy(index):
    from ragforge.vectordb import QdrantIndex

    q = QdrantIndex(index.chunks, index.embedder, index.vectors)
    query = "How often are encryption keys rotated?"
    assert q.search(query, k=1)[0].chunk.id == index.search(query, k=1)[0].chunk.id
    filtered = q.filter_sources(query, ["api.md"], k=3)
    assert filtered and all(cid.startswith("api.md") for cid, _ in filtered)


def test_reranker_in_pipeline(index):
    p = RAGPipeline(index, FakeLLM(), k=3, reranker=OverlapReranker())
    hits = p.retrieve("What does error LMN-422 mean?")
    assert len(hits) == 3 and hits[0].chunk.source == "api.md"


class _Rewriter:
    """What a real rewriter model returns for a paraphrased question (fixed here, so the test is offline)."""

    def structured(self, system, prompt, schema):
        return schema(
            queries=["annual plan refund policy"],
            sub_questions=[],
            hypothetical_answer="Annual plans can be refunded pro-rata within the first 60 days.",
        )


def test_query_rewrite_fixes_paraphrase_miss(index):
    q = "Can I get my money back on a yearly plan?"
    # "money back" shares no keyword with "refund": plain hybrid search misses the refunds doc...
    plain = [h.chunk.source for h in RAGPipeline(index, FakeLLM(), k=3).retrieve(q)]
    assert "refunds.md" not in plain
    # ...and query rewriting (multi-query + HyDE, fused with RRF) brings it back.
    rewritten = [h.chunk.source for h in RAGPipeline(index, FakeLLM(), k=3, rewriter=_Rewriter()).retrieve(q)]
    assert "refunds.md" in rewritten
    assert fused_search(index, ["refund", "annual plan refund"], k=2)


def test_semantic_cache(index):
    cache = SemanticCache(HashingEmbedder(), threshold=0.9)
    p = RAGPipeline(index, FakeLLM(), cache=cache)
    first = p.ask("Is Lumen SOC 2 certified?")
    second = p.ask("Is Lumen SOC 2 certified?")
    assert not first.cached and second.cached and second.answer == first.answer
    assert cache.get("What is the bug bounty reward?") is None
    assert cache.hit_rate == pytest.approx(1 / 3)  # miss, hit, miss


def _make_pdf(path: Path, pages: list[str]) -> None:
    from pypdf import PdfWriter
    from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

    w = PdfWriter()
    font = DictionaryObject(
        {
            NameObject("/Type"): NameObject("/Font"),
            NameObject("/Subtype"): NameObject("/Type1"),
            NameObject("/BaseFont"): NameObject("/Helvetica"),
        }
    )
    for text in pages:
        page = w.add_blank_page(612, 792)
        stream = DecodedStreamObject()
        stream.set_data(f"BT /F1 12 Tf 72 720 Td ({text}) Tj ET".encode())
        page[NameObject("/Contents")] = w._add_object(stream)
        page[NameObject("/Resources")] = DictionaryObject(
            {NameObject("/Font"): DictionaryObject({NameObject("/F1"): w._add_object(font)})}
        )
    with open(path, "wb") as f:
        w.write(f)


def test_pdf_ingestion(tmp_path):
    _make_pdf(tmp_path / "policy.pdf", ["Laptops are replaced every three years.", "Travel needs approval."])
    text = read_pdf(tmp_path / "policy.pdf")
    assert "# Page 1" in text and "three years" in text and "# Page 2" in text
    chunks = load_directory(tmp_path)
    assert {c.heading for c in chunks} == {"Page 1", "Page 2"}


# ------------------------------------------------------------- open models


def test_salvage_parses_messy_small_model_output():
    out = _salvage(
        'Sure! {"answer": "A [1]", "citations": [1], "confidence": "high", "answerable": true} hope it helps',
        RAGAnswer,
    )
    assert out.citations == [1]
    loose = _salvage("The Growth plan costs $199 [2].", RAGAnswer)
    assert loose.citations == [2] and loose.answerable
    assert not _salvage("I don't know.", RAGAnswer).answerable


def test_openai_compatible_backend_uses_constrained_json():
    import httpx

    seen = {}

    def handler(request):
        seen.update(json.loads(request.content))
        body = {
            "choices": [
                {
                    "message": {
                        "content": '{"answer": "x [1]", "citations": [1], "confidence": '
                        '"high", "answerable": true}'
                    }
                }
            ],
            "usage": {"prompt_tokens": 10, "completion_tokens": 5},
        }
        return httpx.Response(200, json=body)

    llm = OpenAICompatLLM()
    llm.http = httpx.Client(base_url="http://x/v1", transport=httpx.MockTransport(handler))
    assert llm.structured("s", "p", RAGAnswer).citations == [1]
    assert seen["response_format"]["type"] == "json_schema" and seen["temperature"] == 0


def test_cascade_escalates_only_when_needed():
    class Fixed:
        def __init__(self, out):
            self.out, self.calls = out, 0

        def structured(self, *a):
            self.calls += 1
            if isinstance(self.out, Exception):
                raise self.out
            return self.out

    good = RAGAnswer(answer="a [1]", citations=[1], confidence="high", answerable=True)
    uncited = RAGAnswer(answer="a", citations=[], confidence="high", answerable=True)
    strong = Fixed(good)
    for primary, escalated in ((Fixed(good), False), (Fixed(uncited), True), (Fixed(ValueError()), True)):
        c = CascadeLLM(primary, strong)
        c.structured("s", "p", RAGAnswer)
        assert (c.escalations == 1) is escalated


def test_bench_table(index):
    rows = bench(index, {"baseline": FakeLLM()}, load_cases(ROOT / "evals/golden.jsonl"))
    assert rows[0]["backend"] == "baseline" and 0 <= rows[0]["answer_accuracy"] <= 1
    assert answer_accuracy([{"expected_answerable": False, "predicted_answerable": False}]) == 1.0


# --------------------------------------------------------------- data


def test_training_data_has_refusals_and_hard_negatives(index):
    rows = load_jsonl(ROOT / "data/train/seed_qa.jsonl")
    sft = build_sft(index, rows)
    answers = [json.loads(r["messages"][-1]["content"]) for r in sft]
    assert any(not a["answerable"] for a in answers) and any(a["answerable"] for a in answers)
    assert all(a["citations"] for a in answers if a["answerable"])
    prefs = build_preferences(index, rows)
    assert all(p["chosen"][0]["content"] != p["rejected"][0]["content"] for p in prefs)


def test_leakage_filter():
    rows = [{"question": "What does error LMN-422 mean?"}, {"question": "How many seats on Starter?"}]
    assert [r["question"] for r in drop_leaks(rows, ["What does error LMN-422 mean exactly?"])] == [
        "How many seats on Starter?"
    ]


# --------------------------------------------------------- from scratch


def tiny_cfg(vocab):
    return gpt.GPTConfig(vocab_size=vocab, block_size=32, n_layer=2, n_head=2, n_embd=32, dropout=0.0)


def test_gpt_learns_and_generates():
    text = "the growth plan costs 199 dollars per month. " * 40
    tok = gpt.CharTokenizer(text)
    model, tok, hist = gpt.train(
        text, cfg=tiny_cfg(tok.vocab_size), steps=60, batch_size=8, device="cpu", log_every=30
    )
    assert hist[-1]["train_loss"] < 1.5  # random init ~ ln(vocab) ~ 2.9
    out = model.generate(torch.tensor([tok.encode("the ")]), 10)
    assert out.shape == (1, 14)


def test_causal_mask_blocks_future():
    model = gpt.GPT(tiny_cfg(10)).eval()
    a = torch.tensor([[1, 2, 3, 4]])
    b = torch.tensor([[1, 2, 3, 9]])  # differs only in the last token
    la, _ = model(a)
    lb, _ = model(b)
    assert torch.allclose(la[:, :3], lb[:, :3], atol=1e-6)  # earlier positions can't see the future


def test_distill_loss_is_zero_when_student_equals_teacher_and_alpha0():
    logits = torch.randn(2, 5, 7)
    targets = torch.randint(0, 7, (2, 5))
    assert gpt.distill_loss(logits, logits, targets, alpha=0.0).item() == pytest.approx(0.0, abs=1e-6)


def test_gpt_save_load(tmp_path):
    tok = gpt.CharTokenizer("abc")
    model = gpt.GPT(tiny_cfg(tok.vocab_size))
    gpt.save(model, tok, tmp_path / "m.pt")
    m2, t2 = gpt.load(tmp_path / "m.pt")
    assert t2.chars == tok.chars and m2.num_params() == model.num_params()


def test_lora_from_scratch():
    model = apply_lora(gpt.GPT(tiny_cfg(10)), r=2)
    rep = trainable_report(model)
    assert 0 < rep["trainable_pct"] < 20
    for m in model.modules():
        if isinstance(m, LoRALinear):
            torch.nn.init.normal_(m.B)  # pretend it was trained
    model.eval()
    x = torch.tensor([[1, 2, 3]])
    before = model(x)[0]
    merge_all(model)
    assert torch.allclose(before, model(x)[0], atol=1e-4)  # merged == unmerged


def test_quantization_from_scratch():
    assert quant_error(torch.randn(64, 64), 8)["rel_err_pct"] < 2
    assert (
        quant_error(torch.randn(64, 64), 4)["rel_err_pct"]
        > quant_error(torch.randn(64, 64), 8)["rel_err_pct"]
    )
    lin = torch.nn.Linear(64, 32)
    x = torch.randn(4, 64)
    assert torch.allclose(lin(x), Int8Linear(lin)(x), atol=0.05)
    model = gpt.GPT(gpt.GPTConfig(vocab_size=20, block_size=16, n_layer=2, n_head=2, n_embd=64))
    before = model_size_mb(model)
    assert model_size_mb(quantize_model_scratch(model)) < before


# ----------------------------------------------------------------- slow


@pytest.mark.slow
def test_local_hf_model_end_to_end(index, tmp_path):
    from ragforge.llm import HFLocalLLM
    from ragforge.models.sft import train_sft

    rows = build_sft(index, load_jsonl(ROOT / "data/train/seed_qa.jsonl")[:8])
    res = train_sft(rows, tmp_path / "sft", max_steps=2, batch_size=2)
    assert res["steps"] == 2 and (tmp_path / "sft" / "adapter_config.json").exists()
    llm = HFLocalLLM("HuggingFaceTB/SmolLM2-135M-Instruct", adapter=str(tmp_path / "sft"), max_new_tokens=40)
    r = RAGPipeline(index, llm, k=3).ask("How much does the Growth plan cost per month?")
    assert isinstance(r.answer, str) and r.backend.startswith("SmolLM2")


def test_wilson_interval_shrinks_with_more_questions():
    from ragforge.bench import wilson_halfwidth

    small, large = wilson_halfwidth(0.65, 17), wilson_halfwidth(0.65, 105)
    assert 0.2 < small < 0.3
    assert 0.08 < large < 0.1
    assert wilson_halfwidth(0.0, 0) == 0.0


def test_every_bench_backend_has_its_arguments(monkeypatch):
    """Each backend factory must only read options the bench parser defines (no model is loaded)."""
    import ragforge.llm as llm_mod
    from ragforge import cli

    built = []
    monkeypatch.setattr(llm_mod, "HFLocalLLM", lambda *a, **k: built.append((a, k)) or llm_mod.FakeLLM())
    names = (
        "offline,local,local-sft,local-dpo,local-distill,local-qwen,local-qwen-sft,local-sft-int8,local-large"
    )
    makers = cli.bench_makers(
        cli.build_parser().parse_args(["bench", "--backends", names, "--dpo-adapter", "d"])
    )
    for name in names.split(","):
        makers[name]()  # AttributeError here = a missing CLI argument
    assert len(built) == 8


def test_mcnemar_paired_test():
    from ragforge.bench import mcnemar_p

    a = [True] * 60 + [False] * 40
    assert mcnemar_p(a, a) == (0, 0, 1.0)
    b = [True] * 60 + [True] * 25 + [False] * 15  # b fixes 25 of a's misses, breaks none
    wins, losses, p = mcnemar_p(a, b)
    assert (wins, losses) == (25, 0) and p < 0.001
    c = a[:]  # 20 vs 13 disagreements: a real-looking gap that is still noise
    c[60:80] = [True] * 20
    c[:13] = [False] * 13
    assert mcnemar_p(a, c)[2] > 0.05
