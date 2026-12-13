# RAGForge

[![ci](https://github.com/AURA-stack-svg/ragforge/actions/workflows/ci.yml/badge.svg)](https://github.com/AURA-stack-svg/ragforge/actions/workflows/ci.yml) ![python](https://img.shields.io/badge/python-3.12-blue) ![torch](https://img.shields.io/badge/PyTorch-2.x-ee4c2c) ![license](https://img.shields.io/badge/license-MIT-green)

**Production RAG, plus your own LLM: from a GPT written from scratch, to fine-tuning, alignment, distillation,
quantization and serving, benchmarked against a bigger model. 100% free: runs on a laptop, no API keys.**

👉 **Interactive explainer** in [`docs/`](docs/index.html): before/after answers from each model, training curves, and a live search demo. Open it with
`python3 -m http.server 8000 -d docs` and visit http://localhost:8000.

RAGForge answers questions about a document set with citations you can check. Then it asks the question every
AI team faces: *can a small model we own replace the expensive API call, and where does it break?* To answer it,
the repo builds the whole model-level stack:

```mermaid
flowchart TB
    subgraph app [Application: production RAG]
        D[Docs: Markdown, PDF] --> C[Heading-aware chunker]
        C --> IDX[(BM25 + vectors<br/>NumPy or Qdrant)]
        Q[Question] --> RW[Query rewriting<br/>multi-query, HyDE] --> IDX
        IDX --> RRF[RRF fusion] --> RR[Cross-encoder rerank] --> G{Relevance guard}
        G --> LLM[[Answer model<br/>structured JSON + citations]]
        Q -.-> SC[(Semantic cache)]
    end
    subgraph model [Model: build, train, compress, serve]
        GPT[GPT from scratch<br/>attention, LoRA, KD] --> DATA
        DATA[Training data<br/>seed + synthetic + leakage filter] --> SFT[LoRA / QLoRA SFT]
        SFT --> DPO[DPO alignment]
        SFT --> DIST[On-policy distillation]
        SFT --> MERGE[Merge adapter] --> QUANT[int8 / GGUF] --> SERVE[vLLM / Ollama<br/>OpenAI-compatible]
    end
    SERVE --> LLM
    LLM --> ROUTER{Cascade router<br/>small model first,<br/>Qwen2.5-1.5B on low confidence}
    ROUTER --> BENCH[Benchmark: quality vs latency vs $]
```

## Skills map: what's in here and where

### Model-level skills

| Skill | What this repo does | File |
|---|---|---|
| **Transformer internals** | GPT from scratch: tokenizer, causal self-attention with masking, pre-LN blocks, weight tying, AdamW + OneCycle, gradient clipping, top-k sampling, best-checkpoint early stopping | `models/gpt.py` |
| **LoRA from scratch** | `LoRALinear` (frozen W + scaled BA), injection into attention, trainable-parameter report, exact merge | `models/lora.py` |
| **Knowledge distillation from scratch** | Hinton KD loss: temperature-softened KL + hard-label CE | `models/gpt.py` |
| **Quantization from scratch** | Per-row absmax int8/int4, an `Int8Linear` layer, error analysis; compared with PyTorch dynamic int8 on size, latency and perplexity | `models/quantize.py` |
| **Training data engineering** | Hand-written seed set, synthetic QA generation with any teacher model (local Qwen by default), near-duplicate **leakage filter** against the eval set, forced-unanswerable examples, hard-negative preference pairs | `models/data.py` |
| **Supervised fine-tuning** | LoRA and **QLoRA** (4-bit NF4) SFT with TRL on SmolLM2 / Qwen, completion-only loss | `models/sft.py` |
| **Preference alignment** | **DPO** on rejected answers that drop citations, cite the wrong source, refuse wrongly or hallucinate | `models/dpo.py` |
| **Model distillation** | Sequence-level (teacher → synthetic data → student) and **on-policy GKD** (SmolLM2-360M teacher → 135M student) | `models/data.py`, `models/distill.py` |
| **Model serving** | Merge the adapter to safetensors, export for vLLM / llama.cpp GGUF / Ollama, and serve through any **OpenAI-compatible** endpoint with JSON-schema constrained decoding | `models/merge.py`, `llm.py` |
| **Inference optimization** | int8 weights, greedy decoding, latency p50, semantic cache | `models/quantize.py`, `cache.py` |
| **LLM routing** | Cascade: the small model answers first; escalate to a bigger free model (Qwen2.5-1.5B) on parse failure, missing citations or low confidence; track the escalation rate | `router.py` |
| **Benchmarking** | Base vs SFT vs SFT+DPO vs an 11× bigger model vs cascade: answer accuracy, refusal accuracy, citation precision, faithfulness, p50 latency, $/1k queries | `bench.py` |

### Application-level skills

| Skill | What this repo does | File |
|---|---|---|
| **Hybrid retrieval** | BM25 + dense embeddings fused with Reciprocal Rank Fusion | `retrieval.py` |
| **Vector database** | Qdrant (in-memory, local path or server), payload storage, metadata filtering | `vectordb.py` |
| **Reranking** | Cross-encoder (`ms-marco-MiniLM-L6-v2`) second stage | `rerank.py` |
| **Query transformation** | Multi-query rewriting, sub-question decomposition, HyDE, fused across queries | `query.py` |
| **Semantic caching** | Embedding-similarity cache with threshold and TTL, hit rate tracking | `cache.py` |
| **Document ingestion** | Markdown + PDF (page-aware), heading-aware chunking with overlap | `chunking.py` |
| **Structured outputs** | JSON-schema-constrained answers: `answer`, `citations`, `confidence`, `answerable` | `pipeline.py`, `llm.py` |
| **Hallucination control** | Relevance guard (skips the LLM entirely), citation validation, prompt-injection-safe context wrapping | `pipeline.py` |
| **Evals** | Hit rate, MRR, refusal accuracy, citation precision, LLM-as-judge faithfulness; **CI gates** | `evals.py` |
| **Serving** | FastAPI, Docker, Streamlit UI, pluggable backends (local / vLLM / Ollama / optional Claude) | `api.py`, `ui.py` |
| **Monitoring & drift** | Prometheus metrics, label-free drift signals (refusal rate, low-confidence rate, retrieval score), alert rules, Grafana dashboard | `monitoring.py`, `monitoring/` |
| **Load testing** | Concurrent users, p50/p95/p99 latency, throughput, error rate | `loadtest.py` |
| **Feedback loop** | 👍/👎 in the app and API; thumbs-down answers become candidate eval cases | `monitoring.py`, `ui.py` |

## Quickstart

```bash
uv sync --all-extras
uv run ragforge ingest data/docs
uv run ragforge model download                                         # trained adapters from the GitHub release
uv run ragforge ask "Can I get a refund on an annual plan?" --backend local \
    --base Qwen/Qwen2.5-0.5B-Instruct --adapter runs/sft-qwen2.5-0.5b    # the best model (89%)
uv run ragforge ask "What does error LMN-422 mean?" --offline           # no model at all: extractive baseline
uv run streamlit run src/ragforge/ui.py                                 # the app: switch models and compare
```

Everything is free by default. Any OpenAI-compatible server works too (`--backend served --base-url ...` for
Ollama, LM Studio or vLLM), and Claude is an optional paid backend (`--backend claude`).

### Where are the model weights?

Trained weights are **not committed to git**, on purpose: git stores every version of every file forever, so
binary weights bloat the repo for everyone who clones it, and GitHub rejects files over 100 MB. Instead:

- **LoRA adapters are tiny.** Fine-tuning only trains a few percent of the model, so each adapter is 19-35 MB, not the
  full 540 MB-2 GB model. The base model (SmolLM2-135M) is downloaded from Hugging Face as usual.
- **They're attached to a [GitHub Release](https://github.com/AURA-stack-svg/ragforge/releases/tag/v0.4.0)**
  (versioned binary downloads, outside git history). `ragforge model download` fetches and unpacks them into `runs/`.
- To publish new ones: `ragforge model package` writes `dist/*.tar.gz`, then attach them to a release.

### Build your own model

```bash
# 1. A GPT from scratch (~1 min on a laptop)
uv run ragforge model gpt-train --data data/docs --steps 600 --out runs/gpt

# 2. Training data: seed QA + (optional) teacher-generated synthetic QA, leakage-filtered
uv run ragforge data sft   --out data/train/sft.jsonl
uv run ragforge data prefs --out data/train/prefs.jsonl
uv run ragforge data synth --out data/train/synth.jsonl            # teacher: local Qwen (free)

# 3. Fine-tune, align, distill (8 GB Mac: add --batch-size 1 --grad-accum 4; CUDA: --qlora for bigger bases)
uv run ragforge model sft --out runs/sft --epochs 3                                        # 135M, ~5 min
uv run ragforge model dpo --data data/train/prefs.jsonl --adapter runs/sft --out runs/dpo --epochs 1
uv run ragforge model sft --base HuggingFaceTB/SmolLM2-360M-Instruct --out runs/sft-360m   # the teacher
uv run ragforge model distill --adapter runs/sft --teacher-adapter runs/sft-360m --out runs/distill
uv run ragforge model sft --base Qwen/Qwen2.5-0.5B-Instruct --out runs/sft-qwen --epochs 2 # ~8 min

# 4. Compress and serve
uv run ragforge model quantize --adapter runs/sft --data data/docs     # fp32 vs int8: size, latency, perplexity
uv run ragforge model merge    --adapter runs/sft --out runs/merged    # writes SERVING.md (vLLM, Ollama, GGUF)
vllm serve runs/merged --served-model-name ragforge                    # on a GPU box
uv run ragforge ask "..." --backend served --base-url http://localhost:8000/v1

# 5. Benchmark everything on the golden set
uv run ragforge bench --adapter runs/sft --dpo-adapter runs/dpo --distill-adapter runs/distill \
    --qwen-adapter runs/sft-qwen --dump docs/answers.json \
    --backends offline,local,local-sft,local-dpo,local-distill,local-qwen,local-qwen-sft,local-large,cascade
```

No GPU? [`notebooks/train_on_colab.ipynb`](notebooks/train_on_colab.ipynb) runs the whole pipeline on a free Colab T4.

## Results

### Every model on the same test (105 held-out questions, 8 GB MacBook, all free)

| answer model | answer accuracy (95% range) | refusal acc. | citation precision | p50 latency |
|---|---|---|---|---|
| extractive baseline (no model) | 0.77 ± 0.09 | 0.80 | 0.96 | 0 ms |
| SmolLM2-135M (base) | 0.02 ± 0.05 | 0.81 | n/a (never cites) | 281 ms |
| 135M + LoRA SFT | 0.69 ± 0.09 | 0.74 | 0.90 | 262 ms |
| 135M + SFT + DPO | 0.75 ± 0.09 | 0.82 | 0.92 | 286 ms |
| 135M + SFT + distilled from 360M SFT | 0.70 ± 0.09 | 0.75 | 0.91 | 266 ms |
| Qwen2.5-0.5B (base) | 0.12 ± 0.08 | 0.81 | 0.48 | 383 ms |
| **Qwen2.5-0.5B + LoRA SFT** | **0.89 ± 0.07** | **0.96** | 0.91 | 635 ms |
| Qwen2.5-1.5B (base, 3× bigger again) | 0.22 ± 0.09 | 0.81 | 0.43 | 1272 ms |
| cascade: 135M SFT+DPO → Qwen 1.5B | 0.75 ± 0.09 | 0.82 | 0.92 | 291 ms (2% escalated) |

Paired comparisons on the same questions (exact McNemar test, `bench.mcnemar_p`):

| comparison | fixed | broke | p | verdict |
|---|---|---|---|---|
| 0.5B + SFT vs 135M + SFT | 23 | 2 | < 0.001 | clearly better |
| 0.5B + SFT vs no-model baseline | 18 | 6 | 0.02 | the first model to beat the baseline |
| 135M SFT + DPO vs 135M SFT | 20 | 13 | 0.30 | better on average, not yet distinguishable from noise |
| 135M SFT + distill vs 135M SFT | 4 | 3 | 1.00 | no effect |

What this shows:

- **Fine-tuning matters more than size.** Untuned, the 1.5B model gets 22%; the fine-tuned 0.5B gets 89% and
  the fine-tuned 135M 69%. Base models know language but not this task's contract (JSON, cite the passage,
  refuse when the evidence is missing).
- **A bigger *fine-tuned* student is the biggest lever.** Same 130 training questions, same recipe, 0.5B instead of
  135M: +20 points and refusal accuracy from 0.74 to 0.96. It trains in 8 minutes on the laptop.
- **DPO, round two.** In v0.3 (40 prompts, β 0.1, pure DPO loss) it hit 100% on its training pairs but *cut* test
  accuracy from 65% to 47% by drifting off the JSON format. Fixed with 3× more prompts, broken-JSON rejects, β 0.3
  and an SFT term in the loss: now +6.6 points and refusals up from 0.74 to 0.82. With 33 disagreeing questions
  that is still within noise, which the paired test makes explicit.
- **Distillation from a fine-tuned teacher didn't add anything** on top of the student's own SFT. The 360M teacher
  isn't much better at this task than the 135M student after SFT, so there is little to transfer; distilling
  from the 0.5B model needs a shared tokenizer (a Qwen student) or sequence-level distillation.
- **The cascade barely escalates (2%).** The small model is confidently wrong: it says `high` and cites something
  on the questions it misses, so the confidence/citation trigger doesn't fire. A calibrated signal (token
  log-probs, or a small verifier) is the fix; until then, routing everything to the fine-tuned 0.5B is better.
- **The ± ranges matter.** With the old 17-question set every range was about ±0.22, wide enough to swallow
  most of these differences.

Reproduce: `uv run ragforge bench --adapter runs/sft-smollm2-135m --dpo-adapter runs/dpo-smollm2-135m --backends offline,local,local-sft,local-dpo,local-distill,local-qwen,local-qwen-sft,local-large,cascade`

### Quantization (SmolLM2-135M, CPU)

| variant | size | latency | perplexity |
|---|---|---|---|
| fp32 | 538 MB | 525 ms | 14.06 |
| **int8, from scratch** (per-row absmax) | **220 MB** | 841 ms | **14.16** |
| int8, PyTorch dynamic (per-tensor) | 249 MB | 624 ms | 23.82 |

The from-scratch per-row quantizer keeps quality (+0.7% perplexity) where per-tensor dynamic quantization loses
69%, at 2.4× smaller weights. It's slower because it dequantizes in Python; real int8 kernels (llama.cpp, vLLM,
bitsandbytes) remove that cost. That trade-off is the lesson.

### GPT from scratch

~820K parameters, char-level, trained on the docs in about 30 s on an M-series GPU. The tiny corpus makes
overfitting visible: train loss keeps falling while validation loss turns up, so `train()` keeps the best-validation
checkpoint (early stopping).

### Retrieval (offline, gated in CI)

On 105 questions over 78 chunks (hashing embedder, no model): hit rate@5 **0.99**, MRR **0.94**, citation
precision **0.96**. The bigger set exposed a real weakness the old one hid: *"Can I get my money back on a
yearly plan?"* shares no keyword with "refund" and lands on a retention chart ("look **back** 12 months"). Even a
sentence-transformer embedder misses it. Query rewriting (multi-query + HyDE) fixes it; there is now a
regression test for exactly this case.

### Serving under load (8 GB MacBook)

```bash
RAGFORGE_OFFLINE=1 RAGFORGE_CACHE=0 uv run ragforge serve &
uv run ragforge loadtest --concurrency 16 --requests 1000
```

| setup | throughput | p50 | p95 | p99 | errors |
|---|---|---|---|---|---|
| retrieval + guard, no cache | 857 req/s | 8 ms | 40 ms | 150 ms | 0 / 1000 |
| with semantic cache (67% hits) | 711 req/s | 8 ms | 34 ms | 527 ms | 0 / 1000 |

The retrieval layer is not the bottleneck: a fine-tuned 135M model adds ~300 ms per answer, so production
throughput is set by the model server (batching in vLLM), not by the API. The cache run shows why p99 matters:
the first request for each question pays the full price, which an average would hide.

### Monitoring

`GET /metrics` exposes request counts by outcome and model, a latency histogram, the best retrieval score per
question, feedback counts, and rolling drift rates over the last 200 answers. Nothing in production has labels,
so drift is read from signals the system already produces: if the refusal rate climbs far above the ~20%
unanswerable share of the eval set, or the median retrieval score falls, the questions or the documents changed.
`docker compose -f docker-compose.monitoring.yml up` starts the API with Prometheus (alert rules in
`monitoring/alerts.yml`) and a preloaded Grafana dashboard. User 👎 feedback goes to `feedback/feedback.jsonl`, and
`ragforge feedback promote` turns it into candidate eval cases to label.

## Project layout

```
src/ragforge/
  chunking.py retrieval.py vectordb.py rerank.py query.py cache.py   retrieval stack
  pipeline.py llm.py router.py                                        generation + backends + cascade
  evals.py bench.py                                                   quality measurement
  api.py cli.py ui.py                                                 serving
  monitoring.py loadtest.py                                           metrics, drift, feedback, load tests
  models/
    gpt.py lora.py quantize.py                                        from scratch, in plain PyTorch
    data.py sft.py dpo.py distill.py merge.py                         Hugging Face / TRL pipeline
data/docs/            the "Lumen Analytics" knowledge base (15 documents)
data/train/           seed QA, built SFT and preference sets
evals/golden.jsonl    105 eval cases (21 unanswerable), never used for training
monitoring/           Prometheus config, alert rules, Grafana dashboard
notebooks/            Colab GPU notebook
```

## Design decisions

- **Never train on the eval set.** Training questions are hand-written separately, and `drop_leaks` removes
  near-duplicates of eval questions (Jaccard ≥ 0.6). Without that, fine-tuning numbers are meaningless.
- **Teach refusal explicitly.** 25% of SFT examples have the evidence removed, and the target is "not answerable".
  DPO then penalises the two failure modes that matter in RAG: hallucinating, and refusing when the answer is there.
- **Small model first, frontier model on doubt.** The cascade sends only low-confidence or uncited answers to the bigger model.
  The escalation rate is the number that decides the cost.
- **Constrained decoding for small models.** vLLM's JSON-schema decoding makes a 135M model emit valid JSON;
  `_salvage` handles the backends that can't.
- **Build it once by hand.** Attention, LoRA, KD and quantization are each under 100 lines here, so you can explain
  what PEFT, TRL and bitsandbytes do under the hood.

## Tests

```bash
uv run pytest -q          # 36 fast tests: retrieval, GPT, LoRA merge, quantization, data, router, cache, PDF, monitoring
uv run pytest -m slow     # downloads SmolLM2 and runs a real LoRA SFT step + local inference
```

MIT licensed.
