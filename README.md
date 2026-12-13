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

## Quickstart

```bash
uv sync --all-extras
uv run ragforge ingest data/docs
uv run ragforge model download                                         # trained adapters from the GitHub release
uv run ragforge ask "Can I get a refund on an annual plan?" --backend local --adapter runs/sft-smollm2-135m
uv run ragforge ask "What does error LMN-422 mean?" --offline           # no model at all: extractive baseline
uv run streamlit run src/ragforge/ui.py                                 # the app: switch models and compare
```

Everything is free by default. Any OpenAI-compatible server works too (`--backend served --base-url ...` for
Ollama, LM Studio or vLLM), and Claude is an optional paid backend (`--backend claude`).

### Where are the model weights?

Trained weights are **not committed to git**, on purpose: git stores every version of every file forever, so
binary weights bloat the repo for everyone who clones it, and GitHub rejects files over 100 MB. Instead:

- **LoRA adapters are tiny.** Fine-tuning only trains 3.5% of the model, so each adapter is ~19 MB, not the full
  540 MB model. The base model (SmolLM2-135M) is downloaded from Hugging Face as usual.
- **They're attached to a [GitHub Release](https://github.com/AURA-stack-svg/ragforge/releases/tag/v0.3.0)**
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

# 3. Fine-tune, align, distill
uv run ragforge model sft     --data data/train/sft.jsonl   --out runs/sft --epochs 3   # add --qlora on CUDA; 8 GB Mac: --batch-size 1 --grad-accum 4
uv run ragforge model dpo     --data data/train/prefs.jsonl --adapter runs/sft --out runs/dpo
uv run ragforge model distill --data data/train/sft.jsonl   --out runs/distill

# 4. Compress and serve
uv run ragforge model quantize --adapter runs/sft --data data/docs     # fp32 vs int8: size, latency, perplexity
uv run ragforge model merge    --adapter runs/sft --out runs/merged    # writes SERVING.md (vLLM, Ollama, GGUF)
vllm serve runs/merged --served-model-name ragforge                    # on a GPU box
uv run ragforge ask "..." --backend served --base-url http://localhost:8000/v1

# 5. Benchmark everything on the golden set
uv run ragforge bench --adapter runs/sft --dpo-adapter runs/dpo \
    --backends offline,local,local-sft,local-dpo,local-large,cascade --dump docs/answers.json
```

No GPU? [`notebooks/train_on_colab.ipynb`](notebooks/train_on_colab.ipynb) runs the whole pipeline on a free Colab T4.

## Results

### Every model on the same test (17 held-out questions, 8 GB MacBook, all free)

| answer model | answer accuracy | citation precision | refusal accuracy | p50 latency |
|---|---|---|---|---|
| extractive baseline (no model) | 0.76 | 1.00 | 0.76 | 0 ms |
| SmolLM2-135M-Instruct (base) | 0.06 | n/a (never cites) | 0.82 | 213 ms |
| **135M + LoRA SFT (this repo)** | **0.65** | **1.00** | 0.82 | 319 ms |
| 135M + SFT + DPO | 0.47 | 1.00 | 0.82 | 449 ms |
| 135M distilled from 360M (no SFT) | 0.06 | n/a | 0.82 | 982 ms |
| Qwen2.5-1.5B-Instruct (11× bigger, not fine-tuned) | 0.35 | 0.50 | 0.82 | 1314 ms |
| **cascade: 135M SFT+DPO → Qwen 1.5B** | **0.65** | 0.83 | 0.82 | 958 ms (47% escalated) |

What this shows, including what didn't work:

- **Fine-tuning beats size.** The 135M model went from 6% to 65% with LoRA SFT on 43 examples (3.5% of weights
  trained; loss 1.99 → 0.54). An off-the-shelf model 11× bigger scores 35% and cites the right file only half the time.
- **DPO hit its training target but hurt the benchmark.** Preference accuracy went 50% → 100% on the training
  pairs, yet answer accuracy fell from 65% to 47%. With ~40 pairs it over-fitted to *how* the pairs differ rather than
  to being right. More and harder pairs, or a lower β, are the next experiment. This is why you benchmark after every stage.
- **Distillation needs a teacher that knows the task.** The 360M teacher was never fine-tuned on this format, so
  the student learned nothing usable (6%). The fix is to distill from the SFT'd model, not the raw one.
- **The cascade matches the best small model while sending only half the traffic to the big one.** That's the cost
  lever: in production the expensive model only sees the questions the cheap one is unsure about.
- **Refusals didn't move** for any model, because the relevance guard handles most unanswerable questions before a
  model is called. The remaining misses are questions that *look* answerable.

Reproduce: `uv run ragforge bench --adapter runs/sft-smollm2-135m --dpo-adapter runs/dpo-smollm2-135m --backends offline,local,local-sft,local-dpo,local-distill,local-large,cascade`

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

| metric | hybrid | + overlap rerank |
|---|---|---|
| hit_rate@5 | 1.00 | 1.00 |
| MRR | 1.00 | 1.00 |
| citation_precision | 1.00 | - |

## Project layout

```
src/ragforge/
  chunking.py retrieval.py vectordb.py rerank.py query.py cache.py   retrieval stack
  pipeline.py llm.py router.py                                        generation + backends + cascade
  evals.py bench.py                                                   quality measurement
  api.py cli.py ui.py                                                 serving
  models/
    gpt.py lora.py quantize.py                                        from scratch, in plain PyTorch
    data.py sft.py dpo.py distill.py merge.py                         Hugging Face / TRL pipeline
data/docs/            the "Lumen Analytics" knowledge base
data/train/           seed QA, built SFT and preference sets
evals/golden.jsonl    17 eval cases (3 unanswerable), never used for training
notebooks/            Colab GPU notebook
```

## Design decisions (interview talking points)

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
uv run pytest -q          # 31 fast tests: retrieval, GPT, LoRA merge, quantization, data, router, cache, PDF
uv run pytest -m slow     # downloads SmolLM2 and runs a real LoRA SFT step + local inference
```

MIT licensed.
