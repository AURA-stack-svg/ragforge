# RAGForge

[![ci](https://github.com/AURA-stack-svg/ragforge/actions/workflows/ci.yml/badge.svg)](https://github.com/AURA-stack-svg/ragforge/actions/workflows/ci.yml) ![python](https://img.shields.io/badge/python-3.11%2B-blue) ![license](https://img.shields.io/badge/license-MIT-green)

**Production-style Retrieval-Augmented Generation, with an eval harness that gates CI.**

Most RAG demos stop at "embed, search, prompt". RAGForge covers what teams ask for in interviews and job posts:
hybrid retrieval, structured answers with citations you can check, a guard against hallucinated answers,
an HTTP API, a Docker image, and **evals that fail the build when quality drops**.

```mermaid
flowchart LR
    D[Markdown docs] --> C[Heading-aware chunker]
    C --> B[BM25 index]
    C --> E[Embeddings]
    Q[Question] --> B & E
    B --> R[Reciprocal Rank Fusion]
    E --> R
    R --> G{Relevance guard}
    G -- nothing relevant --> N["I don't know" with no LLM call]
    G -- relevant --> L["Claude: structured output<br/>answer + citations + confidence + answerable"]
    L --> V[Citation validation]
    V --> A[API / CLI response]
    A -.-> X[Eval harness: hit rate, MRR, refusals,<br/>citation precision, LLM-judge faithfulness]
```

## Features

| Area | What it does | File |
|---|---|---|
| Chunking | Splits on Markdown headings first, then sliding word windows with overlap. Each chunk keeps its heading path (`Pricing > Growth plan`). | `chunking.py` |
| Hybrid retrieval | BM25 for exact terms (error codes, plan names) plus dense vectors for paraphrases, fused with RRF | `retrieval.py` |
| Embeddings | No-dependency hashing embedder by default; `st:<model>` for sentence-transformers | `retrieval.py` |
| Generation | Claude (`claude-opus-5-5`) with **JSON-schema structured outputs**. The model has to return `answer`, `citations`, `confidence` and `answerable`. | `llm.py`, `pipeline.py` |
| Safety | Context is escaped and wrapped in XML tags against prompt injection. A retrieval guard skips the LLM when nothing is relevant, and cited indexes are checked against the documents actually sent. Safety-classifier fallbacks are enabled. | `pipeline.py`, `llm.py` |
| Evals | Hit rate, MRR, refusal accuracy, citation precision, and LLM-as-judge faithfulness (Claude Sonnet 5.5). Writes JSON and Markdown reports and exits non-zero when below thresholds. | `evals.py` |
| Cost tracking | Token and USD accounting for every call | `llm.py` |
| Serving | FastAPI (`/ask`, `/health`), Dockerfile, GitHub Actions CI | `api.py` |
| Offline mode | A deterministic `FakeLLM` (extractive baseline), so tests and CI need no API key | `llm.py` |

## Quickstart

```bash
uv sync
uv run ragforge ingest data/docs                      # build the index
uv run ragforge ask "What does error LMN-422 mean?" --offline
```

Using Claude needs credentials. Either sign in with `ant auth login` or set `ANTHROPIC_API_KEY`:

```bash
uv run ragforge ask "Can I get a refund on an annual plan?"
uv run ragforge eval evals/golden.jsonl               # full eval with LLM judge
uv run ragforge serve                                 # http://127.0.0.1:8000/docs
```

Docker:

```bash
docker build -t ragforge . && docker run -p 8000:8000 -e ANTHROPIC_API_KEY ragforge
```

## Evals

`evals/golden.jsonl` has 17 cases. 3 of them are deliberately unanswerable, so the eval checks that the system says "I don't know".

Offline baseline (no LLM, extractive `FakeLLM`):

| metric | value |
|---|---|
| hit_rate@5 | 1.00 |
| MRR | 1.00 |
| citation_precision | 1.00 |
| refusal_accuracy | 0.71 |

The extractive baseline gets refusal accuracy wrong because it cannot reason about what is missing. Closing that gap
is exactly what the LLM is for, and the eval measures it. Run `ragforge eval evals/golden.jsonl` with Claude to fill
in the live column for your own run.

CI runs the offline eval on every push and gates on the retrieval metrics (`--gate hit_rate,mrr,citation_precision`).
If an `ANTHROPIC_API_KEY` repo secret exists, it also runs the full live eval.

## Design decisions (talking points for interviews)

- **Why hybrid + RRF?** BM25 and cosine scores are on different scales. RRF only uses ranks, so it needs no tuning.
- **Why structured outputs?** Free text can't be graded automatically. A schema makes citations and refusals machine-checkable.
- **Why a retrieval guard?** The cheapest hallucination is the one you never let the model attempt. It saves money too.
- **Why judge with a different model?** It reduces self-preference bias, and Sonnet is cheaper for bulk grading.
- **What I'd add next:** a reranker stage, query rewriting for multi-hop questions, semantic caching, PDF ingestion,
  pgvector or Qdrant for scale, and OpenTelemetry tracing.

## Tests

```bash
uv run pytest -q    # 14 tests, no network
```

MIT licensed.
