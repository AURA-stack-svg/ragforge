# AI Engineer learning path: RAGForge + AgentFlow

Two repos, one course. **RAGForge** covers the *model* side: transformers, fine-tuning, alignment, distillation,
quantization and serving. **AgentFlow** covers the *application* side: agents, LangGraph, memory, guardrails,
red-teaming, evals, protocols and observability. Together they cover what 2026 AI-engineer and
applied-ML job posts ask for.

**16 weeks at about 10 hours a week.** Every week is **learn → read the code → change something and measure it**.
"Measure it" matters most: in interviews you'll be asked *how you knew it worked*.

Repos: [ragforge](https://github.com/AURA-stack-svg/ragforge) · [agentflow](https://github.com/AURA-stack-svg/agentflow)

---

## Part 1: Foundations (weeks 1-4)

### Week 1: How LLMs work, by building one
- **Learn:** Karpathy's *Neural Networks: Zero to Hero* (free on YouTube), especially "Let's build GPT" and "Let's
  build the GPT tokenizer". 3Blue1Brown's transformer videos for intuition.
- **Read:** `ragforge/src/ragforge/models/gpt.py` from top to bottom. Draw the shapes `(B, T, C)` through
  `CausalSelfAttention`.
- **Do:** `ragforge model gpt-train --steps 600`. Why does val loss go *up* while train loss falls? Change
  `dropout`, `n_layer`, `block_size`, and record what happens to the best val loss.
- **Check yourself:** `test_causal_mask_blocks_future`. Explain why changing token 4 can't change the logits at
  positions 1-3.

### Week 2: Calling LLMs well
- **Learn:** Anthropic's free courses (`anthropics/courses` on GitHub): prompt engineering, then tool use.
  Read the Claude docs on structured outputs and prompt caching.
- **Read:** `ragforge/llm.py` (`ClaudeLLM`, `strict_schema`, `_salvage`) and `agentflow/llm.py` (`tool_loop`,
  caching, streaming).
- **Do:** call Claude twice with the same long system prompt. Print `cache_read_input_tokens`. Compute the saving
  with `Tracer.llm`.

### Week 3: Retrieval
- **Learn:** BM25, embeddings, vector databases, RRF, cross-encoders vs bi-encoders, HyDE. Chip Huyen's *AI
  Engineering* (O'Reilly), the RAG chapter.
- **Read:** `chunking.py`, `retrieval.py`, `vectordb.py`, `rerank.py`, `query.py`.
- **Do:** work RRF out by hand for two rankings. Run the eval with `--rerank cross` and with `--embedder
  st:sentence-transformers/all-MiniLM-L6-v2`. Which metric moves?

### Week 4: Evals (the most requested skill in job posts)
- **Learn:** golden sets, retrieval metrics (hit rate, MRR), LLM-as-judge and its biases. Hamel Husain's blog posts
  on evals are the best practical source.
- **Read:** `ragforge/evals.py`, `agentflow/evals.py` (outcome vs **trajectory** metrics).
- **Do:** add 5 golden cases, including a multi-hop question. Make CI fail on purpose by breaking the chunker,
  then fix it.

## Part 2: Model-level skills (weeks 5-9), in RAGForge

### Week 5: LoRA and PEFT
- **Learn:** the LoRA paper (Hu et al., 2021). Read the "Method" section; it's short. Then QLoRA (Dettmers et
  al., 2023): NF4, double quantization.
- **Read:** `models/lora.py` (from scratch), then `models/sft.py` (PEFT + TRL).
- **Do:** `test_lora_from_scratch` proves merged equals unmerged. Change `r` and `alpha`; how do the trainable
  parameters scale?

### Week 6: Data for fine-tuning
- **Learn:** synthetic data generation, data leakage, why teaching refusal needs negative examples.
- **Read:** `models/data.py`: `drop_leaks`, `_example` (evidence removal), `build_preferences`.
- **Do:** run `ragforge data synth` with Claude as the teacher. Inspect 20 rows by hand and throw out the bad ones.
  This is the job.

### Week 7: Supervised fine-tuning
- **Learn:** chat templates, completion-only loss, learning rates for LoRA, overfitting on small data.
- **Do:** run SFT (locally or with `notebooks/train_on_colab.ipynb`). Then
  `ragforge bench --backends local,local-sft`. Write down what improved and what didn't.

### Week 8: Alignment and distillation
- **Learn:** RLHF → DPO (Rafailov et al., 2023: read section 4). Hinton's knowledge distillation (2015).
  On-policy distillation (GKD, Agarwal et al., 2024).
- **Read:** `models/dpo.py`, `distill_loss` in `gpt.py`, `models/distill.py`.
- **Do:** train DPO on Colab. Did `rewards/accuracies` rise? Did the refusal accuracy in `bench` move?

### Week 9: Quantization and serving
- **Learn:** int8/int4, absmax vs per-channel, GPTQ/AWQ (concepts only), GGUF, the vLLM paper (PagedAttention),
  continuous batching.
- **Read:** `models/quantize.py`, `models/merge.py`, `OpenAICompatLLM` in `llm.py`, `router.py`.
- **Do:** `ragforge model quantize`. Explain why per-row beats per-tensor. Serve the merged model with Ollama and
  run `bench --backends served`. Then run `cascade` and report the escalation rate and $/1k queries.

## Part 3: Application-level skills (weeks 10-15), in AgentFlow

### Week 10: Agents and orchestration
- **Learn:** Anthropic's "Building effective agents" essay (workflows vs agents, evaluator-optimizer,
  orchestrator-workers).
- **Read:** `graph.py`, then `workflow.py`. Trace one offline run with `agentflow trace`.
- **Do:** add a `fact_check` node between `write` and `critique`.

### Week 11: LangGraph
- **Learn:** the LangGraph docs: StateGraph, conditional edges, checkpointers, `interrupt`, `Command`.
- **Read:** `langgraph_flow.py`, keeping the from-scratch/LangGraph mapping table at the top beside you.
- **Do:** swap `InMemorySaver` for `SqliteSaver` and resume a run after restarting Python.

### Week 12: Memory and context
- **Learn:** semantic, episodic and procedural memory; recency/importance scoring (the Generative Agents paper,
  Park et al., 2023).
- **Read:** `memory.py` and the `learn` node.
- **Do:** replace keyword overlap in `MemoryStore.search` with embeddings (reuse RAGForge's embedder).

### Week 13: Security (guardrails and red-teaming)
- **Learn:** the OWASP Top 10 for LLM Applications; Simon Willison's writing on prompt injection; "indirect" injection.
- **Read:** `guardrails.py`, `redteam.py`, `test_redteam_detects_a_regression`.
- **Do:** write a new attack that gets past the regex layer (paraphrase it!), then turn on `--llm-guard` and see
  whether it is caught. Add it to `ATTACKS`.

### Week 14: Production APIs and protocols
- **Learn:** Server-Sent Events, MCP (modelcontextprotocol.io), A2A (a2a-protocol.org).
- **Read:** `server.py`, `mcp_server.py`.
- **Do:** connect AgentFlow to Claude Code via MCP. Write a 20-line client agent that discovers AgentFlow through
  its agent card and calls `message/send`.

### Week 15: Observability, cost and multimodal
- **Learn:** OpenTelemetry basics, the GenAI semantic conventions, Langfuse/Phoenix.
- **Do:** `docker compose up`, run 3 briefs, and find the slowest span in Jaeger. Route the critic to
  `claude-sonnet-5-5` and compare cost per run. Try `--image` with an architecture diagram, and `--voice`.

## Part 4: Capstone (week 16)

Combine them: make RAGForge a **tool** inside AgentFlow (the researcher calls `ragforge` over HTTP), with your
fine-tuned small model behind the cascade router. Measure end-to-end quality with AgentFlow's evals and the cost
with its traces. Write a one-page README section: *what I built, how I measured it, what I'd do next.* That page
is your interview story.

---

## How to talk about these projects

- Lead with a **number**: "Per-row int8 kept perplexity within 1% at 2.4× smaller", "attack success rate 0% across
  7 OWASP attacks, enforced in CI", "the cascade sends X% of queries to the frontier model".
- Then give the **trade-off**: why the from-scratch quantizer is slower, why regex guardrails are bypassable, why
  the critic threshold is enforced in code.
- Then say **what you'd do next**. Every README ends with this on purpose.
