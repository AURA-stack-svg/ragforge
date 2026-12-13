"""RAGForge command line.

ragforge ingest data/docs
ragforge ask "..." [--backend claude|offline|local|served|cascade] [--rerank cross] [--rewrite]
ragforge eval evals/golden.jsonl [...same options]
ragforge data sft|prefs|synth --out data/train/sft.jsonl
ragforge model gpt-train|sft|dpo|distill|merge|quantize ...
ragforge bench --backends offline,local,local-sft,claude
ragforge serve
"""

from __future__ import annotations

import argparse
import json
import sys

from .llm import DEFAULT_MODEL, JUDGE_MODEL

SMOL = "HuggingFaceTB/SmolLM2-135M-Instruct"
LARGE = "Qwen/Qwen2.5-1.5B-Instruct"  # free "strong" model: cascade fallback, judge, synthetic-data teacher


def add_backend_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--backend", default="local", choices=["claude", "offline", "local", "served", "cascade"])
    p.add_argument("--offline", action="store_true", help="shortcut for --backend offline")
    p.add_argument("--model", default=DEFAULT_MODEL, help="Claude model (only for --backend claude)")
    p.add_argument("--base", default=SMOL, help="open model for --backend local")
    p.add_argument("--adapter", default=None, help="LoRA adapter dir for --backend local")
    p.add_argument("--int8", action="store_true", help="quantize the local model to int8 (CPU)")
    p.add_argument("--base-url", default="http://localhost:8000/v1", help="vLLM/Ollama endpoint")
    p.add_argument("--served-model", default="ragforge")
    p.add_argument("--rerank", choices=["none", "cross", "overlap"], default="none")
    p.add_argument("--rewrite", action="store_true", help="multi-query + HyDE query rewriting (uses the LLM)")
    p.add_argument("--vectordb", choices=["numpy", "qdrant"], default="numpy")
    p.add_argument("-k", type=int, default=5)


def make_backend(a, kind: str | None = None):
    from .llm import ClaudeLLM, FakeLLM, HFLocalLLM, OpenAICompatLLM
    from .router import CascadeLLM

    kind = kind or ("offline" if a.offline else a.backend)
    if kind == "offline":
        return FakeLLM()
    if kind == "claude":
        return ClaudeLLM(model=a.model)
    if kind == "local":
        return HFLocalLLM(a.base, adapter=a.adapter, quantize_int8=a.int8)
    if kind == "served":
        return OpenAICompatLLM(a.base_url, a.served_model)
    if kind == "cascade":
        return CascadeLLM(HFLocalLLM(a.base, adapter=a.adapter), HFLocalLLM(LARGE, max_new_tokens=200))
    raise ValueError(kind)


def make_pipeline(a, llm):
    from .pipeline import RAGPipeline
    from .rerank import CrossEncoderReranker, OverlapReranker
    from .retrieval import Index, get_embedder

    embedder = get_embedder(a.embedder)
    index = Index.load(a.index, embedder)
    if a.vectordb == "qdrant":
        from .vectordb import QdrantIndex

        index = QdrantIndex(index.chunks, embedder, index.vectors)
    reranker = {"cross": CrossEncoderReranker, "overlap": OverlapReranker}.get(a.rerank)
    return RAGPipeline(
        index, llm, k=a.k, reranker=reranker() if reranker else None, rewriter=llm if a.rewrite else None
    )


def cmd_model(a) -> dict | list:
    from pathlib import Path

    from .models.data import load_jsonl

    if a.task == "gpt-train":
        from .models import gpt

        text = "\n\n".join(p.read_text() for p in sorted(Path(a.data).glob("*.md")))
        model, tok, hist = gpt.train(text, steps=a.steps)
        Path(a.out).mkdir(parents=True, exist_ok=True)
        gpt.save(model, tok, Path(a.out) / "gpt.pt")
        import torch

        dev = next(model.parameters()).device
        sample = tok.decode(model.generate(torch.tensor([tok.encode("The ")], device=dev), 200)[0].tolist())
        return {"params": model.num_params(), "history": hist, "sample": sample}
    if a.task == "sft":
        from .models.sft import train_sft

        return train_sft(
            load_jsonl(a.data),
            a.out,
            base=a.base,
            epochs=a.epochs,
            max_steps=a.max_steps,
            batch_size=a.batch_size,
            grad_accum=a.grad_accum,
            qlora=a.qlora,
        )
    if a.task == "download":
        from .models.hub import download

        return {"downloaded": download(dest="runs" if a.out == "runs/model" else a.out)}
    if a.task == "package":
        from .models.hub import package

        return {"packaged": [str(p) for p in package(out="dist" if a.out == "runs/model" else a.out)]}
    if a.task == "dpo":
        from .models.dpo import train_dpo

        return train_dpo(
            load_jsonl(a.data),
            a.out,
            base=a.base,
            sft_adapter=a.adapter,
            epochs=a.epochs,
            max_steps=a.max_steps,
            batch_size=a.batch_size,
            grad_accum=a.grad_accum,
        )
    if a.task == "distill":
        from .models.distill import train_on_policy

        return train_on_policy(
            load_jsonl(a.data),
            a.out,
            student=a.base,
            student_adapter=a.adapter,
            teacher=a.teacher,
            teacher_adapter=a.teacher_adapter,
            max_steps=a.max_steps if a.max_steps > 0 else 40,
            batch_size=a.batch_size if a.batch_size != 4 else 1,
        )
    if a.task == "merge":
        from .models.merge import merge_adapter

        return merge_adapter(a.base, a.adapter, a.out)
    if a.task == "quantize":
        from .models.quantize import compare

        text = "\n\n".join(p.read_text() for p in sorted(Path(a.data).glob("*.md")))
        return compare(a.base, text, adapter=a.adapter)
    raise ValueError(a.task)


def bench_makers(a) -> dict:
    """Backend name -> zero-arg factory. Factories let `bench` load one model at a time."""
    from .llm import ClaudeLLM, FakeLLM, HFLocalLLM
    from .router import CascadeLLM

    def small():
        return HFLocalLLM(a.base, adapter=",".join(x for x in (a.adapter, a.dpo_adapter) if x))

    def strong():
        return (
            HFLocalLLM(a.large, max_new_tokens=200)
            if a.fallback == "local-large"
            else ClaudeLLM(model=a.model)
        )

    makers = {
        "offline": lambda: FakeLLM(),
        "local": lambda: HFLocalLLM(a.base),
        "local-sft": lambda: HFLocalLLM(a.base, adapter=a.adapter),
        "local-dpo": lambda: HFLocalLLM(a.base, adapter=f"{a.adapter},{a.dpo_adapter}"),
        "local-distill": lambda: HFLocalLLM(a.base, adapter=f"{a.adapter},{a.distill_adapter}"),
        "local-qwen": lambda: HFLocalLLM(a.qwen_base),
        "local-qwen-sft": lambda: HFLocalLLM(a.qwen_base, adapter=a.qwen_adapter),
        "local-sft-int8": lambda: HFLocalLLM(a.base, adapter=a.adapter, quantize_int8=True),
        "local-large": lambda: HFLocalLLM(a.large, max_new_tokens=200),
        "claude": lambda: ClaudeLLM(model=a.model),
        "cascade": lambda: CascadeLLM(small(), strong()),
    }
    return makers


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="ragforge")
    p.add_argument("--index", default=".index", help="index directory")
    p.add_argument("--embedder", default="hashing", help="'hashing' or 'st:<sentence-transformers model>'")
    sub = p.add_subparsers(dest="cmd", required=True)

    ing = sub.add_parser("ingest", help="chunk + embed a folder of .md/.txt/.pdf files")
    ing.add_argument("path")
    ing.add_argument("--chunk-size", type=int, default=160)
    ing.add_argument("--overlap", type=int, default=40)

    ask = sub.add_parser("ask")
    ask.add_argument("question")
    add_backend_args(ask)

    ev = sub.add_parser("eval")
    ev.add_argument("cases")
    add_backend_args(ev)
    ev.add_argument("--judge-model", default=JUDGE_MODEL)
    ev.add_argument("--no-judge", action="store_true")
    ev.add_argument("--out", default="reports")
    ev.add_argument("--gate", default="", help="comma-separated metrics that must pass (default: all)")

    data = sub.add_parser("data", help="build training data")
    data.add_argument("kind", choices=["sft", "prefs", "synth"])
    data.add_argument("--seed-qa", default="data/train/seed_qa.jsonl")
    data.add_argument("--eval-cases", default="evals/golden.jsonl", help="dropped from training (leakage)")
    data.add_argument("--out", required=True)
    data.add_argument("--teacher", default=LARGE, help="local model id, or a claude-* model (paid)")

    model = sub.add_parser("model", help="train / merge / quantize models")
    model.add_argument(
        "task", choices=["gpt-train", "sft", "dpo", "distill", "merge", "quantize", "download", "package"]
    )
    model.add_argument("--data", default="data/train/sft.jsonl")
    model.add_argument("--batch-size", type=int, default=4)
    model.add_argument("--grad-accum", type=int, default=1, help="effective batch = batch-size x grad-accum")
    model.add_argument("--out", default="runs/model")
    model.add_argument("--base", default=SMOL)
    model.add_argument("--adapter", default=None)
    model.add_argument("--epochs", type=float, default=3)
    model.add_argument("--max-steps", type=int, default=-1)
    model.add_argument("--steps", type=int, default=600, help="gpt-train steps")
    model.add_argument("--qlora", action="store_true")
    model.add_argument("--teacher", default="HuggingFaceTB/SmolLM2-360M-Instruct", help="distill teacher")
    model.add_argument("--teacher-adapter", default=None, help="LoRA adapter of a fine-tuned teacher")

    b = sub.add_parser("bench", help="compare backends on the eval set")
    b.add_argument("cases", nargs="?", default="evals/golden.jsonl")
    b.add_argument("--backends", default="offline,local", help="offline,local,local-sft,claude,cascade")
    b.add_argument("--adapter", default=None, help="LoRA adapter for local-sft / cascade")
    b.add_argument("--dpo-adapter", default=None, help="DPO adapter trained on top of --adapter (local-dpo)")
    b.add_argument(
        "--distill-adapter", default="runs/distill-360m-to-135m", help="stacked on --adapter (local-distill)"
    )
    b.add_argument(
        "--qwen-base", default="Qwen/Qwen2.5-0.5B-Instruct", help="bigger base for local-qwen(-sft)"
    )
    b.add_argument("--qwen-adapter", default="runs/sft-qwen2.5-0.5b", help="LoRA adapter for local-qwen-sft")
    b.add_argument(
        "--large", default="Qwen/Qwen2.5-1.5B-Instruct", help="free local model for local-large/cascade"
    )
    b.add_argument(
        "--fallback",
        default="local-large",
        choices=["local-large", "claude"],
        help="where the cascade escalates: a bigger free local model (default) or Claude (paid)",
    )
    b.add_argument(
        "--dump", default=None, help="write every backend's per-question answers to this JSON file"
    )
    b.add_argument("--base", default=SMOL)
    b.add_argument("--model", default=DEFAULT_MODEL)
    b.add_argument("--out", default="reports/bench.md")
    b.add_argument("-k", type=int, default=4)

    srv = sub.add_parser("serve")
    srv.add_argument("--host", default="127.0.0.1")
    srv.add_argument("--port", type=int, default=8000)

    lt = sub.add_parser("loadtest", help="concurrent load test against a running API")
    lt.add_argument("--url", default="http://127.0.0.1:8000")
    lt.add_argument("--concurrency", type=int, default=8)
    lt.add_argument("--requests", type=int, default=200)
    lt.add_argument("--cases", default="evals/golden.jsonl")
    lt.add_argument("--out", default="reports/loadtest.json")

    fb = sub.add_parser("feedback", help="user feedback: stats, or promote thumbs-down to eval candidates")
    fb.add_argument("action", choices=["stats", "promote"])
    fb.add_argument("--file", default="feedback/feedback.jsonl")
    fb.add_argument("--cases", default="evals/golden.jsonl")
    fb.add_argument("--out", default="evals/candidates.jsonl")

    return p


def main(argv: list[str] | None = None) -> int:
    p = build_parser()
    a = p.parse_args(argv)

    if a.cmd == "loadtest":
        from pathlib import Path

        from .loadtest import load_test

        result = load_test(a.url, a.cases, a.concurrency, a.requests)
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(result, indent=2))
        print(json.dumps(result, indent=2))
        return 0 if result["error_rate"] < 0.01 else 1

    if a.cmd == "feedback":
        from .monitoring import FeedbackStore

        store = FeedbackStore(a.file)
        if a.action == "stats":
            rows = store.all()
            down = [r for r in rows if not r["helpful"]]
            print(
                json.dumps(
                    {
                        "total": len(rows),
                        "unhelpful": len(down),
                        "examples": [r["question"] for r in down[:5]],
                    },
                    indent=2,
                )
            )
        else:
            rows = store.promote(a.cases, a.out)
            print(
                f"{len(rows)} candidate eval cases -> {a.out} (label expected_sources, then append to {a.cases})"
            )
        return 0

    if a.cmd == "ingest":
        from .chunking import load_directory
        from .retrieval import Index, get_embedder

        chunks = load_directory(a.path, a.chunk_size, a.overlap)
        Index(chunks, get_embedder(a.embedder)).save(a.index)
        print(f"indexed {len(chunks)} chunks from {a.path} -> {a.index}")
        return 0

    if a.cmd == "serve":
        import os

        import uvicorn

        os.environ.setdefault("RAGFORGE_INDEX", a.index)
        os.environ.setdefault("RAGFORGE_EMBEDDER", a.embedder)
        uvicorn.run("ragforge.api:app", host=a.host, port=a.port)
        return 0

    if a.cmd == "data":
        from .models import data as d
        from .retrieval import Index, get_embedder

        index = Index.load(a.index, get_embedder(a.embedder))
        evalq = [r["question"] for r in d.load_jsonl(a.eval_cases)]
        if a.kind == "synth":
            from .llm import ClaudeLLM, HFLocalLLM

            teacher = ClaudeLLM(model=a.teacher) if a.teacher.startswith("claude") else HFLocalLLM(a.teacher)
            rows = d.drop_leaks(d.synthesize(index, teacher), evalq)
        else:
            seed = d.drop_leaks(d.load_jsonl(a.seed_qa), evalq)
            rows = d.build_sft(index, seed) if a.kind == "sft" else d.build_preferences(index, seed)
        print(f"wrote {len(rows)} rows -> {d.write_jsonl(rows, a.out)}")
        return 0

    if a.cmd == "model":
        print(json.dumps(cmd_model(a), indent=2, default=str))
        return 0

    if a.cmd == "bench":
        from pathlib import Path

        from .bench import bench, to_markdown
        from .evals import load_cases
        from .retrieval import Index, get_embedder

        makers = bench_makers(a)
        index = Index.load(a.index, get_embedder(a.embedder))
        unknown = [n for n in a.backends.split(",") if n not in makers]
        if unknown:
            raise SystemExit(f"unknown backends: {unknown}; choose from {sorted(makers)}")
        backends = {n: makers[n] for n in a.backends.split(",")}  # factories: load one model at a time
        dump: dict = {}

        def save(rows: list[dict]) -> None:  # after every backend, so a crash keeps finished results
            if a.dump:
                Path(a.dump).parent.mkdir(parents=True, exist_ok=True)
                Path(a.dump).write_text(json.dumps({"metrics": rows, "answers": dump}, indent=1))

        rows = bench(index, backends, load_cases(a.cases), k=a.k, dump=dump, on_row=save)
        save(rows)
        md = to_markdown(rows)
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(md + "\n")
        print(md)
        return 0

    llm = make_backend(a)
    pipeline = make_pipeline(a, llm)

    if a.cmd == "ask":
        print(json.dumps(pipeline.ask(a.question).model_dump(exclude={"retrieved"}), indent=2))
        return 0

    from .evals import load_cases, run_eval, write_report
    from .llm import ClaudeLLM, FakeLLM, HFLocalLLM

    if a.no_judge:
        judge = None
    elif a.backend == "offline" or a.offline:
        judge = FakeLLM()
    elif a.backend == "claude":
        judge = ClaudeLLM(model=a.judge_model, effort="low")
    else:
        judge = HFLocalLLM(LARGE, max_new_tokens=200)  # free judge
    result = run_eval(pipeline, load_cases(a.cases), judge)
    if a.gate:
        gated = set(a.gate.split(","))
        result["failures"] = {k: v for k, v in result["failures"].items() if k in gated}
        result["passed"] = not result["failures"]
    report = write_report(result, a.out, llm.usage)
    print(report.read_text())
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
