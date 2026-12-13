"""Command line: ingest, ask, eval, serve."""

from __future__ import annotations

import argparse
import json
import sys

from .chunking import load_directory
from .evals import load_cases, run_eval, write_report
from .llm import DEFAULT_MODEL, JUDGE_MODEL, ClaudeLLM, FakeLLM
from .pipeline import RAGPipeline
from .retrieval import Index, get_embedder


def make_llm(offline: bool, model: str):
    return FakeLLM() if offline else ClaudeLLM(model=model)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="ragforge")
    p.add_argument("--index", default=".index", help="index directory")
    p.add_argument("--embedder", default="hashing", help="'hashing' or 'st:<sentence-transformers model>'")
    sub = p.add_subparsers(dest="cmd", required=True)

    ing = sub.add_parser("ingest", help="chunk + embed a folder of .md/.txt files")
    ing.add_argument("path")
    ing.add_argument("--chunk-size", type=int, default=160)
    ing.add_argument("--overlap", type=int, default=40)

    for name in ("ask", "eval"):
        sp = sub.add_parser(name)
        sp.add_argument("--offline", action="store_true", help="use the deterministic FakeLLM (no API calls)")
        sp.add_argument("--model", default=DEFAULT_MODEL)
        sp.add_argument("-k", type=int, default=5)
    sub.choices["ask"].add_argument("question")
    ev = sub.choices["eval"]
    ev.add_argument("cases")
    ev.add_argument("--judge-model", default=JUDGE_MODEL)
    ev.add_argument("--no-judge", action="store_true")
    ev.add_argument("--out", default="reports")
    ev.add_argument("--gate", default="", help="comma-separated metrics that must pass (default: all)")

    srv = sub.add_parser("serve")
    srv.add_argument("--host", default="127.0.0.1")
    srv.add_argument("--port", type=int, default=8000)

    a = p.parse_args(argv)
    embedder = get_embedder(a.embedder)

    if a.cmd == "ingest":
        chunks = load_directory(a.path, a.chunk_size, a.overlap)
        Index(chunks, embedder).save(a.index)
        print(f"indexed {len(chunks)} chunks from {a.path} -> {a.index}")
        return 0

    if a.cmd == "serve":
        import os

        import uvicorn

        os.environ.setdefault("RAGFORGE_INDEX", a.index)
        os.environ.setdefault("RAGFORGE_EMBEDDER", a.embedder)
        uvicorn.run("ragforge.api:app", host=a.host, port=a.port)
        return 0

    index = Index.load(a.index, embedder)
    llm = make_llm(a.offline, a.model)
    pipeline = RAGPipeline(index, llm, k=a.k)

    if a.cmd == "ask":
        print(json.dumps(pipeline.ask(a.question).model_dump(exclude={"retrieved"}), indent=2))
        return 0

    judge = None if a.no_judge else (FakeLLM() if a.offline else ClaudeLLM(model=a.judge_model, effort="low"))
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
