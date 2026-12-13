"""Load test the HTTP API: concurrent users, latency percentiles, throughput, errors.

Averages hide the slow requests users actually notice, so this reports p50, p95 and p99. Run the
API in one terminal (`ragforge serve`) and this in another:

    ragforge loadtest --url http://localhost:8000 --concurrency 8 --requests 200

Questions are drawn from the eval set, so the mix of easy, hard and unanswerable questions matches
what the system is measured on.
"""

from __future__ import annotations

import asyncio
import json
import random
import statistics
import time
from pathlib import Path


def percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    i = min(len(s) - 1, max(0, round(p / 100 * (len(s) - 1))))
    return s[i]


async def _run(url: str, questions: list[str], concurrency: int, total: int, timeout: float) -> dict:
    import httpx

    latencies: list[float] = []
    errors: dict[str, int] = {}
    cached = 0
    queue: asyncio.Queue[str] = asyncio.Queue()
    for i in range(total):
        queue.put_nowait(questions[i % len(questions)])

    async def worker(client: httpx.AsyncClient) -> None:
        nonlocal cached
        while not queue.empty():
            q = queue.get_nowait()
            t = time.perf_counter()
            try:
                r = await client.post(f"{url}/ask", json={"question": q})
                if r.status_code == 200:
                    latencies.append((time.perf_counter() - t) * 1000)
                    cached += bool(r.json().get("cached"))
                else:
                    errors[str(r.status_code)] = errors.get(str(r.status_code), 0) + 1
            except httpx.HTTPError as e:
                errors[type(e).__name__] = errors.get(type(e).__name__, 0) + 1

    start = time.perf_counter()
    async with httpx.AsyncClient(timeout=timeout) as client:
        await asyncio.gather(*(worker(client) for _ in range(concurrency)))
    wall = time.perf_counter() - start
    ok = len(latencies)
    return {
        "url": url,
        "concurrency": concurrency,
        "requests": total,
        "ok": ok,
        "errors": errors,
        "error_rate": round(1 - ok / total, 4) if total else 0.0,
        "throughput_rps": round(ok / wall, 2) if wall else 0.0,
        "latency_ms": {
            "mean": round(statistics.mean(latencies), 1) if latencies else 0.0,
            "p50": round(percentile(latencies, 50), 1),
            "p95": round(percentile(latencies, 95), 1),
            "p99": round(percentile(latencies, 99), 1),
            "max": round(max(latencies), 1) if latencies else 0.0,
        },
        "cache_hit_rate": round(cached / ok, 3) if ok else 0.0,
        "wall_seconds": round(wall, 2),
    }


def load_test(
    url: str,
    cases_path: str | Path = "evals/golden.jsonl",
    concurrency: int = 8,
    requests: int = 200,
    timeout: float = 120.0,
    seed: int = 0,
) -> dict:
    questions = [
        json.loads(line)["question"] for line in Path(cases_path).read_text().splitlines() if line.strip()
    ]
    random.Random(seed).shuffle(questions)
    return asyncio.run(_run(url.rstrip("/"), questions, concurrency, requests, timeout))
