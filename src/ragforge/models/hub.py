"""Download / package trained adapters.

Why weights aren't committed to git: git keeps every version of every file forever, so
retraining a 19 MB adapter ten times adds 190 MB to every clone, and GitHub rejects files
over 100 MB. Weights are release artifacts, like a compiled binary. They live in GitHub
Releases (or the Hugging Face Hub); the repo holds the code and data that reproduce them.

    ragforge model download            # fetches the published adapters into runs/
    ragforge model package --out dist  # tars runs/<adapter> dirs for a new release
"""

from __future__ import annotations

import tarfile
from pathlib import Path

REPO = "AURA-stack-svg/ragforge"
RELEASE = "v0.4.0"
ADAPTERS = [
    "sft-smollm2-135m",
    "dpo-smollm2-135m",
    "sft-smollm2-360m",
    "distill-360m-to-135m",
    "sft-qwen2.5-0.5b",
]
KEEP = (
    "adapter_config.json",
    "adapter_model.safetensors",
    "tokenizer.json",
    "tokenizer_config.json",
    "chat_template.jinja",
    "special_tokens_map.json",
    "README.md",
)


def url(name: str, release: str = RELEASE, repo: str = REPO) -> str:
    return f"https://github.com/{repo}/releases/download/{release}/{name}.tar.gz"


def download(names: list[str] | None = None, dest: str | Path = "runs", release: str = RELEASE) -> list[str]:
    import io

    import httpx

    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    got = []
    for name in names or ADAPTERS:
        if (dest / name / "adapter_model.safetensors").exists():
            got.append(f"{name} (already present)")
            continue
        r = httpx.get(url(name, release), follow_redirects=True, timeout=300)
        r.raise_for_status()
        with tarfile.open(fileobj=io.BytesIO(r.content), mode="r:gz") as tar:
            tar.extractall(dest, filter="data")  # "data" filter blocks path traversal / links
        got.append(f"{name} ({len(r.content) / 1e6:.1f} MB)")
    return got


def package(names: list[str] | None = None, src: str | Path = "runs", out: str | Path = "dist") -> list[Path]:
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    made = []
    for name in names or ADAPTERS:
        d = Path(src) / name
        if not d.exists():
            continue
        path = out / f"{name}.tar.gz"
        with tarfile.open(path, "w:gz") as tar:
            for f in KEEP:
                if (d / f).exists():
                    tar.add(d / f, arcname=f"{name}/{f}")
        made.append(path)
    return made
