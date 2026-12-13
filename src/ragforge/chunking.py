"""Structure-aware chunking.

Markdown is split on headings first (so a chunk never straddles two topics),
then each section is windowed by words with overlap. Every chunk keeps its
heading path, which is both a retrieval signal and a citation label.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

HEADING = re.compile(r"^(#{1,6})\s+(.*)$")


@dataclass
class Chunk:
    id: str
    source: str
    heading: str
    text: str
    metadata: dict = field(default_factory=dict)

    @property
    def embed_text(self) -> str:
        # Prepending the heading path gives short chunks the context they lack.
        return f"{self.heading}\n{self.text}" if self.heading else self.text


def split_sections(markdown: str) -> list[tuple[str, str]]:
    """Return (heading_path, body) pairs. heading_path looks like 'Pricing > Pro plan'."""
    stack: list[str] = []
    sections: list[tuple[str, list[str]]] = [("", [])]
    for line in markdown.splitlines():
        m = HEADING.match(line)
        if m:
            level, title = len(m.group(1)), m.group(2).strip()
            stack = stack[: level - 1] + [title]
            sections.append((" > ".join(stack), []))
        else:
            sections[-1][1].append(line)
    out = []
    for heading, lines in sections:
        body = "\n".join(lines).strip()
        if body:
            out.append((heading, body))
    return out


def window(words: list[str], size: int, overlap: int) -> list[list[str]]:
    if size <= overlap:
        raise ValueError("chunk size must be larger than overlap")
    if len(words) <= size:
        return [words]
    step = size - overlap
    return [words[i : i + size] for i in range(0, max(len(words) - overlap, 1), step)]


def chunk_text(text: str, source: str, size: int = 160, overlap: int = 40) -> list[Chunk]:
    chunks: list[Chunk] = []
    for heading, body in split_sections(text):
        for piece in window(body.split(), size, overlap):
            chunks.append(
                Chunk(
                    id=f"{source}#{len(chunks)}",
                    source=source,
                    heading=heading,
                    text=" ".join(piece),
                )
            )
    return chunks


def read_pdf(path: str | Path) -> str:
    """Extract text page by page; each page becomes a '# Page n' section so
    chunks never straddle pages and citations can point at a page."""
    from pypdf import PdfReader

    reader = PdfReader(str(path))
    pages = [(i + 1, (page.extract_text() or "").strip()) for i, page in enumerate(reader.pages)]
    return "\n\n".join(f"# Page {n}\n{text}" for n, text in pages if text)


def read_file(path: Path) -> str:
    if path.suffix.lower() == ".pdf":
        return read_pdf(path)
    return path.read_text(encoding="utf-8")


def load_directory(path: str | Path, size: int = 160, overlap: int = 40) -> list[Chunk]:
    root = Path(path)
    files = sorted(p for p in root.rglob("*") if p.suffix.lower() in {".md", ".txt", ".pdf"})
    chunks: list[Chunk] = []
    for f in files:
        chunks.extend(chunk_text(read_file(f), f.relative_to(root).as_posix(), size, overlap))
    return chunks
