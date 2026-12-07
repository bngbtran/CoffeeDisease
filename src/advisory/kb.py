"""Load the Markdown knowledge base and split it into retrievable chunks (one per ``##`` section)."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

import yaml

_FRONT = re.compile(r"^---\s*\n(.*?)\n---\s*\n", re.S)


@dataclass(frozen=True)
class Chunk:
    id: str
    doc_id: str
    title: str  # document title
    section: str
    text: str
    disease: str
    source: str
    status: str
    url: str | None = None
    verify_against: tuple[str, ...] = field(default_factory=tuple)

    @property
    def display_title(self) -> str:
        return f"{self.title} – {self.section}"


def parse_document(text: str, fallback_id: str) -> list[Chunk]:
    m = _FRONT.match(text)
    meta = yaml.safe_load(m.group(1)) if m else {}
    body = text[m.end() :] if m else text
    doc_id = str(meta.get("id", fallback_id))
    title = str(meta.get("title", doc_id))
    chunks: list[Chunk] = []
    parts = re.split(r"^##\s+(.+)$", body, flags=re.M)
    # parts = [preamble, heading1, body1, heading2, body2, ...]
    for i in range(1, len(parts), 2):
        section, content = parts[i].strip(), re.sub(r"\s+", " ", parts[i + 1]).strip()
        if not content:
            continue
        chunks.append(
            Chunk(
                id=f"{doc_id}#{len(chunks) + 1}",
                doc_id=doc_id,
                title=title,
                section=section,
                text=content,
                disease=str(meta.get("disease", "general")),
                source=str(meta.get("source", "")),
                status=str(meta.get("status", "draft-unverified")),
                url=meta.get("url"),
                verify_against=tuple(meta.get("verify_against", []) or []),
            )
        )
    return chunks


def load_knowledge_base(docs_dir: str | Path) -> list[Chunk]:
    chunks: list[Chunk] = []
    for path in sorted(Path(docs_dir).glob("*.md")):
        chunks.extend(parse_document(path.read_text(encoding="utf-8"), path.stem))
    if not chunks:
        raise FileNotFoundError(f"no knowledge base documents in {docs_dir}")
    return chunks
