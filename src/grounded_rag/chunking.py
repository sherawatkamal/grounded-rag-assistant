"""Chunking strategies. Chunks keep character offsets into the source document.

Offsets make evaluation independent of the strategy: gold evidence is a document span, so the
same labels score any chunking.
"""

from __future__ import annotations

import re
from collections.abc import Iterator

from langchain_text_splitters import RecursiveCharacterTextSplitter
from pydantic import BaseModel

from grounded_rag.config import ChunkStrategy
from grounded_rag.corpus import Document

_HEADING = re.compile(r"^(#{1,6})\s+(.+?)\s*$")
_FENCE = re.compile(r"^\s*(```|~~~)")


class Chunk(BaseModel):
    chunk_id: str
    doc_id: str
    title: str
    url: str
    section: str
    start: int
    end: int
    text: str
    index_text: str


def _sections(text: str) -> Iterator[tuple[str, int, int]]:
    """Yield ``(heading path, start, end)``, ignoring ``#`` comments inside code fences."""
    path: list[tuple[int, str]] = []
    start = position = 0
    label = ""
    in_fence = False
    for line in text.splitlines(keepends=True):
        if _FENCE.match(line):
            in_fence = not in_fence
        heading = None if in_fence else _HEADING.match(line)
        if heading:
            if text[start:position].strip():
                yield label, start, position
            level = len(heading.group(1))
            path = [p for p in path if p[0] < level] + [(level, heading.group(2))]
            label = " > ".join(name for _, name in path)
            start = position
        position += len(line)
    if text[start:].strip():
        yield label, start, len(text)


def _section_at(sections: list[tuple[str, int, int]], offset: int) -> str:
    return next((label for label, start, end in sections if start <= offset < end), "")


def chunk_document(
    doc: Document, strategy: ChunkStrategy, size: int = 1000, overlap: int = 150
) -> list[Chunk]:
    """Split one document.

    ``fixed``: sliding character window that ignores structure (baseline).
    ``structured``: never crosses a heading; splits long sections at paragraph boundaries.
    ``contextual``: ``structured`` plus the title and heading path in the indexed text.
    """
    if overlap >= size:
        raise ValueError("chunk_overlap must be smaller than chunk_size")
    sections = list(_sections(doc.text))
    spans: list[tuple[int, int]] = []
    if strategy == "fixed":
        for start in range(0, len(doc.text), size - overlap):
            spans.append((start, min(start + size, len(doc.text))))
            if start + size >= len(doc.text):
                break
    else:
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=size, chunk_overlap=overlap, add_start_index=True
        )
        for _, begin, end in sections:
            for piece in splitter.create_documents([doc.text[begin:end]]):
                offset = begin + int(piece.metadata["start_index"])
                spans.append((offset, offset + len(piece.page_content)))

    chunks = []
    for number, (start, end) in enumerate(spans):
        text = doc.text[start:end]
        section = _section_at(sections, start)
        prefix = f"{doc.title}" + (f" > {section}" if section else "")
        chunks.append(
            Chunk(
                chunk_id=f"{doc.doc_id}:{number}",
                doc_id=doc.doc_id,
                title=doc.title,
                url=doc.url,
                section=section,
                start=start,
                end=end,
                text=text,
                index_text=f"{prefix}\n{text}" if strategy == "contextual" else text,
            )
        )
    return chunks
