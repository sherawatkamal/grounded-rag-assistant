"""Dense (FAISS), lexical (BM25) and reciprocal-rank-fusion retrieval over one chunk list."""

from __future__ import annotations

import hashlib
import math
import re
from collections import Counter, defaultdict
from pathlib import Path

import faiss
import numpy as np
from pydantic import BaseModel

from grounded_rag.chunking import Chunk, chunk_document
from grounded_rag.config import RetrievalMode, Settings
from grounded_rag.corpus import Document
from grounded_rag.embeddings import Embedder

_WORD = re.compile(r"[A-Za-z0-9]+")
_CAMEL = re.compile(r"[A-Z]?[a-z]+|[A-Z]+(?![a-z])|\d+")
_STOP = frozenset(
    "a an and are as at be by do does for from how i if in is it my of on or that the this to "
    "was what when which will with you your".split()
)
RRF_K = 60


class Hit(BaseModel):
    chunk: Chunk
    score: float
    similarity: float


class Retrieval(BaseModel):
    hits: list[Hit]
    best_similarity: float


def tokenize(text: str) -> list[str]:
    """Lower-case words; identifiers such as ``backoffLimit`` also emit their parts."""
    tokens = []
    for word in _WORD.findall(text):
        parts = _CAMEL.findall(word)
        tokens.append(word.lower())
        if len(parts) > 1:
            tokens.extend(p.lower() for p in parts)
    return [t for t in tokens if t not in _STOP]


class BM25:
    def __init__(self, texts: list[str], k1: float = 1.2, b: float = 0.75) -> None:
        self.k1, self.b, self.n = k1, b, len(texts)
        self.postings: dict[str, list[tuple[int, int]]] = defaultdict(list)
        lengths = []
        for i, text in enumerate(texts):
            counts = Counter(tokenize(text))
            lengths.append(sum(counts.values()))
            for token, count in counts.items():
                self.postings[token].append((i, count))
        self.lengths = np.array(lengths, dtype=np.float64)
        self.mean_length = float(self.lengths.mean()) or 1.0

    def scores(self, query: str) -> np.ndarray:
        out = np.zeros(self.n)
        for token in set(tokenize(query)):
            posting = self.postings.get(token, [])
            idf = math.log(1 + (self.n - len(posting) + 0.5) / (len(posting) + 0.5))
            for i, tf in posting:
                norm = self.k1 * (1 - self.b + self.b * self.lengths[i] / self.mean_length)
                out[i] += idf * tf * (self.k1 + 1) / (tf + norm)
        return out


class Index:
    def __init__(self, chunks: list[Chunk], vectors: np.ndarray, embedder: Embedder) -> None:
        if len(chunks) != len(vectors):
            raise ValueError("chunks and vectors differ in length")
        self.chunks = chunks
        self.embedder = embedder
        self.faiss = faiss.IndexFlatIP(vectors.shape[1])
        self.faiss.add(vectors)
        self.bm25 = BM25([c.index_text for c in chunks])

    @classmethod
    def build(cls, documents: list[Document], settings: Settings, embedder: Embedder) -> Index:
        """Load a cached index, or build one. The key covers the chunk texts and the embedder."""
        chunks = [
            chunk
            for doc in documents
            for chunk in chunk_document(
                doc, settings.chunk_strategy, settings.chunk_size, settings.chunk_overlap
            )
        ]
        digest = hashlib.sha256(embedder.name.encode())
        for chunk in chunks:
            digest.update(b"\0" + chunk.index_text.encode())
        path: Path = settings.index_dir / f"{digest.hexdigest()[:16]}.npy"
        if path.exists():
            vectors = np.load(path, allow_pickle=False)
        else:
            vectors = embedder.embed([c.index_text for c in chunks])
            path.parent.mkdir(parents=True, exist_ok=True)
            np.save(path, vectors, allow_pickle=False)
        return cls(chunks, vectors, embedder)

    def search(self, query: str, mode: RetrievalMode, k: int) -> Retrieval:
        n = len(self.chunks)
        # An exact search over every chunk is cheap at this size and gives true ranks for fusion.
        sims, ids = self.faiss.search(self.embedder.embed([query]), n)
        similarity = np.empty(n)
        similarity[ids[0]] = sims[0]
        dense_order = ids[0]
        lexical = self.bm25.scores(query)
        lexical_order = [int(i) for i in np.argsort(-lexical, kind="stable") if lexical[i] > 0]
        if mode == "dense":
            scores = {int(i): float(similarity[i]) for i in dense_order[:k]}
        elif mode == "bm25":
            scores = {i: float(lexical[i]) for i in lexical_order[:k]}
        else:
            scores = defaultdict(float)
            for order in (dense_order[:50], lexical_order[:50]):
                for rank, i in enumerate(order, start=1):
                    scores[int(i)] += 1 / (RRF_K + rank)
        ranked = sorted(scores, key=lambda i: (-scores[i], i))[:k]
        return Retrieval(
            hits=[
                Hit(chunk=self.chunks[i], score=scores[i], similarity=float(similarity[i]))
                for i in ranked
            ],
            best_similarity=float(sims[0][0]),
        )
