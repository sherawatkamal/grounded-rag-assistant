from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from grounded_rag.chunking import Chunk
from grounded_rag.config import Settings
from grounded_rag.corpus import Document
from grounded_rag.embeddings import HashingEmbedder
from grounded_rag.llm import LLMResponse
from grounded_rag.pipeline import Assistant
from grounded_rag.retrieval import Hit, Index

TEXTS = {
    "job": "Intro to jobs.\n\n## Retries\n\nThe `.spec.backoffLimit` is set by default to 6.\n\n"
    "```yaml\n# not a heading\nkind: Job\n```\n\n### Per index\n\nIndexed Jobs retry per index.\n",
    "secret": "## Size limit\n\nIndividual Secrets are limited to 1MiB in size.\n\n"
    "## Storage\n\nSecrets are stored\nunencrypted by *default* in etcd.\n",
}


def make_doc(doc_id: str, text: str) -> Document:
    return Document(
        doc_id=doc_id,
        title=doc_id.title(),
        url=f"https://example.test/{doc_id}/",
        source_path="",
        license="test",
        retrieved="2026-01-01",
        sha256="",
        text=text,
    )


def make_hit(text: str, chunk_id: str = "d:0", start: int = 0) -> Hit:
    chunk = Chunk(
        chunk_id=chunk_id,
        doc_id=chunk_id.split(":")[0],
        title="T",
        url="u",
        section="S",
        start=start,
        end=start + len(text),
        text=text,
        index_text=text,
    )
    return Hit(chunk=chunk, score=1, similarity=0.9)


class ScriptedLLM:
    """Returns queued replies and records the prompts it was given."""

    model = "scripted"

    def __init__(self, *replies: Any) -> None:
        self.replies = list(replies)
        self.prompts: list[str] = []

    def complete(self, system: str, user: str, schema: dict[str, Any]) -> LLMResponse:
        self.prompts.append(user)
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        text = reply if isinstance(reply, str) else json.dumps(reply)
        return LLMResponse(text=text, model="s", input_tokens=100, output_tokens=10, latency_s=0)


@pytest.fixture
def documents() -> list[Document]:
    return [make_doc(k, v) for k, v in TEXTS.items()]


@pytest.fixture
def settings(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Settings:
    monkeypatch.chdir(tmp_path)  # keeps a developer's .env out of the tests
    for name in ("RAG_LLM_PROVIDER", "RAG_LLM_MODEL"):
        monkeypatch.delenv(name, raising=False)
    return Settings(index_dir=tmp_path / "index", embedder="hashing", top_k=3)


@pytest.fixture
def index(documents: list[Document], settings: Settings) -> Index:
    return Index.build(documents, settings, HashingEmbedder())


@pytest.fixture
def assistant(index: Index, settings: Settings) -> Any:
    def build(*replies: Any, **overrides: Any) -> Assistant:
        return Assistant(index, ScriptedLLM(*replies), settings.model_copy(update=overrides))

    return build
