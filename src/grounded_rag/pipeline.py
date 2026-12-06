"""Question answering: retrieve, gate, generate, verify, decide."""

from __future__ import annotations

import logging
import time
from typing import Literal

from pydantic import BaseModel

from grounded_rag.config import Settings
from grounded_rag.corpus import load_corpus
from grounded_rag.embeddings import Embedder, HashingEmbedder, SentenceTransformerEmbedder
from grounded_rag.grounding import (
    SYSTEM_PROMPT,
    Citation,
    Draft,
    RejectedCitation,
    build_prompt,
    draft_schema,
    parse_draft,
    verify_citations,
)
from grounded_rag.llm import LLM, LLMRefusal, build_llm
from grounded_rag.retrieval import Hit, Index

logger = logging.getLogger(__name__)

Reason = Literal[
    "answered",
    "low_retrieval_similarity",
    "model_abstained",
    "no_verified_citation",
    "malformed_output",
    "model_refused",
]
INSUFFICIENT = "The indexed documents do not contain enough evidence to answer this question."


class Usage(BaseModel):
    model_calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    estimated_cost_usd: float | None = None


class Answer(BaseModel):
    question: str
    status: Literal["answered", "insufficient_evidence"]
    reason: Reason
    answer: str
    citations: list[Citation]
    rejected_citations: list[RejectedCitation]
    draft: Draft | None
    hits: list[Hit]
    best_similarity: float
    model: str
    usage: Usage
    retrieval_s: float
    generation_s: float


def decide(
    draft: Draft | None, citations: list[Citation], best_similarity: float, settings: Settings
) -> Reason:
    """Pure policy, so evaluation can replay recorded drafts under other settings."""
    if best_similarity < settings.min_similarity:
        return "low_retrieval_similarity"
    if draft is None:
        return "malformed_output"
    if not draft.sufficient or not draft.answer.strip():
        return "model_abstained"
    if settings.enforce_citations and not citations:
        return "no_verified_citation"
    return "answered"


class Assistant:
    def __init__(self, index: Index, llm: LLM, settings: Settings) -> None:
        self.index, self.llm, self.settings = index, llm, settings

    @classmethod
    def from_settings(cls, settings: Settings) -> Assistant:
        embedder: Embedder = (
            HashingEmbedder()
            if settings.embedder == "hashing"
            else SentenceTransformerEmbedder(settings.embedding_model)
        )
        index = Index.build(load_corpus(settings.corpus_dir), settings, embedder)
        return cls(index, build_llm(settings), settings)

    def ask(self, question: str) -> Answer:
        question = question.strip()
        if not question:
            raise ValueError("question is empty")
        cfg = self.settings
        started = time.perf_counter()
        retrieval = self.index.search(question, cfg.retrieval_mode, cfg.top_k)
        retrieval_s = time.perf_counter() - started

        draft: Draft | None = None
        usage = Usage()
        refused = False
        started = time.perf_counter()
        # The gate runs first, so hopeless questions cost no tokens.
        if retrieval.hits and retrieval.best_similarity >= cfg.min_similarity:
            try:
                draft = self._generate(question, retrieval.hits, usage)
            except LLMRefusal:
                refused = True
        generation_s = time.perf_counter() - started

        citations, rejected = verify_citations(draft, retrieval.hits) if draft else ([], [])
        reason = decide(draft, citations, retrieval.best_similarity, cfg)
        if refused:
            reason = "model_refused"
        elif not retrieval.hits:
            reason = "low_retrieval_similarity"
        answered = reason == "answered"
        logger.info(
            "question answered",
            extra={
                "reason": reason,
                "input_tokens": usage.input_tokens,
                "output_tokens": usage.output_tokens,
                "latency_s": round(retrieval_s + generation_s, 3),
            },
        )
        return Answer(
            question=question,
            status="answered" if answered else "insufficient_evidence",
            reason=reason,
            answer=draft.answer.strip() if answered and draft else INSUFFICIENT,
            citations=citations if answered else [],
            rejected_citations=rejected,
            draft=draft,
            hits=retrieval.hits,
            best_similarity=retrieval.best_similarity,
            model=self.llm.model,
            usage=usage,
            retrieval_s=retrieval_s,
            generation_s=generation_s,
        )

    def _generate(self, question: str, hits: list[Hit], usage: Usage) -> Draft | None:
        """One call, plus at most one repair call when the output does not parse."""
        prompt = build_prompt(question, hits)
        for attempt in range(2):
            response = self.llm.complete(SYSTEM_PROMPT, prompt, draft_schema())
            usage.model_calls += 1
            usage.input_tokens += response.input_tokens
            usage.output_tokens += response.output_tokens
            cfg = self.settings
            if cfg.price_input_per_mtok is not None and cfg.price_output_per_mtok is not None:
                usage.estimated_cost_usd = (
                    usage.input_tokens * cfg.price_input_per_mtok
                    + usage.output_tokens * cfg.price_output_per_mtok
                ) / 1e6
            try:
                return parse_draft(response.text)
            except ValueError as exc:
                logger.warning("unparseable model output", extra={"attempt": attempt})
                prompt += (
                    f"\n\nYour previous reply was rejected ({str(exc)[:200]}). "
                    "Return only the JSON object, with short quotes."
                )
        return None
