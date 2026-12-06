"""HTTP API."""

from __future__ import annotations

import logging
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, Field

from grounded_rag.config import RetrievalMode, Settings
from grounded_rag.llm import BudgetExceeded, LLMError
from grounded_rag.logs import configure_logging
from grounded_rag.pipeline import Answer, Assistant
from grounded_rag.retrieval import Retrieval

logger = logging.getLogger(__name__)


class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=1000, pattern=r"\S")


class RetrieveRequest(AskRequest):
    mode: RetrievalMode = "hybrid"
    top_k: int = Field(5, ge=1, le=20)


class Info(BaseModel):
    model: str
    chunk_strategy: str
    retrieval_mode: str
    top_k: int
    min_similarity: float
    enforce_citations: bool
    chunks: int


def create_app(
    factory: Callable[[], Assistant] = lambda: Assistant.from_settings(Settings()),
) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        configure_logging()
        app.state.assistant = factory()
        yield

    app = FastAPI(title="Grounded RAG Assistant", version="0.1.0", lifespan=lifespan)

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/info")
    def info(request: Request) -> Info:
        assistant: Assistant = request.app.state.assistant
        cfg = assistant.settings
        return Info(
            model=assistant.llm.model,
            chunk_strategy=cfg.chunk_strategy,
            retrieval_mode=cfg.retrieval_mode,
            top_k=cfg.top_k,
            min_similarity=cfg.min_similarity,
            enforce_citations=cfg.enforce_citations,
            chunks=len(assistant.index.chunks),
        )

    # The draft is omitted: it can hold an answer that verification rejected.
    @app.post("/ask", response_model=Answer, response_model_exclude={"draft"})
    def ask(body: AskRequest, request: Request) -> Answer:
        assistant: Assistant = request.app.state.assistant
        try:
            return assistant.ask(body.question)
        except BudgetExceeded as exc:
            raise HTTPException(429, "model call budget exhausted") from exc
        except LLMError as exc:
            logger.error("model call failed: %s", exc)
            raise HTTPException(502, "the language model is unavailable") from exc

    @app.post("/retrieve")
    def retrieve(body: RetrieveRequest, request: Request) -> Retrieval:
        assistant: Assistant = request.app.state.assistant
        return assistant.index.search(body.question, body.mode, body.top_k)

    return app
