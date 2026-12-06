"""Environment-based configuration. Every field can be set as ``RAG_<FIELD>``."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

ChunkStrategy = Literal["fixed", "structured", "contextual"]
RetrievalMode = Literal["dense", "bm25", "hybrid"]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="RAG_", env_file=".env", extra="ignore")

    corpus_dir: Path = Path("data/corpus")
    index_dir: Path = Path("data/index")

    chunk_strategy: ChunkStrategy = "structured"
    chunk_size: int = Field(1000, ge=200, le=4000, description="characters")
    chunk_overlap: int = Field(150, ge=0)
    embedder: Literal["sentence-transformers", "hashing"] = "sentence-transformers"
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"

    retrieval_mode: RetrievalMode = "hybrid"
    top_k: int = Field(5, ge=1, le=20)
    min_similarity: float = Field(
        0.0, ge=-1, le=1, description="abstain before generation if the best cosine is lower"
    )
    enforce_citations: bool = True

    llm_provider: Literal["openai-compatible", "anthropic", "mock"] = "mock"
    llm_model: str = ""
    llm_base_url: str = "http://127.0.0.1:8080/v1"
    llm_api_key: SecretStr = SecretStr("")
    llm_native_json_schema: bool = False
    max_tokens: int = Field(400, ge=16)
    timeout_s: float = Field(120, gt=0)
    max_retries: int = Field(2, ge=0, le=5)
    max_model_calls: int = Field(1000, ge=1, description="per assistant instance")
    price_input_per_mtok: float | None = None
    price_output_per_mtok: float | None = None
