"""Typed application settings loaded from environment / .env."""

from __future__ import annotations

from functools import lru_cache
from typing import Annotated

from pydantic import field_validator, model_validator
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    app_env: str = "dev"
    log_level: str = "INFO"
    api_host: str = "0.0.0.0"
    api_port: int = 8000
    cors_origins: Annotated[list[str], NoDecode] = ["http://localhost:8501"]

    qdrant_url: str = "http://localhost:6333"
    qdrant_api_key: str = ""
    qdrant_collection: str = "rag_chunks"
    qdrant_version: str = "1.15.4"

    embedding_model: str = "BAAI/bge-m3"
    embedding_device: str = "cpu"
    embedding_dim: int = 1024
    embedding_batch_size: int = 16

    reranker_model: str = "BAAI/bge-reranker-v2-m3"
    reranker_device: str = "cpu"
    hf_endpoint: str = "https://hf-mirror.com"

    llm_base_url: str = "https://api.deepseek.com/v1"
    llm_api_key: str = ""
    llm_model: str = "deepseek-chat"
    llm_temperature: float = 0.1
    llm_max_tokens: int = 1024
    llm_mode: str = "api"

    sqlite_path: str = "data/app.db"
    upload_dir: str = "data/uploads"

    chunk_size: int = 500
    chunk_overlap: int = 80
    chunk_min_size: int = 80

    retrieval_dense_top_k: int = 20
    retrieval_sparse_top_k: int = 20
    retrieval_exact_top_k: int = 10
    fusion_top_k: int = 20
    final_top_k: int = 5
    rerank_score_threshold: float = 0.25
    context_max_chars: int = 4000
    history_max_turns: int = 6

    model_warmup: bool = True

    @field_validator("cors_origins", mode="before")
    @classmethod
    def _split_origins(cls, value: object) -> object:
        if isinstance(value, str):
            stripped = value.strip()
            if stripped.startswith("["):
                import json

                return json.loads(stripped)
            return [part.strip() for part in stripped.split(",") if part.strip()]
        return value

    @field_validator("llm_mode")
    @classmethod
    def _validate_mode(cls, value: str) -> str:
        normalized = value.lower().strip()
        if normalized not in {"api", "extractive"}:
            raise ValueError("LLM_MODE must be 'api' or 'extractive'")
        return normalized

    @model_validator(mode="after")
    def _validate_consistency(self) -> Settings:
        if self.embedding_dim != 1024:
            raise ValueError("EMBEDDING_DIM must be 1024 for BAAI/bge-m3")
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError("CHUNK_OVERLAP must be smaller than CHUNK_SIZE")
        if self.chunk_min_size > self.chunk_size:
            raise ValueError("CHUNK_MIN_SIZE must not exceed CHUNK_SIZE")
        if self.final_top_k > self.fusion_top_k:
            raise ValueError("FINAL_TOP_K must not exceed FUSION_TOP_K")
        if self.final_top_k < 1 or self.fusion_top_k < 1:
            raise ValueError("Top-K values must be positive")
        return self

    @property
    def has_llm_key(self) -> bool:
        return bool(self.llm_api_key.strip())

    @property
    def llm_available(self) -> bool:
        return self.llm_mode == "api" and self.has_llm_key


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()


settings = get_settings()
