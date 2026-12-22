"""Application configuration loaded from environment variables and .env file."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

_PLACEHOLDER_MARKERS = ("your_", "replace_", "changeme", "<", "example")


def _clean_secret(value: str | None) -> str | None:
    """Return None when a secret is blank or still contains a placeholder string."""
    if value is None:
        return None
    stripped = value.strip()
    if not stripped:
        return None
    lower = stripped.lower()
    if any(marker in lower for marker in _PLACEHOLDER_MARKERS):
        return None
    return stripped


class Settings(BaseSettings):
    """Typed application settings."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # API Keys (free tiers)
    google_api_key: str | None = Field(default=None, alias="GOOGLE_API_KEY")
    gemini_api_key: str | None = Field(default=None, alias="GEMINI_API_KEY")
    hf_token: str | None = Field(default=None, alias="HF_TOKEN")
    huggingfacehub_api_token: str | None = Field(
        default=None,
        alias="HUGGINGFACEHUB_API_TOKEN",
    )

    # Models
    gemini_model: str = Field(default="gemini-2.5-flash", alias="GEMINI_MODEL")
    embedding_provider: Literal["huggingface_api", "huggingface_local"] = Field(
        default="huggingface_api",
        alias="EMBEDDING_PROVIDER",
    )
    hf_embedding_model: str = Field(
        default="sentence-transformers/all-MiniLM-L6-v2",
        alias="HF_EMBEDDING_MODEL",
    )
    hf_provider: str | None = Field(default="hf-inference", alias="HF_PROVIDER")
    embedding_batch_size: int = Field(
        default=32,
        ge=1,
        le=128,
        alias="EMBEDDING_BATCH_SIZE",
    )

    # Chunking & Hybrid Retrieval Defaults
    chunk_size: int = Field(default=1000, ge=200, le=4000, alias="CHUNK_SIZE")
    chunk_overlap: int = Field(default=200, ge=0, le=1000, alias="CHUNK_OVERLAP")
    default_top_k: int = Field(default=5, ge=1, le=20, alias="DEFAULT_TOP_K")
    default_dense_weight: float = Field(
        default=0.6,
        ge=0.0,
        le=1.0,
        alias="DEFAULT_DENSE_WEIGHT",
    )
    default_bm25_weight: float = Field(
        default=0.4,
        ge=0.0,
        le=1.0,
        alias="DEFAULT_BM25_WEIGHT",
    )
    default_rrf_k: int = Field(default=60, ge=1, le=200, alias="DEFAULT_RRF_K")
    default_temperature: float = Field(
        default=0.2,
        ge=0.0,
        le=1.0,
        alias="DEFAULT_TEMPERATURE",
    )
    max_history_messages: int = Field(
        default=12,
        ge=2,
        le=40,
        alias="MAX_HISTORY_MESSAGES",
    )

    # Storage & Server
    data_dir: Path = Field(default=Path("data"), alias="DATA_DIR")
    chroma_collection_name: str = Field(
        default="youtube_transcripts",
        alias="CHROMA_COLLECTION_NAME",
    )
    api_host: str = Field(default="127.0.0.1", alias="API_HOST")
    api_port: int = Field(default=8000, alias="API_PORT")
    cors_origins: list[str] = Field(
        default=["http://localhost:8501", "http://127.0.0.1:8501"],
        alias="CORS_ORIGINS",
    )
    log_level: str = Field(default="INFO", alias="LOG_LEVEL")

    @field_validator("hf_provider", mode="before")
    @classmethod
    def _empty_provider_to_none(cls, value: str | None) -> str | None:
        if value is None:
            return None
        stripped = str(value).strip()
        return stripped or None

    @property
    def effective_google_api_key(self) -> str | None:
        return _clean_secret(self.google_api_key) or _clean_secret(self.gemini_api_key)

    @property
    def effective_hf_token(self) -> str | None:
        return _clean_secret(self.hf_token) or _clean_secret(
            self.huggingfacehub_api_token
        )

    @property
    def chroma_dir(self) -> Path:
        return self.data_dir / "chroma_db"

    @property
    def bm25_corpus_path(self) -> Path:
        return self.data_dir / "bm25_corpus.json"

    @property
    def registry_path(self) -> Path:
        return self.data_dir / "videos_registry.json"

    def ensure_dirs(self) -> None:
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.chroma_dir.mkdir(parents=True, exist_ok=True)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached singleton settings instance."""
    settings = Settings()
    settings.ensure_dirs()
    return settings
