"""Hugging Face free embeddings factory with batching, retries, and clean error handling."""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
from langchain_core.embeddings import Embeddings
from langchain_huggingface import HuggingFaceEndpointEmbeddings
from tenacity import retry, retry_if_exception, stop_after_attempt, wait_exponential

from app.config import Settings
from app.errors import ConfigurationError, ExternalServiceError, RateLimitError

logger = logging.getLogger(__name__)


def _is_retryable_hf_error(exc: BaseException) -> bool:
    """Retry transient rate-limit, cold-start (503), timeout, or network errors."""
    msg = str(exc).lower()
    return any(
        token in msg
        for token in (
            "503",
            "502",
            "504",
            "loading",
            "timeout",
            "timed out",
            "temporarily unavailable",
            "connection reset",
        )
    )


def _normalize_vectors(raw: Any, expected_count: int) -> list[list[float]]:
    """Convert Hugging Face feature-extraction responses into 2D float lists."""
    arr = np.asarray(raw, dtype=np.float32)

    if arr.ndim == 1:
        # Single vector returned for a 1-item request
        vectors = arr.reshape(1, -1)
    elif arr.ndim == 2:
        vectors = arr
    elif arr.ndim == 3:
        # Token-level embeddings: (batch, seq_len, hidden) -> mean pool over tokens
        vectors = arr.mean(axis=1)
    else:
        raise ExternalServiceError(
            f"Unexpected embedding tensor shape returned by Hugging Face: {arr.shape}"
        )

    if vectors.shape[0] != expected_count:
        raise ExternalServiceError(
            f"Embedding count mismatch: expected {expected_count}, got {vectors.shape[0]}."
        )

    # Guard against NaN/Inf values
    if not np.isfinite(vectors).all():
        raise ExternalServiceError("Hugging Face returned invalid non-finite embedding values.")

    # L2-normalize locally so cosine similarity is consistent across all HF providers
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    norms = np.where(norms == 0, 1.0, norms)
    vectors = vectors / norms

    return vectors.tolist()


def _translate_hf_error(exc: BaseException, model_name: str) -> Exception:
    msg = str(exc)
    lower = msg.lower()
    if any(code in lower for code in ("401", "unauthorized", "invalid token", "403", "forbidden")):
        return ConfigurationError(
            "Hugging Face authentication failed. Check HF_TOKEN in your .env file "
            "(create a free Read token at https://huggingface.co/settings/tokens)."
        )
    if "429" in lower or "rate limit" in lower or "too many requests" in lower:
        return RateLimitError(
            "Hugging Face free Inference API rate limit reached. Wait briefly and retry."
        )
    return ExternalServiceError(
        f"Hugging Face embedding error for model '{model_name}': {msg}"
    )


class BatchedHuggingFaceEmbeddings(Embeddings):
    """Batched wrapper around LangChain's HuggingFaceEndpointEmbeddings."""

    def __init__(
        self,
        *,
        model: str,
        api_token: str,
        provider: str | None = "hf-inference",
        batch_size: int = 32,
    ) -> None:
        self.model = model
        self.provider = provider
        self.batch_size = max(1, batch_size)
        kwargs: dict[str, Any] = {
            "model": model,
            "task": "feature-extraction",
            "huggingfacehub_api_token": api_token,
        }
        if provider:
            kwargs["provider"] = provider
        self._inner = HuggingFaceEndpointEmbeddings(**kwargs)

    @retry(
        reraise=True,
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1.0, min=1.0, max=6.0),
        retry=retry_if_exception(_is_retryable_hf_error),
    )
    def _embed_batch(self, batch: list[str]) -> list[list[float]]:
        cleaned = [text.replace("\n", " ").strip() or " " for text in batch]
        raw = self._inner.client.feature_extraction(text=cleaned)
        return _normalize_vectors(raw, expected_count=len(cleaned))

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        all_vectors: list[list[float]] = []
        try:
            for i in range(0, len(texts), self.batch_size):
                batch = texts[i : i + self.batch_size]
                all_vectors.extend(self._embed_batch(batch))
        except (ConfigurationError, RateLimitError, ExternalServiceError):
            raise
        except Exception as exc:
            raise _translate_hf_error(exc, self.model) from exc
        return all_vectors

    def embed_query(self, text: str) -> list[float]:
        return self.embed_documents([text])[0]


def build_embeddings(settings: Settings) -> Embeddings:
    """Create the configured free Hugging Face embeddings instance."""
    if settings.embedding_provider == "huggingface_local":
        try:
            from langchain_huggingface import HuggingFaceEmbeddings
        except ImportError as exc:
            raise ConfigurationError(
                "Local embeddings require langchain-huggingface and sentence-transformers. "
                "Install with: pip install sentence-transformers"
            ) from exc

        try:
            return HuggingFaceEmbeddings(
                model_name=settings.hf_embedding_model,
                model_kwargs={"device": "cpu"},
                encode_kwargs={"normalize_embeddings": True},
            )
        except Exception as exc:
            raise ConfigurationError(
                f"Failed to load local Hugging Face model '{settings.hf_embedding_model}'. "
                "Ensure 'sentence-transformers' is installed, or set EMBEDDING_PROVIDER=huggingface_api. "
                f"Details: {exc}"
            ) from exc

    token = settings.effective_hf_token
    if not token:
        raise ConfigurationError(
            "HF_TOKEN is not configured. Add a free Hugging Face Read token to your .env file "
            "(https://huggingface.co/settings/tokens)."
        )

    return BatchedHuggingFaceEmbeddings(
        model=settings.hf_embedding_model,
        api_token=token,
        provider=settings.hf_provider,
        batch_size=settings.embedding_batch_size,
    )
