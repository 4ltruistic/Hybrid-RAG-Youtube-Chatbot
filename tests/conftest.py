"""Shared offline deterministic fixtures for unit and API integration tests."""

from __future__ import annotations

import hashlib
import math
import uuid
from pathlib import Path

import chromadb
import pytest
from langchain_core.embeddings import Embeddings
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult

from app.config import Settings
from app.retrieval import HybridIndexStore
from app.service import RAGService
from app.youtube import FetchedTranscriptData, TranscriptSnippet, VideoMetadata


class KeywordHashEmbeddings(Embeddings):
    """Deterministic unit-norm bag-of-words hash embeddings for fast offline tests."""

    def __init__(self, dim: int = 32) -> None:
        self.dim = dim

    def _embed(self, text: str) -> list[float]:
        vec = [0.0] * self.dim
        words = [w.strip(".,!?;:\"'()[]{}").lower() for w in text.split()]
        for word in words:
            if not word:
                continue
            digest = hashlib.sha256(word.encode("utf-8")).digest()
            idx = int.from_bytes(digest[:2], "big") % self.dim
            sign = 1.0 if digest[2] % 2 == 0 else -1.0
            vec[idx] += sign
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [v / norm for v in vec]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed(text)


class RecordingFakeChatModel(BaseChatModel):
    """Minimal LangChain chat model recording prompts and returning deterministic responses."""

    responses: list[str]
    calls: list[list[BaseMessage]] = []
    _cursor: int = 0

    @property
    def _llm_type(self) -> str:
        return "recording-fake-chat"

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: object = None,
        **kwargs: object,
    ) -> ChatResult:
        self.calls.append(list(messages))
        text = self.responses[min(self._cursor, len(self.responses) - 1)]
        self._cursor += 1
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content=text))])


@pytest.fixture
def tmp_settings(tmp_path: Path) -> Settings:
    return Settings(
        DATA_DIR=tmp_path / "data",
        GOOGLE_API_KEY="test-google-key-valid-value",
        HF_TOKEN="test-hf-token-valid-value",
        CHUNK_SIZE=220,
        CHUNK_OVERLAP=40,
        CHROMA_COLLECTION_NAME=f"test_{uuid.uuid4().hex[:8]}",
    )


@pytest.fixture
def fake_embeddings() -> KeywordHashEmbeddings:
    return KeywordHashEmbeddings(dim=32)


@pytest.fixture
def ephemeral_chroma() -> chromadb.ClientAPI:
    return chromadb.EphemeralClient()


@pytest.fixture
def index_store(
    tmp_settings: Settings,
    fake_embeddings: KeywordHashEmbeddings,
    ephemeral_chroma: chromadb.ClientAPI,
) -> HybridIndexStore:
    return HybridIndexStore(
        corpus_path=tmp_settings.bm25_corpus_path,
        collection_name=tmp_settings.chroma_collection_name,
        embeddings_factory=lambda: fake_embeddings,
        chroma_client=ephemeral_chroma,
    )


@pytest.fixture
def sample_service(
    tmp_settings: Settings,
    index_store: HybridIndexStore,
) -> RAGService:
    fake_llm = RecordingFakeChatModel(
        responses=[
            "Hybrid retrieval combines Chroma dense vectors and BM25 using RRF [S1, 00:00].",
            "RRF combines dense and sparse ranks cleanly",
            "Reciprocal Rank Fusion scores documents using 1 / (k + rank) [S1, 00:15].",
        ],
        calls=[],
    )

    def _meta(video_id: str) -> VideoMetadata:
        return VideoMetadata(
            video_id=video_id,
            title=f"Lecture {video_id}",
            author="Test Channel",
            thumbnail_url=f"https://img.youtube.com/vi/{video_id}/hqdefault.jpg",
            source_url=f"https://www.youtube.com/watch?v={video_id}",
        )

    def _transcript(video_id: str, languages: list[str]) -> FetchedTranscriptData:
        if video_id == "dQw4w9WgXcQ":
            snippets = [
                TranscriptSnippet(
                    "Hybrid retrieval combines dense semantic embeddings with sparse BM25 keyword search.",
                    0.0,
                    15.0,
                ),
                TranscriptSnippet(
                    "Reciprocal Rank Fusion RRF computes 1 divided by k plus rank for each document.",
                    15.0,
                    15.0,
                ),
                TranscriptSnippet(
                    "Error code E402 happens when Hugging Face token authentication fails.",
                    30.0,
                    12.0,
                ),
            ]
        else:
            snippets = [
                TranscriptSnippet(
                    "FastAPI provides typed Pydantic v2 validation and automatic OpenAPI docs.",
                    0.0,
                    14.0,
                ),
                TranscriptSnippet(
                    "Streamlit offers a rapid frontend UI for conversational AI prototypes.",
                    14.0,
                    14.0,
                ),
            ]
        return FetchedTranscriptData(
            snippets=snippets,
            language_code=languages[0] if languages else "en",
            is_generated=False,
            duration_seconds=max(s.end for s in snippets),
        )

    return RAGService(
        tmp_settings,
        index_store=index_store,
        llm_factory=lambda _temp: fake_llm,
        metadata_fetcher=_meta,
        transcript_fetcher=_transcript,
    )
