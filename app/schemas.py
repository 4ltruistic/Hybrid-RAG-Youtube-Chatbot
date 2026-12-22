"""Pydantic v2 request and response schemas for the FastAPI backend."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, model_validator

RetrievalMode = Literal["hybrid", "dense", "sparse"]


class ErrorResponse(BaseModel):
    error: str
    code: str
    detail: str | None = None


class HealthResponse(BaseModel):
    status: str
    version: str
    indexed_videos: int
    total_chunks: int
    embedding_provider: str
    embedding_model: str
    gemini_model: str
    hf_token_configured: bool
    google_api_key_configured: bool
    framework: str = "LangChain LCEL (no LangGraph)"


class IngestRequest(BaseModel):
    url: str = Field(
        ...,
        min_length=5,
        max_length=500,
        description="YouTube video URL or 11-character video ID.",
        examples=["https://www.youtube.com/watch?v=dQw4w9WgXcQ"],
    )
    languages: list[str] = Field(
        default=["en", "en-US", "en-GB"],
        min_length=1,
        description="Preferred transcript language codes in priority order.",
    )
    force_reindex: bool = Field(
        default=False,
        description="Re-fetch and overwrite existing chunks if the video is already indexed.",
    )


class VideoInfo(BaseModel):
    video_id: str
    title: str
    author: str | None = None
    thumbnail_url: str
    source_url: str
    language_code: str
    is_generated_transcript: bool
    chunk_count: int
    duration_seconds: float
    duration_formatted: str
    indexed_at: str


class IngestResponse(BaseModel):
    video: VideoInfo
    already_indexed: bool
    message: str


class VideoListResponse(BaseModel):
    videos: list[VideoInfo]
    total_videos: int
    total_chunks: int


class DeleteVideoResponse(BaseModel):
    video_id: str
    deleted_chunks: int
    message: str


class RetrievalParams(BaseModel):
    video_ids: list[str] | None = Field(
        default=None,
        description="Optional list of indexed video IDs to filter retrieval. None searches all videos.",
    )
    top_k: int = Field(default=5, ge=1, le=20)
    mode: RetrievalMode = Field(default="hybrid")
    dense_weight: float = Field(default=0.6, ge=0.0, le=1.0)
    bm25_weight: float = Field(default=0.4, ge=0.0, le=1.0)
    rrf_k: int = Field(default=60, ge=1, le=200)

    @model_validator(mode="after")
    def _validate_hybrid_weights(self) -> RetrievalParams:
        if self.mode == "hybrid" and self.dense_weight == 0.0 and self.bm25_weight == 0.0:
            raise ValueError("In hybrid mode, at least one of dense_weight or bm25_weight must be > 0.")
        return self


class RetrieveRequest(RetrievalParams):
    query: str = Field(..., min_length=1, max_length=2000)


class SourceChunk(BaseModel):
    citation_id: str
    chunk_id: str
    video_id: str
    video_title: str
    chunk_index: int
    start_time: float
    end_time: float
    start_timestamp: str
    end_timestamp: str
    youtube_url: str
    text: str
    rrf_score: float
    dense_rank: int | None = None
    dense_score: float | None = None
    bm25_rank: int | None = None
    bm25_score: float | None = None
    retrieval_sources: list[str]


class RetrieveResponse(BaseModel):
    query: str
    retrieval_mode: RetrievalMode
    sources: list[SourceChunk]
    latency_ms: float


class ChatRequest(RetrievalParams):
    question: str = Field(..., min_length=1, max_length=2000)
    session_id: str = Field(
        default="default",
        min_length=1,
        max_length=128,
        pattern=r"^[A-Za-z0-9_.:-]+$",
    )
    temperature: float | None = Field(default=None, ge=0.0, le=1.0)


class ChatResponse(BaseModel):
    answer: str
    session_id: str
    question: str
    rewritten_query: str | None = None
    retrieval_mode: RetrievalMode
    model_used: str
    sources: list[SourceChunk]
    latency_ms: float


class HistoryMessage(BaseModel):
    role: Literal["human", "ai"]
    content: str


class SessionHistoryResponse(BaseModel):
    session_id: str
    messages: list[HistoryMessage]
    message_count: int


class ClearSessionResponse(BaseModel):
    session_id: str
    cleared: bool
    message: str
