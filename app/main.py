"""FastAPI application entrypoint for the Hybrid Retrieval RAG YouTube Chatbot."""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from typing import AsyncIterator

from fastapi import Depends, FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app import __version__
from app.config import get_settings
from app.errors import AppError
from app.schemas import (
    ChatRequest,
    ChatResponse,
    ClearSessionResponse,
    DeleteVideoResponse,
    ErrorResponse,
    HealthResponse,
    IngestRequest,
    IngestResponse,
    RetrieveRequest,
    RetrieveResponse,
    SessionHistoryResponse,
    VideoInfo,
    VideoListResponse,
)
from app.service import RAGService

logger = logging.getLogger(__name__)


def _configure_logging(level_name: str) -> None:
    level = getattr(logging, level_name.upper(), logging.INFO)
    logging.basicConfig(
        level=level,
        format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
    )


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    settings = get_settings()
    _configure_logging(settings.log_level)
    if not hasattr(app.state, "rag_service") or app.state.rag_service is None:
        app.state.rag_service = RAGService(settings)
    svc: RAGService = app.state.rag_service
    info = svc.health()
    logger.info(
        "Started Hybrid RAG YouTube Chatbot API v%s | videos=%d chunks=%d | "
        "embeddings=%s (%s) | llm=%s | hf_ready=%s gemini_ready=%s",
        info.version,
        info.indexed_videos,
        info.total_chunks,
        info.embedding_provider,
        info.embedding_model,
        info.gemini_model,
        info.hf_token_configured,
        info.google_api_key_configured,
    )
    yield
    logger.info("Shutting down Hybrid RAG YouTube Chatbot API.")


def get_service(request: Request) -> RAGService:
    return request.app.state.rag_service


def create_app(service: RAGService | None = None) -> FastAPI:
    """Create and configure the FastAPI application (supports injecting mocks for tests)."""
    settings = get_settings()
    application = FastAPI(
        title="Hybrid Retrieval RAG YouTube Chatbot API",
        description=(
            "Production-structured Hybrid Retrieval RAG backend combining Chroma dense vector search "
            "(Hugging Face embeddings) and BM25 sparse keyword search via Reciprocal Rank Fusion (RRF), "
            "powered by Google Gemini through pure LangChain LCEL (no LangGraph)."
        ),
        version=__version__,
        lifespan=lifespan,
    )

    if service is not None:
        application.state.rag_service = service

    application.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @application.exception_handler(AppError)
    async def handle_app_error(_request: Request, exc: AppError) -> JSONResponse:
        body = ErrorResponse(error=exc.message, code=exc.code, detail=exc.message)
        return JSONResponse(status_code=exc.http_status, content=body.model_dump())

    @application.exception_handler(Exception)
    async def handle_unexpected_error(_request: Request, exc: Exception) -> JSONResponse:
        logger.exception("Unhandled server error: %s", exc)
        body = ErrorResponse(
            error="An unexpected internal server error occurred.",
            code="internal_error",
            detail=str(exc) if settings.log_level.upper() == "DEBUG" else None,
        )
        return JSONResponse(status_code=500, content=body.model_dump())

    @application.get("/", tags=["Meta"])
    def root() -> dict[str, str]:
        return {
            "service": "Hybrid Retrieval RAG YouTube Chatbot API",
            "version": __version__,
            "docs": "/docs",
            "health": "/api/v1/health",
        }

    @application.get("/api/v1/health", response_model=HealthResponse, tags=["Meta"])
    def health(svc: RAGService = Depends(get_service)) -> HealthResponse:
        return svc.health()

    @application.post(
        "/api/v1/videos/ingest",
        response_model=IngestResponse,
        tags=["Videos"],
    )
    def ingest_video(
        payload: IngestRequest,
        svc: RAGService = Depends(get_service),
    ) -> IngestResponse:
        return svc.ingest_video(payload)

    @application.get("/api/v1/videos", response_model=VideoListResponse, tags=["Videos"])
    def list_videos(svc: RAGService = Depends(get_service)) -> VideoListResponse:
        return svc.list_videos()

    @application.get(
        "/api/v1/videos/{video_id}",
        response_model=VideoInfo,
        tags=["Videos"],
    )
    def get_video(
        video_id: str,
        svc: RAGService = Depends(get_service),
    ) -> VideoInfo:
        return svc.get_video(video_id)

    @application.delete(
        "/api/v1/videos/{video_id}",
        response_model=DeleteVideoResponse,
        tags=["Videos"],
    )
    def delete_video(
        video_id: str,
        svc: RAGService = Depends(get_service),
    ) -> DeleteVideoResponse:
        return svc.delete_video(video_id)

    @application.post(
        "/api/v1/retrieve",
        response_model=RetrieveResponse,
        tags=["RAG"],
    )
    def retrieve_only(
        payload: RetrieveRequest,
        svc: RAGService = Depends(get_service),
    ) -> RetrieveResponse:
        return svc.retrieve(payload)

    @application.post("/api/v1/chat", response_model=ChatResponse, tags=["RAG"])
    def chat(
        payload: ChatRequest,
        svc: RAGService = Depends(get_service),
    ) -> ChatResponse:
        return svc.chat(payload)

    @application.get(
        "/api/v1/sessions/{session_id}",
        response_model=SessionHistoryResponse,
        tags=["Sessions"],
    )
    def get_session(
        session_id: str,
        svc: RAGService = Depends(get_service),
    ) -> SessionHistoryResponse:
        return svc.get_session_history(session_id)

    @application.delete(
        "/api/v1/sessions/{session_id}",
        response_model=ClearSessionResponse,
        tags=["Sessions"],
    )
    def clear_session(
        session_id: str,
        svc: RAGService = Depends(get_service),
    ) -> ClearSessionResponse:
        return svc.clear_session(session_id)

    return application


app = create_app()
