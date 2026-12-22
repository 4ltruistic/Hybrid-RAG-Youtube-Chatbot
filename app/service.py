"""Application service layer orchestrating ingestion, hybrid indexing, memory, and RAG chat."""

from __future__ import annotations

import json
import logging
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

from langchain_core.embeddings import Embeddings
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import HumanMessage

from app import __version__
from app.config import Settings
from app.embeddings import build_embeddings
from app.errors import VideoNotFoundError
from app.memory import SessionMemoryStore
from app.rag_chain import build_gemini_llm, documents_to_sources, run_hybrid_rag_chain
from app.retrieval import HybridIndexStore, _atomic_write_json
from app.schemas import (
    ChatRequest,
    ChatResponse,
    ClearSessionResponse,
    DeleteVideoResponse,
    HealthResponse,
    HistoryMessage,
    IngestRequest,
    IngestResponse,
    RetrieveRequest,
    RetrieveResponse,
    SessionHistoryResponse,
    VideoInfo,
    VideoListResponse,
)
from app.youtube import (
    FetchedTranscriptData,
    VideoMetadata,
    chunk_transcript_snippets,
    extract_video_id,
    fetch_transcript,
    fetch_video_metadata,
    format_timestamp,
)

logger = logging.getLogger(__name__)


class VideoRegistry:
    """Thread-safe JSON-backed metadata registry for indexed YouTube videos."""

    def __init__(self, path: Path) -> None:
        self._lock = threading.RLock()
        self._path = path
        self._videos: dict[str, VideoInfo] = {}
        self._load()

    def _load(self) -> None:
        with self._lock:
            if not self._path.exists():
                self._videos = {}
                return
            try:
                raw = json.loads(self._path.read_text(encoding="utf-8"))
                self._videos = {
                    vid: VideoInfo.model_validate(data) for vid, data in raw.items()
                }
                logger.info("Loaded %d indexed video records.", len(self._videos))
            except Exception as exc:
                logger.error("Failed to load video registry from %s: %s", self._path, exc)
                self._videos = {}

    def _save(self) -> None:
        payload = {vid: info.model_dump() for vid, info in self._videos.items()}
        _atomic_write_json(self._path, payload)

    def get(self, video_id: str) -> VideoInfo | None:
        with self._lock:
            return self._videos.get(video_id)

    def list_all(self) -> list[VideoInfo]:
        with self._lock:
            return sorted(
                self._videos.values(),
                key=lambda item: item.indexed_at,
                reverse=True,
            )

    def upsert(self, info: VideoInfo) -> None:
        with self._lock:
            self._videos[info.video_id] = info
            self._save()

    def delete(self, video_id: str) -> VideoInfo | None:
        with self._lock:
            removed = self._videos.pop(video_id, None)
            if removed is not None:
                self._save()
            return removed


class RAGService:
    """Facade coordinating YouTube ingestion, Hybrid RRF retrieval, and LCEL Gemini chat."""

    def __init__(
        self,
        settings: Settings,
        *,
        embeddings_factory: Callable[[], Embeddings] | None = None,
        llm_factory: Callable[[float | None], BaseChatModel] | None = None,
        index_store: HybridIndexStore | None = None,
        metadata_fetcher: Callable[[str], VideoMetadata] | None = None,
        transcript_fetcher: Callable[[str, list[str]], FetchedTranscriptData] | None = None,
    ) -> None:
        self.settings = settings
        self.settings.ensure_dirs()

        self._embeddings_factory = embeddings_factory or (lambda: build_embeddings(self.settings))
        self._llm_factory = llm_factory or (
            lambda temp: build_gemini_llm(self.settings, temperature=temp)
        )
        self._metadata_fetcher = metadata_fetcher or fetch_video_metadata
        self._transcript_fetcher = transcript_fetcher or (
            lambda vid, langs: fetch_transcript(vid, languages=langs)
        )

        self.registry = VideoRegistry(self.settings.registry_path)
        self.index_store = index_store or HybridIndexStore(
            corpus_path=self.settings.bm25_corpus_path,
            collection_name=self.settings.chroma_collection_name,
            embeddings_factory=self._embeddings_factory,
            persist_directory=self.settings.chroma_dir,
        )
        self.memory_store = SessionMemoryStore(max_messages=self.settings.max_history_messages)

    def health(self) -> HealthResponse:
        videos = self.registry.list_all()
        return HealthResponse(
            status="ok",
            version=__version__,
            indexed_videos=len(videos),
            total_chunks=self.index_store.total_chunks,
            embedding_provider=self.settings.embedding_provider,
            embedding_model=self.settings.hf_embedding_model,
            gemini_model=self.settings.gemini_model,
            hf_token_configured=(
                self.settings.embedding_provider == "huggingface_local"
                or self.settings.effective_hf_token is not None
            ),
            google_api_key_configured=self.settings.effective_google_api_key is not None,
        )

    def _validate_video_ids(self, video_ids: list[str] | None) -> list[str] | None:
        if not video_ids:
            return None
        cleaned = list(dict.fromkeys(vid.strip() for vid in video_ids if vid.strip()))
        if not cleaned:
            return None
        missing = [vid for vid in cleaned if self.registry.get(vid) is None]
        if missing:
            raise VideoNotFoundError(
                f"Requested video ID(s) are not indexed: {', '.join(missing)}"
            )
        return cleaned

    def ingest_video(self, request: IngestRequest) -> IngestResponse:
        video_id = extract_video_id(request.url)
        existing = self.registry.get(video_id)
        if existing is not None and not request.force_reindex:
            return IngestResponse(
                video=existing,
                already_indexed=True,
                message=f"Video '{existing.title}' is already indexed with {existing.chunk_count} chunks.",
            )

        logger.info("Ingesting YouTube video %s (force_reindex=%s)", video_id, request.force_reindex)
        metadata = self._metadata_fetcher(video_id)
        transcript = self._transcript_fetcher(video_id, request.languages)

        documents = chunk_transcript_snippets(
            transcript.snippets,
            video_id=video_id,
            video_title=metadata.title,
            language_code=transcript.language_code,
            is_generated=transcript.is_generated,
            chunk_size=self.settings.chunk_size,
            chunk_overlap=self.settings.chunk_overlap,
        )

        chunk_count = self.index_store.add_video_documents(video_id, documents)
        info = VideoInfo(
            video_id=video_id,
            title=metadata.title,
            author=metadata.author,
            thumbnail_url=metadata.thumbnail_url,
            source_url=metadata.source_url,
            language_code=transcript.language_code,
            is_generated_transcript=transcript.is_generated,
            chunk_count=chunk_count,
            duration_seconds=round(transcript.duration_seconds, 2),
            duration_formatted=format_timestamp(transcript.duration_seconds),
            indexed_at=datetime.now(timezone.utc).isoformat(),
        )
        self.registry.upsert(info)

        action = "Re-indexed" if existing is not None else "Indexed"
        return IngestResponse(
            video=info,
            already_indexed=False,
            message=f"{action} '{info.title}' into {chunk_count} timestamped chunks.",
        )

    def list_videos(self) -> VideoListResponse:
        videos = self.registry.list_all()
        total_chunks = sum(v.chunk_count for v in videos)
        return VideoListResponse(
            videos=videos,
            total_videos=len(videos),
            total_chunks=total_chunks,
        )

    def get_video(self, video_id: str) -> VideoInfo:
        info = self.registry.get(video_id)
        if info is None:
            raise VideoNotFoundError(f"Video '{video_id}' is not indexed.")
        return info

    def delete_video(self, video_id: str) -> DeleteVideoResponse:
        info = self.registry.get(video_id)
        if info is None:
            raise VideoNotFoundError(f"Video '{video_id}' is not indexed.")

        deleted_chunks = self.index_store.delete_video(video_id)
        self.registry.delete(video_id)
        return DeleteVideoResponse(
            video_id=video_id,
            deleted_chunks=deleted_chunks,
            message=f"Deleted '{info.title}' and removed {deleted_chunks} chunks from hybrid indices.",
        )

    def retrieve(self, request: RetrieveRequest) -> RetrieveResponse:
        start_perf = time.perf_counter()
        scoped_ids = self._validate_video_ids(request.video_ids)
        retriever = self.index_store.build_retriever(
            top_k=request.top_k,
            mode=request.mode,
            dense_weight=request.dense_weight,
            bm25_weight=request.bm25_weight,
            rrf_k=request.rrf_k,
            video_ids=scoped_ids,
        )
        docs = retriever.invoke(request.query)
        elapsed_ms = round((time.perf_counter() - start_perf) * 1000, 2)
        return RetrieveResponse(
            query=request.query,
            retrieval_mode=request.mode,
            sources=documents_to_sources(docs),
            latency_ms=elapsed_ms,
        )

    def chat(self, request: ChatRequest) -> ChatResponse:
        scoped_ids = self._validate_video_ids(request.video_ids)
        retriever = self.index_store.build_retriever(
            top_k=request.top_k,
            mode=request.mode,
            dense_weight=request.dense_weight,
            bm25_weight=request.bm25_weight,
            rrf_k=request.rrf_k,
            video_ids=scoped_ids,
        )
        llm = self._llm_factory(request.temperature)
        return run_hybrid_rag_chain(
            question=request.question,
            session_id=request.session_id,
            retriever=retriever,
            llm=llm,
            model_name=self.settings.gemini_model,
            retrieval_mode=request.mode,
            memory_store=self.memory_store,
        )

    def get_session_history(self, session_id: str) -> SessionHistoryResponse:
        raw_messages = self.memory_store.get_history(session_id)
        messages = [
            HistoryMessage(
                role="human" if isinstance(msg, HumanMessage) else "ai",
                content=str(msg.content),
            )
            for msg in raw_messages
        ]
        return SessionHistoryResponse(
            session_id=session_id,
            messages=messages,
            message_count=len(messages),
        )

    def clear_session(self, session_id: str) -> ClearSessionResponse:
        cleared = self.memory_store.clear_session(session_id)
        return ClearSessionResponse(
            session_id=session_id,
            cleared=cleared,
            message=(
                f"Cleared conversation history for session '{session_id}'."
                if cleared
                else f"No active conversation history found for session '{session_id}'."
            ),
        )
