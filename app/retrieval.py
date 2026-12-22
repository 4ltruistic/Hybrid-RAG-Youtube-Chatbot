"""Hybrid Retrieval engine: Chroma dense vectors + persistent BM25 + Reciprocal Rank Fusion (RRF).

Implemented strictly as a LangChain BaseRetriever (no LangGraph).
"""

from __future__ import annotations

import json
import logging
import os
import re
import tempfile
import threading
from pathlib import Path
from typing import Any, Callable

import chromadb
from langchain_chroma import Chroma
from langchain_core.callbacks import CallbackManagerForRetrieverRun
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.retrievers import BaseRetriever
from pydantic import ConfigDict, Field
from rank_bm25 import BM25Okapi

from app.schemas import RetrievalMode

logger = logging.getLogger(__name__)

# Matches words, numbers, contractions, and technical tokens (e.g., gpt-4, c++, api_v2)
_TOKEN_RE = re.compile(r"[a-z0-9]+(?:[-_+.'][a-z0-9]+)*|\b[a-z]\+\+\b", re.IGNORECASE)
_STOPWORDS = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "for",
        "from",
        "has",
        "have",
        "he",
        "in",
        "is",
        "it",
        "its",
        "of",
        "on",
        "or",
        "that",
        "the",
        "to",
        "was",
        "were",
        "will",
        "with",
        "this",
        "these",
        "those",
    }
)


def tokenize_for_bm25(text: str) -> list[str]:
    """Tokenize text for BM25 lexical search while preserving technical identifiers."""
    tokens = [match.group(0).lower() for match in _TOKEN_RE.finditer(text or "")]
    filtered = [tok for tok in tokens if tok not in _STOPWORDS]
    # Keep original tokens if stopword removal would empty a very short query like "to be"
    return filtered if filtered else tokens


def _atomic_write_json(path: Path, payload: Any) -> None:
    """Write JSON atomically via temp file + os.replace to prevent corpus corruption."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=str(path.parent), suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, ensure_ascii=False, indent=2)
        os.replace(tmp_name, path)
    except Exception:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise


def _chroma_where_filter(video_ids: list[str] | None) -> dict[str, Any] | None:
    """Build a Chroma metadata filter for optional video_id scoping."""
    if not video_ids:
        return None
    unique_ids = list(dict.fromkeys(video_ids))
    if len(unique_ids) == 1:
        return {"video_id": unique_ids[0]}
    return {"video_id": {"$in": unique_ids}}


def _clone_doc_with_metadata(doc: Document, extra: dict[str, Any]) -> Document:
    """Return a fresh Document copy without mutating the stored corpus object."""
    merged = dict(doc.metadata)
    merged.update(extra)
    return Document(page_content=doc.page_content, metadata=merged)


def compute_rrf_fusion(
    *,
    dense_results: list[tuple[Document, float]],
    bm25_results: list[tuple[Document, float]],
    top_k: int = 5,
    mode: RetrievalMode = "hybrid",
    dense_weight: float = 0.6,
    bm25_weight: float = 0.4,
    rrf_k: int = 60,
) -> list[Document]:
    """Fuse dense vector hits and BM25 lexical hits using weighted Reciprocal Rank Fusion.

    Formula:
        RRF(d) = w_dense / (rrf_k + rank_dense(d)) + w_bm25 / (rrf_k + rank_bm25(d))
    where ranks are 1-indexed.
    """
    candidates: dict[str, dict[str, Any]] = {}

    def _doc_key(doc: Document, fallback_idx: int) -> str:
        return str(doc.metadata.get("chunk_id") or f"doc::{fallback_idx}::{hash(doc.page_content)}")

    if mode in ("hybrid", "dense"):
        eff_dense_w = 1.0 if mode == "dense" else dense_weight
        if eff_dense_w > 0:
            for rank, (doc, sim_score) in enumerate(dense_results, start=1):
                key = _doc_key(doc, rank)
                entry = candidates.setdefault(
                    key,
                    {
                        "doc": doc,
                        "rrf_score": 0.0,
                        "dense_rank": None,
                        "dense_score": None,
                        "bm25_rank": None,
                        "bm25_score": None,
                        "sources": [],
                    },
                )
                entry["dense_rank"] = rank
                entry["dense_score"] = round(float(sim_score), 6)
                entry["rrf_score"] += eff_dense_w / (rrf_k + rank)
                if "dense" not in entry["sources"]:
                    entry["sources"].append("dense")

    if mode in ("hybrid", "sparse"):
        eff_bm25_w = 1.0 if mode == "sparse" else bm25_weight
        if eff_bm25_w > 0:
            for rank, (doc, lex_score) in enumerate(bm25_results, start=1):
                # Skip zero/negative BM25 scores so unrelated chunks don't pollute RRF
                if lex_score <= 0:
                    continue
                key = _doc_key(doc, rank)
                entry = candidates.setdefault(
                    key,
                    {
                        "doc": doc,
                        "rrf_score": 0.0,
                        "dense_rank": None,
                        "dense_score": None,
                        "bm25_rank": None,
                        "bm25_score": None,
                        "sources": [],
                    },
                )
                entry["bm25_rank"] = rank
                entry["bm25_score"] = round(float(lex_score), 6)
                entry["rrf_score"] += eff_bm25_w / (rrf_k + rank)
                if "bm25" not in entry["sources"]:
                    entry["sources"].append("bm25")

    ranked = sorted(
        candidates.values(),
        key=lambda item: (
            item["rrf_score"],
            len(item["sources"]),
            item["dense_score"] if item["dense_score"] is not None else -1.0,
            item["bm25_score"] if item["bm25_score"] is not None else -1.0,
        ),
        reverse=True,
    )

    fused_docs: list[Document] = []
    for item in ranked[:top_k]:
        fused_docs.append(
            _clone_doc_with_metadata(
                item["doc"],
                {
                    "rrf_score": round(float(item["rrf_score"]), 6),
                    "dense_rank": item["dense_rank"],
                    "dense_score": item["dense_score"],
                    "bm25_rank": item["bm25_rank"],
                    "bm25_score": item["bm25_score"],
                    "retrieval_sources": item["sources"],
                },
            )
        )
    return fused_docs


class HybridIndexStore:
    """Manages synchronized Chroma dense vector store and persistent BM25 sparse index."""

    def __init__(
        self,
        *,
        corpus_path: Path,
        collection_name: str,
        embeddings_factory: Callable[[], Embeddings],
        persist_directory: Path | None = None,
        chroma_client: chromadb.ClientAPI | None = None,
    ) -> None:
        self._lock = threading.RLock()
        self.corpus_path = corpus_path
        self.collection_name = collection_name
        self._embeddings_factory = embeddings_factory
        self._persist_directory = persist_directory
        self._chroma_client = chroma_client
        self._embeddings: Embeddings | None = None
        self._vectorstore: Chroma | None = None

        self._documents: list[Document] = []
        self._doc_tokens: list[list[str]] = []
        self._bm25: BM25Okapi | None = None

        self._load_bm25_corpus()

    def _get_embeddings(self) -> Embeddings:
        if self._embeddings is None:
            self._embeddings = self._embeddings_factory()
        return self._embeddings

    def _get_vectorstore(self, *, require_embeddings: bool = True) -> Chroma:
        """Lazily initialize Chroma store (allows server startup even before keys are configured)."""
        if self._vectorstore is not None:
            return self._vectorstore

        emb = self._get_embeddings() if require_embeddings else None
        kwargs: dict[str, Any] = {
            "collection_name": self.collection_name,
            "embedding_function": emb,
            "collection_metadata": {"hnsw:space": "cosine"},
        }
        if self._chroma_client is not None:
            kwargs["client"] = self._chroma_client
        elif self._persist_directory is not None:
            self._persist_directory.mkdir(parents=True, exist_ok=True)
            kwargs["persist_directory"] = str(self._persist_directory)
        self._vectorstore = Chroma(**kwargs)
        return self._vectorstore

    def _rebuild_bm25(self) -> None:
        if not self._documents:
            self._doc_tokens = []
            self._bm25 = None
            return
        self._doc_tokens = [tokenize_for_bm25(doc.page_content) for doc in self._documents]
        self._bm25 = BM25Okapi(self._doc_tokens)

    def _load_bm25_corpus(self) -> None:
        with self._lock:
            if not self.corpus_path.exists():
                self._documents = []
                self._rebuild_bm25()
                return
            try:
                raw = json.loads(self.corpus_path.read_text(encoding="utf-8"))
                self._documents = [
                    Document(page_content=item["page_content"], metadata=item["metadata"])
                    for item in raw
                ]
                self._rebuild_bm25()
                logger.info("Restored BM25 corpus with %d chunks.", len(self._documents))
            except Exception as exc:
                logger.error("Failed to load BM25 corpus from %s: %s", self.corpus_path, exc)
                self._documents = []
                self._rebuild_bm25()

    def _save_bm25_corpus(self) -> None:
        payload = [
            {"page_content": doc.page_content, "metadata": doc.metadata}
            for doc in self._documents
        ]
        _atomic_write_json(self.corpus_path, payload)

    @property
    def total_chunks(self) -> int:
        with self._lock:
            return len(self._documents)

    def has_video(self, video_id: str) -> bool:
        with self._lock:
            return any(doc.metadata.get("video_id") == video_id for doc in self._documents)

    def add_video_documents(self, video_id: str, documents: list[Document]) -> int:
        """Index documents for a video idempotently into both Chroma and BM25."""
        if not documents:
            return 0
        ids = [str(doc.metadata["chunk_id"]) for doc in documents]
        with self._lock:
            # Remove any stale chunks first to guarantee idempotent re-indexing
            if self.has_video(video_id):
                self.delete_video(video_id)

            vectorstore = self._get_vectorstore(require_embeddings=True)
            vectorstore.add_documents(documents=documents, ids=ids)

            self._documents.extend(documents)
            self._rebuild_bm25()
            self._save_bm25_corpus()
            return len(documents)

    def delete_video(self, video_id: str) -> int:
        """Remove all chunks for a video from both Chroma and BM25."""
        with self._lock:
            matching_ids = [
                str(doc.metadata["chunk_id"])
                for doc in self._documents
                if doc.metadata.get("video_id") == video_id
            ]
            remaining = [
                doc for doc in self._documents if doc.metadata.get("video_id") != video_id
            ]

            # Delete from Chroma directly via client collection if embeddings aren't configured yet
            try:
                if self._vectorstore is not None:
                    if matching_ids:
                        self._vectorstore.delete(ids=matching_ids)
                    else:
                        self._vectorstore.delete(where={"video_id": video_id})
                else:
                    client = self._chroma_client or (
                        chromadb.PersistentClient(path=str(self._persist_directory))
                        if self._persist_directory is not None
                        else None
                    )
                    if client is not None:
                        col = client.get_or_create_collection(name=self.collection_name)
                        if matching_ids:
                            col.delete(ids=matching_ids)
                        else:
                            col.delete(where={"video_id": video_id})
            except Exception as exc:
                logger.warning("Chroma delete warning for %s: %s", video_id, exc)

            deleted_count = len(matching_ids)
            self._documents = remaining
            self._rebuild_bm25()
            self._save_bm25_corpus()
            return deleted_count

    def dense_search(
        self,
        query: str,
        *,
        k: int,
        video_ids: list[str] | None = None,
    ) -> list[tuple[Document, float]]:
        """Perform dense cosine similarity search in Chroma, returning (Document, similarity)."""
        with self._lock:
            if not self._documents:
                return []
            candidate_k = min(k, len(self._documents))
            if video_ids:
                allowed = set(video_ids)
                scoped_count = sum(
                    1 for doc in self._documents if doc.metadata.get("video_id") in allowed
                )
                if scoped_count == 0:
                    return []
                candidate_k = min(k, scoped_count)

            vectorstore = self._get_vectorstore(require_embeddings=True)
            where = _chroma_where_filter(video_ids)
            raw_results = vectorstore.similarity_search_with_score(
                query,
                k=candidate_k,
                filter=where,
            )

        # Chroma returns cosine distance (0 = identical, 2 = opposite); convert to similarity
        converted: list[tuple[Document, float]] = []
        for doc, distance in raw_results:
            similarity = max(-1.0, min(1.0, 1.0 - float(distance)))
            converted.append((doc, similarity))
        return converted

    def bm25_search(
        self,
        query: str,
        *,
        k: int,
        video_ids: list[str] | None = None,
    ) -> list[tuple[Document, float]]:
        """Perform sparse BM25 lexical search over the indexed chunks."""
        query_tokens = tokenize_for_bm25(query)
        if not query_tokens:
            return []

        with self._lock:
            if not self._documents or self._bm25 is None:
                return []

            if video_ids:
                allowed = set(video_ids)
                subset_docs = [
                    doc for doc in self._documents if doc.metadata.get("video_id") in allowed
                ]
                if not subset_docs:
                    return []
                subset_tokens = [tokenize_for_bm25(doc.page_content) for doc in subset_docs]
                scorer = BM25Okapi(subset_tokens)
                scores = scorer.get_scores(query_tokens)
                target_docs = subset_docs
            else:
                scores = self._bm25.get_scores(query_tokens)
                target_docs = self._documents

            paired = [
                (target_docs[idx], float(score))
                for idx, score in enumerate(scores)
                if score > 0
            ]

        paired.sort(key=lambda item: item[1], reverse=True)
        return paired[:k]

    def build_retriever(
        self,
        *,
        top_k: int = 5,
        mode: RetrievalMode = "hybrid",
        dense_weight: float = 0.6,
        bm25_weight: float = 0.4,
        rrf_k: int = 60,
        video_ids: list[str] | None = None,
        candidate_multiplier: int = 3,
    ) -> HybridRRFRetriever:
        """Create a LangChain BaseRetriever configured with runtime hybrid parameters."""
        return HybridRRFRetriever(
            store=self,
            top_k=top_k,
            mode=mode,
            dense_weight=dense_weight,
            bm25_weight=bm25_weight,
            rrf_k=rrf_k,
            video_ids=video_ids,
            candidate_multiplier=candidate_multiplier,
        )


class HybridRRFRetriever(BaseRetriever):
    """Custom LangChain BaseRetriever combining Chroma dense and BM25 sparse search via RRF."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    store: HybridIndexStore
    top_k: int = Field(default=5, ge=1, le=20)
    mode: RetrievalMode = "hybrid"
    dense_weight: float = Field(default=0.6, ge=0.0, le=1.0)
    bm25_weight: float = Field(default=0.4, ge=0.0, le=1.0)
    rrf_k: int = Field(default=60, ge=1, le=200)
    video_ids: list[str] | None = None
    candidate_multiplier: int = Field(default=3, ge=1, le=10)

    def _get_relevant_documents(
        self,
        query: str,
        *,
        run_manager: CallbackManagerForRetrieverRun,
    ) -> list[Document]:
        fetch_k = max(self.top_k * self.candidate_multiplier, 10)
        dense_hits: list[tuple[Document, float]] = []
        bm25_hits: list[tuple[Document, float]] = []

        if self.mode in ("hybrid", "dense") and (self.mode == "dense" or self.dense_weight > 0):
            dense_hits = self.store.dense_search(query, k=fetch_k, video_ids=self.video_ids)

        if self.mode in ("hybrid", "sparse") and (self.mode == "sparse" or self.bm25_weight > 0):
            bm25_hits = self.store.bm25_search(query, k=fetch_k, video_ids=self.video_ids)

        return compute_rrf_fusion(
            dense_results=dense_hits,
            bm25_results=bm25_hits,
            top_k=self.top_k,
            mode=self.mode,
            dense_weight=self.dense_weight,
            bm25_weight=self.bm25_weight,
            rrf_k=self.rrf_k,
        )
