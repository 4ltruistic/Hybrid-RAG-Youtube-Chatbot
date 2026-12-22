"""Unit tests for HybridIndexStore, BM25 persistence, video scoping, and RRF fusion math."""

from __future__ import annotations

import chromadb
from langchain_core.documents import Document

from app.config import Settings
from app.retrieval import HybridIndexStore, compute_rrf_fusion, tokenize_for_bm25
from tests.conftest import KeywordHashEmbeddings


def _make_doc(chunk_id: str, video_id: str, text: str, idx: int = 0) -> Document:
    return Document(
        page_content=text,
        metadata={
            "chunk_id": chunk_id,
            "video_id": video_id,
            "video_title": f"Video {video_id}",
            "chunk_index": idx,
            "start_time": float(idx * 10),
            "end_time": float((idx + 1) * 10),
            "start_timestamp": f"00:{idx * 10:02d}",
            "end_timestamp": f"00:{(idx + 1) * 10:02d}",
            "youtube_url": f"https://www.youtube.com/watch?v={video_id}&t={idx * 10}s",
        },
    )


def test_tokenize_for_bm25_preserves_technical_terms() -> None:
    tokens = tokenize_for_bm25("Using GPT-4 and API_v2 with the BM25 algorithm!")
    assert "gpt-4" in tokens
    assert "api_v2" in tokens
    assert "bm25" in tokens
    assert "the" not in tokens
    assert "and" not in tokens


def test_compute_rrf_fusion_boosts_consensus_document() -> None:
    doc_a = _make_doc("a", "vid1", "Doc A")
    doc_b = _make_doc("b", "vid1", "Doc B")
    doc_c = _make_doc("c", "vid1", "Doc C")

    # doc_b appears in BOTH retrievers (#2 dense, #1 bm25) -> should beat doc_a (#1 dense only)
    fused = compute_rrf_fusion(
        dense_results=[(doc_a, 0.95), (doc_b, 0.85)],
        bm25_results=[(doc_b, 5.2), (doc_c, 3.1)],
        top_k=3,
        mode="hybrid",
        dense_weight=0.6,
        bm25_weight=0.4,
        rrf_k=60,
    )

    assert [d.metadata["chunk_id"] for d in fused] == ["b", "a", "c"]
    top = fused[0].metadata
    assert top["dense_rank"] == 2
    assert top["bm25_rank"] == 1
    assert set(top["retrieval_sources"]) == {"dense", "bm25"}
    expected_rrf = 0.6 / 62 + 0.4 / 61
    assert abs(top["rrf_score"] - round(expected_rrf, 6)) < 1e-6


def test_rrf_skips_zero_bm25_scores() -> None:
    doc_a = _make_doc("a", "vid1", "Doc A")
    doc_z = _make_doc("z", "vid1", "Unrelated")
    fused = compute_rrf_fusion(
        dense_results=[(doc_a, 0.8)],
        bm25_results=[(doc_z, 0.0)],
        top_k=5,
        mode="hybrid",
    )
    assert [d.metadata["chunk_id"] for d in fused] == ["a"]


def test_hybrid_store_index_filter_persist_and_delete(
    tmp_settings: Settings,
    fake_embeddings: KeywordHashEmbeddings,
    ephemeral_chroma: chromadb.ClientAPI,
) -> None:
    store = HybridIndexStore(
        corpus_path=tmp_settings.bm25_corpus_path,
        collection_name=tmp_settings.chroma_collection_name,
        embeddings_factory=lambda: fake_embeddings,
        chroma_client=ephemeral_chroma,
    )

    v1_docs = [
        _make_doc("v1::0", "vid11111111", "Reciprocal Rank Fusion combines BM25 and dense vectors.", 0),
        _make_doc("v1::1", "vid11111111", "Error code E904 occurs during Chroma indexing.", 1),
    ]
    v2_docs = [
        _make_doc("v2::0", "vid22222222", "FastAPI serves REST endpoints with OpenAPI schemas.", 0),
    ]

    assert store.add_video_documents("vid11111111", v1_docs) == 2
    assert store.add_video_documents("vid22222222", v2_docs) == 1
    assert store.total_chunks == 3

    # Exact acronym/error-code search succeeds cleanly via BM25 + hybrid
    sparse_hits = store.build_retriever(mode="sparse", top_k=2).invoke("E904")
    assert sparse_hits[0].metadata["chunk_id"] == "v1::1"

    # Video filtering isolates results strictly
    scoped = store.build_retriever(mode="hybrid", top_k=5, video_ids=["vid22222222"]).invoke(
        "Reciprocal Rank Fusion FastAPI"
    )
    assert all(doc.metadata["video_id"] == "vid22222222" for doc in scoped)

    # Simulate process restart: new store instance loads persisted BM25 corpus automatically
    reloaded = HybridIndexStore(
        corpus_path=tmp_settings.bm25_corpus_path,
        collection_name=tmp_settings.chroma_collection_name,
        embeddings_factory=lambda: fake_embeddings,
        chroma_client=ephemeral_chroma,
    )
    assert reloaded.total_chunks == 3
    assert reloaded.has_video("vid11111111")

    # Deleting a video removes it from both stores cleanly
    deleted = reloaded.delete_video("vid11111111")
    assert deleted == 2
    assert reloaded.total_chunks == 1
    assert not reloaded.has_video("vid11111111")
