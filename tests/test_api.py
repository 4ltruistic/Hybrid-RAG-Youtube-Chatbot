"""FastAPI end-to-end tests using TestClient and offline mocks."""

from __future__ import annotations

from fastapi.testclient import TestClient

from app.main import create_app
from app.service import RAGService


def test_full_api_lifecycle(sample_service: RAGService) -> None:
    app = create_app(service=sample_service)
    client = TestClient(app)

    # 1. Health check
    health = client.get("/api/v1/health")
    assert health.status_code == 200
    h_data = health.json()
    assert h_data["status"] == "ok"
    assert h_data["indexed_videos"] == 0
    assert h_data["framework"] == "LangChain LCEL (no LangGraph)"

    # 2. Invalid URL returns 400
    bad_ingest = client.post("/api/v1/videos/ingest", json={"url": "https://example.com/nope"})
    assert bad_ingest.status_code == 400
    assert bad_ingest.json()["code"] == "invalid_youtube_url"

    # 3. Ingest two videos
    ing1 = client.post(
        "/api/v1/videos/ingest",
        json={"url": "https://www.youtube.com/watch?v=dQw4w9WgXcQ"},
    )
    assert ing1.status_code == 200
    assert ing1.json()["already_indexed"] is False
    assert ing1.json()["video"]["chunk_count"] >= 1

    # Duplicate ingest skips re-embedding when force_reindex=False
    dup = client.post(
        "/api/v1/videos/ingest",
        json={"url": "dQw4w9WgXcQ", "force_reindex": False},
    )
    assert dup.status_code == 200
    assert dup.json()["already_indexed"] is True

    ing2 = client.post(
        "/api/v1/videos/ingest",
        json={"url": "https://youtu.be/abcDEF12345"},
    )
    assert ing2.status_code == 200

    # 4. List videos
    listed = client.get("/api/v1/videos")
    assert listed.status_code == 200
    assert listed.json()["total_videos"] == 2

    # 5. Retrieve-only debug endpoint (hybrid & sparse)
    ret_sparse = client.post(
        "/api/v1/retrieve",
        json={"query": "E402 Hugging Face", "mode": "sparse", "top_k": 3},
    )
    assert ret_sparse.status_code == 200
    assert "E402" in ret_sparse.json()["sources"][0]["text"]

    # Unknown video_id filter returns 404
    bad_scope = client.post(
        "/api/v1/retrieve",
        json={"query": "test", "video_ids": ["nonexistent"]},
    )
    assert bad_scope.status_code == 404

    # Both weights zero in hybrid mode returns 422 validation error
    bad_weights = client.post(
        "/api/v1/retrieve",
        json={"query": "test", "mode": "hybrid", "dense_weight": 0.0, "bm25_weight": 0.0},
    )
    assert bad_weights.status_code == 422

    # 6. Chat endpoint (2 turns to exercise history)
    chat1 = client.post(
        "/api/v1/chat",
        json={
            "question": "How does hybrid retrieval work?",
            "session_id": "resume-demo",
            "mode": "hybrid",
            "top_k": 3,
        },
    )
    assert chat1.status_code == 200
    assert "[S1" in chat1.json()["answer"]
    assert len(chat1.json()["sources"]) >= 1

    hist = client.get("/api/v1/sessions/resume-demo")
    assert hist.status_code == 200
    assert hist.json()["message_count"] == 2

    # Clear session history
    cleared = client.delete("/api/v1/sessions/resume-demo")
    assert cleared.status_code == 200
    assert cleared.json()["cleared"] is True

    # 7. Delete video & verify removal
    deleted = client.delete("/api/v1/videos/dQw4w9WgXcQ")
    assert deleted.status_code == 200
    assert deleted.json()["deleted_chunks"] >= 1

    after = client.get("/api/v1/videos")
    assert after.json()["total_videos"] == 1
    assert client.get("/api/v1/videos/dQw4w9WgXcQ").status_code == 404
