"""Unit tests for YouTube URL parsing, transcript formatting, and timestamp-preserving chunking."""

from __future__ import annotations

import pytest

from app.errors import InvalidYouTubeURLError
from app.youtube import (
    TranscriptSnippet,
    build_youtube_url,
    chunk_transcript_snippets,
    clean_caption_text,
    extract_video_id,
    format_timestamp,
)


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("dQw4w9WgXcQ", "dQw4w9WgXcQ"),
        ("https://www.youtube.com/watch?v=dQw4w9WgXcQ", "dQw4w9WgXcQ"),
        ("https://www.youtube.com/watch?v=dQw4w9WgXcQ&t=42s", "dQw4w9WgXcQ"),
        ("https://youtu.be/dQw4w9WgXcQ?si=abc123", "dQw4w9WgXcQ"),
        ("https://www.youtube.com/embed/dQw4w9WgXcQ", "dQw4w9WgXcQ"),
        ("https://www.youtube.com/shorts/dQw4w9WgXcQ", "dQw4w9WgXcQ"),
        ("https://www.youtube.com/live/dQw4w9WgXcQ", "dQw4w9WgXcQ"),
        ("youtube.com/watch?v=dQw4w9WgXcQ", "dQw4w9WgXcQ"),
    ],
)
def test_extract_video_id_valid(raw: str, expected: str) -> None:
    assert extract_video_id(raw) == expected


@pytest.mark.parametrize(
    "bad_input",
    [
        "",
        "   ",
        "https://vimeo.com/123456789",
        "https://www.youtube.com/watch?v=short",
        "https://www.youtube.com/",
        "not-a-valid-id",
    ],
)
def test_extract_video_id_invalid(bad_input: str) -> None:
    with pytest.raises(InvalidYouTubeURLError):
        extract_video_id(bad_input)


def test_format_timestamp() -> None:
    assert format_timestamp(0) == "00:00"
    assert format_timestamp(65.9) == "01:05"
    assert format_timestamp(3661) == "01:01:01"


def test_build_youtube_url() -> None:
    assert build_youtube_url("dQw4w9WgXcQ") == "https://www.youtube.com/watch?v=dQw4w9WgXcQ"
    assert build_youtube_url("dQw4w9WgXcQ", 83.7) == "https://www.youtube.com/watch?v=dQw4w9WgXcQ&t=83s"


def test_clean_caption_text() -> None:
    assert clean_caption_text("Hello &amp; welcome\n\n  to   RAG&#39;s demo") == "Hello & welcome to RAG's demo"


def test_chunk_transcript_preserves_timestamps_and_overlap() -> None:
    snippets = [
        TranscriptSnippet("Segment one introduces hybrid retrieval clearly.", 0.0, 10.0),
        TranscriptSnippet("Segment two explains dense vector search with Chroma.", 10.0, 10.0),
        TranscriptSnippet("Segment three covers sparse BM25 lexical matching.", 20.0, 10.0),
        TranscriptSnippet("Segment four describes Reciprocal Rank Fusion math.", 30.0, 10.0),
        TranscriptSnippet("Segment five summarizes grounding with citations.", 40.0, 10.0),
    ]
    docs = chunk_transcript_snippets(
        snippets,
        video_id="dQw4w9WgXcQ",
        video_title="RAG Deep Dive",
        chunk_size=130,
        chunk_overlap=45,
    )

    assert len(docs) >= 3
    assert docs[0].metadata["chunk_id"] == "dQw4w9WgXcQ::chunk_0000"
    assert docs[0].metadata["start_time"] == 0.0
    assert docs[0].metadata["start_timestamp"] == "00:00"
    assert docs[-1].metadata["end_time"] == 50.0
    assert docs[-1].metadata["youtube_url"].startswith("https://www.youtube.com/watch?v=dQw4w9WgXcQ&t=")
    # Ensure chunk ordering is monotonic
    for prev, curr in zip(docs, docs[1:]):
        assert curr.metadata["start_time"] >= prev.metadata["start_time"]


def test_chunk_oversized_single_snippet() -> None:
    huge = " ".join(["token"] * 120)
    docs = chunk_transcript_snippets(
        [TranscriptSnippet(huge, 10.0, 60.0)],
        video_id="abcDEF12345",
        video_title="Long Snippet",
        chunk_size=150,
        chunk_overlap=30,
    )
    assert len(docs) > 2
    assert docs[0].metadata["start_time"] == 10.0
    assert docs[-1].metadata["end_time"] == pytest.approx(70.0, abs=0.5)
