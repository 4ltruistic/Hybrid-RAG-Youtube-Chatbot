"""YouTube URL parsing, metadata lookup, transcript fetching, and timestamp-preserving chunking."""

from __future__ import annotations

import html
import logging
import re
from dataclasses import dataclass
from typing import Sequence
from urllib.parse import parse_qs, urlparse

import requests
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from youtube_transcript_api import YouTubeTranscriptApi
from youtube_transcript_api._errors import (
    AgeRestricted,
    CouldNotRetrieveTranscript,
    HTTPError,
    InvalidVideoId,
    IpBlocked,
    NoTranscriptFound,
    RequestBlocked,
    TranscriptsDisabled,
    VideoUnavailable,
    VideoUnplayable,
    YouTubeTranscriptApiException,
)

from app.errors import (
    ExternalServiceError,
    InvalidYouTubeURLError,
    RateLimitError,
    TranscriptUnavailableError,
)

logger = logging.getLogger(__name__)

_VIDEO_ID_RE = re.compile(r"^[A-Za-z0-9_-]{11}$")
_WHITESPACE_RE = re.compile(r"\s+")
_ALLOWED_YOUTUBE_HOSTS = {
    "youtube.com",
    "www.youtube.com",
    "m.youtube.com",
    "music.youtube.com",
    "youtube-nocookie.com",
    "www.youtube-nocookie.com",
}


@dataclass(frozen=True)
class TranscriptSnippet:
    text: str
    start: float
    duration: float

    @property
    def end(self) -> float:
        return self.start + max(0.0, self.duration)


@dataclass(frozen=True)
class VideoMetadata:
    video_id: str
    title: str
    author: str | None
    thumbnail_url: str
    source_url: str


@dataclass(frozen=True)
class FetchedTranscriptData:
    snippets: list[TranscriptSnippet]
    language_code: str
    is_generated: bool
    duration_seconds: float


def extract_video_id(url_or_id: str) -> str:
    """Extract and validate the 11-character YouTube video ID from a URL or raw ID."""
    candidate = (url_or_id or "").strip()
    if not candidate:
        raise InvalidYouTubeURLError("YouTube URL or video ID cannot be empty.")

    if _VIDEO_ID_RE.match(candidate):
        return candidate

    # Add scheme if user pasted something like "youtube.com/watch?v=..."
    normalized = candidate
    if not normalized.startswith(("http://", "https://")):
        normalized = f"https://{normalized}"

    parsed = urlparse(normalized)
    host = (parsed.hostname or "").lower()
    video_id: str | None = None

    if host == "youtu.be":
        segments = [seg for seg in parsed.path.split("/") if seg]
        if segments:
            video_id = segments[0]
    elif host in _ALLOWED_YOUTUBE_HOSTS:
        path = parsed.path or ""
        if path == "/watch":
            video_id = parse_qs(parsed.query).get("v", [None])[0]
        else:
            segments = [seg for seg in path.split("/") if seg]
            if len(segments) >= 2 and segments[0] in {"embed", "shorts", "live", "v"}:
                video_id = segments[1]

    if not video_id or not _VIDEO_ID_RE.match(video_id):
        raise InvalidYouTubeURLError(
            f"Could not extract a valid 11-character YouTube video ID from: '{url_or_id}'."
        )
    return video_id


def format_timestamp(seconds: float) -> str:
    """Format seconds into MM:SS or HH:MM:SS."""
    total = max(0, int(seconds))
    hours, rem = divmod(total, 3600)
    minutes, secs = divmod(rem, 60)
    if hours > 0:
        return f"{hours:02d}:{minutes:02d}:{secs:02d}"
    return f"{minutes:02d}:{secs:02d}"


def build_youtube_url(video_id: str, start_time: float | None = None) -> str:
    """Build a canonical YouTube watch URL with optional deep-link timestamp."""
    base = f"https://www.youtube.com/watch?v={video_id}"
    if start_time is not None and start_time > 0:
        return f"{base}&t={int(start_time)}s"
    return base


def build_thumbnail_url(video_id: str) -> str:
    return f"https://img.youtube.com/vi/{video_id}/hqdefault.jpg"


def clean_caption_text(text: str) -> str:
    """Decode HTML entities and collapse excessive whitespace in caption text."""
    unescaped = html.unescape(text or "")
    return _WHITESPACE_RE.sub(" ", unescaped).strip()


def fetch_video_metadata(video_id: str, timeout: float = 6.0) -> VideoMetadata:
    """Fetch video title and author via YouTube's free no-key oEmbed endpoint."""
    source_url = build_youtube_url(video_id)
    title = f"YouTube Video ({video_id})"
    author: str | None = None

    try:
        resp = requests.get(
            "https://www.youtube.com/oembed",
            params={"url": source_url, "format": "json"},
            timeout=timeout,
        )
        if resp.status_code == 200:
            payload = resp.json()
            fetched_title = (payload.get("title") or "").strip()
            fetched_author = (payload.get("author_name") or "").strip()
            if fetched_title:
                title = fetched_title
            if fetched_author:
                author = fetched_author
    except requests.RequestException as exc:
        logger.warning("oEmbed metadata lookup failed for %s: %s", video_id, exc)

    return VideoMetadata(
        video_id=video_id,
        title=title,
        author=author,
        thumbnail_url=build_thumbnail_url(video_id),
        source_url=source_url,
    )


def _select_transcript(transcript_list: object, languages: Sequence[str]) -> tuple[object, bool]:
    """Pick the best available transcript: manual -> auto-generated -> translated -> first."""
    lang_list = list(languages) or ["en"]

    # 1. Prefer manually created captions in requested languages
    try:
        selected = transcript_list.find_manually_created_transcript(lang_list)  # type: ignore[attr-defined]
        return selected, False
    except NoTranscriptFound:
        pass

    # 2. Fall back to auto-generated captions in requested languages
    try:
        selected = transcript_list.find_generated_transcript(lang_list)  # type: ignore[attr-defined]
        return selected, True
    except NoTranscriptFound:
        pass

    # 3. Try translating any translatable transcript into the primary preferred language
    target_lang = lang_list[0].split("-")[0]
    available = list(transcript_list)  # type: ignore[arg-type]
    for candidate in available:
        if getattr(candidate, "is_translatable", False):
            try:
                translated = candidate.translate(target_lang)
                return translated, bool(getattr(candidate, "is_generated", True))
            except Exception as exc:  # pragma: no cover - upstream translation quirk
                logger.debug("Transcript translation failed for %s: %s", candidate.language_code, exc)

    # 4. Fall back to the first available transcript in any language
    if available:
        first = available[0]
        return first, bool(getattr(first, "is_generated", False))

    raise TranscriptUnavailableError("No transcripts were found for this video.")


def fetch_transcript(
    video_id: str,
    languages: Sequence[str] = ("en", "en-US", "en-GB"),
) -> FetchedTranscriptData:
    """Fetch transcript snippets using youtube-transcript-api v1.x."""
    api = YouTubeTranscriptApi()
    try:
        transcript_list = api.list(video_id)
        selected, is_generated = _select_transcript(transcript_list, languages)
        fetched = selected.fetch()  # type: ignore[attr-defined]
        language_code = str(getattr(selected, "language_code", languages[0] if languages else "en"))
    except (TranscriptsDisabled, NoTranscriptFound) as exc:
        raise TranscriptUnavailableError(
            f"Captions/transcripts are disabled or unavailable for video '{video_id}'."
        ) from exc
    except (InvalidVideoId, VideoUnavailable, VideoUnplayable, AgeRestricted) as exc:
        raise TranscriptUnavailableError(
            f"Video '{video_id}' is unavailable, unplayable, or age-restricted."
        ) from exc
    except (IpBlocked, RequestBlocked) as exc:
        raise RateLimitError(
            "YouTube temporarily blocked transcript requests from this IP. Please try again later."
        ) from exc
    except HTTPError as exc:
        raise ExternalServiceError(f"YouTube returned an HTTP error while fetching transcript: {exc}") from exc
    except (CouldNotRetrieveTranscript, YouTubeTranscriptApiException) as exc:
        raise TranscriptUnavailableError(f"Could not retrieve transcript for '{video_id}': {exc}") from exc
    except Exception as exc:
        raise ExternalServiceError(f"Unexpected error fetching transcript for '{video_id}': {exc}") from exc

    raw_items = fetched.to_raw_data() if hasattr(fetched, "to_raw_data") else list(fetched)
    snippets: list[TranscriptSnippet] = []
    for item in raw_items:
        text = clean_caption_text(item.get("text", "") if isinstance(item, dict) else getattr(item, "text", ""))
        if not text:
            continue
        start = float(item.get("start", 0.0) if isinstance(item, dict) else getattr(item, "start", 0.0))
        duration = float(
            item.get("duration", 0.0) if isinstance(item, dict) else getattr(item, "duration", 0.0)
        )
        snippets.append(TranscriptSnippet(text=text, start=max(0.0, start), duration=max(0.0, duration)))

    if not snippets:
        raise TranscriptUnavailableError(f"Transcript for video '{video_id}' contained no usable text.")

    duration_seconds = max((s.end for s in snippets), default=0.0)
    return FetchedTranscriptData(
        snippets=snippets,
        language_code=language_code,
        is_generated=is_generated,
        duration_seconds=duration_seconds,
    )


def _split_oversized_snippet(
    snippet: TranscriptSnippet,
    chunk_size: int,
    chunk_overlap: int,
) -> list[TranscriptSnippet]:
    """Split an unusually long caption snippet while interpolating timestamps proportionally."""
    if len(snippet.text) <= chunk_size:
        return [snippet]

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=min(chunk_overlap, chunk_size // 3),
        separators=[" ", ""],
    )
    parts = [p.strip() for p in splitter.split_text(snippet.text) if p.strip()]
    if not parts:
        return []

    total_len = max(1, sum(len(p) for p in parts))
    out: list[TranscriptSnippet] = []
    cursor = snippet.start
    for part in parts:
        part_duration = snippet.duration * (len(part) / total_len)
        out.append(TranscriptSnippet(text=part, start=cursor, duration=part_duration))
        cursor += part_duration
    return out


def chunk_transcript_snippets(
    snippets: Sequence[TranscriptSnippet],
    *,
    video_id: str,
    video_title: str,
    language_code: str = "en",
    is_generated: bool = False,
    chunk_size: int = 1000,
    chunk_overlap: int = 200,
) -> list[Document]:
    """Group transcript snippets into overlapping LangChain Documents with exact timestamps."""
    if chunk_size < 100:
        raise ValueError("chunk_size must be at least 100 characters.")
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be >= 0 and strictly less than chunk_size.")

    normalized: list[TranscriptSnippet] = []
    for snippet in snippets:
        cleaned = clean_caption_text(snippet.text)
        if not cleaned:
            continue
        base = TranscriptSnippet(text=cleaned, start=snippet.start, duration=snippet.duration)
        normalized.extend(_split_oversized_snippet(base, chunk_size, chunk_overlap))

    if not normalized:
        return []

    documents: list[Document] = []
    idx = 0
    n = len(normalized)

    while idx < n:
        window: list[TranscriptSnippet] = []
        current_len = 0
        end_idx = idx

        while end_idx < n:
            snip = normalized[end_idx]
            added_len = len(snip.text) + (1 if window else 0)
            if window and current_len + added_len > chunk_size:
                break
            window.append(snip)
            current_len += added_len
            end_idx += 1

        chunk_text = " ".join(s.text for s in window).strip()
        start_time = window[0].start
        end_time = window[-1].end
        chunk_index = len(documents)
        chunk_id = f"{video_id}::chunk_{chunk_index:04d}"

        documents.append(
            Document(
                page_content=chunk_text,
                metadata={
                    "chunk_id": chunk_id,
                    "video_id": video_id,
                    "video_title": video_title,
                    "chunk_index": chunk_index,
                    "start_time": round(start_time, 2),
                    "end_time": round(end_time, 2),
                    "start_timestamp": format_timestamp(start_time),
                    "end_timestamp": format_timestamp(end_time),
                    "youtube_url": build_youtube_url(video_id, start_time),
                    "language_code": language_code,
                    "is_generated_transcript": is_generated,
                },
            )
        )

        if end_idx >= n:
            break

        # Advance start index while keeping trailing snippets up to chunk_overlap chars
        if chunk_overlap == 0:
            idx = end_idx
            continue

        overlap_chars = 0
        next_idx = end_idx
        while next_idx > idx + 1:
            candidate_len = len(normalized[next_idx - 1].text)
            if overlap_chars + candidate_len > chunk_overlap and next_idx < end_idx:
                break
            overlap_chars += candidate_len + 1
            next_idx -= 1
            if overlap_chars >= chunk_overlap:
                break

        # Always guarantee forward progress
        idx = max(next_idx, idx + 1)

    return documents
