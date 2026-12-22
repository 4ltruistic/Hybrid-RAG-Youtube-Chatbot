"""Domain exception classes mapped cleanly to HTTP responses."""

from __future__ import annotations


class AppError(Exception):
    """Base application exception with HTTP status and machine-readable code."""

    http_status: int = 500
    code: str = "internal_error"

    def __init__(self, message: str, *, code: str | None = None) -> None:
        super().__init__(message)
        self.message = message
        if code is not None:
            self.code = code


class ConfigurationError(AppError):
    """Raised when required API keys or backend configuration are missing/invalid."""

    http_status = 503
    code = "configuration_error"


class InvalidYouTubeURLError(AppError):
    """Raised when a YouTube URL or video ID cannot be parsed."""

    http_status = 400
    code = "invalid_youtube_url"


class TranscriptUnavailableError(AppError):
    """Raised when captions are disabled, missing, or video cannot be accessed."""

    http_status = 422
    code = "transcript_unavailable"


class VideoNotFoundError(AppError):
    """Raised when querying or deleting a video ID that is not indexed."""

    http_status = 404
    code = "video_not_found"


class ExternalServiceError(AppError):
    """Raised when Hugging Face, Gemini, or YouTube returns an upstream failure."""

    http_status = 502
    code = "external_service_error"


class RateLimitError(AppError):
    """Raised when a free-tier upstream API rate limit is hit."""

    http_status = 429
    code = "rate_limit_exceeded"
