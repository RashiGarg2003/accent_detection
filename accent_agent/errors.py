"""Typed pipeline errors. Each carries a machine-readable code."""
from __future__ import annotations


class PipelineError(Exception):
    code = "PIPELINE_ERROR"

    def __init__(self, message: str, code: str | None = None):
        super().__init__(message)
        self.message = message
        if code:
            self.code = code


class InvalidURLError(PipelineError):
    code = "INVALID_URL"


class DownloadError(PipelineError):
    code = "DOWNLOAD_FAILED"


class AudioError(PipelineError):
    code = "AUDIO_FAILED"


class TranscriptionError(PipelineError):
    code = "TRANSCRIPTION_FAILED"


class AccentModelError(PipelineError):
    code = "ACCENT_MODEL_UNAVAILABLE"


class LLMError(PipelineError):
    code = "LLM_UNAVAILABLE"
