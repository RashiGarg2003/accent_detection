"""Explicit MCP wrappers for project utilities."""
from __future__ import annotations

import json
from pathlib import Path

from mcp.server import MCPServer
from mcp.server.mcpserver.exceptions import ToolError

from common.exceptions import PipelineError
from configuration.settings import Settings
from services.security_service import ValidatedURL
from tools.accent_classifier import MODEL_DIR, predict_accent as _predict_accent
from tools.audio import (
    audio_duration as _audio_duration,
    convert_audio_format as _convert_audio_format,
    describe_acoustics as _describe_acoustics,
    extract_acoustic_features as _extract_acoustic_features,
    extract_audio as _extract_audio,
    ffmpeg_exe as _ffmpeg_exe,
)
from tools.downloader import DownloadResult, download_media as _download_media
from tools.transcriber import TranscriptResult, transcribe as _transcribe

_ERROR_PREFIX = "__mcp_utility_error__:"
mcp = MCPServer("Accent analysis utilities")


def _call_utility(function, *args, **kwargs):
    try:
        return function(*args, **kwargs)
    except Exception as exc:
        payload = {
            "type": f"{type(exc).__module__}.{type(exc).__qualname__}",
            "message": str(exc),
        }
        if isinstance(exc, PipelineError):
            payload["code"] = exc.code
        raise ToolError(f"{_ERROR_PREFIX}{json.dumps(payload)}") from exc


@mcp.tool()
def ffmpeg_exe() -> str | None:
    """System ffmpeg if installed, otherwise the binary bundled with imageio-ffmpeg."""
    return _call_utility(_ffmpeg_exe)


@mcp.tool()
def extract_audio(src: Path, dst: Path, max_seconds: int) -> Path:
    """Agent 1 / Extract audio: pull the first audio stream out of the media (lossless PCM)."""
    return _call_utility(_extract_audio, src, dst, max_seconds)


@mcp.tool()
def convert_audio_format(src: Path, dst: Path) -> Path:
    """Agent 1 / Convert audio format: 16 kHz mono 16-bit WAV (what Whisper and librosa expect)."""
    return _call_utility(_convert_audio_format, src, dst)


@mcp.tool()
def audio_duration(path: Path) -> float:
    """Return the duration of a readable audio file in seconds."""
    return _call_utility(_audio_duration, path)


@mcp.tool()
def extract_acoustic_features(
    wav_path: Path | str,
    segments: list[dict] | None = None,
) -> dict:
    """Measure prosodic/spectral properties of the speech (pitch, rate, pauses, energy, brightness)."""
    return _call_utility(_extract_acoustic_features, wav_path, segments)


@mcp.tool()
def describe_acoustics(f: dict) -> list[str]:
    """Human-readable observations derived from measured acoustic features."""
    return _call_utility(_describe_acoustics, f)


@mcp.tool()
def predict_accent(
    audio_path: Path | str,
    model_dir: Path | str = MODEL_DIR,
) -> tuple[str, float, dict[str, float], dict[str, float]]:
    """Run the local audio classifier and return its mapped and native-class probabilities."""
    return _call_utility(_predict_accent, audio_path, model_dir)


@mcp.tool()
def transcribe(
    wav_path: Path | str,
    settings: Settings,
    english_only: bool = True,
) -> TranscriptResult:
    """Transcribe, generate timestamps and detect language. Stops early if the language is not English."""
    return _call_utility(_transcribe, wav_path, settings, english_only)


@mcp.tool()
def download_media(
    validated: ValidatedURL,
    workdir: Path,
    settings: Settings,
) -> DownloadResult:
    """Download validated media into the working directory using configured limits."""
    return _call_utility(_download_media, validated, workdir, settings)


if __name__ == "__main__":
    mcp.run(transport="stdio")
