"""Agent 1: Video Processing Agent - validate URL, download media, extract audio, convert audio format."""
from __future__ import annotations

from pathlib import Path

from ..errors import DownloadError, PipelineError
from ..security import validate_url
from ..state import AccentState, error_dict, step
from ..tools.audio import audio_duration, convert_audio_format, extract_audio
from ..tools.downloader import download_media
from .context import Deps

AGENT = "video_processing"


def run(state: AccentState, deps: Deps) -> dict:
    trace = [step(AGENT, "start", "Validating input and preparing media")]
    try:
        workdir = Path(state["workdir"])
        if state.get("upload_error"):
            raise DownloadError(state["upload_error"], code="INVALID_UPLOAD")

        if state.get("local_media_path"):
            media_path = Path(state["local_media_path"])
            if not media_path.is_file():
                raise DownloadError("The uploaded media file is no longer available.", code="INVALID_UPLOAD")
            media_title = state.get("local_media_title", "uploaded media")
            media_duration = None
            media_kind = "upload"
            trace.append(step(AGENT, "ok", f"Using uploaded file '{media_title}'"))
        else:
            validated = validate_url(state["url"])
            trace.append(step(AGENT, "ok", f"URL accepted ({validated.kind})"))
            media = download_media(validated, workdir, deps.settings)
            media_path = media.path
            media_title = media.title
            media_duration = media.duration
            media_kind = validated.kind
            size_mb = media.path.stat().st_size / 1_048_576
            trace.append(step(AGENT, "ok", f"Downloaded '{media.title}' ({size_mb:.1f} MB)"))

        extracted = extract_audio(media_path, workdir / "extracted.wav", deps.settings.max_audio_seconds)
        trace.append(step(AGENT, "ok", f"Extracted audio (first {deps.settings.max_audio_seconds}s at most)"))

        wav = convert_audio_format(extracted, workdir / "audio_16k_mono.wav")   # 4. Convert audio format
        seconds = audio_duration(wav)
        trace.append(step(AGENT, "ok", f"Converted to 16 kHz mono WAV ({seconds:.0f}s)"))
    except PipelineError as exc:
        trace.append(step(AGENT, "error", exc.message))
        return {"error": error_dict(AGENT, exc.code, exc.message), "trace": trace}

    return {
        "media_kind": media_kind,
        "media_title": media_title,
        "media_duration": media_duration,
        "audio_path": str(wav),
        "audio_seconds": seconds,
        "trace": trace,
    }
