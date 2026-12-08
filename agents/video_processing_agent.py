"""Agent 1: Video Processing Agent - validate URL, download media, extract audio, convert audio format."""
from __future__ import annotations

from pathlib import Path

from common.exceptions import DownloadError, PipelineError
from mcp_integration import mcp_client
from schemas.context import Deps
from services.security_service import validate_url
from workflow.state import AccentState, error_dict, step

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
            media = mcp_client.invoke_for_task(
                deps.llm,
                "Obtain the validated media in the run directory while respecting configured limits.",
                {"validated": validated, "workdir": workdir, "settings": deps.settings},
                dict,
            )
            media_path = Path(media["path"])
            media_title = media["title"]
            media_duration = media["duration"]
            media_kind = validated.kind
            size_mb = media_path.stat().st_size / 1_048_576
            trace.append(step(AGENT, "ok", f"Downloaded '{media_title}' ({size_mb:.1f} MB)"))

        extracted = mcp_client.invoke_for_task(
            deps.llm,
            "Extract the first configured portion of audio from the source to the destination.",
            {
                "src": media_path,
                "dst": workdir / "extracted.wav",
                "max_seconds": deps.settings.max_audio_seconds,
            },
            Path,
        )
        trace.append(step(AGENT, "ok", f"Extracted audio (first {deps.settings.max_audio_seconds}s at most)"))

        wav = mcp_client.invoke_for_task(
            deps.llm,
            "Convert the extracted audio to mono 16 kHz WAV at the destination.",
            {"src": extracted, "dst": workdir / "audio_16k_mono.wav"},
            Path,
        )
        seconds = mcp_client.invoke_for_task(
            deps.llm,
            "Measure the duration of the converted audio in seconds.",
            {"path": wav},
            float,
        )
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
