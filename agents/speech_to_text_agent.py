"""Agent 2: Speech-to-Text Agent - transcript, timestamps, language detection (English gate)."""
from __future__ import annotations

from common.exceptions import PipelineError
from mcp_integration import mcp_client
from schemas.context import Deps
from workflow.state import AccentState, error_dict, step

AGENT = "speech_to_text"


def run(state: AccentState, deps: Deps) -> dict:
    s = deps.settings
    trace = [step(AGENT, "start", f"Transcribing with Whisper '{s.whisper_model}' (local)")]
    warnings: list[str] = []
    try:
        result = mcp_client.invoke_for_task(
            deps.llm,
            "Transcribe the audio, retain word timestamps, detect its language, and apply the requested language gate.",
            {"wav_path": state["audio_path"], "settings": s, "english_only": True},
            dict,
        )
    except PipelineError as exc:
        trace.append(step(AGENT, "error", exc.message))
        return {"error": error_dict(AGENT, exc.code, exc.message), "trace": trace}

    trace.append(step(AGENT, "ok", f"Detected language: {result['language']} ({result['language_probability']:.0%})"))

    if result["language"] != "en":                                                # decision: English speech detected?
        msg = f"The speech was detected as '{result['language']}', not English. This system analyses English-language speech only."
        trace.append(step(AGENT, "error", msg))
        return {"error": error_dict(AGENT, "NON_ENGLISH", msg), "language": result["language"],
                "language_probability": result["language_probability"], "trace": trace}

    if not result["text"].strip():
        msg = "No speech was found in the audio."
        trace.append(step(AGENT, "error", msg))
        return {"error": error_dict(AGENT, "NO_SPEECH", msg), "trace": trace}

    words = len(result["text"].split())
    if result["language_probability"] < 0.6:
        warnings.append(f"Language detection confidence is low ({result['language_probability']:.0%}).")
    if words < s.min_transcript_words:
        warnings.append(f"Very short transcript ({words} words); accent evidence will be limited.")
    trace.append(step(AGENT, "ok", f"Transcript ready: {words} words in {len(result['segments'])} timestamped segments"))

    deps.db.save_transcript(
        state.get("run_id"),
        result["language"],
        result["language_probability"],
        result["text"],
        result["segments"],
    )
    return {
        "transcript": result["text"],
        "segments": result["segments"],
        "language": result["language"],
        "language_probability": result["language_probability"],
        "warnings": warnings,
        "trace": trace,
    }
