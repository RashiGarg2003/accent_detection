"""Failure & uncertainty handler: turns any agent failure into a clear explanation with next steps."""
from __future__ import annotations

import json

from common.exceptions import PipelineError
from configuration.prompts import FAILURE_SYSTEM
from schemas.context import Deps
from schemas.models import FailureExplanation
from workflow.state import AccentState, step

AGENT = "error_handler"

SUGGESTIONS = {
    "INVALID_URL": ["Paste a full YouTube, Loom share, or direct .mp4 link.", "Make sure the video is public and the link has no extra spaces."],
    "INVALID_UPLOAD": ["Choose a supported audio/video file (MP3, WAV, M4A, FLAC, OGG, OPUS, AAC, WMA, MP4, MOV, MKV, WEBM, or AVI).",
                       "Check that the file is non-empty and below the configured size limit."],
    "DOWNLOAD_FAILED": ["Check that the video is public and still available.", "Update the downloader: pip install -U yt-dlp",
                        "For TLS/certificate errors, correct the HTTPS proxy or add its trusted CA certificate; do not disable certificate checks.",
                        "If YouTube asks you to sign in, export cookies and set YTDLP_COOKIES_FILE in .env."],
    "AUDIO_FAILED": ["Make sure the video actually contains an audio track.", "Try a different video or a direct audio/video link."],
    "NON_ENGLISH": ["Use a video where the speaker talks in English.", "Try a clip with clear speech and little background music."],
    "NO_SPEECH": ["Use a clip with clear spoken English.", "Avoid videos that are mostly music or silence."],
    "TRANSCRIPTION_FAILED": ["The first run downloads the Whisper model from the internet; check your connection.",
                             "For TLS errors, correct the HTTPS proxy or add its trusted CA certificate; do not disable certificate checks.",
                             "Try a smaller model: set WHISPER_MODEL=tiny in .env."],
    "ACCENT_MODEL_UNAVAILABLE": ["Check that model/hyperparams.yaml, model/label_encoder.ckpt, model/embedding_model.ckpt, and model/classifier.ckpt are present.",
                                 "Install the project requirements, including PyTorch, torchaudio, and SpeechBrain."],
    "LLM_UNAVAILABLE": ["Start Ollama (open the Ollama app, or run `ollama serve`).", "Run `ollama list` and set OLLAMA_MODEL in .env to a model you have.",
                        "Run python scripts/check_setup.py to diagnose."],
    "LLM_BAD_OUTPUT": ["Use a larger or instruction-tuned Llama model (e.g. llama3.1:8b).", "Increase LLM_MAX_RETRIES in .env."],
}
FALLBACK_TEXT = {
    "INVALID_URL": "The link was not accepted by the safety checks.",
    "INVALID_UPLOAD": "The uploaded file could not be used.",
    "DOWNLOAD_FAILED": "The video could not be downloaded.",
    "AUDIO_FAILED": "The audio could not be extracted from the media.",
    "NON_ENGLISH": "The speech is not English, so accent analysis was not performed.",
    "NO_SPEECH": "No spoken words were found in the audio.",
    "TRANSCRIPTION_FAILED": "Speech-to-text failed.",
    "ACCENT_MODEL_UNAVAILABLE": "The local accent classifier could not be loaded or used.",
    "LLM_UNAVAILABLE": "The local Llama model (Ollama) could not be reached or used.",
    "LLM_BAD_OUTPUT": "The local Llama model kept returning malformed output.",
}


def run(state: AccentState, deps: Deps) -> dict:
    err = state["error"]
    code = err.get("code", "PIPELINE_ERROR")
    trace = [step(AGENT, "start", f"Handling failure in '{err.get('agent')}' ({code})")]
    suggestions = SUGGESTIONS.get(code, ["Try again with a different video.", "Run python scripts/check_setup.py to verify your setup."])
    explanation = f"{FALLBACK_TEXT.get(code, 'The analysis could not be completed.')} Details: {err.get('message', '')}"

    if code not in ("LLM_UNAVAILABLE", "LLM_BAD_OUTPUT"):           # the LLM is fine -> let it explain in plain language
        user = f"Failed step: {err.get('agent')}\nError code: {code}\nError message: {err.get('message')}\nKnown fixes: {json.dumps(suggestions)}"
        try:
            fe = deps.llm.chat_json(FAILURE_SYSTEM, user, FailureExplanation)
            explanation = fe.explanation.strip() or explanation
            suggestions = fe.suggestions or suggestions
        except PipelineError:
            pass                                                     # keep the deterministic message
    trace.append(step(AGENT, "ok", "Failure explained; routing to the reporting agent"))
    return {"failure_explanation": {"explanation": explanation, "suggestions": suggestions}, "trace": trace}
