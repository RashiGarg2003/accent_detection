"""Tool: local speech-to-text with faster-whisper."""
from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

from common.exceptions import TranscriptionError
from configuration.settings import Settings


@dataclass
class TranscriptResult:
    language: str
    language_probability: float
    text: str = ""
    segments: list[dict] = field(default_factory=list)


@lru_cache(maxsize=2)
def _load_model(size: str, device: str, compute_type: str):
    try:
        from faster_whisper import WhisperModel
        return WhisperModel(size, device=device, compute_type=compute_type)
    except Exception as exc:  # noqa: BLE001
        raise TranscriptionError(
            f"Could not load the Whisper model '{size}': {exc}. "
            "The first run needs internet to download it once. Check HTTPS proxy and trusted certificate settings."
        )


def transcribe(wav_path: Path | str, settings: Settings, english_only: bool = True) -> TranscriptResult:
    """Transcribe, generate timestamps and detect language. Stops early if the language is not English."""
    model = _load_model(settings.whisper_model, settings.whisper_device, settings.whisper_compute_type)
    try:
        segments_iter, info = model.transcribe(
            str(wav_path),
            beam_size=5,
            vad_filter=True,
            condition_on_previous_text=False,
            word_timestamps=True,
        )
        result = TranscriptResult(language=info.language, language_probability=float(info.language_probability))
        if english_only and info.language != "en":
            return result  # caller routes to failure handling without wasting time transcribing
        for seg in segments_iter:
            text = seg.text.strip()
            if text:
                segment = {"start": round(seg.start, 2), "end": round(seg.end, 2), "text": text}
                words = []
                for word in getattr(seg, "words", None) or []:
                    start, end = getattr(word, "start", None), getattr(word, "end", None)
                    token = getattr(word, "word", "").strip()
                    if token and start is not None and end is not None and end >= start:
                        words.append({"word": token, "start": round(start, 3), "end": round(end, 3)})
                if words:
                    segment["words"] = words
                result.segments.append(segment)
    except TranscriptionError:
        raise
    except Exception as exc:  # noqa: BLE001
        raise TranscriptionError(f"Transcription failed: {exc}")
    result.text = " ".join(s["text"] for s in result.segments)
    return result
