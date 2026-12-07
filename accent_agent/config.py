"""Central configuration, loaded from environment variables / .env."""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")


def _get(name: str, default: str) -> str:
    value = os.getenv(name)
    return default if value is None or value.strip() == "" else value.strip()


def _int(name: str, default: int) -> int:
    try:
        return int(_get(name, str(default)))
    except ValueError:
        return default


def _float(name: str, default: float) -> float:
    try:
        return float(_get(name, str(default)))
    except ValueError:
        return default


def _path(name: str, default: str) -> Path:
    p = Path(_get(name, default))
    return p if p.is_absolute() else ROOT / p


@dataclass(frozen=True)
class Settings:
    # --- Local Llama via Ollama ---
    ollama_host: str
    ollama_model: str
    ollama_temperature: float
    ollama_num_ctx: int
    ollama_timeout: int
    llm_max_retries: int
    max_transcript_chars: int
    # --- Speech to text ---
    whisper_model: str
    whisper_device: str
    whisper_compute_type: str
    accent_model_dir: Path
    # --- Safety / resource limits ---
    max_video_minutes: int
    max_audio_seconds: int
    max_download_mb: int
    ytdlp_cookies_file: str
    # --- Agent behaviour ---
    confidence_threshold: float
    min_transcript_words: int
    # --- Storage ---
    database_path: Path
    temp_dir: Path


def get_settings() -> Settings:
    return Settings(
        ollama_host=_get("OLLAMA_HOST", "http://127.0.0.1:11434"),
        ollama_model=_get("OLLAMA_MODEL", "llama3.1:8b"),
        ollama_temperature=_float("OLLAMA_TEMPERATURE", 0.1),
        ollama_num_ctx=_int("OLLAMA_NUM_CTX", 8192),
        ollama_timeout=_int("OLLAMA_TIMEOUT", 300),
        llm_max_retries=_int("LLM_MAX_RETRIES", 2),
        max_transcript_chars=_int("MAX_TRANSCRIPT_CHARS", 7000),
        whisper_model=_get("WHISPER_MODEL", "tiny"),
        whisper_device=_get("WHISPER_DEVICE", "cpu"),
        whisper_compute_type=_get("WHISPER_COMPUTE_TYPE", "int8"),
        accent_model_dir=_path("ACCENT_MODEL_DIR", "model"),
        max_video_minutes=_int("MAX_VIDEO_MINUTES", 30),
        max_audio_seconds=_int("MAX_AUDIO_SECONDS", 300),
        max_download_mb=_int("MAX_DOWNLOAD_MB", 300),
        ytdlp_cookies_file=_get("YTDLP_COOKIES_FILE", ""),
        confidence_threshold=_float("CONFIDENCE_THRESHOLD", 0.55),
        min_transcript_words=_int("MIN_TRANSCRIPT_WORDS", 40),
        database_path=_path("DATABASE_PATH", "data/accent_agent.db"),
        temp_dir=_path("TEMP_DIR", "data/tmp"),
    )
