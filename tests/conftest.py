import sys
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from configuration.settings import get_settings  # noqa: E402


@pytest.fixture()
def settings(tmp_path, monkeypatch):
    monkeypatch.setenv("DATABASE_PATH", str(tmp_path / "test.db"))
    monkeypatch.setenv("TEMP_DIR", str(tmp_path / "tmp"))
    monkeypatch.setenv("MIN_TRANSCRIPT_WORDS", "10")
    return get_settings()


@pytest.fixture()
def speech_like_wav(tmp_path) -> Path:
    """4 seconds of synthetic voiced audio with pauses (no real speech, but exercises ffmpeg + librosa)."""
    sr = 22050
    t = np.arange(int(sr * 4)) / sr
    f0 = 120 + 25 * np.sin(2 * np.pi * 0.7 * t)
    phase = 2 * np.pi * np.cumsum(f0) / sr
    y = sum(np.sin(k * phase) / k for k in range(1, 6)) * 0.3
    env = ((np.sin(2 * np.pi * 2.5 * t) > -0.3)).astype(float)
    path = tmp_path / "speech_like.wav"
    sf.write(path, (y * env).astype(np.float32), sr)
    return path
