import pytest

from accent_agent.tools.audio import (audio_duration, convert_audio_format, describe_acoustics,
                                      extract_acoustic_features, extract_audio, ffmpeg_exe)


def test_ffmpeg_available():
    assert ffmpeg_exe()


def test_extract_convert_and_features(speech_like_wav, tmp_path):
    extracted = extract_audio(speech_like_wav, tmp_path / "e.wav", 300)
    wav = convert_audio_format(extracted, tmp_path / "c.wav")
    assert 3.5 < audio_duration(wav) < 4.5
    feats = extract_acoustic_features(wav, [{"start": 0, "end": 3.5, "text": "one two three four five six seven eight"}])
    assert feats["available"] is True
    assert 80 < feats["pitch_median_hz"] < 200
    assert feats["speaking_rate_wpm"] > 0
    assert describe_acoustics(feats)


def test_word_timestamps_drive_speech_rate_and_pause_features(speech_like_wav):
    from accent_agent.tools.audio import extract_acoustic_features

    segments = [{
        "start": 0.0,
        "end": 1.5,
        "text": "one two three",
        "words": [
            {"word": "one", "start": 0.0, "end": 0.2},
            {"word": "two", "start": 0.25, "end": 0.45},
            {"word": "three", "start": 1.0, "end": 1.5},
        ],
    }]
    features = extract_acoustic_features(speech_like_wav, segments)

    assert features["speaking_rate_source"] == "word_timestamps"
    assert features["long_pause_count"] == 1
    assert features["word_pause_ratio"] == pytest.approx(0.367, abs=0.01)
    assert features["speaking_rate_wpm"] == pytest.approx(189, abs=1)
    assert features["usable_speech_duration_source"] == "word_timestamps"
    assert features["usable_speech_duration_s"] == pytest.approx(0.9)


def test_transcriber_requests_and_preserves_word_timestamps(monkeypatch, settings, tmp_path):
    from types import SimpleNamespace

    from accent_agent.tools import transcriber

    captured = {}
    word = SimpleNamespace(word=" hello", start=0.1, end=0.4)
    segment = SimpleNamespace(start=0.1, end=0.4, text=" hello", words=[word])

    class Model:
        def transcribe(self, path, **kwargs):
            captured.update(kwargs)
            return iter([segment]), SimpleNamespace(language="en", language_probability=0.99)

    monkeypatch.setattr(transcriber, "_load_model", lambda *args: Model())
    result = transcriber.transcribe(tmp_path / "audio.wav", settings)

    assert captured["word_timestamps"] is True
    assert result.segments[0]["words"] == [{"word": "hello", "start": 0.1, "end": 0.4}]


def test_max_seconds_trim(speech_like_wav, tmp_path):
    out = extract_audio(speech_like_wav, tmp_path / "t.wav", 2)
    assert audio_duration(out) < 2.2


def test_missing_audio_track(tmp_path):
    import pytest
    from accent_agent.errors import AudioError
    bad = tmp_path / "bad.mp4"
    bad.write_bytes(b"not media" * 500)
    with pytest.raises(AudioError):
        extract_audio(bad, tmp_path / "o.wav", 10)


