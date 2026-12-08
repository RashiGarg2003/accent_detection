"""Tools: ffmpeg audio extraction/conversion and librosa acoustic feature analysis."""
from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

from common.exceptions import AudioError


def ffmpeg_exe() -> str | None:
    """System ffmpeg if installed, otherwise the binary bundled with imageio-ffmpeg."""
    found = shutil.which("ffmpeg")
    if found:
        return found
    try:
        import imageio_ffmpeg

        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:  # noqa: BLE001
        return None


def _run_ffmpeg(args: list[str]) -> None:
    from mcp_integration import mcp_client

    exe = mcp_client.invoke_tool("ffmpeg_exe", {})
    if not exe:
        raise AudioError("ffmpeg was not found. Run `pip install -r requirements.txt` (it includes imageio-ffmpeg) or install ffmpeg.")
    kwargs = {}
    if os.name == "nt":
        kwargs["creationflags"] = subprocess.CREATE_NO_WINDOW
    try:
        proc = subprocess.run([exe, "-y", "-hide_banner", "-loglevel", "error", *args], capture_output=True, text=True, timeout=900, **kwargs)
    except subprocess.TimeoutExpired:
        raise AudioError("ffmpeg timed out while processing the audio.")
    if proc.returncode != 0:
        err = (proc.stderr or "").strip().splitlines()
        tail = err[-1] if err else "unknown ffmpeg error"
        if "matches no streams" in (proc.stderr or "") or "does not contain any stream" in (proc.stderr or ""):
            raise AudioError("The media has no audio track.")
        raise AudioError(f"ffmpeg failed: {tail}")


def extract_audio(src: Path, dst: Path, max_seconds: int) -> Path:
    """Agent 1 / Extract audio: pull the first audio stream out of the media (lossless PCM)."""
    _run_ffmpeg(["-i", str(src), "-vn", "-map", "0:a:0", "-t", str(max_seconds), "-acodec", "pcm_s16le", str(dst)])
    if not dst.exists() or dst.stat().st_size < 1024:
        raise AudioError("No usable audio could be extracted from the media.")
    return dst


def convert_audio_format(src: Path, dst: Path) -> Path:
    """Agent 1 / Convert audio format: 16 kHz mono 16-bit WAV (what Whisper and librosa expect)."""
    _run_ffmpeg(["-i", str(src), "-ac", "1", "-ar", "16000", "-acodec", "pcm_s16le", str(dst)])
    if not dst.exists() or dst.stat().st_size < 1024:
        raise AudioError("Audio conversion produced an empty file.")
    return dst


def audio_duration(path: Path) -> float:
    """Return the duration of a readable audio file in seconds."""
    import soundfile as sf

    try:
        return float(sf.info(str(path)).duration)
    except Exception as exc:  # noqa: BLE001
        raise AudioError(f"Cannot read the converted audio: {exc}")


def _interval_union_duration(intervals: list[tuple[float, float]]) -> float:
    if not intervals:
        return 0.0
    ordered = sorted(intervals)
    total = 0.0
    active_start, active_end = ordered[0]
    for start, end in ordered[1:]:
        if start <= active_end:
            active_end = max(active_end, end)
        else:
            total += active_end - active_start
            active_start, active_end = start, end
    return total + active_end - active_start


def _word_timing_features(segments: list[dict]) -> dict:
    words = []
    for segment in segments:
        for word in segment.get("words", []):
            try:
                start, end = float(word["start"]), float(word["end"])
            except (KeyError, TypeError, ValueError):
                continue
            if end >= start:
                words.append((start, end))
    words.sort()
    if not words:
        return {}

    features = {
        "usable_speech_duration_s": round(_interval_union_duration(words), 2),
        "usable_speech_duration_source": "word_timestamps",
    }
    if len(words) < 2:
        return features

    span = words[-1][1] - words[0][0]
    if span <= 0:
        return features
    pause_gaps = [
        max(0.0, current[0] - previous[1])
        for previous, current in zip(words, words[1:])
    ]
    long_pauses = [gap for gap in pause_gaps if gap >= 0.25]
    pause_duration = sum(long_pauses)
    active_duration = max(0.0, span - pause_duration)
    features.update({
        "word_pause_ratio": round(min(1.0, pause_duration / span), 3),
        "long_pause_count": len(long_pauses),
        "long_pause_mean_s": round(pause_duration / len(long_pauses), 2) if long_pauses else 0.0,
    })
    if active_duration > 0:
        features["speaking_rate_wpm"] = round(len(words) / active_duration * 60, 0)
    return features


def extract_acoustic_features(wav_path: Path | str, segments: list[dict] | None = None) -> dict:
    """Measure prosodic/spectral properties of the speech (pitch, rate, pauses, energy, brightness)."""
    import librosa
    import numpy as np

    try:
        y, sr = librosa.load(str(wav_path), sr=16000, mono=True)
    except Exception as exc:  # noqa: BLE001
        return {"available": False, "reason": f"could not load audio: {exc}"}
    if len(y) < sr:
        return {"available": False, "reason": "audio shorter than 1 second"}

    frame, hop = 1024, 256
    rms = librosa.feature.rms(y=y, frame_length=frame, hop_length=hop)[0]
    f0 = librosa.yin(y, fmin=65, fmax=400, sr=sr, frame_length=frame * 2, hop_length=hop)
    centroid = librosa.feature.spectral_centroid(y=y, sr=sr, n_fft=frame, hop_length=hop)[0]
    n = min(len(rms), len(f0), len(centroid))
    rms, f0, centroid = rms[:n], f0[:n], centroid[:n]

    voiced = rms >= 0.1 * np.percentile(rms, 95)
    result: dict = {
        "available": True,
        "duration_s": round(len(y) / sr, 1),
        "pause_ratio": round(float(1 - voiced.mean()), 3),
    }

    pitch = f0[voiced]
    pitch = pitch[(pitch > 70) & (pitch < 390)]
    if len(pitch) >= 20:
        median = float(np.median(pitch))
        semitones = 12 * np.log2(pitch / median)
        result.update(
            pitch_median_hz=round(median, 1),
            pitch_std_semitones=round(float(np.std(semitones)), 2),
            pitch_range_semitones=round(float(np.percentile(semitones, 95) - np.percentile(semitones, 5)), 2),
            pitch_dynamism=round(float(np.mean(np.abs(np.diff(semitones)))), 3),
        )
    if voiced.sum() > 10:
        db = 20 * np.log10(rms[voiced] + 1e-8)
        result["energy_std_db"] = round(float(np.std(db)), 2)
        result["spectral_centroid_hz"] = round(float(np.mean(centroid[voiced])), 0)

    if segments:
        timing = _word_timing_features(segments)
        if timing:
            result.update(timing)
            result["speaking_rate_source"] = "word_timestamps"
        else:
            intervals = []
            for segment in segments:
                try:
                    start, end = float(segment["start"]), float(segment["end"])
                except (KeyError, TypeError, ValueError):
                    continue
                if end >= start:
                    intervals.append((start, end))
            speech_time = _interval_union_duration(intervals)
            if speech_time > 0:
                result["usable_speech_duration_s"] = round(speech_time, 2)
                result["usable_speech_duration_source"] = "segment_timestamps"
                words = sum(len(segment.get("text", "").split()) for segment in segments)
                if speech_time > 1:
                    result["speaking_rate_wpm"] = round(words / speech_time * 60, 0)
                    result["speaking_rate_source"] = "segment_timestamps"
    return result


def describe_acoustics(f: dict) -> list[str]:
    """Human-readable observations derived from measured acoustic features."""
    if not f or not f.get("available"):
        return []
    out = []
    if "pitch_median_hz" in f:
        out.append(f"Median pitch {f['pitch_median_hz']} Hz with a range of {f['pitch_range_semitones']} semitones (intonation variability).")
    if "speaking_rate_wpm" in f:
        source = "using word timestamps with pauses over 0.25 s excluded" if f.get("speaking_rate_source") == "word_timestamps" else "from segment timestamps"
        out.append(f"Speaking rate about {int(f['speaking_rate_wpm'])} words per minute ({source}).")
    if "word_pause_ratio" in f:
        out.append(
            f"Word-aligned pauses of at least 0.25 s occupy {f['word_pause_ratio'] * 100:.0f}% "
            f"of the speech span ({f['long_pause_count']} pauses)."
        )
    if "pause_ratio" in f:
        out.append(f"{f['pause_ratio'] * 100:.0f}% of the audio is pauses/silence.")
    if "spectral_centroid_hz" in f:
        out.append(f"Average spectral centroid {int(f['spectral_centroid_hz'])} Hz (voice brightness).")
    return out
