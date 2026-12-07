"""Agent 4: classify audio directly with the local ECAPA-TDNN model."""
from __future__ import annotations

from ..errors import AccentModelError
from ..state import AccentState, error_dict, step
from ..tools.accent_classifier import predict_accent
from ..tools.audio import extract_acoustic_features
from .context import Deps

AGENT = "accent_classification"


def run(state: AccentState, deps: Deps) -> dict:
    attempts = state.get("attempts", 0) + 1
    is_retry = attempts > 1
    trace = [step(AGENT, "retry" if is_retry else "start",
                  f"Re-running local ECAPA-TDNN inference (attempt {attempts})" if is_retry else "Classifying audio with local ECAPA-TDNN model")]
    warnings: list[str] = []

    acoustic = state.get("acoustic")
    if acoustic is None:                                # computed once, reused on retries
        try:
            acoustic = extract_acoustic_features(state["audio_path"], state.get("segments"))
        except Exception as exc:  # noqa: BLE001
            acoustic = {"available": False, "reason": str(exc)}
        if acoustic.get("available"):
            trace.append(step(AGENT, "ok", "Acoustic features measured (pitch, rate, pauses, brightness)"))
        else:
            warnings.append(f"Acoustic analysis unavailable: {acoustic.get('reason')}")
            trace.append(step(AGENT, "warn", f"Acoustic analysis unavailable: {acoustic.get('reason')}"))

    try:
        predicted, confidence, scores, model_scores = predict_accent(
            state["audio_path"], deps.settings.accent_model_dir
        )
    except AccentModelError as exc:
        trace.append(step(AGENT, "error", exc.message))
        return {"error": error_dict(AGENT, exc.code, exc.message), "acoustic": acoustic, "trace": trace}

    classification = {
        "predicted_accent": predicted,
        "confidence": confidence,
        "scores": scores,
        "model_label_scores": model_scores,
        "reasoning": "",
        "key_evidence": [],
    }
    history = list(state.get("attempt_history", [])) + [{"attempt": attempts, "predicted_accent": predicted, "confidence": confidence}]
    trace.append(step(AGENT, "ok", f"Attempt {attempts}: {predicted} (confidence {confidence:.0%})"))
    return {"acoustic": acoustic, "classification": classification, "attempts": attempts,
            "attempt_history": history, "warnings": warnings, "trace": trace}
