"""Agent 6: Reporting Agent - consolidate everything into a final explainable report."""
from __future__ import annotations

import json
from datetime import datetime, timezone

from ..errors import PipelineError
from ..prompts import EXPLAINER_SYSTEM
from ..report import render_markdown
from ..schemas import Explanation
from ..state import AccentState, step
from .context import Deps

AGENT = "reporting"


def _level(conf: float) -> str:
    return "High" if conf >= 0.75 else "Medium" if conf >= 0.5 else "Low"


def _reliability_level(confidence: float, validation_status: str) -> str:
    if confidence < 0.5 or validation_status != "validated":
        return "Uncertain"
    return _level(confidence)


def _metadata(state: AccentState, deps: Deps) -> dict:
    return {
        "url": state.get("url"),
        "title": state.get("media_title"),
        "language": state.get("language"),
        "language_probability": state.get("language_probability"),
        "audio_seconds": state.get("audio_seconds"),
        "media_duration": state.get("media_duration"),
        "word_count": len(state.get("transcript", "").split()),
        "attempts": state.get("attempts", 0),
        "attempt_history": state.get("attempt_history", []),
        "validation_status": state.get("validation_status", "not_run"),
        "validation_reason": state.get("validation_reason"),
        "llm_model": deps.settings.ollama_model,
        "whisper_model": deps.settings.whisper_model,
        "accent_model": "Local SpeechBrain ECAPA-TDNN",
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }


def _supporting_evidence(
    state: AccentState,
    predicted: str,
    reliability_level: str,
) -> list[dict]:
    ev: list[dict] = []
    for ind in state.get("linguistic", {}).get("indicators", []):
        if predicted in ind["associated_accents"] and ind.get("strength") in {"moderate", "strong"}:
            ev.append({
                "type": "linguistic",
                "detected_feature": ind.get("category", "language pattern").replace("_", " ").title(),
                "observed_value": ind["evidence"],
                "how_it_supports": (
                    f"The transcript analysis associated this phrase with {predicted} English; "
                    "it is a clue, not proof."
                ),
                "evidence_strength": ind["strength"].title(),
                "source": "Transcript analysis",
            })
    for h in state.get("lexicon_hits", []):
        if h["accent"] == predicted:
            ev.append({
                "type": "lexical",
                "detected_feature": "Lexicon marker",
                "observed_value": f"{h['note']} (found {h['count']} time(s))",
                "how_it_supports": (
                    f"The reference list links this transcript marker to {predicted} English; "
                    "it is a clue, not proof."
                ),
                "evidence_strength": "Rule-based match; not standalone proof",
                "source": "Transcript analysis",
            })
    classification = state.get("classification", {})
    scores = classification.get("scores", {})
    if scores:
        ranked_scores = sorted(scores.values(), reverse=True)
        score_gap = ranked_scores[0] - ranked_scores[1] if len(ranked_scores) > 1 else ranked_scores[0]
        ev.append({
            "type": "acoustic",
            "detected_feature": "ECAPA voice-embedding similarity",
            "observed_value": (
                f"{predicted} ranked highest ({classification['confidence']:.1%} model score); "
                f"lead over the next class: {score_gap:.1%}"
            ),
            "how_it_supports": (
                f"ECAPA produced an embedding-level similarity that ranked {predicted} English highest. "
                "It does not identify specific vowels, rhythm, or intonation."
            ),
            "evidence_strength": (
                "Meets score and separation checks"
                if reliability_level != "Uncertain"
                else "Uncertain; the model evidence is not decisive"
            ),
            "source": "ECAPA model output",
        })
    return ev


def _quality_limitations(state: AccentState, issues: list[str]) -> list[str]:
    notes: list[str] = []
    duration = state.get("audio_seconds")
    source_duration = state.get("media_duration")
    if duration is not None:
        if source_duration is not None and source_duration > duration + 1:
            notes.append(
                f"Only the first {duration:.1f} seconds of a {source_duration:.1f}-second recording were analyzed."
            )
        else:
            notes.append(f"{duration:.1f} seconds of audio were analyzed.")
        notes.append("Very short recordings may contain fewer accent cues; the score is not adjusted for duration.")
    else:
        notes.append("The analyzed audio duration was unavailable.")

    acoustic = state.get("acoustic", {})
    if not acoustic.get("available"):
        notes.append("Additional speech measurements were unavailable for this recording.")
        notes.append("Recording clarity was not separately rated, so the system cannot confirm whether audio quality affected the result.")
    else:
        notes.append("The audio could be analyzed, but recording clarity was not separately rated.")
    notes.append("Background noise was not directly measured, so its effect on this result is unknown.")
    if any(issue.startswith("Transcript is very short") for issue in issues):
        notes.append("The transcript was short, so there were fewer words available for linguistic evidence.")
    notes.append("Accent classes can overlap, and other accents may share speech patterns.")
    return notes


def _alternatives(scores: dict, predicted: str) -> list[dict]:
    ranked = sorted(
        ((name, float(score)) for name, score in scores.items() if name != predicted),
        key=lambda item: item[1],
        reverse=True,
    )
    return [
        {
            "accent": name,
            "confidence": score,
            "rank": rank,
            "rationale": f"The model gave this the next-highest score (alternative #{rank}).",
        }
        for rank, (name, score) in enumerate(ranked[:3], start=1)
    ]


def _conflicting_evidence(state: AccentState, predicted: str) -> list[str]:
    conflicts: list[str] = []
    for indicator in state.get("linguistic", {}).get("indicators", []):
        if indicator.get("strength") not in {"moderate", "strong"}:
            continue
        other_accents = [
            accent for accent in indicator.get("associated_accents", [])
            if accent != predicted
        ]
        if other_accents:
            labels = ", ".join(f"{accent} English" for accent in other_accents)
            conflicts.append(
                f"The transcript phrase \"{indicator['evidence']}\" was associated with {labels} "
                "by the linguistic analysis."
            )
    for hit in state.get("lexicon_hits", []):
        if hit.get("accent") != predicted:
            conflicts.append(
                f"The transcript also matched this marker for {hit['accent']} English: {hit['note']} "
                f"(found {hit['count']} time(s))."
            )
    return conflicts


def _evidence_basis(evidence: list[dict]) -> str:
    modalities = {item["type"] for item in evidence}
    linguistic = bool(modalities & {"linguistic", "lexical"})
    acoustic = "acoustic" in modalities
    if linguistic and acoustic:
        return "both acoustic and linguistic evidence"
    elif linguistic:
        return "linguistic evidence only"
    elif acoustic:
        return "acoustic evidence only"
    return "neither acoustic nor linguistic evidence"


def _fallback_explanation(
    state: AccentState,
    predicted: str,
    evidence_basis: str,
) -> dict:
    sentences = [
        f"The audio model's closest match is {predicted} English."
    ]

    supported_by_transcript = any(
        predicted in item.get("associated_accents", [])
        and item.get("strength") in {"moderate", "strong"}
        for item in state.get("linguistic", {}).get("indicators", [])
    ) or any(hit.get("accent") == predicted for hit in state.get("lexicon_hits", []))
    if supported_by_transcript:
        sentences.append("Some words or phrases in the transcript support this match.")
    else:
        sentences.append("The transcript did not contain clear regional words or grammar to support this match.")

    sentences.append(f"The prediction is supported by {evidence_basis}.")
    if state.get("validation_status") != "validated":
        sentences.append("The result is tentative because other accents scored similarly or the evidence was limited.")

    return {
        "summary": " ".join(sentences),
        "conclusion": " ".join(sentences),
        "caveats": [
            "The model score is a comparison between accent labels, not a guaranteed chance that the prediction is correct.",
            "Pitch, pace, and pauses vary from person to person and are not strong accent clues by themselves.",
        ],
    }


def run(state: AccentState, deps: Deps) -> dict:
    trace = [step(AGENT, "start", "Consolidating results from all agents")]
    warnings: list[str] = []
    meta = _metadata(state, deps)

    if state.get("error"):                                           # failure path (from the error handler)
        err = state["error"]
        report = {"status": "failed", "detected_accent": None, "confidence": None, "error": err,
                  "explanation": state.get("failure_explanation", {}), "warnings": list(state.get("warnings", [])), "metadata": meta}
        if state.get("classification"):
            report["partial_result"] = {"predicted_accent": state["classification"]["predicted_accent"], "confidence": state["classification"]["confidence"]}
        trace.append(step(AGENT, "warn", "Generated a failure report"))
        return {"report": report, "report_markdown": render_markdown(report), "trace": trace}

    cls, crit = state["classification"], state["critique"]
    predicted, confidence = cls["predicted_accent"], crit["refined_confidence"]
    reliability_level = _reliability_level(confidence, meta["validation_status"])
    evidence = _supporting_evidence(state, predicted, reliability_level)
    evidence_basis = _evidence_basis(evidence)
    alternatives = _alternatives(cls["scores"], predicted)
    quality_limitations = _quality_limitations(state, crit["issues"])
    conflicting_evidence = _conflicting_evidence(state, predicted)
    conflicting_evidence_summary = (
        " ".join(conflicting_evidence) if conflicting_evidence
        else "No reliable conflicting evidence found."
    )
    validation_reason = meta["validation_reason"]
    if reliability_level == "Uncertain" and meta["validation_status"] == "validated":
        validation_reason = "The model score is low, so the reliability level is marked Uncertain."
    confidence_explanation = (
        f"{validation_reason} "
        "The score is a relative model comparison, not a calibrated probability that the result is correct."
    )
    all_warnings = list(state.get("warnings", []))

    facts = {
        "detected_accent": f"{predicted} English",
        "confidence_score": f"{confidence:.0%}",
        "confidence_level": _level(confidence),
        "reliability_level": reliability_level,
        "confidence_explanation": confidence_explanation,
        "validation_status": meta["validation_status"],
        "validation_reason": meta["validation_reason"],
        "validation_issues": crit["issues"],
        "evidence_basis": evidence_basis,
        "acoustic_evidence": [item for item in evidence if item["type"] == "acoustic"],
        "linguistic_evidence": [item for item in evidence if item["type"] != "acoustic"],
        "alternative_accent_hypotheses": alternatives,
        "conflicting_evidence": conflicting_evidence_summary,
        "quality_and_limitations": quality_limitations,
    }
    try:
        generated = deps.llm.chat_json(
            EXPLAINER_SYSTEM,
            f"REPORT FACTS:\n{json.dumps(facts, ensure_ascii=False)}\n\nWrite the explanation.",
            Explanation,
        )
        explanation = {
            "summary": generated.summary.strip(),
            "conclusion": generated.conclusion.strip(),
            "caveats": generated.caveats,
        }
        trace.append(step(AGENT, "ok", "Explanation written by the local Llama"))
    except PipelineError as exc:
        warnings.append(
            f"The LLM explanation could not be generated ({exc.message}); a plain-language fallback was used."
        )
        explanation = _fallback_explanation(
            state, predicted, evidence_basis
        )
        trace.append(step(AGENT, "warn", "Used a plain-language fallback explanation"))

    report = {
        "status": "completed", "detected_accent": predicted, "confidence": confidence, "confidence_level": _level(confidence),
        "reliability_level": reliability_level,
        "confidence_explanation": confidence_explanation,
        "class_scores": cls["scores"], "supporting_evidence": evidence, "evidence_basis": evidence_basis,
        "acoustic_evidence": [item for item in evidence if item["type"] == "acoustic"],
        "linguistic_evidence": [item for item in evidence if item["type"] != "acoustic"],
        "model_label_scores": cls.get("model_label_scores", {}), "alternatives": alternatives,
        "conflicting_evidence": conflicting_evidence,
        "conflicting_evidence_summary": conflicting_evidence_summary,
        "audio_features": state.get("acoustic", {}),
        "quality_and_limitations": quality_limitations,
        "reviewer_verdict": crit["verdict"],
        "explanation": explanation, "warnings": all_warnings + warnings, "metadata": meta,
    }
    trace.append(step(AGENT, "ok", f"Final report ready: {predicted} ({confidence:.0%})"))
    return {"report": report, "report_markdown": render_markdown(report), "warnings": warnings, "trace": trace}
