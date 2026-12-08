"""Agent 6: Reporting Agent - consolidate everything into a final explainable report."""
from __future__ import annotations

import json
import re
from datetime import datetime, timezone

from common.exceptions import PipelineError
from common.score_analysis import has_clear_lead, ranked_scores
from configuration.prompts import EXPLAINER_SYSTEM
from reporting.report_builder import render_markdown
from schemas.context import Deps
from schemas.models import Explanation
from workflow.state import AccentState, step

AGENT = "reporting"


def _reliability_level(validation_status: str, clear_lead: bool) -> str:
    return "Supported" if validation_status == "validated" and clear_lead else "Uncertain"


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


def _format_duration(seconds: float | None) -> str:
    if seconds is None:
        return "Not measured"
    if seconds >= 3600:
        hours, remainder = divmod(int(seconds), 3600)
        minutes, whole_seconds = divmod(remainder, 60)
        return f"{hours} hr {minutes} min {whole_seconds} sec"
    if seconds >= 60:
        minutes, remainder = divmod(int(seconds), 60)
        return f"{minutes} min {remainder} sec"
    return f"{seconds:.1f} sec"


def _measured_text(value: object) -> str:
    return str(value) if value is not None and str(value).strip() else "Not measured"


def _audio_details(state: AccentState, deps: Deps) -> list[dict]:
    features = state.get("acoustic", {}) or {}
    analyzed_duration = state.get("audio_seconds", features.get("duration_s"))
    total_duration = state.get("media_duration")
    if total_duration is None and analyzed_duration is not None:
        if analyzed_duration < deps.settings.max_audio_seconds:
            total_duration = analyzed_duration

    language = state.get("language")
    if language == "en":
        language = "English"
    language_value = str(language).title() if language else "Not measured"
    language_probability = state.get("language_probability")
    if language_probability is not None:
        language_value += f" (language detection {language_probability:.0%})"

    usable_duration = features.get("usable_speech_duration_s")
    if usable_duration is None:
        usable_value = "Not measured"
    else:
        usable_value = _format_duration(float(usable_duration))
        source = features.get("usable_speech_duration_source")
        if source:
            usable_value += f" (estimated from {str(source).replace('_', ' ')})"

    silence_ratio = features.get("pause_ratio")
    silence_value = (
        f"{float(silence_ratio):.0%} estimated low-energy / silence"
        if silence_ratio is not None
        else "Not measured"
    )
    segments = state.get("segments", [])
    speaker_count = state.get("speaker_count")
    if speaker_count is None:
        speaker_ids = {
            segment.get("speaker_id", segment.get("speaker"))
            for segment in segments
            if segment.get("speaker_id", segment.get("speaker")) is not None
        }
        speaker_count = len(speaker_ids) if speaker_ids else None

    return [
        {
            "label": "Total duration",
            "value": _format_duration(total_duration),
            "detail": "The original source length was unavailable." if total_duration is None else "",
        },
        {
            "label": "Analyzed duration",
            "value": _format_duration(analyzed_duration),
            "detail": "This is the portion of audio that was processed.",
        },
        {
            "label": "Usable speech duration",
            "value": usable_value,
            "detail": "Estimated from speech timings; brief gaps may remain in this estimate.",
        },
        {
            "label": "Language detected",
            "value": language_value,
            "detail": "Language detection does not measure whether each transcript word is correct.",
        },
        {"label": "Recording clarity", "value": _measured_text(state.get("audio_clarity"))},
        {"label": "Background noise", "value": _measured_text(state.get("background_noise"))},
        {
            "label": "Silence / low-energy audio",
            "value": silence_value,
            "detail": "Quiet speech may be counted as low-energy audio.",
        },
        {
            "label": "Number of speakers",
            "value": str(speaker_count) if speaker_count is not None else "Not measured",
            "detail": "No speaker-separation data were available." if speaker_count is None else "",
        },
        {
            "label": "Transcription quality",
            "value": _measured_text(state.get("transcription_quality")),
            "detail": "No verified transcript was available for an accuracy check.",
        },
    ]


def _supporting_evidence(
    state: AccentState,
    candidate: str,
    reliability_level: str,
    clear_lead: bool,
) -> list[dict]:
    ev: list[dict] = []
    for ind in state.get("linguistic", {}).get("indicators", []):
        if candidate in ind["associated_accents"] and ind.get("strength") == "strong":
            ev.append({
                "type": "linguistic",
                "detected_feature": ind.get("category", "language pattern").replace("_", " ").title(),
                "observed_value": ind["evidence"],
                "how_it_supports": (
                    f"Transcript analysis identified this specific pattern as a clue for {candidate}. "
                    "It supports the result, but a transcript cannot confirm pronunciation on its own."
                ),
                "evidence_strength": "Strong transcript clue",
                "source": "Transcript analysis",
            })
    classification = state.get("classification", {})
    ranked = ranked_scores(classification.get("scores", {}))
    if ranked:
        leading_label, leading_score = ranked[0]
        second_label, second_score = ranked[1] if len(ranked) > 1 else (None, None)
        observed = (
            f"{leading_label} has the highest available score ({leading_score:.1%})."
            if second_label is None
            else (
                f"{leading_label} scored {leading_score:.1%}; {second_label} scored "
                f"{second_score:.1%}; the difference is {leading_score - second_score:.1%}."
            )
        )
        ev.append({
            "type": "acoustic",
            "detected_feature": "Audio classification result",
            "observed_value": observed,
            "how_it_supports": (
                f"The highest available score points to {leading_label} as a possible match."
                if reliability_level == "Uncertain"
                else (
                    f"{leading_label} has the clearest lead among the available labels. "
                    "This is the audio-based evidence for the result."
                )
            ),
            "evidence_strength": (
                "Clear lead within the available score distribution"
                if clear_lead
                else "Limited; the available scores do not clearly support one label"
            ),
            "source": "Audio classification results",
        })
    return ev


def _quality_limitations(
    state: AccentState,
    audio_details: list[dict],
    issues: list[str],
    max_audio_seconds: int,
) -> list[str]:
    notes: list[str] = []
    duration = state.get("audio_seconds")
    source_duration = state.get("media_duration")
    if duration is not None and source_duration is not None and source_duration > duration:
        notes.append(
            f"Only the analyzed portion ({_format_duration(duration)}) of the "
            f"{_format_duration(source_duration)} source was used. Speech after that point did not contribute."
        )
    elif duration is not None and source_duration is None and duration >= max_audio_seconds:
        notes.append(
            "The source duration was not measured, so it is unclear whether audio beyond the analyzed portion was omitted."
        )

    details = {item["label"]: item["value"] for item in audio_details}
    if details.get("Recording clarity") == "Not measured" or details.get("Background noise") == "Not measured":
        notes.append(
            "Recording clarity and background noise were not measured. Poor clarity or noise can hide voice details "
            "and words, so their effect on reliability is unknown."
        )
    if details.get("Transcription quality") == "Not measured":
        notes.append(
            "Transcript accuracy was not independently checked. Recognition mistakes could affect the linguistic evidence."
        )
    if any(issue.startswith("The transcript is short") for issue in issues):
        notes.append("The transcript is short, leaving fewer words to assess for language patterns.")
    return notes


def _alternatives(scores: dict, candidate: str, uncertain: bool) -> list[dict]:
    ranked = [
        (name, score) for name, score in ranked_scores(scores)
        if uncertain or name != candidate
    ]
    return [
        {
            "accent": name,
            "confidence": score,
            "rank": rank,
            "rationale": (
                f"This ranks #{rank} among available labels; the scores do not establish a reliable result."
                if uncertain
                else f"This ranks #{rank + 1} among available labels by score."
            ),
        }
        for rank, (name, score) in enumerate(ranked[:3], start=1)
    ]


def _conflicting_evidence(state: AccentState, candidate: str) -> list[str]:
    conflicts: list[str] = []
    for indicator in state.get("linguistic", {}).get("indicators", []):
        if indicator.get("strength") != "strong":
            continue
        other_accents = [
            accent for accent in indicator.get("associated_accents", [])
            if accent != candidate
        ]
        if other_accents:
            labels = ", ".join(other_accents)
            conflicts.append(
                f"Transcript analysis linked the phrase \"{indicator['evidence']}\" with {labels}."
            )
    return conflicts


def _evidence_basis(evidence: list[dict]) -> str:
    modalities = {item["type"] for item in evidence}
    linguistic = "linguistic" in modalities
    acoustic = "acoustic" in modalities
    if linguistic and acoustic:
        return "audio classification and transcript evidence"
    elif linguistic:
        return "transcript evidence only"
    elif acoustic:
        return "audio classification evidence only"
    return "neither audio classification nor transcript evidence"


def _fallback_explanation(
    candidate: str,
    evidence_basis: str,
    uncertain: bool,
    evidence: list[dict],
    audio_details: list[dict],
) -> dict:
    if uncertain:
        sentences = ["The result is Uncertain because the available scores do not clearly distinguish one label."]
    else:
        sentences = [f"The strongest available match is {candidate}."]

    audio_item = next((item for item in evidence if item["type"] == "acoustic"), None)
    if audio_item:
        if uncertain:
            sentences.append(
                "The audio scores do not clearly support one label, so no single accent is confirmed."
            )
        else:
            sentences.append(
                f"Audio evidence: {audio_item['observed_value']} {audio_item['how_it_supports']}"
            )
    transcript_items = [item for item in evidence if item["type"] == "linguistic"]
    if transcript_items:
        for item in transcript_items:
            if uncertain:
                sentences.append(
                    f"The transcript includes “{item['observed_value']}”, which was flagged as a possible "
                    "regional pattern but does not confirm one accent."
                )
            else:
                sentences.append(
                    f"The transcript includes “{item['observed_value']}”. "
                    f"{item['how_it_supports']}"
                )
    else:
        sentences.append("No distinctive transcript pattern was strong enough to include as evidence.")

    details = {item["label"]: item["value"] for item in audio_details}
    duration = details.get("Analyzed duration", "Not measured")
    speech_duration = details.get("Usable speech duration", "Not measured")
    if speech_duration == "Not measured":
        sentences.append(f"{duration} of audio was analyzed; usable speech duration was not measured.")
    else:
        sentences.append(
            f"{duration} of audio was analyzed, with {speech_duration} of usable speech estimated."
        )
    unmeasured = [
        label for label in ("Recording clarity", "Background noise", "Transcription quality")
        if details.get(label) == "Not measured"
    ]
    if unmeasured:
        sentences.append(
            f"{', '.join(unmeasured)} were not measured, so their effect on reliability is unknown."
        )
    sentences.append(f"The evidence comes from {evidence_basis}.")

    summary = " ".join(sentences)
    return {
        "summary": summary,
        "conclusion": summary,
        "caveats": [
            f"The available information comes from {evidence_basis}.",
        ],
    }


def _mentions_score_label(text: str, scores: dict) -> bool:
    normalized_text = text.casefold()
    for label, _ in ranked_scores(scores):
        words = re.findall(r"\w+", label.casefold())
        if not words:
            continue
        pattern = r"(?<!\w)" + r"\W+".join(re.escape(word) for word in words) + r"(?!\w)"
        if re.search(pattern, normalized_text):
            return True
    return False


def _mentions_implementation_details(text: str, metadata: dict) -> bool:
    technical_terms = ("model", "embedding", "logit", "architecture", "classifier", "implementation")
    normalized_text = text.casefold()
    if any(re.search(rf"\b{term}\w*\b", normalized_text) for term in technical_terms):
        return True
    implementation_name = metadata.get("accent_model")
    return bool(implementation_name and str(implementation_name).casefold() in normalized_text)


def run(state: AccentState, deps: Deps) -> dict:
    trace = [step(AGENT, "start", "Consolidating results from all agents")]
    warnings: list[str] = []
    meta = _metadata(state, deps)

    if state.get("error"):                                           # failure path (from the error handler)
        err = state["error"]
        report = {"status": "failed", "detected_accent": None, "confidence": None, "error": err,
                  "explanation": state.get("failure_explanation", {}), "warnings": list(state.get("warnings", [])), "metadata": meta}
        if state.get("classification"):
            report["partial_result"] = {
                "predicted_accent": "Uncertain",
                "confidence": state["classification"]["confidence"],
            }
        trace.append(step(AGENT, "warn", "Generated a failure report"))
        return {"report": report, "report_markdown": render_markdown(report), "trace": trace}

    cls, crit = state["classification"], state["critique"]
    ranked = ranked_scores(cls.get("scores", {}))
    candidate = ranked[0][0] if ranked else ""
    confidence = ranked[0][1] if ranked else float(crit["refined_confidence"])
    clear_lead = has_clear_lead(cls.get("scores", {}))
    reliability_level = _reliability_level(meta["validation_status"], clear_lead)
    uncertain = reliability_level == "Uncertain"
    predicted = "Uncertain" if uncertain else candidate
    evidence = _supporting_evidence(state, candidate, reliability_level, clear_lead)
    evidence_basis = _evidence_basis(evidence)
    alternatives = _alternatives(cls.get("scores", {}), candidate, uncertain)
    audio_details = _audio_details(state, deps)
    quality_limitations = _quality_limitations(
        state, audio_details, crit["issues"], deps.settings.max_audio_seconds
    )
    conflicting_evidence = _conflicting_evidence(state, candidate)
    conflicting_evidence_summary = (
        " ".join(conflicting_evidence) if conflicting_evidence
        else "No reliable conflicting evidence found."
    )
    validation_reason = meta["validation_reason"]
    score_explanation = (
        "The percentage is a relative score for the leading available label, not a guarantee of correctness."
        if ranked
        else "No usable class scores were available, so a reliable label could not be established."
    )
    confidence_explanation = (
        f"{validation_reason} {score_explanation}"
    )
    all_warnings = list(state.get("warnings", []))

    facts = {
        "detected_accent": predicted,
        "confidence_score": f"{confidence:.0%}",
        "confidence_level": reliability_level,
        "reliability_level": reliability_level,
        "confidence_explanation": confidence_explanation,
        "validation_status": meta["validation_status"],
        "validation_reason": validation_reason,
        "validation_issues": crit["issues"],
        "evidence_basis": evidence_basis,
        "acoustic_evidence": [item for item in evidence if item["type"] == "acoustic"],
        "linguistic_evidence": [item for item in evidence if item["type"] != "acoustic"],
        "alternative_accent_hypotheses": alternatives,
        "conflicting_evidence": conflicting_evidence_summary,
        "audio_details": audio_details,
        "quality_and_limitations": quality_limitations,
    }
    try:
        generated = deps.llm.chat_json(
            EXPLAINER_SYSTEM,
            f"REPORT FACTS:\n{json.dumps(facts, ensure_ascii=False)}\n\nWrite the explanation.",
            Explanation,
        )
        summary = generated.summary.strip()
        conclusion = generated.conclusion.strip()
        generated_text = f"{summary} {conclusion}"
        if (
            _mentions_implementation_details(generated_text, meta)
            or uncertain and _mentions_score_label(generated_text, cls.get("scores", {}))
        ):
            explanation = _fallback_explanation(
                candidate, evidence_basis, uncertain, evidence, audio_details
            )
        else:
            uncertainty_prefix = "The result is marked Uncertain. "
            explanation = {
                "summary": (
                    summary if not uncertain or "uncertain" in summary.casefold()
                    else uncertainty_prefix + summary
                ),
                "conclusion": (
                    conclusion if not uncertain or "uncertain" in conclusion.casefold()
                    else uncertainty_prefix + conclusion
                ),
                "caveats": generated.caveats,
            }
        trace.append(step(AGENT, "ok", "Explanation written by the local Llama"))
    except PipelineError as exc:
        warnings.append(
            f"The LLM explanation could not be generated ({exc.message}); a plain-language fallback was used."
        )
        explanation = _fallback_explanation(
            candidate, evidence_basis, uncertain, evidence, audio_details
        )
        trace.append(step(AGENT, "warn", "Used a plain-language fallback explanation"))

    report = {
        "status": "completed", "detected_accent": predicted, "confidence": confidence, "confidence_level": reliability_level,
        "reliability_level": reliability_level,
        "confidence_explanation": confidence_explanation,
        "class_scores": cls["scores"], "supporting_evidence": evidence, "evidence_basis": evidence_basis,
        "acoustic_evidence": [item for item in evidence if item["type"] == "acoustic"],
        "linguistic_evidence": [item for item in evidence if item["type"] != "acoustic"],
        "model_label_scores": cls.get("model_label_scores", {}), "alternatives": alternatives,
        "conflicting_evidence": conflicting_evidence,
        "conflicting_evidence_summary": conflicting_evidence_summary,
        "audio_features": state.get("acoustic", {}),
        "audio_details": audio_details,
        "quality_and_limitations": quality_limitations,
        "reviewer_verdict": crit["verdict"],
        "explanation": explanation, "warnings": all_warnings + warnings, "metadata": meta,
    }
    trace.append(step(AGENT, "ok", f"Final report ready: {predicted} ({confidence:.0%})"))
    return {"report": report, "report_markdown": render_markdown(report), "warnings": warnings, "trace": trace}
