"""Agent 6: Reporting Agent - consolidate everything into a final explainable report."""
from __future__ import annotations

import json
import re
from datetime import datetime, timezone

from ..errors import PipelineError
from ..prompts import EXPLAINER_SYSTEM
from ..report import render_markdown
from ..score_analysis import has_clear_lead, ranked_scores
from ..schemas import Explanation
from ..state import AccentState, step
from .context import Deps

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


def _supporting_evidence(
    state: AccentState,
    candidate: str,
    reliability_level: str,
    clear_lead: bool,
) -> list[dict]:
    ev: list[dict] = []
    for ind in state.get("linguistic", {}).get("indicators", []):
        if candidate in ind["associated_accents"] and ind.get("strength") in {"moderate", "strong"}:
            ev.append({
                "type": "linguistic",
                "detected_feature": ind.get("category", "language pattern").replace("_", " ").title(),
                "observed_value": ind["evidence"],
                "how_it_supports": (
                    f"Transcript analysis associated this exact phrase with {candidate}. "
                    "It is a clue, not proof."
                ),
                "evidence_strength": ind["strength"].title(),
                "source": "Transcript analysis",
            })
    for h in state.get("lexicon_hits", []):
        if h["accent"] == candidate:
            ev.append({
                "type": "lexical",
                "detected_feature": "Lexicon marker",
                "observed_value": f"{h['note']} (found {h['count']} time(s))",
                "how_it_supports": (
                    f"The transcript marker was linked to {candidate} in the reference list. "
                    "It is a clue, not proof."
                ),
                "evidence_strength": "Rule-based match; not standalone proof",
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
                else f"{leading_label} has the clearest lead among the available labels."
            ),
            "evidence_strength": (
                "Clear lead within the available score distribution"
                if clear_lead
                else "Limited; the available scores do not clearly support one label"
            ),
            "source": "Audio classification results",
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
        notes.append("A short recording may contain fewer speech patterns to assess.")
    else:
        notes.append("The analyzed audio duration was unavailable.")

    acoustic = state.get("acoustic", {})
    if not acoustic.get("available"):
        notes.append("Additional speech measurements were unavailable for this recording.")
        notes.append("Recording clarity was not separately assessed, so its effect is unknown.")
    else:
        notes.append("The audio could be assessed, but recording clarity was not separately measured.")
    notes.append("Background noise was not measured, so its effect is unknown.")
    if any(issue.startswith("The transcript is short") for issue in issues):
        notes.append("The short transcript provides fewer words for linguistic analysis.")
    notes.append("Some labels can share speech patterns.")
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
        if indicator.get("strength") not in {"moderate", "strong"}:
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
    for hit in state.get("lexicon_hits", []):
        if hit.get("accent") != candidate:
            conflicts.append(
                f"The transcript also matched a marker linked to {hit['accent']}: {hit['note']} "
                f"(found {hit['count']} time(s))."
            )
    return conflicts


def _evidence_basis(evidence: list[dict]) -> str:
    modalities = {item["type"] for item in evidence}
    linguistic = bool(modalities & {"linguistic", "lexical"})
    acoustic = "acoustic" in modalities
    if linguistic and acoustic:
        return "audio classification and transcript evidence"
    elif linguistic:
        return "transcript evidence only"
    elif acoustic:
        return "audio classification evidence only"
    return "neither audio classification nor transcript evidence"


def _fallback_explanation(
    state: AccentState,
    candidate: str,
    evidence_basis: str,
    uncertain: bool,
) -> dict:
    sentences = []
    if uncertain:
        sentences.append(
            "The available results do not clearly distinguish one accent, so the result is marked Uncertain."
        )
    else:
        sentences.append(f"The strongest available match is {candidate}.")

    supported_by_transcript = any(
        candidate in item.get("associated_accents", [])
        and item.get("strength") in {"moderate", "strong"}
        for item in state.get("linguistic", {}).get("indicators", [])
    ) or any(hit.get("accent") == candidate for hit in state.get("lexicon_hits", []))
    if supported_by_transcript:
        sentences.append("The transcript contains a phrase that analysis linked to this possible match.")
    else:
        sentences.append("No distinctive transcript evidence was available to support a specific label.")

    sentences.append(f"The available information comes from {evidence_basis}.")

    return {
        "summary": " ".join(sentences),
        "conclusion": " ".join(sentences),
        "caveats": [
            "The displayed percentage is a relative score, not a guarantee that a label is correct.",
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
    quality_limitations = _quality_limitations(state, crit["issues"])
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
            explanation = _fallback_explanation(state, candidate, evidence_basis, uncertain)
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
            state, candidate, evidence_basis, uncertain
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
        "quality_and_limitations": quality_limitations,
        "reviewer_verdict": crit["verdict"],
        "explanation": explanation, "warnings": all_warnings + warnings, "metadata": meta,
    }
    trace.append(step(AGENT, "ok", f"Final report ready: {predicted} ({confidence:.0%})"))
    return {"report": report, "report_markdown": render_markdown(report), "warnings": warnings, "trace": trace}
