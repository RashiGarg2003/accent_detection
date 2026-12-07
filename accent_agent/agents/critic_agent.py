"""Agent 5: Critic / Validation Agent - review result, find conflicts, and report score-based validation."""
from __future__ import annotations

import json

from ..accents import mask_accent_label_mentions
from ..errors import PipelineError
from ..prompts import CRITIC_SYSTEM
from ..schemas import Critique
from ..state import AccentState, error_dict, step
from .context import Deps, truncate_text

AGENT = "critic_validation"
MIN_TOP_GAP = 0.15
MIN_ALTERNATIVE_SCORE = 0.05


def run(state: AccentState, deps: Deps) -> dict:
    s = deps.settings
    cls = state["classification"]
    predicted, scores = cls["predicted_accent"], cls["scores"]
    attempts = state.get("attempts", 1)
    trace = [step(AGENT, "start", f"Reviewing classification '{predicted}' (attempt {attempts})")]

    indicators = state.get("linguistic", {}).get("indicators", [])
    hits = state.get("lexicon_hits", [])
    user = (
        f"PREDICTION: {predicted} (confidence {cls['confidence']})\n"
        f"ALL SCORES: {json.dumps(scores)}\n"
        "Review the evidence, not the classifier's narrative or confidence alone.\n\n"
        f"TRANSCRIPT EXCERPT (explicit accent-label claims are masked):\n\"\"\"\n"
        f"{truncate_text(mask_accent_label_mentions(state['transcript']), 3000)}\n\"\"\"\n\n"
        f"LINGUISTIC INDICATORS: {json.dumps(indicators)}\n"
        f"RULE-BASED MARKER HITS: {json.dumps(hits)}\n"
        f"ACOUSTIC MEASUREMENTS: {json.dumps(state.get('acoustic', {}))}\n\n"
        "Review the prediction now."
    )
    try:
        critique = deps.llm.chat_json(CRITIC_SYSTEM, user, Critique)
    except PipelineError as exc:
        trace.append(step(AGENT, "error", exc.message))
        return {"error": error_dict(AGENT, exc.code, exc.message), "trace": trace}

    # ---- deterministic cross-checks (identify conflicting evidence) -------------------------------
    issues: list[str] = []
    conflicts = list(critique.conflicting_evidence)
    # Keep confidence tied to the local model distribution; heuristic penalties
    # and LLM-generated confidence estimates are not calibrated.
    refined = float(cls["confidence"])

    words = len(state["transcript"].split())
    if words < s.min_transcript_words:
        issues.append(f"Transcript is very short ({words} words).")
    if not indicators and not hits:
        issues.append("No accent-specific linguistic evidence; broad acoustic measures alone are weak cues.")
    if not state.get("acoustic", {}).get("available"):
        issues.append("Acoustic features were unavailable.")

    ranked = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
    gap = ranked[0][1] - (ranked[1][1] if len(ranked) > 1 else 0)
    ambiguous = gap < MIN_TOP_GAP
    if ambiguous:
        issues.append(f"Top two accents are very close (gap {gap:.2f}).")

    refined = round(max(0.0, min(1.0, refined)), 3)
    validation_reasons: list[str] = []
    if refined < s.confidence_threshold:
        validation_reasons.append(
            f"The model score ({refined:.0%}) is below the {s.confidence_threshold:.0%} validation threshold."
        )
    if ambiguous:
        validation_reasons.append("The two highest accent scores are too close to distinguish confidently.")
    validated = not validation_reasons
    status = "validated" if validated else "unvalidated"
    validation_reason = (
        "The model score and separation from the next accent met the validation thresholds."
        if validated else " ".join(validation_reasons)
    )

    # ---- alternative hypotheses -------------------------------------------------------------------
    alternatives = [
        {
            "accent": name,
            "confidence": score,
            "rationale": f"The local model assigned this category a {score:.1%} score.",
        }
        for name, score in ranked
        if name != predicted and score >= MIN_ALTERNATIVE_SCORE
    ][:3]

    feedback = " ".join(x for x in [critique.feedback_for_classifier, *issues] if x).strip()
    result = {
        "verdict": critique.verdict,
        "refined_confidence": refined,
        "conflicting_evidence": conflicts,
        "alternatives": alternatives,
        "issues": issues,
        "validation_reason": validation_reason,
        "comments": critique.comments,
        "feedback_for_classifier": feedback,
    }
    warnings: list[str] = []
    if not validated:
        warnings.append("The local model prediction did not meet validation criteria; treat it as tentative.")
        trace.append(step(AGENT, "warn", f"Keeping the model prediction as tentative (model score {refined:.0%})"))
    else:
        trace.append(step(AGENT, "ok", f"Validated: {predicted} with model score {refined:.0%}"))

    return {"critique": result, "validated": validated, "validation_status": status,
            "validation_reason": validation_reason, "warnings": warnings, "trace": trace}
