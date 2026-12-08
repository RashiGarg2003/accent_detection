"""Agent 5: Critic / Validation Agent - review result, find conflicts, and report score-based validation."""
from __future__ import annotations

import json

from common.exceptions import PipelineError
from common.score_analysis import has_clear_lead, ranked_scores
from configuration.prompts import CRITIC_SYSTEM
from resources.accent_definitions import mask_accent_label_mentions
from schemas.context import Deps, truncate_text
from schemas.models import Critique
from workflow.state import AccentState, error_dict, step

AGENT = "critic_validation"


def run(state: AccentState, deps: Deps) -> dict:
    s = deps.settings
    cls = state["classification"]
    scores = cls["scores"]
    ranked = ranked_scores(scores)
    predicted = ranked[0][0] if ranked else cls["predicted_accent"]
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
        issues.append(f"The transcript is short ({words} words), so there are fewer words to assess.")
    if not indicators and not hits:
        issues.append("No distinctive transcript evidence was found.")
    clear_lead = has_clear_lead(scores)
    if not clear_lead:
        issues.append("The available scores do not clearly support one leading result.")

    refined = round(max(0.0, min(1.0, refined)), 3)
    validation_reasons: list[str] = []
    if not ranked:
        validation_reasons.append("No usable class scores were available.")
    elif not clear_lead:
        validation_reasons.append(
            "The available scores do not provide enough separation or concentration to support one reliable result."
        )
    validated = not validation_reasons
    status = "validated" if validated else "unvalidated"
    validation_reason = (
        "The leading score is distinctly separated from the other available scores."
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
        if name != predicted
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
        warnings.append("The available scores do not support a reliable single result; treat it as uncertain.")
        trace.append(step(AGENT, "warn", "The available scores do not support a reliable single result."))
    else:
        trace.append(step(AGENT, "ok", "The leading result is clearly separated in the available scores."))

    return {"critique": result, "validated": validated, "validation_status": status,
            "validation_reason": validation_reason, "warnings": warnings, "trace": trace}
