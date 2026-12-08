"""Agent 3: Linguistic Analysis Agent - vocabulary, grammar, regional phrases -> accent indicators."""
from __future__ import annotations

import json
import re

from common.exceptions import PipelineError
from configuration.prompts import CATEGORIES_TEXT, LINGUISTIC_SYSTEM
from resources.accent_definitions import mask_accent_label_mentions, normalize_accent
from resources.linguistic_lexicon import scan_lexicon
from schemas.context import Deps, truncate_text
from schemas.models import LinguisticAnalysis
from workflow.state import AccentState, error_dict, step

AGENT = "linguistic_analysis"


def _grounded(evidence: str, transcript: str) -> bool:
    """True if the quoted evidence really occurs in the transcript (anti-hallucination check)."""
    clean = lambda t: " ".join(re.sub(r"[^a-z0-9' ]+", " ", t.lower()).split())  # noqa: E731
    return bool(clean(evidence)) and clean(evidence) in clean(transcript)


def run(state: AccentState, deps: Deps) -> dict:
    trace = [step(AGENT, "start", "Scanning vocabulary, grammar and regional phrases")]
    transcript = state["transcript"]
    hits = scan_lexicon(transcript)                                            # rule-based tool
    trace.append(step(AGENT, "ok", f"Lexical marker scan: {len(hits)} marker(s) found"))

    hit_text = "\n".join(f"- {h['accent']}: {h['note']} (x{h['count']})" for h in hits) or "(none)"
    user = (
        f"Allowed accent labels: {CATEGORIES_TEXT}\n\n"
        f"TRANSCRIPT (explicit accent-label claims are masked and are not evidence):\n\"\"\"\n"
        f"{truncate_text(mask_accent_label_mentions(transcript), deps.settings.max_transcript_chars)}\n\"\"\"\n\n"
        f"RULE-BASED MARKER HITS (indicative only):\n{hit_text}\n\n"
        "Extract the linguistic indicators now."
    )
    try:
        analysis = deps.llm.chat_json(LINGUISTIC_SYSTEM, user, LinguisticAnalysis)   # local Llama
    except PipelineError as exc:
        trace.append(step(AGENT, "error", exc.message))
        return {"error": error_dict(AGENT, exc.code, exc.message), "trace": trace}

    kept, dropped = [], 0
    for ind in analysis.indicators:
        if not _grounded(ind.evidence, transcript):
            dropped += 1
            continue
        d = ind.model_dump()
        d["associated_accents"] = sorted({normalize_accent(a) for a in ind.associated_accents})
        kept.append(d)

    warnings = []
    if dropped:
        warnings.append(f"{dropped} linguistic indicator(s) from the LLM were discarded because the quoted evidence was not found in the transcript.")
    trace.append(step(AGENT, "ok", f"{len(kept)} grounded linguistic indicator(s) extracted"))
    return {
        "lexicon_hits": hits,
        "linguistic": {"indicators": kept, "summary": analysis.summary},
        "warnings": warnings,
        "trace": trace,
    }
