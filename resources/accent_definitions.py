"""Accent categories and name normalisation."""
from __future__ import annotations

import re

ACCENT_CATEGORIES = [
    "American",
    "British",
    "Scottish",
    "Irish",
    "Australian",
    "Canadian",
    "Indian",
    "South African",
    "African",
    "Welsh",
    "Malaysian",
    "New Zealand",
    "South Atlantic",
    "Bermudan",
    "Philippine",
    "Hong Kong",
    "Singaporean",
    "Other",
]

_ALIASES = {
    "us": "American", "usa": "American", "united states": "American",
    "general american": "American", "north american": "American", "american english": "American",
    "uk": "British", "english": "British", "rp": "British", "received pronunciation": "British",
    "southern british": "British", "british english": "British", "england": "British",
    "cockney": "British", "northern english": "British", "welsh": "British",
    "scots": "Scottish", "scotland": "Scottish",
    "ireland": "Irish", "hiberno-english": "Irish",
    "aussie": "Australian", "australia": "Australian", "new zealand": "Australian",
    "canada": "Canadian",
    "malaysia": "Malaysian",
    "newzealand": "New Zealand",
    "bermuda": "Bermudan",
    "philippines": "Philippine",
    "hongkong": "Hong Kong",
    "singapore": "Singaporean",
    "indian english": "Indian", "south asian": "Indian", "india": "Indian",
    "south africa": "South African", "south african english": "South African",
    "non-native": "Other", "other / non-native english": "Other", "unknown": "Other",
}

_ACCENT_LABELS = "|".join(
    re.escape(label)
    for label in sorted(
        (label for label in ACCENT_CATEGORIES if label != "Other"),
        key=len,
        reverse=True,
    )
)
_ACCENT_LABEL_MENTION = re.compile(
    rf"\b(?:{_ACCENT_LABELS})(?:\s+English)?\s+accent\b"
    rf"|\baccent\s+(?:is|from|sounds?\s+like)\s+(?:{_ACCENT_LABELS})\b",
    re.IGNORECASE,
)


def mask_accent_label_mentions(text: str) -> str:
    """Prevent explicit accent-label claims in a transcript from acting as classification evidence."""
    return _ACCENT_LABEL_MENTION.sub("[accent label omitted]", text)


def normalize_accent(name: str | None) -> str:
    """Map any accent label the LLM produces onto one of ACCENT_CATEGORIES."""
    if not name:
        return "Other"
    key = str(name).strip().lower()
    for cat in ACCENT_CATEGORIES:
        if key == cat.lower():
            return cat
    if key in _ALIASES:
        return _ALIASES[key]
    for cat in ACCENT_CATEGORIES:
        if cat.lower() in key and cat != "Other":
            return cat
    return "Other"
