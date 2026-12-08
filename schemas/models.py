"""Pydantic schemas for every structured LLM output."""
from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator


def _to_unit_interval(v: Any) -> float:
    try:
        x = float(v)
    except (TypeError, ValueError):
        return 0.0
    if x > 1.0 and x <= 100.0:
        x = x / 100.0
    return max(0.0, min(1.0, x))


class LinguisticIndicator(BaseModel):
    category: Literal["vocabulary", "grammar", "regional_phrase", "discourse"] = "vocabulary"
    evidence: str
    associated_accents: list[str] = Field(default_factory=list)
    strength: Literal["weak", "moderate", "strong"] = "weak"

    @field_validator("category", "strength", mode="before")
    @classmethod
    def _lower(cls, v):
        return str(v).strip().lower().replace(" ", "_") if v is not None else v

    @field_validator("associated_accents", mode="before")
    @classmethod
    def _as_list(cls, v):
        if isinstance(v, str):
            return [v]
        return v or []


class LinguisticAnalysis(BaseModel):
    indicators: list[LinguisticIndicator] = Field(default_factory=list)
    summary: str = ""


class AccentScore(BaseModel):
    accent: str
    score: float

    @field_validator("score", mode="before")
    @classmethod
    def _score(cls, v):
        return _to_unit_interval(v)


class Classification(BaseModel):
    predicted_accent: str
    confidence: float = 0.0
    scores: list[AccentScore] = Field(default_factory=list)
    reasoning: str = ""
    key_evidence: list[str] = Field(default_factory=list)

    @field_validator("confidence", mode="before")
    @classmethod
    def _conf(cls, v):
        return _to_unit_interval(v)

    @field_validator("scores", mode="before")
    @classmethod
    def _scores(cls, v):
        if isinstance(v, dict):
            return [{"accent": k, "score": s} for k, s in v.items()]
        return v or []


class Alternative(BaseModel):
    accent: str
    confidence: float = 0.0
    rationale: str = ""

    @field_validator("confidence", mode="before")
    @classmethod
    def _conf(cls, v):
        return _to_unit_interval(v)


class Critique(BaseModel):
    verdict: Literal["accept", "revise"] = "revise"
    conflicting_evidence: list[str] = Field(default_factory=list)
    alternatives: list[Alternative] = Field(default_factory=list)
    adjusted_confidence: float = 0.0
    feedback_for_classifier: str = ""
    comments: str = ""

    @field_validator("verdict", mode="before")
    @classmethod
    def _verdict(cls, v):
        return str(v).strip().lower() if v is not None else v

    @field_validator("adjusted_confidence", mode="before")
    @classmethod
    def _conf(cls, v):
        return _to_unit_interval(v)


class Explanation(BaseModel):
    summary: str
    conclusion: str
    caveats: list[str] = Field(default_factory=list)


class FailureExplanation(BaseModel):
    explanation: str
    suggestions: list[str] = Field(default_factory=list)
