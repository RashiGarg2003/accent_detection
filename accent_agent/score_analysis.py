"""Helpers for interpreting the classifier's available score distribution."""
from __future__ import annotations

from math import isfinite, sqrt
from statistics import median
from typing import Mapping


def ranked_scores(scores: Mapping[str, object]) -> list[tuple[str, float]]:
    ranked = []
    for label, raw_score in scores.items():
        try:
            score = float(raw_score)
        except (TypeError, ValueError):
            continue
        if isfinite(score):
            ranked.append((str(label), score))
    return sorted(ranked, key=lambda item: item[1], reverse=True)


def has_clear_lead(scores: Mapping[str, object]) -> bool:
    ranked = ranked_scores(scores)
    if len(ranked) < 3:
        return False

    gaps = [left[1] - right[1] for left, right in zip(ranked, ranked[1:])]
    total = sum(max(score, 0.0) for _, score in ranked)
    if total <= 0:
        return False

    # Compare both the leading gap and the leader's share with the available class count.
    concentrated_lead = ranked[0][1] / total > 1 / sqrt(len(ranked))
    return concentrated_lead and gaps[0] > median(gaps[1:])
