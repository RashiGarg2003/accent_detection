"""Shared LangGraph state passed between all agents."""
from __future__ import annotations

import operator
import time
from typing import Annotated, Any, TypedDict


class AccentState(TypedDict, total=False):
    # inputs / bookkeeping
    run_id: int
    url: str
    workdir: str
    local_media_path: str
    local_media_title: str
    upload_error: str
    # Agent 1
    media_kind: str
    media_title: str
    media_duration: float | None
    audio_path: str
    audio_seconds: float
    # Agent 2
    transcript: str
    segments: list[dict]
    language: str
    language_probability: float
    # Agent 3
    lexicon_hits: list[dict]
    linguistic: dict
    # Agent 4
    acoustic: dict
    classification: dict
    attempts: int
    attempt_history: list[dict]
    # Agent 5
    critique: dict
    validated: bool
    validation_status: str
    validation_reason: str
    # failure handling
    error: dict | None
    failure_explanation: dict
    # Agent 6
    report: dict
    report_markdown: str
    # accumulators (reducers append)
    warnings: Annotated[list[str], operator.add]
    trace: Annotated[list[dict], operator.add]


def step(agent: str, status: str, message: str, **data: Any) -> dict:
    """Create one trace entry (status: start | ok | warn | retry | error)."""
    return {"ts": time.strftime("%H:%M:%S"), "agent": agent, "status": status, "message": message, "data": data or None}


def error_dict(agent: str, code: str, message: str) -> dict:
    return {"agent": agent, "code": code, "message": message}
