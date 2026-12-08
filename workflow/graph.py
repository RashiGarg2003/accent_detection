"""LangGraph workflow that mirrors the architecture diagram.

START -> video_processing -> speech_to_text -> linguistic_analysis -> accent_classification
      -> critic_validation -> reporting -> END
 any agent failure -> error_handler -> reporting -> END
"""
from __future__ import annotations

import logging
from typing import Callable

from langgraph.graph import END, START, StateGraph

from agents import (
    accent_classification_agent,
    critic_validation_agent,
    linguistic_analysis_agent,
    reporting_agent,
    speech_to_text_agent,
    video_processing_agent,
)
from common import error_handler
from common.exceptions import PipelineError
from schemas.context import Deps
from workflow.state import AccentState, error_dict, step

log = logging.getLogger(__name__)

N_VIDEO, N_SPEECH, N_LING = "video_processing", "speech_to_text", "linguistic_analysis"
N_CLASS, N_CRITIC, N_REPORT, N_ERROR = "accent_classification", "critic_validation", "reporting", "error_handler"


def _wrap(name: str, fn: Callable, deps: Deps) -> Callable[[AccentState], dict]:
    """Run an agent, convert unexpected exceptions into failure state, and persist trace events to SQLite."""

    def node(state: AccentState) -> dict:
        try:
            update = fn(state, deps) or {}
        except PipelineError as exc:
            update = {"error": error_dict(name, exc.code, exc.message), "trace": [step(name, "error", exc.message)]}
        except Exception as exc:  # noqa: BLE001
            log.exception("Unexpected error in %s", name)
            msg = f"{type(exc).__name__}: {exc}"
            update = {"error": error_dict(name, "UNEXPECTED_ERROR", msg), "trace": [step(name, "error", msg)]}
        for entry in update.get("trace", []):
            deps.db.log_event(state.get("run_id"), name, entry["status"], entry["message"], entry.get("data"))
        return update

    return node


def _on_error(next_node: str) -> Callable[[AccentState], str]:
    def route(state: AccentState) -> str:
        return N_ERROR if state.get("error") else next_node

    return route


def route_after_critic(state: AccentState) -> str:
    return N_ERROR if state.get("error") else N_REPORT


def build_graph(deps: Deps):
    g = StateGraph(AccentState)
    g.add_node(N_VIDEO, _wrap(N_VIDEO, video_processing_agent.run, deps))
    g.add_node(N_SPEECH, _wrap(N_SPEECH, speech_to_text_agent.run, deps))
    g.add_node(N_LING, _wrap(N_LING, linguistic_analysis_agent.run, deps))
    g.add_node(N_CLASS, _wrap(N_CLASS, accent_classification_agent.run, deps))
    g.add_node(N_CRITIC, _wrap(N_CRITIC, critic_validation_agent.run, deps))
    g.add_node(N_REPORT, _wrap(N_REPORT, reporting_agent.run, deps))
    g.add_node(N_ERROR, _wrap(N_ERROR, error_handler.run, deps))

    g.add_edge(START, N_VIDEO)
    for src, nxt in [(N_VIDEO, N_SPEECH), (N_SPEECH, N_LING), (N_LING, N_CLASS), (N_CLASS, N_CRITIC)]:
        g.add_conditional_edges(src, _on_error(nxt), {nxt: nxt, N_ERROR: N_ERROR})
    g.add_conditional_edges(N_CRITIC, route_after_critic, {N_REPORT: N_REPORT, N_ERROR: N_ERROR})
    g.add_edge(N_ERROR, N_REPORT)
    g.add_edge(N_REPORT, END)
    return g.compile()
