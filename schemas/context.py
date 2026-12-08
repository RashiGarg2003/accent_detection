"""Dependency container handed to every agent."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from configuration.settings import Settings
from storage.database import Database


@dataclass
class Deps:
    settings: Settings
    llm: Any  # LocalLlama (or a compatible object with chat_json / chat_text)
    db: Database


def truncate_text(text: str, max_chars: int) -> str:
    """Keep the head and tail of long transcripts so they fit the model context."""
    if len(text) <= max_chars:
        return text
    half = max_chars // 2
    return text[:half] + "\n[... middle of transcript omitted ...]\n" + text[-half:]
