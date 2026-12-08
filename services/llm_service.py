"""Thin wrapper around the LOCAL Ollama server (your downloaded Llama model).

No cloud LLM API is ever contacted: the client talks to OLLAMA_HOST only
(default http://127.0.0.1:11434).
"""
from __future__ import annotations

import json
import logging
import re
from typing import TypeVar

import httpx
import ollama
from pydantic import BaseModel, ValidationError

from common.exceptions import LLMError
from configuration.settings import Settings, get_settings

log = logging.getLogger(__name__)
T = TypeVar("T", bound=BaseModel)


def _extract_json(text: str) -> dict:
    text = text.strip()
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.IGNORECASE)
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end == -1 or end < start:
        raise json.JSONDecodeError("no JSON object found", text, 0)
    return json.loads(text[start : end + 1])


class LocalLlama:
    def __init__(self, settings: Settings | None = None, client: ollama.Client | None = None):
        self.settings = settings or get_settings()
        self.client = client or ollama.Client(host=self.settings.ollama_host, timeout=self.settings.ollama_timeout)

    # ------------------------------------------------------------------ health
    def ping(self) -> tuple[bool, str, list[str]]:
        try:
            response = self.client.list()
        except Exception as exc:  # noqa: BLE001
            return False, f"Cannot reach Ollama at {self.settings.ollama_host}: {exc}", []
        names: list[str] = []
        for m in response["models"]:
            name = getattr(m, "model", None) or (m.get("model") if isinstance(m, dict) else None) or (m.get("name") if isinstance(m, dict) else None)
            if name:
                names.append(name)
        return True, "", names

    def has_model(self, names: list[str]) -> bool:
        wanted = self.settings.ollama_model
        if wanted in names or f"{wanted}:latest" in names:
            return True
        if ":" not in wanted:
            return any(n.split(":")[0] == wanted for n in names)
        return False

    # -------------------------------------------------------------------- chat
    def _chat(self, messages: list[dict], fmt, temperature: float | None) -> str:
        options = {
            "temperature": self.settings.ollama_temperature if temperature is None else temperature,
            "num_ctx": self.settings.ollama_num_ctx,
        }
        try:
            response = self.client.chat(model=self.settings.ollama_model, messages=messages, format=fmt, options=options)
        except ollama.ResponseError as exc:
            if exc.status_code == 404:
                raise LLMError(
                    f"Model '{self.settings.ollama_model}' was not found in Ollama. Run `ollama list` and set OLLAMA_MODEL in .env to a model you have."
                )
            raise
        except (ConnectionError, httpx.HTTPError) as exc:
            raise LLMError(f"Cannot reach the local Ollama server at {self.settings.ollama_host}. Is Ollama running? ({exc})")
        return response["message"]["content"] or ""

    def chat_text(self, system: str, user: str, temperature: float | None = None) -> str:
        messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        return self._chat(messages, None, temperature).strip()

    def chat_json(self, system: str, user: str, model_cls: type[T], temperature: float | None = None) -> T:
        """Ask the local Llama for JSON that validates against `model_cls`; repair-retry on failure."""
        schema = model_cls.model_json_schema()
        sys_msg = f"{system}\n\nReply with ONE JSON object only (no prose, no markdown) matching this JSON schema:\n{json.dumps(schema)}"
        messages = [{"role": "system", "content": sys_msg}, {"role": "user", "content": user}]
        fmt: object = schema
        last_error = "unknown"
        for attempt in range(self.settings.llm_max_retries + 1):
            try:
                raw = self._chat(messages, fmt, temperature)
            except ollama.ResponseError as exc:
                if fmt != "json":  # older Ollama servers: schema formats unsupported -> plain JSON mode
                    log.warning("Structured schema rejected (%s); falling back to format='json'", exc)
                    fmt = "json"
                    continue
                raise LLMError(f"Ollama error: {exc}")
            try:
                return model_cls.model_validate(_extract_json(raw))
            except (json.JSONDecodeError, ValidationError) as exc:
                last_error = str(exc)[:400]
                log.warning("LLM output invalid (attempt %d): %s", attempt + 1, last_error)
                messages.append({"role": "assistant", "content": raw})
                messages.append({
                    "role": "user",
                    "content": f"That reply was invalid: {last_error}\nReply again with ONLY a valid JSON object matching the schema.",
                })
        raise LLMError(f"The local model did not return valid JSON after {self.settings.llm_max_retries + 1} attempts: {last_error}", code="LLM_BAD_OUTPUT")
