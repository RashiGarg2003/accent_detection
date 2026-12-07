"""Tests LocalLlama against a tiny fake Ollama HTTP server (real ollama client, real HTTP)."""
import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from accent_agent.config import get_settings
from accent_agent.errors import LLMError
from accent_agent.llm import LocalLlama
from accent_agent.schemas import Critique


def make_server(replies, models=("llama3.1:8b",)):
    calls = []

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _send(self, obj, code=200):
            body = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            self._send({"models": [{"model": m, "name": m, "size": 1} for m in models]})

        def do_POST(self):
            payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            calls.append(payload)
            content = replies.pop(0)
            self._send({"model": payload["model"], "created_at": "2024-01-01T00:00:00Z",
                        "message": {"role": "assistant", "content": content}, "done": True})

    srv = HTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, calls


@pytest.fixture()
def llm_env(monkeypatch):
    def factory(replies, models=("llama3.1:8b",)):
        srv, calls = make_server(replies, models)
        monkeypatch.setenv("OLLAMA_HOST", f"http://127.0.0.1:{srv.server_port}")
        monkeypatch.setenv("OLLAMA_MODEL", "llama3.1:8b")
        return LocalLlama(get_settings()), calls, srv
    return factory


def test_valid_json_and_percent_normalisation(llm_env):
    llm, calls, srv = llm_env(['```json\n{"verdict":"ACCEPT","adjusted_confidence":85}\n```'])
    out = llm.chat_json("sys", "user", Critique)
    assert out.verdict == "accept" and out.adjusted_confidence == 0.85
    assert calls[0]["model"] == "llama3.1:8b" and isinstance(calls[0]["format"], dict)
    srv.shutdown()


def test_repair_retry_on_bad_json(llm_env):
    llm, calls, srv = llm_env(["this is not json", '{"verdict":"revise","adjusted_confidence":0.4}'])
    out = llm.chat_json("sys", "user", Critique)
    assert out.verdict == "revise" and len(calls) == 2
    assert "invalid" in calls[1]["messages"][-1]["content"]
    srv.shutdown()


def test_gives_up_after_retries(llm_env):
    llm, _, srv = llm_env(["x", "y", "z"])
    with pytest.raises(LLMError) as e:
        llm.chat_json("sys", "user", Critique)
    assert e.value.code == "LLM_BAD_OUTPUT"
    srv.shutdown()


def test_ping_and_has_model(llm_env):
    llm, _, srv = llm_env([], models=("llama3.1:8b", "mistral:latest"))
    ok, _, names = llm.ping()
    assert ok and llm.has_model(names)
    llm.settings = type(llm.settings)(**{**llm.settings.__dict__, "ollama_model": "nope"})
    assert not llm.has_model(names)
    srv.shutdown()


def test_server_down(monkeypatch):
    monkeypatch.setenv("OLLAMA_HOST", "http://127.0.0.1:9")
    llm = LocalLlama(get_settings())
    assert llm.ping()[0] is False
    with pytest.raises(LLMError) as e:
        llm.chat_text("s", "u")
    assert e.value.code == "LLM_UNAVAILABLE"
