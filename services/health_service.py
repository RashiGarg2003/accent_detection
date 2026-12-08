"""Environment checks shown in the UI sidebar and by scripts/check_setup.py."""
from __future__ import annotations

import importlib

from configuration.settings import Settings, get_settings
from mcp_integration import mcp_client
from services.llm_service import LocalLlama
from storage.database import Database


def check_all(settings: Settings | None = None) -> list[dict]:
    s = settings or get_settings()
    checks: list[dict] = []

    llm = LocalLlama(s)
    ok, msg, models = llm.ping()
    checks.append({"name": "Ollama server", "ok": ok, "detail": f"Running at {s.ollama_host}" if ok else msg})
    if ok:
        has = llm.has_model(models)
        detail = f"Model '{s.ollama_model}' is available" if has else (
            f"Model '{s.ollama_model}' not found. Installed: {', '.join(models) or 'none'}. Set OLLAMA_MODEL in .env."
        )
        checks.append({"name": "Llama model", "ok": has, "detail": detail})

    exe = mcp_client.invoke_tool("ffmpeg_exe", {}, str | None)
    checks.append({"name": "ffmpeg", "ok": bool(exe), "detail": exe or "Not found - run pip install -r requirements.txt"})

    for label, module in [("Whisper (faster-whisper)", "faster_whisper"), ("yt-dlp", "yt_dlp"), ("librosa", "librosa"), ("LangGraph", "langgraph")]:
        try:
            importlib.import_module(module)
            checks.append({"name": label, "ok": True, "detail": "installed"})
        except Exception as exc:  # noqa: BLE001
            checks.append({"name": label, "ok": False, "detail": f"missing: {exc}"})

    try:
        Database(s.database_path).init()
        checks.append({"name": "SQLite database", "ok": True, "detail": str(s.database_path)})
    except Exception as exc:  # noqa: BLE001
        checks.append({"name": "SQLite database", "ok": False, "detail": str(exc)})
    return checks
