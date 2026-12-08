"""Runs the compiled LangGraph for one URL and handles run bookkeeping (DB, temp files)."""
from __future__ import annotations

import logging
import shutil
import tempfile
from pathlib import Path
from typing import Callable

from schemas.context import Deps
from configuration.settings import Settings, get_settings
from storage.database import Database
from workflow.graph import build_graph
from services.llm_service import LocalLlama

log = logging.getLogger(__name__)

SUPPORTED_UPLOAD_EXTENSIONS = frozenset({
    ".aac", ".avi", ".flac", ".m4a", ".mkv", ".mov", ".mp3", ".mp4",
    ".ogg", ".opus", ".wav", ".webm", ".wma",
})


def run_analysis(url: str | None, settings: Settings | None = None, llm=None, db: Database | None = None,
                 on_update: Callable[[str, dict], None] | None = None,
                 uploaded_file: tuple[str, bytes] | None = None) -> dict:
    """Analyse a media URL or uploaded file and return the final graph state."""
    settings = settings or get_settings()
    db = db or Database(settings.database_path)
    db.init()
    llm = llm or LocalLlama(settings)
    settings.temp_dir.mkdir(parents=True, exist_ok=True)

    url = (url or "").strip()
    upload_name = ""
    upload_error = ""
    upload_path: str | None = None
    if uploaded_file is not None:
        filename, content = uploaded_file
        upload_name = Path(filename.replace("\\", "/")).name or "uploaded media"
        suffix = Path(upload_name).suffix.lower()
        if url:
            upload_error = "Choose either a video URL or an uploaded file, not both."
        elif suffix not in SUPPORTED_UPLOAD_EXTENSIONS:
            upload_error = f"Unsupported file type '{suffix or '(no extension)'}'. Choose a supported audio or video file."
        elif not content:
            upload_error = "The uploaded file is empty."
        elif len(content) > settings.max_download_mb * 1024 * 1024:
            upload_error = f"The uploaded file exceeds the {settings.max_download_mb} MB limit."
    elif not url:
        upload_error = "Enter a video URL or choose an audio/video file to analyze."

    source_label = f"Uploaded: {upload_name}" if uploaded_file is not None else url
    run_id = db.create_run(source_label)
    workdir = tempfile.mkdtemp(prefix=f"run{run_id}_", dir=settings.temp_dir)
    final: dict = {}
    crash: str | None = None
    try:
        if uploaded_file is not None and not upload_error:
            upload_path = str(Path(workdir) / f"uploaded{suffix}")
            Path(upload_path).write_bytes(content)

        graph = build_graph(Deps(settings=settings, llm=llm, db=db))
        initial = {
            "run_id": run_id, "url": source_label, "workdir": workdir,
            "attempts": 0, "warnings": [], "trace": [],
        }
        if upload_error:
            initial["upload_error"] = upload_error
        if uploaded_file is not None:
            initial["local_media_title"] = upload_name
            if upload_path:
                initial["local_media_path"] = upload_path
        config = {"recursion_limit": 60}
        for mode, chunk in graph.stream(initial, config=config, stream_mode=["updates", "values"]):
            if mode == "updates" and on_update:
                for node_name, delta in chunk.items():
                    on_update(node_name, delta or {})
            elif mode == "values":
                final = chunk
    except Exception as exc:  # noqa: BLE001 - last-resort guard so the UI never crashes
        log.exception("Pipeline crashed")
        crash = f"{type(exc).__name__}: {exc}"
        final = dict(final) if final else {"url": url}
        final["report"] = {"status": "failed", "detected_accent": None, "confidence": None,
                           "error": {"agent": "pipeline", "code": "PIPELINE_CRASH", "message": crash},
                           "explanation": {"explanation": "An unexpected error stopped the analysis.", "suggestions": ["Check the terminal for details and try again."]},
                           "warnings": [], "metadata": {"url": url}}
        final["report_markdown"] = ""
    finally:
        shutil.rmtree(workdir, ignore_errors=True)
        db.finish_run(run_id, final.get("report"), final.get("report_markdown"), crash)
    final["run_id"] = run_id
    return final
