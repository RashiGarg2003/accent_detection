"""Renders the Streamlit app headlessly and checks it loads and shows past runs without exceptions."""
from pathlib import Path

from streamlit.testing.v1 import AppTest

from resources.accent_definitions import ACCENT_CATEGORIES
from storage.database import Database

APP = str(Path(__file__).resolve().parent.parent / "app.py")


def test_app_renders_empty(settings):
    at = AppTest.from_file(APP, default_timeout=60).run()
    assert not at.exception
    assert at.title[0].value.startswith("Multi-Agent")


def test_app_history_renders_completed_and_failed(settings):
    db = Database(settings.database_path)
    db.init()
    scores = {accent: 0.0 for accent in ACCENT_CATEGORIES}
    scores.update({"Indian": 0.8, "British": 0.2})
    ok = {"status": "completed", "detected_accent": "Indian", "confidence": 0.8, "confidence_level": "High",
          "class_scores": scores, "supporting_evidence": [{"type": "lexical", "evidence": "x", "detail": "y"}],
          "alternatives": [{"accent": "British", "confidence": 0.2, "rationale": "r"}], "conflicting_evidence": [],
          "explanation": {"summary": "s", "caveats": ["c"]}, "warnings": ["w"], "metadata": {"validation_status": "validated", "attempts": 1}}
    bad = {"status": "failed", "error": {"code": "INVALID_URL", "message": "nope"}, "explanation": {"explanation": "e", "suggestions": ["s1"]},
           "warnings": [], "metadata": {}}
    for rep in (ok, bad):
        rid = db.create_run("https://youtu.be/abcdefg")
        db.log_event(rid, "video_processing", "ok", "m")
        db.finish_run(rid, rep, "# md")
    at = AppTest.from_file(APP, default_timeout=60).run()
    assert not at.exception
    at.selectbox[0].select(1).run()
    assert not at.exception
