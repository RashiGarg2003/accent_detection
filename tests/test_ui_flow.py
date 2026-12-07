"""Clicks 'Analyze accent' in the headless Streamlit app with stubbed download/Whisper/LLM."""
from pathlib import Path

from streamlit.testing.v1 import AppTest

from accent_agent import pipeline
from tests.test_pipeline import FakeLLM, URL, stubs  # noqa: F401  (fixtures + fake)

APP = str(Path(__file__).resolve().parent.parent / "app.py")


def test_click_analyze(settings, stubs, monkeypatch):  # noqa: F811
    monkeypatch.setattr(pipeline, "LocalLlama", lambda s: FakeLLM())
    run_count = 0
    run_analysis = pipeline.run_analysis

    def counted_run_analysis(*args, **kwargs):
        nonlocal run_count
        run_count += 1
        return run_analysis(*args, **kwargs)

    monkeypatch.setattr(pipeline, "run_analysis", counted_run_analysis)
    at = AppTest.from_file(APP, default_timeout=120).run()
    at.text_input[0].set_value(URL).run()
    at.button(key=None) if False else None
    analyze = [b for b in at.button if b.label == "Analyze accent"][0]
    analyze.click().run()
    assert not at.exception
    assert run_count == 1
    labels = [m.label for m in at.metric]
    assert "Predicted accent" in labels
    assert at.metric[0].value == "Indian English"
    pdf_download = next(
        button for button in at.download_button
        if button.label == "Download Complete Report (PDF)"
    )
    pdf_download.click().run()
    assert not at.exception
    assert run_count == 1
