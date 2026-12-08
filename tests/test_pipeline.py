"""End-to-end tests of the LangGraph workflow.

Real: LangGraph, SQLite, security layer, ffmpeg conversion, librosa features.
Stubbed: network download, Whisper and accent models, and the Llama server (scripted replies).
"""
import shutil
import subprocess

import pytest

from agents.reporting_agent import _conflicting_evidence
from common.exceptions import LLMError
from mcp_integration import mcp_client
from resources.accent_definitions import (
    ACCENT_CATEGORIES,
    mask_accent_label_mentions,
)
from schemas.models import (
    Alternative,
    Critique,
    Explanation,
    FailureExplanation,
    LinguisticAnalysis,
    LinguisticIndicator,
)
from storage.database import Database
from tools.audio import (
    audio_duration,
    extract_acoustic_features,
    extract_audio,
    convert_audio_format,
    ffmpeg_exe,
)
from tools.accent_classifier import (
    _aggregate_probabilities,
    _cosine_scores_to_probabilities,
)
from workflow import pipeline

TEXT = ("Good morning everyone, please do the needful and revert back to me today itself. "
        "I will be out of station next week so kindly share the files only today, isn't it.")
URL = "https://www.youtube.com/watch?v=abcdefghijk"
DOWNLOAD_INTENT = "Obtain the validated media in the run directory while respecting configured limits."
EXTRACT_INTENT = "Extract the first configured portion of audio from the source to the destination."
CONVERT_INTENT = "Convert the extracted audio to mono 16 kHz WAV at the destination."
DURATION_INTENT = "Measure the duration of the converted audio in seconds."
TRANSCRIBE_INTENT = "Transcribe the audio, retain word timestamps, detect its language, and apply the requested language gate."
ACOUSTIC_INTENT = "Measure acoustic properties from the audio and any available timestamps."
CLASSIFY_INTENT = "Classify the supplied audio and return its predicted class and complete score data."


def test_model_class_probabilities_map_to_supported_accents():
    scores = _aggregate_probabilities(
        ["england", "wales", "us", "indian", "newzealand", "malaysia"],
        [0.20, 0.10, 0.25, 0.30, 0.10, 0.05],
    )
    assert sum(scores.values()) == pytest.approx(1.0, abs=0.002)
    assert scores["British"] == pytest.approx(0.20)
    assert scores["Welsh"] == pytest.approx(0.10)
    assert scores["American"] == pytest.approx(0.25)
    assert scores["Indian"] == pytest.approx(0.30)
    assert scores["New Zealand"] == pytest.approx(0.10)
    assert scores["Malaysian"] == pytest.approx(0.05)


def test_cosine_scores_are_scaled_before_normalization():
    probabilities = _cosine_scores_to_probabilities([0.42, 0.30, 0.15, 0.10])
    assert sum(probabilities) == pytest.approx(1.0)
    assert probabilities[0] > 0.5
    assert probabilities[0] > probabilities[1] > probabilities[2]


def test_conflicting_evidence_uses_transcript_grounded_alternatives():
    state = {
        "linguistic": {
            "indicators": [
                {
                    "evidence": "isn't it",
                    "associated_accents": ["Region A", "Region B"],
                    "strength": "strong",
                }
            ]
        },
        "lexicon_hits": [
            {"accent": "Region C", "note": "a common phrase", "count": 1}
        ],
    }

    evidence = _conflicting_evidence(state, "Region A")

    assert len(evidence) == 1
    assert "isn't it" in evidence[0] and "Region B" in evidence[0]


def test_explicit_accent_claims_are_masked():
    text = "I have an Indian accent, but my friend says the accent is British."
    assert mask_accent_label_mentions(text) == (
        "I have an [accent label omitted], but my friend says the [accent label omitted]."
    )


class FakeLLM:
    def __init__(self, verdicts=("accept",), down_at=None, conf=0.82, alternative_confidence=0.1):
        self.verdicts, self.down_at, self.conf = list(verdicts), down_at, conf
        self.alternative_confidence = alternative_confidence
        self.calls = []

    def chat_json(self, system, user, model_cls, temperature=None):
        name = model_cls.__name__
        self.calls.append(name)
        if self.down_at == name:
            raise LLMError("Ollama is down")
        if name == "LinguisticAnalysis":
            return LinguisticAnalysis(
                indicators=[LinguisticIndicator(category="regional_phrase", evidence="do the needful", associated_accents=["Indian English"], strength="strong"),
                            LinguisticIndicator(category="vocabulary", evidence="a phrase that is not in the transcript", associated_accents=["Irish"], strength="strong")],
                summary="Indian English phrasing.")
        if name == "Critique":
            verdict = self.verdicts.pop(0) if len(self.verdicts) > 1 else self.verdicts[0]
            return Critique(verdict=verdict, conflicting_evidence=[], alternatives=[Alternative(accent="British", confidence=self.alternative_confidence, rationale="some overlap")],
                            adjusted_confidence=self.conf, feedback_for_classifier="Re-check the lexical markers." if verdict == "revise" else "")
        if name == "Explanation":
            return Explanation(
                summary="Because of the phrases.",
                conclusion="The audio results and transcript provide support, but some limitations remain.",
                caveats=["Short clip"],
            )
        if name == "FailureExplanation":
            return FailureExplanation(explanation="Something failed, plainly.", suggestions=["Try another video"])
        if name == "MCPToolSelection":
            request = json.loads(user)
            arguments = request["provided_arguments"]
            candidates = [
                tool
                for tool in request["available_tools"]
                if set(arguments).issubset(tool["input_schema"]["properties"])
                and set(tool["input_schema"].get("required", [])).issubset(arguments)
            ]
            if len(candidates) != 1:
                raise AssertionError(f"Expected one schema match, got {len(candidates)}")
            return model_cls(tool_name=candidates[0]["name"])
        raise AssertionError(name)


@pytest.fixture()
def stubs(monkeypatch, speech_like_wav):
    overrides = {}
    invoke_for_task = mcp_client.invoke_for_task

    def invoke_with_overrides(llm, intent, arguments, return_type):
        if intent in overrides:
            return overrides[intent](arguments)
        return invoke_for_task(llm, intent, arguments, return_type)

    monkeypatch.setattr(mcp_client, "invoke_for_task", invoke_with_overrides)

    def fake_download(arguments):
        validated = arguments["validated"]
        workdir = arguments["workdir"]
        workdir.mkdir(parents=True, exist_ok=True)
        dst = workdir / "media.wav"
        shutil.copy(speech_like_wav, dst)
        return {
            "path": str(dst),
            "title": "Demo clip",
            "duration": 4.0,
            "source": validated.kind,
        }

    overrides[DOWNLOAD_INTENT] = fake_download
    overrides[EXTRACT_INTENT] = lambda arguments: extract_audio(
        arguments["src"], arguments["dst"], arguments["max_seconds"]
    )
    overrides[CONVERT_INTENT] = lambda arguments: convert_audio_format(
        arguments["src"], arguments["dst"]
    )
    overrides[DURATION_INTENT] = lambda arguments: audio_duration(arguments["path"])
    overrides[ACOUSTIC_INTENT] = lambda arguments: extract_acoustic_features(
        arguments["wav_path"], arguments.get("segments")
    )
    scores = {accent: 0.0 for accent in ACCENT_CATEGORIES}
    scores.update({
        "American": 0.02, "British": 0.04, "Scottish": 0.01, "Irish": 0.01,
        "Australian": 0.02, "Canadian": 0.02, "Indian": 0.82,
        "South African": 0.01, "Other": 0.05,
    })
    overrides[CLASSIFY_INTENT] = lambda _arguments: (
        "Indian", 0.82, scores, {"indian": 0.82, "england": 0.1, "us": 0.08}
    )
    overrides[TRANSCRIBE_INTENT] = lambda _arguments: {
        "language": "en",
        "language_probability": 0.99,
        "text": TEXT,
        "segments": [{"start": 0.0, "end": 3.5, "text": TEXT}],
    }
    return overrides


def run(settings, llm, url=URL, uploaded_file=None):
    updates = []
    final = pipeline.run_analysis(url, settings=settings, llm=llm,
                                  on_update=lambda n, d: updates.append(n), uploaded_file=uploaded_file)
    return final, updates


def test_happy_path(settings, stubs):
    llm = FakeLLM()
    final, nodes = run(settings, llm)
    rep = final["report"]
    assert rep["status"] == "completed" and rep["detected_accent"] == "Indian"
    assert "Classification" not in llm.calls
    assert rep["metadata"]["validation_status"] == "validated" and rep["metadata"]["attempts"] == 1
    assert nodes == ["video_processing", "speech_to_text", "linguistic_analysis", "accent_classification", "critic_validation", "reporting"]
    types = {e["type"] for e in rep["supporting_evidence"]}
    assert {"linguistic", "acoustic"} <= types
    assert "lexical" not in types
    assert "reasoning" not in types
    assert rep["evidence_basis"] == "audio classification and transcript evidence"
    assert rep["explanation"]["summary"] == "Because of the phrases."
    assert "ECAPA" not in rep["explanation"]["summary"]
    assert rep["confidence"] == pytest.approx(0.82)
    visible_report = final["report_markdown"].split("<details>", 1)[0].casefold()
    assert all(term not in visible_report for term in ("ecapa", "embedding", "logit", "model score"))
    assert len(rep["class_scores"]) == len(ACCENT_CATEGORIES)
    audio_details = {item["label"]: item["value"] for item in rep["audio_details"]}
    assert audio_details["Total duration"] != "Not measured"
    assert audio_details["Analyzed duration"] != "Not measured"
    assert "segment timestamps" in audio_details["Usable speech duration"]
    assert audio_details["Language detected"].startswith("English")
    assert audio_details["Silence / low-energy audio"].endswith("estimated low-energy / silence")
    assert audio_details["Recording clarity"] == "Not measured"
    assert audio_details["Background noise"] == "Not measured"
    assert audio_details["Number of speakers"] == "Not measured"
    assert audio_details["Transcription quality"] == "Not measured"
    assert len(rep["acoustic_evidence"]) == 1
    assert rep["linguistic_evidence"]
    for evidence in rep["supporting_evidence"]:
        assert {
            "detected_feature",
            "observed_value",
            "how_it_supports",
            "evidence_strength",
        } <= evidence.keys()
    assert "clearest lead" in rep["acoustic_evidence"][0]["how_it_supports"]
    assert rep["quality_and_limitations"]
    assert all("not in the transcript" not in e["observed_value"] for e in rep["supporting_evidence"])      # hallucinated quote dropped
    assert all("Speaking pace" not in e["observed_value"] for e in rep["supporting_evidence"])
    assert any("discarded" in w for w in rep["warnings"])
    assert rep["alternatives"][0]["accent"] == "Other"
    assert rep["alternatives"][0]["confidence"] == pytest.approx(rep["class_scores"]["Other"])
    assert "available labels by score" in rep["alternatives"][0]["rationale"]
    for heading in (
        "## Final Result",
        "## Simple Explanation",
        "## Supporting Evidence",
        "## Conflicting Evidence",
        "## Alternative Accents",
        "## Quality and Limitations",
        "## Final Conclusion",
    ):
        assert heading in final["report_markdown"]
    assert "Accent Analysis Report" in final["report_markdown"]
    db = Database(settings.database_path)
    row = db.list_runs()[0]
    assert row["status"] == "completed" and row["detected_accent"] == "Indian"
    bundle = db.get_run_bundle(final["run_id"])
    assert bundle["transcript"]["text"] == TEXT and len(bundle["events"]) >= 8


def test_critic_does_not_rerun_deterministic_model(settings, stubs):
    final, nodes = run(settings, FakeLLM(verdicts=("revise",)))
    assert nodes.count("accent_classification") == 1
    assert nodes.count("critic_validation") == 1
    assert final["report"]["metadata"]["attempts"] == 1
    assert final["report"]["metadata"]["validation_status"] == "validated"
    assert final["report"]["reviewer_verdict"] == "revise"


def test_critic_cannot_lower_classifier_confidence(settings, stubs):
    final, nodes = run(settings, FakeLLM(conf=0.3))
    assert nodes.count("accent_classification") == 1
    assert final["report"]["confidence"] == pytest.approx(0.82)
    assert final["report"]["metadata"]["validation_status"] == "validated"


def test_diffuse_scores_are_reported_as_uncertain(settings, stubs):
    from resources.accent_definitions import ACCENT_CATEGORIES

    competing_score = 0.9 / (len(ACCENT_CATEGORIES) - 1)
    scores = {
        accent: 0.1 if accent == "American" else competing_score
        for accent in ACCENT_CATEGORIES
    }
    stubs[CLASSIFY_INTENT] = lambda _arguments: ("American", 0.1, scores, {"us": 0.1})
    final, _ = run(settings, FakeLLM(conf=0.01, alternative_confidence=0.8))
    report = final["report"]
    assert report["confidence"] == pytest.approx(0.1)
    assert report["metadata"]["validation_status"] == "unvalidated"
    assert report["reliability_level"] == "Uncertain"
    assert report["detected_accent"] == "Uncertain"
    assert "do not provide enough separation or concentration" in report["metadata"]["validation_reason"]
    assert all(item["confidence"] == pytest.approx(scores[item["accent"]])
               for item in report["alternatives"])
    assert len(report["alternatives"]) == 3
    assert all("do not establish a reliable result" in item["rationale"] for item in report["alternatives"])
    assert "Indian" in report["conflicting_evidence_summary"]


def test_classifier_labels_are_used_dynamically(settings, stubs):
    labels = ["Region A", "Region B", "Region C", "Region D"]
    scores = {"Region A": 0.7, "Region B": 0.15, "Region C": 0.1, "Region D": 0.05}
    stubs[CLASSIFY_INTENT] = lambda _arguments: ("Region A", scores["Region A"], scores, {})

    final, _ = run(settings, FakeLLM())
    report = final["report"]

    assert report["detected_accent"] == "Region A"
    assert report["reliability_level"] == "Supported"
    assert [item["accent"] for item in report["alternatives"]] == labels[1:]
    assert set(report["class_scores"]) == set(labels)


def test_close_scores_show_uncertain_without_forcing_a_label(settings, stubs):
    scores = {"Region A": 0.39, "Region B": 0.36, "Region C": 0.25}
    stubs[CLASSIFY_INTENT] = lambda _arguments: ("Region A", scores["Region A"], scores, {})

    final, _ = run(settings, FakeLLM())
    report = final["report"]

    assert report["detected_accent"] == "Uncertain"
    assert report["reliability_level"] == "Uncertain"
    assert [item["accent"] for item in report["alternatives"]] == list(scores)
    assert "Uncertain" in report["explanation"]["summary"]


def test_uncertain_explanation_does_not_promote_a_candidate(settings, stubs):
    scores = {"Region A": 0.39, "Region B": 0.36, "Region C": 0.25}
    stubs[CLASSIFY_INTENT] = lambda _arguments: ("Region A", scores["Region A"], scores, {})

    class CandidateNamingLLM(FakeLLM):
        def chat_json(self, system, user, model_cls, temperature=None):
            if model_cls.__name__ == "Explanation":
                return Explanation(
                    summary="Region A is the predicted result.",
                    conclusion="Region A is the best match.",
                )
            return super().chat_json(system, user, model_cls, temperature)

    final, _ = run(settings, CandidateNamingLLM())
    explanation = final["report"]["explanation"]

    assert final["report"]["detected_accent"] == "Uncertain"
    assert "Region A" not in explanation["summary"] + explanation["conclusion"]
    assert "Uncertain" in explanation["summary"]


def test_explanation_falls_back_from_implementation_terms(settings, stubs):
    class TechnicalExplanationLLM(FakeLLM):
        def chat_json(self, system, user, model_cls, temperature=None):
            if model_cls.__name__ == "Explanation":
                return Explanation(
                    summary="The model's embedding favored the predicted result.",
                    conclusion="The classifier architecture supports the result.",
                )
            return super().chat_json(system, user, model_cls, temperature)

    final, _ = run(settings, TechnicalExplanationLLM())
    explanation = final["report"]["explanation"]

    assert "embedding" not in explanation["summary"].casefold()
    assert "classifier" not in explanation["conclusion"].casefold()
    assert "Indian" in explanation["summary"]


def test_uploaded_audio_uses_local_media_pipeline(settings, stubs, speech_like_wav):
    mp3_path = speech_like_wav.with_suffix(".mp3")
    ffmpeg = ffmpeg_exe()
    assert ffmpeg
    subprocess.run([ffmpeg, "-y", "-i", str(speech_like_wav), str(mp3_path)],
                   check=True, capture_output=True)
    final, nodes = run(
        settings,
        FakeLLM(),
        url=None,
        uploaded_file=("sample.mp3", mp3_path.read_bytes()),
    )
    assert final["report"]["status"] == "completed"
    assert final["report"]["metadata"]["url"] == "Uploaded: sample.mp3"
    assert final["media_kind"] == "upload"
    assert nodes == ["video_processing", "speech_to_text", "linguistic_analysis", "accent_classification", "critic_validation", "reporting"]


def test_unsupported_uploaded_file_fails_clearly(settings, stubs):
    final, nodes = run(settings, FakeLLM(), url=None, uploaded_file=("notes.txt", b"not media"))
    assert nodes[:2] == ["video_processing", "error_handler"]
    assert final["report"]["error"]["code"] == "INVALID_UPLOAD"


def test_invalid_url_goes_to_error_handler(settings, stubs):
    final, nodes = run(settings, FakeLLM(), url="http://localhost/x.mp4")
    assert nodes == ["video_processing", "error_handler", "reporting"]
    rep = final["report"]
    assert rep["status"] == "failed" and rep["error"]["code"] == "INVALID_URL"
    assert rep["explanation"]["suggestions"]
    assert Database(settings.database_path).list_runs()[0]["status"] == "failed"


def test_non_english_branch(settings, stubs):
    stubs[TRANSCRIBE_INTENT] = lambda _arguments: {
        "language": "fr",
        "language_probability": 0.97,
        "text": "",
        "segments": [],
    }
    final, nodes = run(settings, FakeLLM())
    assert nodes == ["video_processing", "speech_to_text", "error_handler", "reporting"]
    assert final["report"]["error"]["code"] == "NON_ENGLISH"


def test_llm_down_midway_keeps_partial_result(settings, stubs):
    final, nodes = run(settings, FakeLLM(down_at="Critique"))
    rep = final["report"]
    assert nodes[-2:] == ["error_handler", "reporting"]
    assert rep["status"] == "failed" and rep["error"]["code"] == "LLM_UNAVAILABLE"
    assert rep["partial_result"]["predicted_accent"] == "Uncertain"
    assert any("Ollama" in s for s in rep["explanation"]["suggestions"])


def test_explanation_uses_local_llm(settings, stubs):
    llm = FakeLLM()
    final, _ = run(settings, llm)
    rep = final["report"]
    assert rep["status"] == "completed"
    assert "Explanation" in llm.calls
    assert rep["explanation"]["summary"] == "Because of the phrases."


def test_explainer_failure_uses_plain_fallback(settings, stubs):
    final, _ = run(settings, FakeLLM(down_at="Explanation"))
    report = final["report"]
    assert report["status"] == "completed"
    assert "plain-language fallback" in " ".join(report["warnings"])
    assert "Indian" in report["explanation"]["summary"]
    assert "audio classification and transcript evidence" in report["explanation"]["summary"]


def test_download_failure(settings, monkeypatch):
    from common.exceptions import DownloadError

    invoke_for_task = mcp_client.invoke_for_task

    def fail_download(llm, intent, arguments, return_type):
        if intent == DOWNLOAD_INTENT:
            raise DownloadError("Video unavailable")
        return invoke_for_task(llm, intent, arguments, return_type)

    monkeypatch.setattr(mcp_client, "invoke_for_task", fail_download)
    final, nodes = run(settings, FakeLLM())
    assert final["report"]["error"]["code"] == "DOWNLOAD_FAILED" and "error_handler" in nodes


def test_unexpected_exception_is_contained(settings, stubs):
    stubs[TRANSCRIBE_INTENT] = lambda _arguments: (_ for _ in ()).throw(RuntimeError("kaboom"))
    final, _ = run(settings, FakeLLM())
    assert final["report"]["error"]["code"] == "UNEXPECTED_ERROR"
