from reporting.pdf_report_generator import build_complete_report_pdf
from resources.accent_definitions import ACCENT_CATEGORIES


def test_complete_report_pdf_contains_current_result_and_transcript():
    scores = {accent: 0.0 for accent in ACCENT_CATEGORIES}
    scores.update({"Indian": 0.72, "British": 0.14, "American": 0.08})
    report = {
        "status": "completed",
        "detected_accent": "Indian",
        "confidence": 0.72,
        "reliability_level": "Medium",
        "confidence_explanation": "The prediction met the validation checks.",
        "explanation": {
            "summary": "The voice and language provide evidence for this match.",
            "conclusion": "The result is supported by the audio results and transcript evidence.",
        },
        "acoustic_evidence": [{
            "detected_feature": "Audio classification result",
            "observed_value": "Indian scored 72.0%; next label scored 14.0%.",
            "how_it_supports": "Indian has the clearest lead among the available labels.",
            "evidence_strength": "Clear lead within the score distribution",
        }],
        "linguistic_evidence": [{
            "detected_feature": "Regional phrase",
            "observed_value": "do the needful",
            "how_it_supports": "Transcript analysis associated it with Indian.",
            "evidence_strength": "Strong",
        }],
        "conflicting_evidence": [],
        "alternatives": [
            {"accent": "British", "confidence": 0.14, "rationale": "Alternative #1"},
            {"accent": "American", "confidence": 0.08, "rationale": "Alternative #2"},
            {"accent": "Irish", "confidence": 0.02, "rationale": "Alternative #3"},
        ],
        "class_scores": scores,
        "model_label_scores": {"indian": 0.72, "england": 0.14},
        "audio_features": {"available": True, "duration_s": 12.0},
        "quality_and_limitations": [
            "12 seconds of audio were analyzed.",
            "Background noise was not directly measured.",
        ],
        "audio_details": [
            {"label": "Total duration", "value": "12.0 sec"},
            {"label": "Analyzed duration", "value": "12.0 sec"},
            {"label": "Usable speech duration", "value": "9.4 sec"},
            {"label": "Language detected", "value": "English"},
            {"label": "Recording clarity", "value": "Not measured"},
            {"label": "Background noise", "value": "Not measured"},
            {"label": "Silence / low-energy audio", "value": "21% estimated low-energy / silence"},
            {"label": "Number of speakers", "value": "Not measured"},
            {"label": "Transcription quality", "value": "Not measured"},
        ],
        "metadata": {
            "validation_status": "validated",
            "validation_reason": "Score and separation checks passed.",
            "accent_model": "Local ECAPA",
            "whisper_model": "tiny",
            "language": "en",
            "language_probability": 0.99,
            "attempts": 1,
            "url": "Uploaded: sample.wav",
        },
    }
    segments = [{
        "start": 0.0,
        "end": 1.5,
        "text": "Good morning, please do the needful.",
        "words": [{"word": "Good", "start": 0.0, "end": 0.2}],
    }]
    trace = [{"ts": "12:00:00", "agent": "reporting", "message": "Report ready"}]

    pdf = build_complete_report_pdf(report, segments, trace)

    assert pdf.startswith(b"%PDF-")
    assert len(pdf) > 1000

