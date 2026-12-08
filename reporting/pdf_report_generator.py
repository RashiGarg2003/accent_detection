"""Build a downloadable, self-contained PDF report from an existing analysis result."""
from __future__ import annotations

from io import BytesIO
from xml.sax.saxutils import escape

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import (
    Flowable,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
)
from reportlab.graphics.shapes import Drawing, Rect, String

PREDICTED_COLOR = "#C2410C"
ALTERNATIVE_COLOR = "#2563EB"
OTHER_COLOR = "#CBD5E1"


def _text(value: object) -> str:
    return escape(str(value if value is not None else ""))


def _paragraph(value: object, style: ParagraphStyle) -> Paragraph:
    return Paragraph(_text(value), style)


def _score_chart(report: dict, width: float, styles: dict) -> Flowable:
    scores = report.get("class_scores", {})
    rows = sorted(scores.items(), key=lambda item: item[1], reverse=True)
    if not rows:
        return _paragraph("Accent scores were not available.", styles["BodyText"])

    alternatives = {item["accent"] for item in report.get("alternatives", [])[:3]}
    predicted = report.get("detected_accent")
    uncertain = predicted == "Uncertain"
    leading = rows[0][0]
    height = 68 + len(rows) * 19
    drawing = Drawing(width, height)
    drawing.add(String(0, height - 12, "Accent-class score comparison", fontName="Helvetica-Bold", fontSize=10))

    legend_y = height - 30
    legend = [
        ("Leading score (uncertain)" if uncertain else "Prediction", PREDICTED_COLOR),
        ("Top alternatives", ALTERNATIVE_COLOR),
        ("Other classes", OTHER_COLOR),
    ]
    legend_x = 0
    for label, color in legend:
        drawing.add(Rect(legend_x, legend_y, 8, 8, fillColor=colors.HexColor(color), strokeColor=None))
        drawing.add(String(legend_x + 12, legend_y, label, fontName="Helvetica", fontSize=7))
        legend_x += 115

    label_width = 115
    bar_x = label_width
    value_width = 45
    bar_width = max(80, width - label_width - value_width - 8)
    max_score = max(float(score) for _, score in rows) or 1.0
    y = height - 48
    for accent, raw_score in rows:
        score = float(raw_score)
        if accent == (leading if uncertain else predicted):
            color = PREDICTED_COLOR
        elif accent in alternatives:
            color = ALTERNATIVE_COLOR
        else:
            color = OTHER_COLOR
        drawing.add(String(0, y + 2, _text(accent), fontName="Helvetica", fontSize=7))
        drawing.add(Rect(
            bar_x,
            y,
            max(1, bar_width * score / max_score),
            10,
            fillColor=colors.HexColor(color),
            strokeColor=None,
        ))
        drawing.add(String(
            bar_x + bar_width + 5,
            y + 2,
            f"{score:.1%}",
            fontName="Helvetica",
            fontSize=7,
        ))
        y -= 19
    return drawing


def _page_footer(canvas, doc) -> None:
    canvas.saveState()
    canvas.setStrokeColor(colors.HexColor("#D1D5DB"))
    canvas.line(doc.leftMargin, 13 * mm, A4[0] - doc.rightMargin, 13 * mm)
    canvas.setFillColor(colors.HexColor("#6B7280"))
    canvas.setFont("Helvetica", 8)
    canvas.drawString(doc.leftMargin, 8 * mm, "Accent Analysis · Complete Report")
    canvas.drawRightString(A4[0] - doc.rightMargin, 8 * mm, f"Page {doc.page}")
    canvas.restoreState()


def _append_section(story: list, title: str, styles: dict) -> None:
    story.extend([Spacer(1, 5 * mm), _paragraph(title, styles["Heading2"])])


def _append_evidence(story: list, title: str, evidence: list[dict], styles: dict) -> None:
    story.append(_paragraph(title, styles["Heading3"]))
    if not evidence:
        story.append(_paragraph("No reliable evidence of this type was found.", styles["BodyText"]))
        return
    for item in evidence:
        fields = (
            ("Detected feature", item.get("detected_feature", "Not specified")),
            ("Observed value / transcript example", item.get("observed_value", item.get("evidence", ""))),
            ("How it supports the result", item.get("how_it_supports", item.get("detail", ""))),
            ("Evidence strength", item.get("evidence_strength", "Not rated")),
        )
        for label, value in fields:
            story.append(Paragraph(f"<b>{_text(label)}:</b> {_text(value)}", styles["BodyText"]))
        story.append(Spacer(1, 2 * mm))


def _append_technical_details(story: list, report: dict, segments: list[dict], trace: list[dict], styles: dict) -> None:
    _append_section(story, "Technical Details", styles)
    metadata = report.get("metadata", {})
    technical_items = [
        ("Validation status", metadata.get("validation_status")),
        ("Validation reason", metadata.get("validation_reason")),
        ("Evidence basis", report.get("evidence_basis")),
        ("Reviewer verdict", report.get("reviewer_verdict")),
        ("Audio model", metadata.get("accent_model")),
        ("Speech model", metadata.get("whisper_model")),
        ("Language", metadata.get("language")),
        ("Language detection score", metadata.get("language_probability")),
        ("Attempts", metadata.get("attempts")),
        ("Source", metadata.get("url")),
    ]
    for label, value in technical_items:
        if value is not None:
            story.append(Paragraph(f"<b>{_text(label)}:</b> {_text(value)}", styles["Small"]))

    for title, key in (
        ("All accent class scores", "class_scores"),
        ("Native model label scores", "model_label_scores"),
        ("Measured audio features", "audio_features"),
    ):
        values = report.get(key)
        if values:
            story.append(_paragraph(title, styles["Heading3"]))
            for name, value in sorted(values.items(), key=lambda item: str(item[0])):
                story.append(Paragraph(f"<b>{_text(name)}:</b> {_text(value)}", styles["Small"]))

    timestamp_rows = []
    for segment in segments:
        words = segment.get("words", [])
        if words:
            timestamp_rows.extend(
                {
                    "start": word.get("start"),
                    "end": word.get("end"),
                    "word": word.get("word"),
                }
                for word in words
            )
    if timestamp_rows:
        story.append(_paragraph("Word-level timestamps", styles["Heading3"]))
        for word in timestamp_rows:
            story.append(Paragraph(
                f"{_text(word['start'])}–{_text(word['end'])} s: {_text(word['word'])}",
                styles["Small"],
            ))

    if trace:
        story.append(_paragraph("Agent trace", styles["Heading3"]))
        for item in trace:
            text = f"{item.get('ts', item.get('created_at', ''))} · {item.get('agent', '')} · {item.get('message', '')}"
            story.append(_paragraph(text, styles["Small"]))
    if report.get("warnings"):
        story.append(_paragraph("Report warnings", styles["Heading3"]))
        for warning in report["warnings"]:
            story.append(_paragraph(warning, styles["Small"]))


def build_complete_report_pdf(report: dict, segments: list[dict], trace: list[dict]) -> bytes:
    """Create PDF bytes from the current report, transcript segments, and trace; no analysis is run."""
    buffer = BytesIO()
    doc = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        rightMargin=18 * mm,
        leftMargin=18 * mm,
        topMargin=17 * mm,
        bottomMargin=18 * mm,
        title="Complete Accent Analysis Report",
    )
    base = getSampleStyleSheet()
    styles = {
        "Title": ParagraphStyle(
            "ReportTitle",
            parent=base["Title"],
            fontName="Helvetica-Bold",
            fontSize=20,
            leading=24,
            textColor=colors.HexColor("#111827"),
            alignment=TA_CENTER,
            spaceAfter=6 * mm,
        ),
        "Heading2": ParagraphStyle(
            "ReportHeading2",
            parent=base["Heading2"],
            fontName="Helvetica-Bold",
            fontSize=14,
            leading=18,
            textColor=colors.HexColor("#111827"),
            spaceBefore=3 * mm,
            spaceAfter=2 * mm,
        ),
        "Heading3": ParagraphStyle(
            "ReportHeading3",
            parent=base["Heading3"],
            fontName="Helvetica-Bold",
            fontSize=10,
            leading=13,
            textColor=colors.HexColor("#1F2937"),
            spaceBefore=2 * mm,
            spaceAfter=1 * mm,
        ),
        "BodyText": ParagraphStyle(
            "ReportBody",
            parent=base["BodyText"],
            fontName="Helvetica",
            fontSize=9,
            leading=13,
            spaceAfter=1.5 * mm,
        ),
        "Small": ParagraphStyle(
            "ReportSmall",
            parent=base["BodyText"],
            fontName="Helvetica",
            fontSize=7.5,
            leading=10,
            spaceAfter=1 * mm,
            wordWrap="CJK",
        ),
    }

    story: list[Flowable] = [
        _paragraph("Complete Accent Analysis Report", styles["Title"]),
    ]
    if report.get("status") == "failed":
        error = report.get("error", {})
        story.append(_paragraph("Analysis could not be completed", styles["Heading2"]))
        story.append(_paragraph(error.get("message", "The analysis failed."), styles["BodyText"]))
        failure_explanation = report.get("explanation", {})
        if failure_explanation.get("explanation"):
            story.append(_paragraph(failure_explanation["explanation"], styles["BodyText"]))
        for suggestion in failure_explanation.get("suggestions", []):
            story.append(Paragraph(f"• {_text(suggestion)}", styles["BodyText"]))
        partial = report.get("partial_result")
        if partial:
            story.append(_paragraph(
                f"Partial result: Uncertain "
                f"({partial.get('confidence', 0):.1%} leading score; validation was not completed).",
                styles["BodyText"],
            ))
    else:
        explanation = report.get("explanation", {})
        reliability = report.get("reliability_level", report.get("confidence_level", "Unknown"))
        story.extend([
            _paragraph("Final Result", styles["Heading2"]),
            _paragraph(f"<b>Predicted accent:</b> {_text(report.get('detected_accent'))}", styles["BodyText"]),
            _paragraph(f"<b>Confidence score:</b> {report.get('confidence', 0):.1%}", styles["BodyText"]),
            _paragraph(f"<b>Reliability:</b> {_text(reliability)}", styles["BodyText"]),
            _paragraph("Confidence Explanation", styles["Heading3"]),
            _paragraph(report.get("confidence_explanation", ""), styles["BodyText"]),
            _paragraph("Simple Explanation", styles["Heading2"]),
            _paragraph(explanation.get("summary", ""), styles["BodyText"]),
        ])

        _append_section(story, "Supporting Evidence", styles)
        _append_evidence(story, "Acoustic Evidence", report.get("acoustic_evidence", []), styles)
        if not report.get("acoustic_evidence"):
            story.append(_paragraph(
                "No accent-specific audio measurements were available to add detail beyond the score comparison.",
                styles["BodyText"],
            ))
        _append_evidence(story, "Linguistic Evidence", report.get("linguistic_evidence", []), styles)

        _append_section(story, "Conflicting Evidence", styles)
        conflicts = report.get("conflicting_evidence", [])
        story.append(_paragraph(
            " ".join(conflicts) if conflicts else "No reliable conflicting evidence found.",
            styles["BodyText"],
        ))

        _append_section(story, "Alternative Accents", styles)
        alternatives = report.get("alternatives", [])
        if alternatives:
            for index, item in enumerate(alternatives, start=1):
                story.append(_paragraph(
                    f"<b>Alternative #{index}: {_text(item.get('accent'))} — "
                    f"{item.get('confidence', 0):.1%} relative score.</b> "
                    f"{_text(item.get('rationale', ''))}",
                    styles["BodyText"],
                ))
        else:
            story.append(_paragraph("No alternative scores were available.", styles["BodyText"]))

        _append_section(story, "Complete Accent Score Graph", styles)
        story.append(_score_chart(report, doc.width, styles))

        _append_section(story, "Quality and Limitations", styles)
        for item in report.get("audio_details", []):
            story.append(Paragraph(
                f"<b>{_text(item['label'])}:</b> {_text(item['value'])}"
                + (f". {_text(item['detail'])}" if item.get("detail") else ""),
                styles["BodyText"],
            ))
        for item in report.get("quality_and_limitations", []):
            story.append(Paragraph(f"• {_text(item)}", styles["BodyText"]))

        _append_section(story, "Final Conclusion", styles)
        story.append(_paragraph(
            explanation.get("conclusion") or explanation.get("summary", ""),
            styles["BodyText"],
        ))

    _append_section(story, "Transcript", styles)
    if segments:
        for segment in segments:
            start = segment.get("start", "")
            end = segment.get("end", "")
            text = segment.get("text", "")
            story.append(Paragraph(
                f"<b>{_text(start)}–{_text(end)} s:</b> {_text(text)}",
                styles["BodyText"],
            ))
    else:
        story.append(_paragraph("No transcript was available.", styles["BodyText"]))

    _append_technical_details(story, report, segments, trace, styles)
    doc.build(story, onFirstPage=_page_footer, onLaterPages=_page_footer)
    return buffer.getvalue()
