"""Markdown rendering of the final report."""
from __future__ import annotations

import json


def _evidence_list(items: list[dict]) -> list[str]:
    return [
        (
            f"- **Detected feature:** {item.get('detected_feature', item.get('type', 'Evidence'))}; "
            f"**Observed value / example:** {item.get('observed_value', item.get('evidence', ''))}; "
            f"**How it supports the result:** {item.get('how_it_supports', item.get('detail', ''))}; "
            f"**Evidence strength:** {item.get('evidence_strength', 'Not rated')}."
        )
        for item in items
    ] or ["- No reliable evidence of this type was found."]


def render_markdown(report: dict) -> str:
    md = ["# Accent Analysis Report", ""]
    meta = report.get("metadata", {})
    if report.get("status") == "failed":
        err = report.get("error", {})
        fx = report.get("explanation", {})
        md += ["**Status:** Analysis could not be completed", "",
               f"**Problem:** {err.get('message', 'unknown error')} (`{err.get('code', '')}`)", "",
               fx.get("explanation", ""), "", "## What you can try", ""]
        md += [f"- {s}" for s in fx.get("suggestions", [])]
        partial = report.get("partial_result")
        if partial:
            md += ["", f"_Partial result: Uncertain; analysis stopped before validation ({partial['confidence']:.1%} leading score)._"]
    else:
        md += [
            "## Final Result",
            "",
            f"**Predicted accent:** {report['detected_accent']}",
            f"**Confidence score:** {report['confidence']:.1%}",
            f"**Reliability level:** {report.get('reliability_level', report.get('confidence_level', 'Unknown'))}",
            "",
            "## Confidence Explanation",
            "",
            report.get("confidence_explanation", ""),
            "",
            "## Simple Explanation",
            "",
            report.get("explanation", {}).get("summary", ""),
            "",
            "## Supporting Evidence",
            "",
            "### Acoustic evidence",
            "",
        ]
        md += _evidence_list(report.get("acoustic_evidence", []))
        md += ["", "### Linguistic evidence", ""]
        md += _evidence_list(report.get("linguistic_evidence", []))
        md += [
            "",
            "## Conflicting Evidence",
            "",
            report.get("conflicting_evidence_summary", "No reliable conflicting evidence found."),
            "",
            "## Alternative Accents",
            "",
        ]
        md += [
            f"- **{item['accent']}** — {item['confidence']:.1%}; {item.get('rationale', '')}"
            for item in report.get("alternatives", [])
        ] or ["- No alternative accent scores were available."]
        md += ["", "## Quality and Limitations", ""]
        md += [
            f"- **{item['label']}:** {item['value']}"
            + (f". {item['detail']}" if item.get("detail") else "")
            for item in report.get("audio_details", [])
        ]
        md += [f"- {item}" for item in report.get("quality_and_limitations", [])]
        md += [
            "",
            "## Final Conclusion",
            "",
            report.get("explanation", {}).get("conclusion", report.get("explanation", {}).get("summary", "")),
        ]

        technical = {
            "validation_status": meta.get("validation_status"),
            "validation_reason": meta.get("validation_reason"),
            "evidence_basis": report.get("evidence_basis"),
            "reviewer_verdict": report.get("reviewer_verdict"),
            "class_scores": report.get("class_scores", {}),
            "model_label_scores": report.get("model_label_scores", {}),
            "audio_features": report.get("audio_features", {}),
            "metadata": meta,
        }
        md += [
            "",
            "<details>",
            "<summary>Technical Details</summary>",
            "",
            "```json",
            json.dumps(technical, indent=2, ensure_ascii=False, default=str),
            "```",
            "</details>",
        ]
    if report.get("warnings"):
        md += ["", "## Warnings", ""] + [f"- {warning}" for warning in report["warnings"]]
    md += ["", "---", f"Source: {meta.get('url', '')}"]
    return "\n".join(md)
