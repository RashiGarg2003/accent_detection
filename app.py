"""Streamlit front-end for the Multi-Agent Accent Detection System."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import plotly.graph_objects as plotly_go
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent))

from configuration.settings import get_settings  # noqa: E402
from reporting.pdf_report_generator import build_complete_report_pdf  # noqa: E402
from services.health_service import check_all  # noqa: E402
from storage.database import Database  # noqa: E402
from workflow.pipeline import SUPPORTED_UPLOAD_EXTENSIONS, run_analysis  # noqa: E402

st.set_page_config(page_title="Accent Detection Agent", page_icon="🎙️", layout="wide")

AGENT_LABELS = {
    "video_processing": "1 · Video Processing",
    "speech_to_text": "2 · Speech-to-Text",
    "linguistic_analysis": "3 · Linguistic Analysis",
    "accent_classification": "4 · Accent Classification",
    "critic_validation": "5 · Critic / Validation",
    "reporting": "6 · Reporting",
    "error_handler": "Failure handler",
}
STATUS_ICON = {"start": "▶️", "ok": "✅", "warn": "⚠️", "retry": "🔁", "error": "❌"}

settings = get_settings()
db = Database(settings.database_path)
db.init()


# ----------------------------------------------------------------------------- rendering helpers
def render_report(report: dict, segments: list[dict], trace: list[dict], chart_key: str) -> None:
    meta = report.get("metadata", {})
    if report.get("status") == "failed":
        err = report.get("error", {})
        st.error(f"Analysis could not be completed: {err.get('message', 'unknown error')}")
        fx = report.get("explanation", {})
        if fx.get("explanation"):
            st.write(fx["explanation"])
        if fx.get("suggestions"):
            st.markdown("**What you can try**\n" + "\n".join(f"- {s}" for s in fx["suggestions"]))
        partial = report.get("partial_result")
        if partial:
            st.info(f"Partial result: **Uncertain**; validation did not finish ({partial['confidence']:.1%} leading score).")
    else:
        ex = report.get("explanation", {})
        is_uncertain = (
            report.get("detected_accent") == "Uncertain"
            or report.get("reliability_level") == "Uncertain"
            or meta.get("validation_status") != "validated"
        )
        reliability = report.get("reliability_level")
        if not reliability:
            reliability = "Uncertain" if is_uncertain else report.get("confidence_level", "Unknown")

        st.subheader("Final Result")
        with st.container(border=True):
            c1, c2, c3 = st.columns(3)
            c1.metric("Predicted accent", "Uncertain" if is_uncertain else report["detected_accent"])
            c2.metric("Confidence score", f"{report['confidence']:.1%}")
            c3.metric("Reliability level", reliability)
            if is_uncertain:
                st.warning("Uncertain")
            else:
                st.success("Validated")
            st.progress(float(report["confidence"]))
            st.markdown("**Confidence Explanation**")
            st.write(report.get("confidence_explanation", ""))

        st.subheader("Simple Explanation")
        with st.container(border=True):
            st.write(ex.get("summary", ""))

        st.subheader("Supporting Evidence")
        acoustic_evidence = report.get(
            "acoustic_evidence",
            [item for item in report.get("supporting_evidence", []) if item.get("type") == "acoustic"],
        )
        linguistic_evidence = report.get(
            "linguistic_evidence",
            [item for item in report.get("supporting_evidence", []) if item.get("type") != "acoustic"],
        )
        acoustic_col, linguistic_col = st.columns(2)
        with acoustic_col:
            with st.container(border=True):
                st.markdown("#### Acoustic evidence")
                if acoustic_evidence:
                    for item in acoustic_evidence:
                        st.markdown(f"**{item.get('detected_feature', 'Acoustic feature')}**")
                        st.write(f"Observed value: {item.get('observed_value', item.get('evidence', ''))}")
                        st.write(f"How it supports the result: {item.get('how_it_supports', item.get('detail', ''))}")
                        st.write(f"Evidence strength: {item.get('evidence_strength', 'Not rated')}")
                else:
                    st.write(
                        "No accent-specific audio measurements were available to add detail beyond the score comparison."
                    )
        with linguistic_col:
            with st.container(border=True):
                st.markdown("#### Linguistic evidence")
                if linguistic_evidence:
                    for item in linguistic_evidence:
                        st.markdown(f"**{item.get('detected_feature', 'Linguistic feature')}**")
                        st.write(
                            f"Transcript example / observed value: "
                            f"{item.get('observed_value', item.get('evidence', ''))}"
                        )
                        st.write(
                            f"How it supports the result: "
                            f"{item.get('how_it_supports', item.get('detail', ''))}"
                        )
                        st.write(f"Evidence strength: {item.get('evidence_strength', 'Not rated')}")
                else:
                    st.write("No reliable linguistic evidence was found.")

        st.subheader("Conflicting Evidence")
        with st.container(border=True):
            conflicts = report.get("conflicting_evidence", [])
            if conflicts:
                for conflict in conflicts:
                    st.markdown(f"- {conflict}")
            else:
                st.write("No reliable conflicting evidence found.")

        st.subheader("Alternative Accents")
        alternatives = report.get("alternatives", [])
        if alternatives:
            alternative_cards = st.columns(len(alternatives))
            for index, (column, item) in enumerate(zip(alternative_cards, alternatives), start=1):
                with column:
                    with st.container(border=True):
                        st.caption(f"{'Possible label' if is_uncertain else 'Alternative'} #{index}")
                        st.markdown(f"**{item['accent']}**")
                        st.metric("Relative score", f"{item['confidence']:.1%}")
        else:
            st.write("No alternative scores were available.")

        st.subheader("Score comparison")
        scores = report.get("class_scores", {})
        score_rows = sorted(
            ((name, score) for name, score in scores.items()),
            key=lambda item: item[1],
            reverse=True,
        )
        if score_rows:
            leading_label = score_rows[0][0]
            ranked_alternatives = {
                item["accent"] for item in alternatives[:3]
                if item["accent"] != leading_label
            }
            labels = [accent for accent, _ in score_rows]
            groups = (
                (
                    "Leading score (uncertain)" if is_uncertain else "Predicted accent",
                    [row for row in score_rows if row[0] == leading_label],
                    "#C2410C",
                ),
                ("Top three alternatives", [row for row in score_rows if row[0] in ranked_alternatives], "#2563EB"),
                ("Other accent classes", [
                    row for row in score_rows
                    if row[0] != leading_label and row[0] not in ranked_alternatives
                ], "#CBD5E1"),
            )
            chart = plotly_go.Figure()
            for label, group_rows, color in groups:
                if group_rows:
                    chart.add_trace(plotly_go.Bar(
                        x=[float(score) * 100 for _, score in group_rows],
                        y=[accent for accent, _ in group_rows],
                        orientation="h",
                        name=label,
                        marker_color=color,
                        text=[f"{score:.1%}" for _, score in group_rows],
                        textposition="outside",
                        cliponaxis=False,
                        hovertemplate="%{y}: %{x:.2f}%<extra></extra>",
                    ))
            chart.update_layout(
                height=max(420, len(score_rows) * 27),
                margin=dict(l=12, r=55, t=8, b=35),
                xaxis_title="Relative score (%)",
                xaxis=dict(range=[
                    0,
                    max(10, max(float(score) * 100 for _, score in score_rows) * 1.25),
                ]),
                yaxis=dict(categoryorder="array", categoryarray=labels[::-1]),
                barmode="overlay",
                legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
            )
            st.plotly_chart(chart, width="stretch", key=f"accent-scores-{chart_key}")
        else:
            st.info("Accent scores were not available to plot.")

        st.subheader("Quality and Limitations")
        with st.container(border=True):
            for item in report.get("audio_details", []):
                detail = f" {item['detail']}" if item.get("detail") else ""
                st.markdown(f"- **{item['label']}:** {item['value']}.{detail}")
            for item in report.get("quality_and_limitations", []):
                st.markdown(f"- {item}")

        st.subheader("Final Conclusion")
        with st.container(border=True):
            st.write(ex.get("conclusion") or ex.get("summary", ""))

    with st.expander("Technical Details"):
        if report.get("class_scores"):
            raw_scores = sorted(report["class_scores"].items(), key=lambda item: item[1], reverse=True)
            st.markdown("**All class scores**")
            st.dataframe(
                pd.DataFrame([{"Accent": name, "Raw score": score} for name, score in raw_scores]),
                width="stretch",
                hide_index=True,
            )
        if report.get("model_label_scores"):
            st.markdown("**Model label scores**")
            st.json(report["model_label_scores"])
        st.json(report)

    for w in report.get("warnings", []):
        st.warning(w)

    t_tr, t_trace = st.tabs(["Transcript", "Agent trace"])
    with t_tr:
        if segments:
            transcript_rows = [
                {"Start (s)": segment.get("start"), "End (s)": segment.get("end"), "What was said": segment.get("text", "")}
                for segment in segments
            ]
            st.dataframe(pd.DataFrame(transcript_rows), width="stretch", hide_index=True)
        else:
            st.write("No transcript available.")
    with t_trace:
        rows = [{"time": t.get("ts") or t.get("created_at", ""), "agent": AGENT_LABELS.get(t["agent"], t["agent"]),
                 "status": f"{STATUS_ICON.get(t['status'], '')} {t['status']}", "message": t["message"]} for t in trace]
        st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)


def download_complete_pdf(
    report: dict,
    key: str,
    segments: list[dict],
    trace: list[dict],
) -> None:
    pdf = build_complete_report_pdf(report, segments, trace)
    st.download_button(
        "Download Complete Report (PDF)",
        pdf,
        f"accent_complete_report_{key}.pdf",
        "application/pdf",
        type="primary",
        width="stretch",
        key=f"pdf{key}",
    )


def downloads(report: dict, markdown: str, key: str) -> None:
    c1, c2 = st.columns(2)
    c1.download_button("Download report (JSON)", json.dumps(report, indent=2, default=str), f"accent_report_{key}.json", "application/json", key=f"j{key}")
    c2.download_button("Download report (Markdown)", markdown or "", f"accent_report_{key}.md", "text/markdown", key=f"m{key}")


def trace_from_state(state: dict) -> list[dict]:
    return state.get("trace", [])


# ----------------------------------------------------------------------------- sidebar
with st.sidebar:
    st.title("🎙️ Accent Agent")
    st.caption("Multi-agent accent detection · LangGraph · local Llama via Ollama")
    st.subheader("System check")
    if st.button("Re-check") or "health" not in st.session_state:
        st.session_state.health = check_all(settings)
    for c in st.session_state.health:
        st.markdown(f"{'✅' if c['ok'] else '❌'} **{c['name']}**")
        if not c["ok"]:
            st.caption(c["detail"])
    st.divider()
    st.caption(f"LLM: `{settings.ollama_model}` @ {settings.ollama_host}")
    st.caption(f"Whisper: `{settings.whisper_model}` · max audio {settings.max_audio_seconds}s")

# ----------------------------------------------------------------------------- main
st.title("Multi-Agent Accent Detection System")
tab_run, tab_hist = st.tabs(["Analyze", "History"])

with tab_run:
    st.write("Analyze English speech from a video link or a media file on your computer. Six cooperating agents will extract the audio, "
             "transcribe it, analyse the language, classify the accent, challenge the result, and write an explainable report.")
    input_mode = st.radio("Input source", ["Video URL", "Upload audio/video"], horizontal=True)
    url = None
    uploaded_file = None
    if input_mode == "Video URL":
        url = st.text_input("Video URL", placeholder="https://www.youtube.com/watch?v=...")
        go = st.button("Analyze accent", type="primary", disabled=not url.strip())
    else:
        uploaded_file = st.file_uploader(
            "Choose an audio or video file",
            type=sorted(ext.lstrip(".") for ext in SUPPORTED_UPLOAD_EXTENSIONS),
            max_upload_size=settings.max_download_mb,
            help=f"Maximum size: {settings.max_download_mb} MB. Audio is limited to the first {settings.max_audio_seconds} seconds.",
        )
        go = st.button("Analyze accent", type="primary", disabled=uploaded_file is None)

    if go:
        with st.status("Running the agents…", expanded=True) as status:
            def on_update(node: str, delta: dict) -> None:
                for t in delta.get("trace", []):
                    if t["status"] == "start":
                        continue
                    st.write(f"{STATUS_ICON.get(t['status'], '')} **{AGENT_LABELS.get(node, node)}** — {t['message']}")

            try:
                upload = (uploaded_file.name, uploaded_file.getvalue()) if uploaded_file else None
                result = run_analysis(url.strip() if url else None, settings=settings, db=db,
                                      on_update=on_update, uploaded_file=upload)
            except Exception as exc:  # noqa: BLE001
                status.update(label="Failed", state="error")
                st.error(f"Unexpected error: {exc}")
                st.stop()
            failed = result["report"].get("status") == "failed"
            status.update(label="Analysis failed" if failed else "Analysis complete", state="error" if failed else "complete", expanded=False)
        st.session_state.result = result

    result = st.session_state.get("result")
    if result:
        st.divider()
        download_complete_pdf(
            result["report"], str(result.get("run_id", "x")),
            result.get("segments", []), trace_from_state(result),
        )
        render_report(
            result["report"], result.get("segments", []), trace_from_state(result),
            f"current-{result.get('run_id', 'latest')}",
        )
        downloads(result["report"], result.get("report_markdown", ""), str(result.get("run_id", "x")))

with tab_hist:
    runs = db.list_runs(100)
    if not runs:
        st.info("No analyses yet. Run one in the Analyze tab.")
    else:
        df = pd.DataFrame(runs)
        df["confidence"] = df["confidence"].map(lambda c: f"{c:.0%}" if pd.notna(c) else "")
        st.dataframe(df[["id", "created_at", "url", "status", "detected_accent", "confidence", "validation_status", "attempts"]],
                     width="stretch", hide_index=True)
        chosen = st.selectbox("Open a past run", [r["id"] for r in runs], format_func=lambda i: f"Run #{i}")
        bundle = db.get_run_bundle(chosen)
        if bundle and bundle["report"]:
            download_complete_pdf(
                bundle["report"], f"h{chosen}", bundle["segments"], bundle["events"],
            )
            render_report(bundle["report"], bundle["segments"], bundle["events"], f"history-{chosen}")
            downloads(bundle["report"], bundle["run"].get("report_markdown") or "", f"h{chosen}")
        if st.button("Delete this run"):
            db.delete_run(chosen)
            st.rerun()
