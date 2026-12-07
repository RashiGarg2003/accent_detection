"""SQLite persistence: runs, agent events, transcripts."""
from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

SCHEMA_FILE = Path(__file__).resolve().parent.parent / "db" / "schema.sql"


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class Database:
    def __init__(self, path: Path | str):
        self.path = Path(path)

    @contextmanager
    def _conn(self):
        conn = sqlite3.connect(self.path, timeout=15)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        try:
            yield conn
            conn.commit()
        finally:
            conn.close()

    def init(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._conn() as c:
            c.executescript(SCHEMA_FILE.read_text(encoding="utf-8"))

    # ---------------------------------------------------------------- runs
    def create_run(self, url: str) -> int:
        with self._conn() as c:
            cur = c.execute("INSERT INTO runs (url, status, created_at) VALUES (?, 'running', ?)", (url, _now()))
            return int(cur.lastrowid)

    def log_event(self, run_id: int | None, agent: str, status: str, message: str = "", payload: Any = None) -> None:
        if run_id is None:
            return
        with self._conn() as c:
            c.execute(
                "INSERT INTO agent_events (run_id, agent, status, message, payload_json, created_at) VALUES (?,?,?,?,?,?)",
                (run_id, agent, status, message, json.dumps(payload, default=str) if payload is not None else None, _now()),
            )

    def save_transcript(self, run_id: int | None, language: str, probability: float, text: str, segments: list[dict]) -> None:
        if run_id is None:
            return
        with self._conn() as c:
            c.execute(
                "INSERT OR REPLACE INTO transcripts (run_id, language, language_probability, text, segments_json) VALUES (?,?,?,?,?)",
                (run_id, language, probability, text, json.dumps(segments)),
            )

    def finish_run(self, run_id: int, report: dict | None, markdown: str | None, error: str | None = None) -> None:
        report = report or {}
        failed = bool(error) or report.get("status") == "failed"
        with self._conn() as c:
            c.execute(
                """UPDATE runs SET status=?, finished_at=?, detected_accent=?, confidence=?, validation_status=?,
                   attempts=?, error=?, report_json=?, report_markdown=? WHERE id=?""",
                (
                    "failed" if failed else "completed",
                    _now(),
                    report.get("detected_accent"),
                    report.get("confidence"),
                    report.get("metadata", {}).get("validation_status"),
                    report.get("metadata", {}).get("attempts"),
                    error or (report.get("error") or {}).get("message"),
                    json.dumps(report, default=str),
                    markdown,
                    run_id,
                ),
            )

    # ------------------------------------------------------------- queries
    def list_runs(self, limit: int = 50) -> list[dict]:
        with self._conn() as c:
            rows = c.execute(
                "SELECT id, created_at, url, status, detected_accent, confidence, validation_status, attempts, error "
                "FROM runs ORDER BY id DESC LIMIT ?",
                (limit,),
            ).fetchall()
        return [dict(r) for r in rows]

    def get_events(self, run_id: int) -> list[dict]:
        with self._conn() as c:
            rows = c.execute("SELECT agent, status, message, payload_json, created_at FROM agent_events WHERE run_id=? ORDER BY id", (run_id,)).fetchall()
        return [dict(r) for r in rows]

    def get_run_bundle(self, run_id: int) -> dict | None:
        with self._conn() as c:
            run = c.execute("SELECT * FROM runs WHERE id=?", (run_id,)).fetchone()
            if run is None:
                return None
            tr = c.execute("SELECT * FROM transcripts WHERE run_id=?", (run_id,)).fetchone()
        run = dict(run)
        return {
            "run": run,
            "report": json.loads(run["report_json"]) if run.get("report_json") else None,
            "transcript": dict(tr) if tr else None,
            "segments": json.loads(tr["segments_json"]) if tr and tr["segments_json"] else [],
            "events": self.get_events(run_id),
        }

    def delete_run(self, run_id: int) -> None:
        with self._conn() as c:
            c.execute("DELETE FROM runs WHERE id=?", (run_id,))
