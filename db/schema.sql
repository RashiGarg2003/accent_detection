-- SQLite schema for the Accent Detection Agent.
-- NOTE: the database is an implementation addition (the architecture diagram had none);
-- it stores run history, per-agent events and transcripts.

CREATE TABLE IF NOT EXISTS runs (
    id                INTEGER PRIMARY KEY AUTOINCREMENT,
    url               TEXT    NOT NULL,
    status            TEXT    NOT NULL DEFAULT 'running',   -- running | completed | failed
    created_at        TEXT    NOT NULL,
    finished_at       TEXT,
    detected_accent   TEXT,
    confidence        REAL,
    validation_status TEXT,
    attempts          INTEGER,
    error             TEXT,
    report_json       TEXT,
    report_markdown   TEXT
);

CREATE TABLE IF NOT EXISTS agent_events (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id       INTEGER NOT NULL REFERENCES runs(id) ON DELETE CASCADE,
    agent        TEXT    NOT NULL,
    status       TEXT    NOT NULL,                          -- start | ok | warn | retry | error
    message      TEXT,
    payload_json TEXT,
    created_at   TEXT    NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_events_run ON agent_events(run_id);

CREATE TABLE IF NOT EXISTS transcripts (
    run_id               INTEGER PRIMARY KEY REFERENCES runs(id) ON DELETE CASCADE,
    language             TEXT,
    language_probability REAL,
    text                 TEXT,
    segments_json        TEXT
);
