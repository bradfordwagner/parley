"""History records keep the session's folder and transcript (M8), and older databases migrate."""

from __future__ import annotations

import sqlite3

from parley.history import History

OLD_SCHEMA = """
CREATE TABLE history (
    id TEXT PRIMARY KEY, played_at REAL NOT NULL, repo TEXT NOT NULL, session TEXT NOT NULL,
    kind TEXT NOT NULL, via TEXT NOT NULL, voice TEXT NOT NULL, text TEXT NOT NULL,
    original TEXT NOT NULL, audio TEXT, timings TEXT
);
INSERT INTO history VALUES ('old', 1.0, 'api', 's', 'stop', 'trim', 'say', 'api: Old.', 'Old.', NULL, NULL);
"""


def test_m7_database_gains_empty_cwd_and_transcript(tmp_path):
    db = sqlite3.connect(tmp_path / "history.db")
    db.executescript(OLD_SCHEMA)
    db.close()
    h = History(tmp_path)
    old = h.get("old")
    assert old.cwd == "" and old.transcript_path == "" and old.text == "api: Old."
    h.record(id="new", repo="api", session="s", kind="stop", via="model", voice="say", text="api: New.",
             original="New.", audio=None, cwd="/home/u/src/api", transcript_path="/home/u/.claude/projects/x.jsonl")
    new = h.get("new")
    assert new.cwd == "/home/u/src/api" and new.transcript_path.endswith("x.jsonl")
    h.close()
    History(tmp_path).close()  # opening again doesn't try to add the columns twice
