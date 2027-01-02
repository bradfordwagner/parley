"""Played-line history in SQLite (~/.parley/data/history.db), for the replay TUI.

One row per line the player is playing or has finished (a failed line's row is removed): when, which repo and
session, the spoken sentence, the original message, the clip and its word timings.
Clips live next to the spool as audio/<id>.mp3 (+ .json timings); the row points
at them. Rows and their clips are pruned together after PARLEY_HISTORY_DAYS.
"""

from __future__ import annotations

import json
import re
import sqlite3
import time
from dataclasses import asdict, dataclass
from pathlib import Path

MAX_ORIGINAL_CHARS = 20_000
MAX_LIMIT = 10_000  # lines in one answer; `parley goto` searches this many

SCHEMA = """
CREATE TABLE IF NOT EXISTS history (
    id          TEXT PRIMARY KEY,   -- the item id (job id, or rollup-<id>)
    played_at   REAL NOT NULL,      -- unix seconds
    repo        TEXT NOT NULL,
    session     TEXT NOT NULL,
    kind        TEXT NOT NULL,      -- stop | notify | rollup
    via         TEXT NOT NULL,      -- model | trim
    voice       TEXT NOT NULL,      -- the voice model that made the clip (kokoro, qwen-0.6b, ...) | say
    text        TEXT NOT NULL,      -- the sentence that was spoken
    original    TEXT NOT NULL,      -- the message it came from (capped)
    audio       TEXT,               -- clip file name in audio/, or NULL
    timings     TEXT,               -- JSON [{"word","start","end"}], or NULL
    cwd         TEXT NOT NULL DEFAULT '',            -- the session's folder (threads find the repo)
    transcript_path TEXT NOT NULL DEFAULT '',        -- the session transcript (thread seed)
    tmux        TEXT NOT NULL DEFAULT ''             -- JSON: tmux session, window, pane (TUI callback)
);
CREATE INDEX IF NOT EXISTS history_played_at ON history (played_at DESC);
CREATE INDEX IF NOT EXISTS history_repo ON history (repo, played_at DESC);
"""


def clip_id(id: str) -> str:
    """A line's id as its section clips' names spell it (h-<this>-s1)."""
    return re.sub(r"[^A-Za-z0-9_.-]", "_", id)[:80]


@dataclass
class Entry:
    id: str
    played_at: float
    repo: str
    session: str
    kind: str
    via: str
    voice: str
    text: str
    original: str
    audio: str | None
    timings: list[dict] | None
    cwd: str = ""
    transcript_path: str = ""
    tmux: dict[str, str] | None = None

    def summary(self) -> dict:
        """The list view: everything except the (long) original message and timings."""
        d = asdict(self)
        d.pop("original")
        d.pop("timings")
        d["has_audio"] = self.audio is not None
        return d


class History:
    def __init__(self, data_dir: Path):
        self.data_dir = data_dir
        self.audio_dir = data_dir / "audio"
        self.audio_dir.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(data_dir / "history.db", check_same_thread=False)
        self.db.row_factory = sqlite3.Row
        self.db.executescript(SCHEMA)
        self._migrate()
        self.db.commit()

    def _migrate(self) -> None:
        """Add columns that newer versions record; older rows get empty values."""
        have = {r["name"] for r in self.db.execute("PRAGMA table_info(history)")}
        for col in ("cwd", "transcript_path", "tmux"):  # M8, M10
            if col not in have:
                self.db.execute(f"ALTER TABLE history ADD COLUMN {col} TEXT NOT NULL DEFAULT ''")

    def close(self) -> None:
        self.db.close()

    def record(
        self, *, id: str, repo: str, session: str, kind: str, via: str, voice: str,
        text: str, original: str, audio: Path | None, played_at: float | None = None,
        cwd: str = "", transcript_path: str = "", tmux: dict[str, str] | None = None,
    ) -> Entry:
        timings = None
        if audio is not None:
            meta = audio.with_suffix(".json")
            try:
                timings = json.loads(meta.read_text()).get("timings")
            except (OSError, ValueError):
                timings = None
        entry = Entry(
            id=id, played_at=played_at or time.time(), repo=repo, session=session, kind=kind,
            via=via, voice=voice, text=text, original=(original or "")[:MAX_ORIGINAL_CHARS],
            audio=audio.name if audio is not None else None, timings=timings,
            cwd=cwd or "", transcript_path=transcript_path or "",
            tmux=tmux or None,
        )
        self.db.execute(
            "INSERT OR REPLACE INTO history (id, played_at, repo, session, kind, via, voice, text, original,"
            " audio, timings, cwd, transcript_path, tmux) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (entry.id, entry.played_at, entry.repo, entry.session, entry.kind, entry.via, entry.voice,
             entry.text, entry.original, entry.audio, json.dumps(timings) if timings is not None else None,
             entry.cwd, entry.transcript_path, json.dumps(entry.tmux) if entry.tmux else ""),
        )
        self.db.commit()
        return entry

    def delete(self, *ids: str) -> None:
        self.db.executemany("DELETE FROM history WHERE id=?", [(i,) for i in ids])
        self.db.commit()

    def _unlink_clips(self, id: str, audio: str | None) -> None:
        """Remove a line's clip and its full-message clip, with their timings."""
        for name in (audio, f"{id}.full.mp3"):
            if name:
                p = self.audio_dir / name
                p.unlink(missing_ok=True)
                p.with_suffix(".json").unlink(missing_ok=True)

    def clips(self, ids: list[str]) -> dict[str, str | None]:
        """The clip name of each of these lines that exists, for `unlink_lines`."""
        rows = (self.db.execute("SELECT id, audio FROM history WHERE id=?", (id,)).fetchone() for id in ids)
        return {r["id"]: r["audio"] for r in rows if r}

    def unlink_lines(self, lines: dict[str, str | None]) -> None:
        """Remove every clip made from these lines, section clips (h-<id>-*) too. Touches only
        files, so it can run in a thread: thousands of lines take seconds."""
        for id, audio in lines.items():
            self._unlink_clips(id, audio)
        gone = {clip_id(id) for id in lines}
        for p in self.audio_dir.glob("h-*") if gone else ():
            # h-<id>-said, h-<id>-s2, h-<id>-ss2, then the speed and voice. An id has "-" in it too.
            if any(p.name[2:m.start()] in gone for m in re.finditer(r"-(?=(said|ss?\d+)[-.])", p.name)):
                p.unlink(missing_ok=True)

    def set_audio(self, id: str, audio: Path, timings: list[dict]) -> None:
        self.db.execute("UPDATE history SET audio=?, timings=? WHERE id=?", (audio.name, json.dumps(timings), id))
        self.db.commit()

    def _entry(self, row: sqlite3.Row) -> Entry:
        d = dict(row)
        d["timings"] = json.loads(d["timings"]) if d["timings"] else None
        d["tmux"] = json.loads(d["tmux"]) if d["tmux"] else None
        return Entry(**d)

    def get(self, id: str) -> Entry | None:
        row = self.db.execute("SELECT * FROM history WHERE id=?", (id,)).fetchone()
        return self._entry(row) if row else None

    def list(self, repo: str | None = None, query: str | None = None, limit: int = 100,
             cwd: str | None = None, under: str | None = None, through: str | None = None) -> list[Entry]:
        where, args = "FROM history WHERE 1=1", []
        if repo:
            where += " AND repo = ?"
            args.append(repo)
        if cwd:
            where += " AND cwd = ?"
            args.append(cwd)
        if under:
            # That folder or below it. Compared as text, not with LIKE: "_" and "%" are
            # ordinary in paths, and the "/" keeps /a/api from matching /a/api-v2.
            under = under.rstrip("/") or "/"  # a trailing "/" must not lose the folder itself
            inside = under.rstrip("/") + "/"
            where += " AND (cwd = ? OR substr(cwd, 1, length(?)) = ?)"
            args += [under, inside, inside]
        if query:
            where += " AND (text LIKE ? OR original LIKE ?)"
            args += [f"%{query}%", f"%{query}%"]
        limit = max(1, min(limit, MAX_LIMIT))
        if through:  # long enough a list to hold this line too, if it passes the filters
            row = self.db.execute(f"SELECT played_at {where} AND id = ?", [*args, through]).fetchone()
            if row:
                newer = self.db.execute(f"SELECT COUNT(*) {where} AND played_at >= ?", [*args, row["played_at"]])
                limit = max(limit, min(newer.fetchone()[0], MAX_LIMIT))
        rows = self.db.execute(f"SELECT * {where} ORDER BY played_at DESC LIMIT ?", [*args, limit])
        return [self._entry(r) for r in rows]

    def audio_path(self, entry: Entry) -> Path | None:
        if entry.audio is None:
            return None
        p = self.audio_dir / entry.audio
        return p if p.exists() else None

    def prune(self, days: float, now: float | None = None) -> int:
        """Delete rows older than `days`, with their clips (and any full-message clips)."""
        cutoff = (now or time.time()) - days * 86400
        old = self.db.execute("SELECT id, audio FROM history WHERE played_at < ?", (cutoff,)).fetchall()
        for row in old:
            self._unlink_clips(row["id"], row["audio"])
        self.db.execute("DELETE FROM history WHERE played_at < ?", (cutoff,))
        self.db.commit()
        return len(old)
