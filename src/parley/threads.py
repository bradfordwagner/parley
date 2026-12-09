"""Deep-dive threads: context layers, the read-only tool loop, the thread store.

A thread starts from a played line (or a repo) and talks to the thread model
through the OpenAI-style chat API. Its context is built from fixed layers, in a
fixed order, and stored with the thread so a resumed thread sees the same thing:

    1 parley's thread prompt     4 project CLAUDE.md files, repo root down to cwd
    2 your thread rules          5 <repo>/.parley/thread.md
      (~/.parley/thread.md,      6 the seed: heard line, full message, transcript
       sent by the TUI)            turns, git log -5 and git diff
    (3, the global ~/.claude/CLAUDE.md, is never loaded; see the design doc.)

Tools only read: files and grep inside granted folders (roots.py), allowlisted
git subcommands, and the session transcript. A path outside every granted folder
raises a permission request, which the TUI answers (granting restarts parleyd to
mount the folder, so the turn is asked again afterwards).

Every turn, thinking, tool call and result is saved as it happens. A turn streams
as events (`Event`), which parleyd sends to the TUI as NDJSON.
"""

from __future__ import annotations

import asyncio
import json
import os
import re
import sqlite3
import subprocess
import time
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import AsyncIterator

import httpx

from . import roots

CHARS_PER_TOKEN = 4  # rough, for budgets; Qwen's tokenizer averages a little under this on English
DEFAULT_WINDOW = 32_768
TOOL_SHARE = 0.125        # one tool result may use this share of the window (4k tokens at 32k)
SEED_SHARE = 0.5          # the whole seed is capped at half the window
TRANSCRIPT_TURNS = 12
GIT_TIMEOUT_S = 10
GREP_MAX_LINES = 200
READ_MAX_BYTES = 8_000_000  # read_file looks this far into a file for a line range
CONNECT_TIMEOUT_S = 2.0

PROMPT = """You are parley's deep-dive assistant. The developer heard a short spoken summary of a \
coding session and wants to dig into it. Answer from evidence: the context below and what your \
tools read. You can only read; you cannot change files, run programs or use the network, so \
never offer to.

- Use tools before answering questions about code. Cite files as path:line.
- Write for listening as well as reading: plain sentences, short paragraphs. Use a markdown \
heading for each separate point when the answer has more than one.
- If the evidence does not answer the question, say what is missing.
- Never invent file contents, commands or results."""

CAPPED_NOTE = "The tool-step limit for this turn is reached. Answer now with what you have, and say what you could not check."

TOOLS = [
    {"type": "function", "function": {
        "name": "read_file",
        "description": "Read a text file inside the repo. Paths are relative to the repo root, or absolute.",
        "parameters": {"type": "object", "properties": {
            "path": {"type": "string"},
            "start": {"type": "integer", "description": "first line, 1-based (optional)"},
            "end": {"type": "integer", "description": "last line, inclusive (optional)"},
        }, "required": ["path"]}}},
    {"type": "function", "function": {
        "name": "grep",
        "description": "Search the repo with ripgrep (regular expression). Returns path:line:text.",
        "parameters": {"type": "object", "properties": {
            "pattern": {"type": "string"},
            "glob": {"type": "string", "description": "limit to files matching this glob, e.g. *.py (optional)"},
        }, "required": ["pattern"]}}},
    {"type": "function", "function": {
        "name": "git",
        "description": "Run a read-only git command in the repo: log, diff, show or blame.",
        "parameters": {"type": "object", "properties": {
            "cmd": {"type": "string", "enum": ["log", "diff", "show", "blame"]},
            "args": {"type": "array", "items": {"type": "string"}},
        }, "required": ["cmd"]}}},
    {"type": "function", "function": {
        "name": "search_transcript",
        "description": "Search the coding session's transcript for turns mentioning a phrase.",
        "parameters": {"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]}}},
]

GIT_ALLOWED = {"log", "diff", "show", "blame"}
# Options that write files or run programs, even in a read-only subcommand.
# --no-index (diff) and --contents / --ignore-revs-file (blame) read files outside the repo.
_GIT_BLOCKED_LONG = ("--output", "--ext-diff", "--textconv", "--config", "--exec", "--upload-pack",
                     "--open-files-in-pager", "--no-index", "--contents", "--ignore-revs-file")
_GIT_BLOCKED = re.compile(r"^(" + "|".join(_GIT_BLOCKED_LONG) + r"|-c$|-O)")


def _git_arg_blocked(arg: str) -> bool:
    """A blocked option, also when abbreviated: git accepts unique prefixes such as --outp=x."""
    if _GIT_BLOCKED.match(arg):
        return True
    if arg.startswith("--") and len(arg) > 3:
        name = arg.split("=", 1)[0]
        return any(b.startswith(name) for b in _GIT_BLOCKED_LONG)
    return False


def tokens(text: str) -> int:
    return (len(text) + CHARS_PER_TOKEN - 1) // CHARS_PER_TOKEN


def cut(text: str, max_tokens: int, note: str = "") -> str:
    limit = max_tokens * CHARS_PER_TOKEN
    if len(text) <= limit:
        return text
    return text[:limit].rstrip() + f"\n… cut at {max_tokens} tokens{note}"


# --- settings sent by the TUI ------------------------------------------------------------


@dataclass
class TurnSettings:
    """Per-request settings (the TUI keeps them in ~/.parley/settings.json)."""
    tool_steps: int = 8
    thinking_budget: int = 4096
    reply_tokens: int = 1536

    @classmethod
    def from_dict(cls, d: dict | None) -> "TurnSettings":
        d = d or {}
        def num(key, default, lo, hi):
            try:
                return max(lo, min(hi, int(d.get(key, default))))
            except (TypeError, ValueError):
                return default
        return cls(
            tool_steps=num("tool_steps", 8, 1, 32),
            thinking_budget=num("thinking_budget", 4096, 256, 32768),
            reply_tokens=num("reply_tokens", 1536, 128, 8192),
        )


# --- the session transcript --------------------------------------------------------------


def transcript_turns(path: str) -> list[dict]:
    """[{"n", "role", "text"}] from a Claude Code JSONL transcript; [] if unreadable."""
    out: list[dict] = []
    try:
        fh = open(path, "rb")
    except OSError:
        return out
    with fh:
        for raw in fh:
            try:
                entry = json.loads(raw)
            except ValueError:
                continue
            if not isinstance(entry, dict) or entry.get("type") not in ("user", "assistant"):
                continue
            msg = entry.get("message")
            content = msg.get("content") if isinstance(msg, dict) else None
            if isinstance(content, str):
                text = content
            elif isinstance(content, list):
                text = "\n".join(c.get("text", "") for c in content if isinstance(c, dict) and c.get("type") == "text")
            else:
                text = ""
            if text.strip():
                out.append({"n": len(out) + 1, "role": entry["type"], "text": text.strip()})
    return out


# --- context layers ----------------------------------------------------------------------


@dataclass
class Layer:
    name: str
    source: str
    text: str

    @property
    def tokens(self) -> int:
        return tokens(self.text)

    def to_dict(self) -> dict:
        return {"name": self.name, "source": self.source, "tokens": self.tokens, "text": self.text}


def _read_text(p: Path, max_chars: int = 40_000) -> str:
    try:
        return p.read_text(errors="replace")[:max_chars]
    except OSError:
        return ""


def _resolve_imports(text: str, base: Path, granted: list[Path]) -> str:
    """Inline `@path` lines (Claude Code memory imports), one level deep, only inside granted folders."""
    def sub(m: re.Match) -> str:
        target = roots.inside((base / m.group(1)).expanduser(), granted)
        if target is None or not target.is_file():
            return m.group(0)
        return _read_text(target, 20_000)
    return re.sub(r"(?m)^@(\S+)\s*$", sub, text)


def memory_files(root: Path, cwd: Path, granted: list[Path]) -> list[Path]:
    """CLAUDE.md, .claude/CLAUDE.md and CLAUDE.local.md from the repo root down to cwd."""
    root, cwd = Path(os.path.realpath(root)), Path(os.path.realpath(cwd))
    if cwd != root and root not in cwd.parents:
        cwd = root
    chain = [root] + [p for p in reversed(cwd.parents) if root in p.parents] + ([cwd] if cwd != root else [])
    out = []
    for d in chain:
        for name in ("CLAUDE.md", ".claude/CLAUDE.md", "CLAUDE.local.md"):
            p = d / name
            if p.is_file() and roots.inside(p, granted):
                out.append(p)
    return out


def git_text(root: Path, *args: str, timeout: float = GIT_TIMEOUT_S) -> str:
    """Run git read-only in `root`. Never raises; errors come back as text."""
    env = {
        **{k: v for k, v in os.environ.items() if k in ("PATH", "HOME", "LANG", "LC_ALL")},
        "GIT_OPTIONAL_LOCKS": "0",        # never write index or lock files (the mount is read-only)
        "GIT_CONFIG_NOSYSTEM": "1",
        "GIT_CONFIG_GLOBAL": os.devnull,
        "GIT_TERMINAL_PROMPT": "0",
        "GIT_PAGER": "cat",
    }
    cmd = [
        "git", "-c", f"safe.directory={root}", "-c", "core.fsmonitor=false", "-c", "core.hooksPath=/dev/null",
        "-c", "diff.external=", "--no-pager", *args,
    ]
    try:
        r = subprocess.run(cmd, cwd=root, env=env, capture_output=True, text=True, timeout=timeout, errors="replace")
    except (OSError, subprocess.TimeoutExpired) as exc:
        return f"git failed: {type(exc).__name__}"
    return r.stdout if r.returncode == 0 else f"git exited {r.returncode}: {r.stderr.strip()[:500]}"


def build_context(
    *, granted: list[Path], window: int, heard: str = "", original: str = "", repo: str = "",
    cwd: str = "", transcript_path: str = "", user_rules: str = "",
) -> list[Layer]:
    """The context layers for a new thread (or a re-seed), in order."""
    granted = [Path(os.path.realpath(g)) for g in granted]
    layers = [Layer("parley thread prompt", "built in, v1", PROMPT)]
    if user_rules.strip():
        layers.append(Layer("your thread rules", "~/.parley/thread.md", user_rules.strip()))
    root = None
    if cwd:
        inside = roots.inside(cwd, granted)
        if inside is not None:
            root = roots.repo_root(inside) or next(g for g in granted if inside == g or g in inside.parents)
            if roots.inside(root, granted) is None:  # the git root sits above the granted folder
                root = next(g for g in granted if inside == g or g in inside.parents)
    if root is not None:
        for p in memory_files(root, Path(cwd), granted):
            name = "project CLAUDE.md" if p.parent == root else "folder CLAUDE.md"
            layers.append(Layer(name, str(p), _resolve_imports(_read_text(p), p.parent, granted)))
        rules = root / ".parley" / "thread.md"
        if rules.is_file():
            layers.append(Layer("repo thread rules", str(rules), _read_text(rules)))
    budget = int(window * SEED_SHARE)
    seed: list[Layer] = []
    if heard or original:
        seed.append(Layer("heard + full message", "history", f"Spoken line: {heard}\n\nFull message:\n{original}".strip()))
    turns = transcript_turns(transcript_path) if transcript_path else []
    if turns:
        last = turns[-TRANSCRIPT_TURNS:]
        text = "\n\n".join(f"[turn {t['n']}, {t['role']}]\n{t['text']}" for t in last)
        seed.append(Layer("transcript", f"last {len(last)} turns · {Path(transcript_path).name}", text))
    if root is not None:
        log = git_text(root, "log", "-5", "--stat", "--no-color", "--no-ext-diff")
        diff = git_text(root, "diff", "--no-color", "--no-ext-diff", "--no-textconv")
        seed.append(Layer("git", f"log -5 · diff · {root}", f"$ git log -5 --stat\n{log}\n$ git diff\n{diff}"))
    # Fit the seed: cut the largest layer first, so a huge diff can't push out the message.
    while sum(x.tokens for x in seed) > budget and seed:
        big = max(seed, key=lambda x: x.tokens)
        over = sum(x.tokens for x in seed) - budget
        big.text = cut(big.text, max(200, big.tokens - over - 20), " to fit the seed")
        if big.tokens <= 220:
            break
    return layers + seed


# --- tools -------------------------------------------------------------------------------


class PermissionNeeded(Exception):
    """A tool reached into a folder that isn't granted. `folder` is what to ask for."""

    def __init__(self, folder: Path, path: str):
        super().__init__(f"{folder} is not granted")
        self.folder = folder
        self.path = path


@dataclass
class Tools:
    granted: list[Path]
    root: Path | None
    transcript_path: str
    window: int
    loaded_memory: set[str] = field(default_factory=set)

    @property
    def max_tokens(self) -> int:
        return max(500, int(self.window * TOOL_SHARE))

    def _path(self, raw: str) -> Path:
        raw = (raw or "").strip()
        if not raw or "\x00" in raw:
            raise ValueError("refused: empty path")
        p = Path(raw).expanduser()
        if not p.is_absolute():
            if self.root is None:
                raise ValueError("refused: no repo for this thread; give an absolute path")
            p = self.root / p
        real = roots.inside(p, self.granted)
        if real is not None:
            return real
        # Outside every granted folder: ask, if it is something that could be granted.
        # In Compose an ungranted folder isn't mounted, so it may not exist here: ask anyway
        # (the TUI checks it, and finds the git repo, on the host before granting).
        target = Path(os.path.realpath(p))
        base = target if target.is_dir() else target.parent
        if not target.exists() and base == roots.host_home():
            base = target  # an unseen ~/notes is more likely a folder than a file in $HOME
        folder = roots.repo_root(base) or base
        try:
            roots.validate(folder, must_exist=False)
        except roots.RootError as exc:
            raise ValueError(f"refused: {exc}") from None
        raise PermissionNeeded(folder, raw)

    def _memory_note(self, real: Path) -> str:
        """Nested CLAUDE.md files met for the first time (as Claude Code adds them)."""
        if self.root is None:
            return ""
        notes = []
        d = real if real.is_dir() else real.parent
        chain = [p for p in [d, *d.parents] if p == self.root or self.root in p.parents]
        for folder in reversed(chain):
            for name in ("CLAUDE.md", "CLAUDE.local.md"):
                f = folder / name
                key = str(f)
                if f.is_file() and key not in self.loaded_memory and roots.inside(f, self.granted):
                    self.loaded_memory.add(key)
                    notes.append(f"\n\n[folder rules from {f}]\n{_read_text(f, 8000)}")
        return "".join(notes)

    def run(self, name: str, args: dict) -> str:
        """The tool's text result. Raises PermissionNeeded; every other problem is returned as text."""
        try:
            if name == "read_file":
                return self.read_file(str(args.get("path", "")), args.get("start"), args.get("end"))
            if name == "grep":
                return self.grep(str(args.get("pattern", "")), args.get("glob"))
            if name == "git":
                return self.git(str(args.get("cmd", "")), args.get("args") or [])
            if name == "search_transcript":
                return self.search_transcript(str(args.get("query", "")))
            return f"refused: no tool named {name!r}"
        except PermissionNeeded:
            raise
        except ValueError as exc:
            return str(exc)
        except Exception as exc:  # noqa: BLE001  a tool error is an answer, not a crash
            return f"tool failed: {type(exc).__name__}: {exc}"

    def read_file(self, raw: str, start=None, end=None) -> str:
        real = self._path(raw)
        if real.is_dir():
            names = sorted(p.name + ("/" if p.is_dir() else "") for p in real.iterdir())[:300]
            return f"{real} is a folder:\n" + "\n".join(names)
        # Read far enough that a line range can reach past the first screenful; only the
        # range asked for is returned, and that is cut to the tool share below.
        with open(real, "rb") as fh:
            data = fh.read(READ_MAX_BYTES + 1)
        if b"\x00" in data[:4096]:
            return f"refused: {real} looks binary"
        more = len(data) > READ_MAX_BYTES
        lines = data[:READ_MAX_BYTES].decode(errors="replace").splitlines()
        a = max(1, int(start or 1))
        b = min(len(lines), int(end or len(lines)))
        body = "\n".join(f"{i}\t{lines[i - 1]}" for i in range(a, b + 1))
        total = f"{len(lines)}+ (the rest is past {READ_MAX_BYTES // 1_000_000} MB)" if more else str(len(lines))
        return cut(f"{real} lines {a}-{b} of {total}\n{body}", self.max_tokens, "; ask for a line range") + self._memory_note(real)

    def grep(self, pattern: str, glob=None) -> str:
        if self.root is None:
            return "refused: no repo for this thread"
        if not pattern:
            return "refused: empty pattern"
        cmd = ["rg", "--no-config", "--line-number", "--no-heading", "--color=never", "--max-count=20",
               "--max-filesize=1M", "--", pattern, "."]
        if glob:
            cmd[1:1] = ["--glob", str(glob)]
        try:
            r = subprocess.run(cmd, cwd=self.root, capture_output=True, text=True, timeout=GIT_TIMEOUT_S, errors="replace")
        except FileNotFoundError:
            return "tool failed: ripgrep (rg) is not installed"
        except subprocess.TimeoutExpired:
            return "tool failed: search took too long; narrow the pattern or add a glob"
        if r.returncode == 1:
            return "no matches"
        if r.returncode != 0:
            return f"grep failed: {r.stderr.strip()[:300]}"
        lines = r.stdout.splitlines()
        more = f"\n… {len(lines) - GREP_MAX_LINES} more lines" if len(lines) > GREP_MAX_LINES else ""
        return cut("\n".join(lines[:GREP_MAX_LINES]) + more, self.max_tokens)

    def git(self, cmd: str, args: list) -> str:
        if self.root is None:
            return "refused: no repo for this thread"
        if cmd not in GIT_ALLOWED:
            return f"refused: only {', '.join(sorted(GIT_ALLOWED))} are allowed"
        if not isinstance(args, list) or not all(isinstance(a, str) for a in args):
            return "refused: args must be a list of strings"
        for a in args:
            if _git_arg_blocked(a) or "\n" in a:
                return f"refused: option {a!r} is not allowed"
        safety = ["--no-ext-diff", "--no-textconv"] if cmd in ("log", "diff", "show") else ["--no-textconv"]
        return cut(git_text(self.root, cmd, "--no-color", *safety, *args) or "(no output)", self.max_tokens)

    def search_transcript(self, query: str) -> str:
        if not self.transcript_path:
            return "no transcript for this thread"
        q = query.strip().lower()
        if not q:
            return "refused: empty query"
        hits = [t for t in transcript_turns(self.transcript_path) if q in t["text"].lower()]
        if not hits:
            return "no matching turns"
        parts = []
        for t in hits[-8:]:
            text = t["text"]
            i = text.lower().find(q)
            snippet = text[max(0, i - 300): i + 500]
            parts.append(f"[turn {t['n']}, {t['role']}] …{snippet}…")
        return cut(f"{len(hits)} matching turns, newest shown last:\n\n" + "\n\n".join(parts), self.max_tokens)


# --- the store ---------------------------------------------------------------------------

SCHEMA = """
CREATE TABLE IF NOT EXISTS threads (
    id              TEXT PRIMARY KEY,
    created_at      REAL NOT NULL,
    updated_at      REAL NOT NULL,
    repo            TEXT NOT NULL,
    history_id      TEXT NOT NULL DEFAULT '',
    heard           TEXT NOT NULL DEFAULT '',
    cwd             TEXT NOT NULL DEFAULT '',
    transcript_path TEXT NOT NULL DEFAULT '',
    title           TEXT NOT NULL DEFAULT '',
    window          INTEGER NOT NULL,
    context         TEXT NOT NULL          -- JSON [Layer], the snapshot the thread started with
);
CREATE INDEX IF NOT EXISTS threads_updated ON threads (updated_at DESC);
CREATE INDEX IF NOT EXISTS threads_history ON threads (history_id);
CREATE TABLE IF NOT EXISTS thread_turns (
    thread_id   TEXT NOT NULL,
    n           INTEGER NOT NULL,
    created_at  REAL NOT NULL,
    role        TEXT NOT NULL,             -- user | assistant | tool | context
    content     TEXT NOT NULL DEFAULT '',
    reasoning   TEXT NOT NULL DEFAULT '',
    tool_calls  TEXT NOT NULL DEFAULT '',  -- JSON, assistant turns that called tools
    tool_call_id TEXT NOT NULL DEFAULT '',
    name        TEXT NOT NULL DEFAULT '',  -- tool name, for tool turns
    meta        TEXT NOT NULL DEFAULT '{}',-- JSON: spoken summary, timings, capped, section summaries
    PRIMARY KEY (thread_id, n)
);
"""


@dataclass
class Turn:
    n: int
    role: str
    content: str = ""
    reasoning: str = ""
    tool_calls: list | None = None
    tool_call_id: str = ""
    name: str = ""
    meta: dict = field(default_factory=dict)
    created_at: float = 0.0

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class Thread:
    id: str
    created_at: float
    updated_at: float
    repo: str
    history_id: str
    heard: str
    cwd: str
    transcript_path: str
    title: str
    window: int
    context: list[dict]

    def summary(self) -> dict:
        d = asdict(self)
        d.pop("context")
        return d


class Store:
    def __init__(self, data_dir: Path):
        self.db = sqlite3.connect(data_dir / "history.db", check_same_thread=False)
        self.db.row_factory = sqlite3.Row
        self.db.executescript(SCHEMA)
        self.db.commit()

    def close(self) -> None:
        self.db.close()

    def create(self, *, repo: str, history_id: str, heard: str, cwd: str, transcript_path: str,
               window: int, context: list[Layer]) -> Thread:
        now = time.time()
        t = Thread(uuid.uuid4().hex[:12], now, now, repo, history_id, heard, cwd, transcript_path, "",
                   window, [x.to_dict() for x in context])
        self.db.execute(
            "INSERT INTO threads VALUES (?,?,?,?,?,?,?,?,?,?,?)",
            (t.id, t.created_at, t.updated_at, t.repo, t.history_id, t.heard, t.cwd, t.transcript_path,
             t.title, t.window, json.dumps(t.context)),
        )
        self.db.commit()
        return t

    def _thread(self, row) -> Thread:
        d = dict(row)
        d["context"] = json.loads(d["context"])
        return Thread(**d)

    def get(self, thread_id: str) -> Thread | None:
        row = self.db.execute("SELECT * FROM threads WHERE id=?", (thread_id,)).fetchone()
        return self._thread(row) if row else None

    def list(self, repo: str | None = None, history_id: str | None = None, query: str | None = None,
             limit: int = 100) -> list[dict]:
        sql, args = "SELECT t.*, (SELECT COUNT(*) FROM thread_turns u WHERE u.thread_id=t.id AND u.role='user') AS turns FROM threads t WHERE 1=1", []
        if repo:
            sql += " AND t.repo=?"
            args.append(repo)
        if history_id:
            sql += " AND t.history_id=?"
            args.append(history_id)
        if query:
            sql += " AND (t.title LIKE ? OR EXISTS (SELECT 1 FROM thread_turns u WHERE u.thread_id=t.id AND u.content LIKE ?))"
            args += [f"%{query}%", f"%{query}%"]
        sql += " ORDER BY t.updated_at DESC LIMIT ?"
        args.append(max(1, min(limit, 1000)))
        out = []
        for row in self.db.execute(sql, args):
            d = dict(row)
            d.pop("context")
            out.append(d)
        return out

    def counts(self, history_ids: list[str]) -> dict[str, int]:
        if not history_ids:
            return {}
        marks = ",".join("?" * len(history_ids))
        rows = self.db.execute(f"SELECT history_id, COUNT(*) c FROM threads WHERE history_id IN ({marks}) GROUP BY history_id", history_ids)
        return {r["history_id"]: r["c"] for r in rows}

    def turns(self, thread_id: str) -> list[Turn]:
        out = []
        for r in self.db.execute("SELECT * FROM thread_turns WHERE thread_id=? ORDER BY n", (thread_id,)):
            out.append(Turn(n=r["n"], role=r["role"], content=r["content"], reasoning=r["reasoning"],
                            tool_calls=json.loads(r["tool_calls"]) if r["tool_calls"] else None,
                            tool_call_id=r["tool_call_id"], name=r["name"], meta=json.loads(r["meta"] or "{}"),
                            created_at=r["created_at"]))
        return out

    def add(self, thread_id: str, turn: Turn) -> Turn:
        row = self.db.execute("SELECT COALESCE(MAX(n), 0) FROM thread_turns WHERE thread_id=?", (thread_id,)).fetchone()
        turn.n = row[0] + 1
        turn.created_at = time.time()
        self.db.execute(
            "INSERT INTO thread_turns VALUES (?,?,?,?,?,?,?,?,?,?)",
            (thread_id, turn.n, turn.created_at, turn.role, turn.content, turn.reasoning,
             json.dumps(turn.tool_calls) if turn.tool_calls else "", turn.tool_call_id, turn.name, json.dumps(turn.meta)),
        )
        if turn.role == "user" and not self.db.execute("SELECT title FROM threads WHERE id=?", (thread_id,)).fetchone()[0]:
            self.db.execute("UPDATE threads SET title=? WHERE id=?", (turn.content.strip().splitlines()[0][:120] if turn.content.strip() else "", thread_id))
        self.db.execute("UPDATE threads SET updated_at=? WHERE id=?", (turn.created_at, thread_id))
        self.db.commit()
        return turn

    def update_meta(self, thread_id: str, n: int, **meta) -> dict:
        row = self.db.execute("SELECT meta FROM thread_turns WHERE thread_id=? AND n=?", (thread_id, n)).fetchone()
        if row is None:
            raise KeyError(n)
        merged = {**json.loads(row["meta"] or "{}"), **meta}
        self.db.execute("UPDATE thread_turns SET meta=? WHERE thread_id=? AND n=?", (json.dumps(merged), thread_id, n))
        self.db.commit()
        return merged

    def truncate_after(self, thread_id: str, n: int) -> None:
        """Drop turns after `n` (regenerate drops the last answer)."""
        self.db.execute("DELETE FROM thread_turns WHERE thread_id=? AND n>?", (thread_id, n))
        self.db.commit()

    def delete(self, thread_id: str) -> bool:
        self.db.execute("DELETE FROM thread_turns WHERE thread_id=?", (thread_id,))
        n = self.db.execute("DELETE FROM threads WHERE id=?", (thread_id,)).rowcount
        self.db.commit()
        return n > 0

    def prune(self, days: float, now: float | None = None) -> int:
        cutoff = (now or time.time()) - days * 86400
        old = [r["id"] for r in self.db.execute("SELECT id FROM threads WHERE updated_at < ?", (cutoff,))]
        for tid in old:
            self.delete(tid)
        return len(old)


# --- rendering a thread for the model ----------------------------------------------------

DROPPED = "[result dropped to save room; run the tool again if you need it]"


def system_text(context: list[dict]) -> str:
    rules = [c for c in context if c["name"] not in ("heard + full message", "transcript", "git")]
    seed = [c for c in context if c not in rules]
    parts = [rules[0]["text"]] if rules else [PROMPT]
    for c in rules[1:]:
        parts.append(f"## {c['name']} ({c['source']})\n{c['text']}")
    if seed:
        parts.append("# Context for this thread")
        for c in seed:
            parts.append(f"## {c['name']} ({c['source']})\n{c['text']}")
    return "\n\n".join(parts)


def messages_for(thread: Thread, turns: list[Turn], budget_tokens: int) -> list[dict]:
    """Chat messages within `budget_tokens`: old tool results go first, then the oldest exchanges."""
    msgs: list[dict] = [{"role": "system", "content": system_text(thread.context)}]
    body: list[dict] = []
    for t in turns:
        if t.role == "user":
            body.append({"role": "user", "content": t.content})
        elif t.role == "context":
            body.append({"role": "user", "content": f"Fresh snapshot of the repo and session (re-seed):\n\n{t.content}"})
        elif t.role == "assistant":
            m: dict = {"role": "assistant", "content": t.content}
            if t.tool_calls:
                m["tool_calls"] = t.tool_calls
            body.append(m)
        elif t.role == "tool":
            body.append({"role": "tool", "tool_call_id": t.tool_call_id, "name": t.name, "content": t.content})

    def size() -> int:
        return sum(tokens(json.dumps(m)) for m in msgs + body)

    i = 0
    while size() > budget_tokens and i < len(body) - 1:
        if body[i]["role"] == "tool" and body[i]["content"] != DROPPED:
            body[i] = {**body[i], "content": DROPPED}
        i += 1
    # Still too big: drop whole exchanges from the front, keeping the newest user turn.
    while size() > budget_tokens:
        users = [k for k, m in enumerate(body) if m["role"] == "user"]
        if len(users) < 2:
            break
        body = body[users[1]:]
    return msgs + body


# --- talking to the model ----------------------------------------------------------------


@dataclass
class Event:
    type: str  # thinking | text | tool_call | tool_result | permission | summary | done | error | status
    data: dict = field(default_factory=dict)

    def json(self) -> str:
        return json.dumps({"type": self.type, **self.data})


class ThreadModel:
    """Streaming OpenAI-style chat with tools, for the thread server (or any compatible endpoint)."""

    def __init__(self, url: str):
        self.url = url.rstrip("/")
        self._client = httpx.AsyncClient(timeout=httpx.Timeout(300.0, connect=CONNECT_TIMEOUT_S))
        self._window: int | None = None

    async def close(self) -> None:
        await self._client.aclose()

    async def ping(self) -> bool:
        try:
            return (await self._client.get(f"{self.url}/v1/models", timeout=1.0)).status_code == 200
        except httpx.HTTPError:
            return False

    async def window(self, hint: int | None = None) -> int:
        """The context window: the endpoint's own report, else the host's hint, else 32k."""
        if self._window:
            return self._window
        found = None
        try:
            r = await self._client.get(f"{self.url}/model/info", timeout=2.0)
            if r.status_code == 200:
                for m in r.json().get("data", []):
                    info = m.get("model_info") or {}
                    found = info.get("max_input_tokens") or info.get("max_tokens")
                    if found:
                        break
        except (httpx.HTTPError, ValueError, AttributeError):
            pass
        if not found:
            try:
                r = await self._client.get(f"{self.url}/v1/models", timeout=2.0)
                for m in r.json().get("data", []) if r.status_code == 200 else []:
                    found = m.get("context_length") or m.get("max_model_len") or m.get("context_window")
                    if found:
                        break
            except (httpx.HTTPError, ValueError, AttributeError):
                pass
        if found:
            try:
                self._window = int(found)
                return self._window
            except (TypeError, ValueError):
                pass
        return int(hint) if hint else DEFAULT_WINDOW

    async def stream(self, messages: list[dict], *, tools: list | None, thinking: bool, max_tokens: int) -> AsyncIterator[dict]:
        """Yields {"reasoning": str} / {"content": str} deltas, then {"tool_calls": [...], "finish": str, "usage": {}}."""
        body = {
            "model": "default_model",
            "messages": messages,
            "max_tokens": max_tokens,
            "stream": True,
            "stream_options": {"include_usage": True},
            "chat_template_kwargs": {"enable_thinking": thinking},
        }
        if tools:
            body["tools"] = tools
        calls: dict[int, dict] = {}
        finish, usage = "", {}
        async with self._client.stream("POST", f"{self.url}/v1/chat/completions", json=body) as r:
            if r.status_code != 200:
                text = (await r.aread()).decode(errors="replace")[:300]
                raise httpx.HTTPStatusError(f"model server returned {r.status_code}: {text}", request=r.request, response=r)
            async for line in r.aiter_lines():
                if not line.startswith("data: ") or line.strip() == "data: [DONE]":
                    continue
                try:
                    chunk = json.loads(line[6:])
                except ValueError:
                    continue
                if chunk.get("usage"):
                    usage = chunk["usage"]
                for choice in chunk.get("choices") or []:
                    delta = choice.get("delta") or {}
                    rz = delta.get("reasoning") or delta.get("reasoning_content")
                    if rz:
                        yield {"reasoning": rz}
                    if delta.get("content"):
                        yield {"content": delta["content"]}
                    for tc in delta.get("tool_calls") or []:
                        slot = calls.setdefault(tc.get("index", len(calls)), {"id": "", "type": "function", "function": {"name": "", "arguments": ""}})
                        if tc.get("id"):
                            slot["id"] = tc["id"]
                        fn = tc.get("function") or {}
                        if fn.get("name"):
                            slot["function"]["name"] += fn["name"]
                        if fn.get("arguments"):
                            args = fn["arguments"]
                            slot["function"]["arguments"] += args if isinstance(args, str) else json.dumps(args)
                    if choice.get("finish_reason"):
                        finish = choice["finish_reason"]
        out = [calls[k] for k in sorted(calls)]
        for i, c in enumerate(out):
            c["id"] = c["id"] or f"call_{i}"
        yield {"tool_calls": out, "finish": finish, "usage": usage}


# --- the engine ----------------------------------------------------------------------------


@dataclass
class Pending:
    folder: str
    path: str
    future: asyncio.Future
    request_id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])


class Engine:
    """Runs turns. One turn at a time per thread; a permission request pauses the turn."""

    def __init__(self, store: Store, model: ThreadModel, granted_fn, speak_summary=None):
        self.store = store
        self.model = model
        self.granted_fn = granted_fn          # () -> list[Path], read fresh each turn
        self.speak_summary = speak_summary    # async (reply) -> str | None: the 4B model's spoken line
        self.pending: dict[str, Pending] = {}
        self.locks: dict[str, asyncio.Lock] = {}

    def tools_for(self, thread: Thread) -> Tools:
        granted = [Path(os.path.realpath(g)) for g in self.granted_fn()]
        root = None
        if thread.cwd:
            inside = roots.inside(thread.cwd, granted)
            if inside is not None:
                g = next(x for x in granted if inside == x or x in inside.parents)
                r = roots.repo_root(inside)
                root = r if r is not None and roots.inside(r, granted) else g
        loaded = {c["source"] for c in thread.context if "CLAUDE" in c["name"]}
        return Tools(granted, root, thread.transcript_path, thread.window, loaded)

    def answer(self, thread_id: str, request_id: str, answer: str) -> bool:
        p = self.pending.get(thread_id)
        if p is None or request_id != p.request_id or p.future.done():
            return False
        p.future.set_result(answer)
        return True

    async def turn(self, thread_id: str, text: str | None, settings: TurnSettings, regenerate: bool = False) -> AsyncIterator[Event]:
        lock = self.locks.setdefault(thread_id, asyncio.Lock())
        if lock.locked():
            yield Event("error", {"message": "this thread is already answering"})
            return
        async with lock:
            async for ev in self._turn(thread_id, text, settings, regenerate):
                yield ev

    async def _turn(self, thread_id: str, text: str | None, settings: TurnSettings, regenerate: bool) -> AsyncIterator[Event]:
        thread = self.store.get(thread_id)
        if thread is None:
            yield Event("error", {"message": "no such thread"})
            return
        turns = self.store.turns(thread_id)
        if regenerate:
            users = [t for t in turns if t.role == "user"]
            if not users:
                yield Event("error", {"message": "nothing to regenerate"})
                return
            self.store.truncate_after(thread_id, users[-1].n)
        elif text is not None and text.strip():
            self.store.add(thread_id, Turn(0, "user", text.strip()))
        else:
            yield Event("error", {"message": "empty message"})
            return
        tools = self.tools_for(thread)
        started = time.monotonic()
        steps = 0
        capped = False
        while True:
            turns = self.store.turns(thread_id)
            budget = thread.window - settings.reply_tokens - settings.thinking_budget
            msgs = messages_for(thread, turns, max(2000, budget))
            if capped:
                msgs.append({"role": "user", "content": CAPPED_NOTE})
            use_tools = None if capped else TOOLS
            reasoning, content, result = "", "", {}
            thinking = True
            try:
                async for d in self.model.stream(msgs, tools=use_tools, thinking=True,
                                                 max_tokens=settings.thinking_budget + settings.reply_tokens):
                    if "reasoning" in d:
                        reasoning += d["reasoning"]
                        yield Event("thinking", {"delta": d["reasoning"], "tokens": tokens(reasoning),
                                                 "elapsed": round(time.monotonic() - started, 1)})
                        if tokens(reasoning) > settings.thinking_budget:
                            thinking = False
                            break
                    elif "content" in d:
                        content += d["content"]
                        yield Event("text", {"delta": d["content"]})
                    else:
                        result = d
                if not thinking:
                    # Over the thinking budget: ask again without thinking, keeping what it thought as a note.
                    yield Event("status", {"message": "thinking budget reached; answering now"})
                    content, result = "", {}
                    async for d in self.model.stream(msgs, tools=use_tools, thinking=False, max_tokens=settings.reply_tokens):
                        if "content" in d:
                            content += d["content"]
                            yield Event("text", {"delta": d["content"]})
                        elif "tool_calls" in d:
                            result = d
            except (httpx.HTTPError, OSError) as exc:
                yield Event("error", {"message": f"the thread model isn't answering ({type(exc).__name__}: {exc})"[:300]})
                return
            calls = result.get("tool_calls") or []
            if calls and not capped:
                self.store.add(thread_id, Turn(0, "assistant", content.strip(), reasoning, calls))
                for call in calls:
                    fn = call.get("function") or {}
                    name = fn.get("name", "")
                    try:
                        args = json.loads(fn.get("arguments") or "{}")
                        if not isinstance(args, dict):
                            raise ValueError
                    except ValueError:
                        args = {}
                    steps += 1
                    yield Event("tool_call", {"id": call["id"], "name": name, "args": args, "step": steps,
                                              "max": settings.tool_steps})
                    t0 = time.monotonic()
                    output = None
                    while output is None:
                        try:
                            output = await asyncio.to_thread(tools.run, name, args)
                        except PermissionNeeded as need:
                            fut = asyncio.get_running_loop().create_future()
                            p = Pending(str(need.folder), need.path, fut)
                            self.pending[thread_id] = p
                            yield Event("permission", {"request_id": p.request_id, "folder": str(need.folder),
                                                       "name": need.folder.name, "path": need.path,
                                                       "why": f"the model asked for {need.path}"})
                            try:
                                answer = await fut
                            finally:
                                self.pending.pop(thread_id, None)
                            if answer == "granted":
                                tools = self.tools_for(thread)  # the list changed under us (dev runs)
                                if roots.inside(need.path if Path(need.path).is_absolute() else (tools.root or Path("/")) / need.path, tools.granted) is None:
                                    output = "refused: folder granted, but parleyd must restart to mount it; ask again after that"
                            else:
                                output = "refused: folder not granted"
                    self.store.add(thread_id, Turn(0, "tool", output, tool_call_id=call["id"], name=name))
                    yield Event("tool_result", {"id": call["id"], "name": name, "tokens": tokens(output),
                                                "result": output[:2000],
                                                "seconds": round(time.monotonic() - t0, 2),
                                                "refused": output.startswith("refused")})
                if steps >= settings.tool_steps:
                    capped = True
                continue
            reply = self.store.add(thread_id, Turn(0, "assistant", content.strip(), reasoning, meta={"capped": capped}))
            said = None
            if self.speak_summary is not None and reply.content:
                said = await self.speak_summary(reply.content)
            if said:
                self.store.update_meta(thread_id, reply.n, said=said)
                yield Event("summary", {"turn": reply.n, "text": said})
            usage = result.get("usage") or {}
            yield Event("done", {"turn": reply.n, "capped": capped, "steps": steps,
                                 "seconds": round(time.monotonic() - started, 1),
                                 "context_tokens": usage.get("prompt_tokens") or sum(tokens(json.dumps(m)) for m in msgs),
                                 "window": thread.window})
            return


CONCLUSION_PROMPT = (
    "Write a short hand-off note (under 90 words) for the developer to paste into their main coding "
    "session. State what this thread found, with file:line references, and any open point. "
    "No greeting, no headings, no markdown lists."
)


async def conclusion(model: ThreadModel, thread: Thread, turns: list[Turn]) -> str:
    """One turn, no tools, no thinking: the hand-off note `y` copies to the clipboard."""
    msgs = messages_for(thread, turns, max(2000, thread.window - 600))
    msgs.append({"role": "user", "content": CONCLUSION_PROMPT})
    out = ""
    async for d in model.stream(msgs, tools=None, thinking=False, max_tokens=400):
        out += d.get("content", "")
    return out.strip()
