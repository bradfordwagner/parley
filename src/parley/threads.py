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

Each thread names its backend (`Backends`): `local`, the MLX thread server, or
`gateway:<model>`, a model behind an opt-in OpenAI-compatible AI gateway such as
LiteLLM. A thread can switch between them; its spoken summaries come from the
same model that answers.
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
from .llm import LLMError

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
        "description": "Run a read-only git command in the repo: status (changed and untracked files), log, diff, show or blame.",
        "parameters": {"type": "object", "properties": {
            "cmd": {"type": "string", "enum": ["status", "log", "diff", "show", "blame"]},
            "args": {"type": "array", "items": {"type": "string"}},
        }, "required": ["cmd"]}}},
    {"type": "function", "function": {
        "name": "search_transcript",
        "description": "Search the coding session's transcript for turns mentioning a phrase.",
        "parameters": {"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]}}},
]

GIT_ALLOWED = {"status", "log", "diff", "show", "blame"}
# Options that write files or run programs, even in a read-only subcommand.
# --no-index (diff) and --contents / --ignore-revs-file (blame) read files outside the repo.
_GIT_BLOCKED_LONG = ("--output", "--ext-diff", "--textconv", "--config", "--exec", "--upload-pack",
                     "--open-files-in-pager", "--no-index", "--contents", "--ignore-revs-file")
_GIT_BLOCKED = re.compile(r"^(" + "|".join(_GIT_BLOCKED_LONG) + r"|-c$|-O)")


# `status -v` prints the staged diff, which can run a textconv filter; status has no --no-textconv.
# git accepts any unique prefix (--v, --ve), and --verbose is the only status option starting --v.
_STATUS_VERBOSE = re.compile(r"^(-[^-]*v|--v)")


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
    _fit_seed(seed, budget)
    return layers + seed


SEED_NAMES = ("heard + full message", "transcript", "git")


def _fit_seed(seed: list[Layer], budget: int) -> None:
    """Cut the largest layer first, so a huge diff can't push out the message."""
    while sum(x.tokens for x in seed) > budget and seed:
        big = max(seed, key=lambda x: x.tokens)
        over = sum(x.tokens for x in seed) - budget
        big.text = cut(big.text, max(200, big.tokens - over - 20), " to fit the seed")
        if big.tokens <= 220:
            break


def refit_context(context: list[dict], window: int) -> list[dict]:
    """A thread's stored context, its seed cut again to fit a smaller window (a switch from a
    large gateway window back to the local model): the system prompt can't be trimmed per turn."""
    layers = [Layer(c["name"], c["source"], c["text"]) for c in context]
    _fit_seed([x for x in layers if x.name in SEED_NAMES], int(window * SEED_SHARE))
    return [x.to_dict() for x in layers]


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
            if _git_arg_blocked(a) or "\n" in a or (cmd == "status" and _STATUS_VERBOSE.match(a)):
                return f"refused: option {a!r} is not allowed"
        if cmd == "status":  # status has no --no-color; turn color off through config instead
            out = git_text(self.root, "-c", "color.status=false", "status", "--short", "--branch", *args)
            return cut(out or "(no output)", self.max_tokens)
        if cmd in ("log", "diff", "show"):
            safety = ["--no-ext-diff", "--no-textconv"]
        else:
            safety = ["--no-textconv"]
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
    context         TEXT NOT NULL,         -- JSON [Layer], the snapshot the thread started with
    model           TEXT NOT NULL DEFAULT 'local'  -- backend: local | gateway:<model>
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
    model: str = "local"

    def summary(self) -> dict:
        d = asdict(self)
        d.pop("context")
        return d


class Store:
    def __init__(self, data_dir: Path):
        self.db = sqlite3.connect(data_dir / "history.db", check_same_thread=False)
        self.db.row_factory = sqlite3.Row
        self.db.executescript(SCHEMA)
        cols = {r[1] for r in self.db.execute("PRAGMA table_info(threads)")}
        if "model" not in cols:  # threads from before M9 ran on the local model
            self.db.execute("ALTER TABLE threads ADD COLUMN model TEXT NOT NULL DEFAULT 'local'")
        self.db.commit()

    def close(self) -> None:
        self.db.close()

    def create(self, *, repo: str, history_id: str, heard: str, cwd: str, transcript_path: str,
               window: int, context: list[Layer], model: str = "local") -> Thread:
        now = time.time()
        t = Thread(uuid.uuid4().hex[:12], now, now, repo, history_id, heard, cwd, transcript_path, "",
                   window, [x.to_dict() for x in context], model)
        self.db.execute(
            "INSERT INTO threads (id, created_at, updated_at, repo, history_id, heard, cwd, transcript_path,"
            " title, window, context, model) VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
            (t.id, t.created_at, t.updated_at, t.repo, t.history_id, t.heard, t.cwd, t.transcript_path,
             t.title, t.window, json.dumps(t.context), t.model),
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

    def set_model(self, thread_id: str, model: str, window: int, context: list[dict] | None = None) -> Thread | None:
        """Switch the backend that answers the next turn; the window (and, when given, the context
        refitted to it) follows the new model."""
        if context is not None:
            self.db.execute("UPDATE threads SET model=?, window=?, context=? WHERE id=?",
                            (model, window, json.dumps(context), thread_id))
        else:
            self.db.execute("UPDATE threads SET model=?, window=? WHERE id=?", (model, window, thread_id))
        self.db.commit()
        return self.get(thread_id)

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


LOCAL = "local"
GATEWAY = "gateway:"
# A closed think block, or one cut off by max_tokens (no closing tag): never speak reasoning.
_THINK = re.compile(r"<think>.*?(?:</think>|$)", re.DOTALL)
REMOTE_REASONING_ROOM = 2048


class ThreadModel:
    """Streaming OpenAI-style chat with tools: the MLX thread server, or a model behind an AI gateway.

    Local (`remote=False`): `model` is "default_model" (whatever the server loaded) and thinking is
    switched with Qwen's `chat_template_kwargs`. Remote: the gateway's model name, a bearer key and
    an optional proxy (Compose's gateway relay); the thinking switch is sent until the gateway
    refuses it for that model."""

    def __init__(self, url: str, *, model: str = "default_model", api_key: str = "", proxy: str = "",
                 remote: bool = False, label: str = "", max_window: int = 0, transport=None, host_header: str = ""):
        self.url = url.rstrip("/")
        self.model = model
        self.remote = remote
        self.label = label or ("local" if not remote else model)
        self.max_window = max_window
        headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        if host_header:
            # Through the http relay the URL names gateway-relay; a name-based proxy in front of
            # the gateway needs the real host.
            headers["Host"] = host_header
        headers = headers or None
        self._client = httpx.AsyncClient(timeout=httpx.Timeout(300.0, connect=CONNECT_TIMEOUT_S),
                                         headers=headers, proxy=None if transport else (proxy or None),
                                         transport=transport)
        self._window: int | None = None
        self.thinking_switch = True  # send chat_template_kwargs until a gateway refuses it

    async def close(self) -> None:
        await self._client.aclose()

    async def ping(self) -> bool:
        try:
            return (await self._client.get(f"{self.url}/v1/models", timeout=3.0 if self.remote else 1.0)).status_code == 200
        except httpx.HTTPError:
            return False

    async def list_models(self) -> list[str]:
        """Model names the endpoint serves (a gateway's configured models). Raises httpx.HTTPError."""
        r = await self._client.get(f"{self.url}/v1/models", timeout=5.0)
        r.raise_for_status()
        return [m["id"] for m in r.json().get("data", []) if isinstance(m, dict) and m.get("id")]

    def _mine(self, name) -> bool:
        # A gateway lists every model it serves; only this one's numbers count. MLX serves one.
        return not self.remote or name == self.model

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
                    if self._mine(m.get("model_name")):
                        found = info.get("max_input_tokens") or info.get("max_tokens")
                    if found:
                        break
        except (httpx.HTTPError, ValueError, AttributeError):
            pass
        if not found:
            try:
                r = await self._client.get(f"{self.url}/v1/models", timeout=2.0)
                for m in r.json().get("data", []) if r.status_code == 200 else []:
                    if self._mine(m.get("id")):
                        found = m.get("context_length") or m.get("max_model_len") or m.get("context_window")
                    if found:
                        break
            except (httpx.HTTPError, ValueError, AttributeError):
                pass
        if found:
            try:
                self._window = int(found)
                if self.max_window:
                    # A 1M window would make every tool result and seed share huge (and costly).
                    self._window = min(self._window, self.max_window)
                return self._window
            except (TypeError, ValueError):
                pass
        return int(hint) if hint else DEFAULT_WINDOW

    def _body(self, messages: list[dict], *, thinking: bool, max_tokens: int, stream: bool) -> dict:
        body = {"model": self.model, "messages": messages, "max_tokens": max_tokens, "stream": stream}
        if stream:
            body["stream_options"] = {"include_usage": True}
        if self.thinking_switch:
            # Qwen3.5's chat template reads this; mlx_lm.server passes it through, and so does
            # LiteLLM to an OpenAI-compatible backend. A gateway that refuses it turns it off.
            body["chat_template_kwargs"] = {"enable_thinking": thinking}
        return body

    def _refused_switch(self, status: int, text: str) -> bool:
        """The gateway refused chat_template_kwargs: stop sending it to this model, and retry."""
        if self.remote and self.thinking_switch and status in (400, 422) and \
                ("chat_template_kwargs" in text or "UnsupportedParams" in text):
            self.thinking_switch = False
            return True
        return False

    async def chat(self, system: str, user: str, *, max_tokens: int = 60, timeout: float = 20.0,
                   thinking: bool = False) -> str:
        """One plain completion (spoken summaries, the conclusion). Raises LLMError, also for an empty reply."""
        if self.remote and not thinking:
            # Not every gateway model can switch thinking off, and a reasoning model spends its
            # max_tokens thinking first: leave room for that, or the answer comes back empty.
            max_tokens += REMOTE_REASONING_ROOM
        msgs = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        try:
            for _ in range(2):
                body = self._body(msgs, thinking=thinking, max_tokens=max_tokens, stream=False)
                body["temperature"] = 0.0
                r = await self._client.post(f"{self.url}/v1/chat/completions", json=body,
                                            timeout=httpx.Timeout(timeout, connect=CONNECT_TIMEOUT_S))
                if not self._refused_switch(r.status_code, r.text):
                    break
            if r.status_code != 200:
                raise httpx.HTTPStatusError(f"model server returned {r.status_code}: {r.text[:300]}", request=r.request, response=r)
            text = r.json()["choices"][0]["message"]["content"]
            if not isinstance(text, str):
                raise ValueError("no text in reply")
        except (httpx.HTTPError, ValueError, KeyError, IndexError, TypeError) as exc:
            raise LLMError(f"{type(exc).__name__}: {exc}") from exc
        text = _THINK.sub("", text)
        if "</think>" in text:  # thinking templates that open the block themselves send only the close
            text = text.rsplit("</think>", 1)[1]
        text = text.strip()
        if not text:
            raise LLMError("the model returned no text (out of tokens while reasoning?)")
        return text

    async def stream(self, messages: list[dict], *, tools: list | None, thinking: bool, max_tokens: int) -> AsyncIterator[dict]:
        """Yields {"reasoning": str} / {"content": str} deltas, then {"tool_calls": [...], "finish": str, "usage": {}}."""
        calls: dict[int, dict] = {}
        finish, usage = "", {}
        for attempt in range(2):
            body = self._body(messages, thinking=thinking, max_tokens=max_tokens, stream=True)
            if tools:
                body["tools"] = tools
            async with self._client.stream("POST", f"{self.url}/v1/chat/completions", json=body) as r:
                if r.status_code != 200:
                    text = (await r.aread()).decode(errors="replace")
                    if attempt == 0 and self._refused_switch(r.status_code, text):
                        continue
                    raise httpx.HTTPStatusError(f"model server returned {r.status_code}: {text[:300]}", request=r.request, response=r)
                async for d in self._deltas(r, calls):
                    if "usage" in d:
                        usage = d["usage"]
                    elif "finish" in d:
                        finish = d["finish"]
                    else:
                        yield d
                break
        out = [calls[k] for k in sorted(calls)]
        for i, c in enumerate(out):
            c["id"] = c["id"] or f"call_{i}"
        yield {"tool_calls": out, "finish": finish, "usage": usage}

    @staticmethod
    async def _deltas(r: httpx.Response, calls: dict[int, dict]) -> AsyncIterator[dict]:
        """Content and reasoning deltas from one SSE response; tool-call fragments go into `calls`.
        Also yields {"usage": ...} and {"finish": ...} for the caller to keep."""
        async for line in r.aiter_lines():
            if not line.startswith("data: ") or line.strip() == "data: [DONE]":
                continue
            try:
                chunk = json.loads(line[6:])
            except ValueError:
                continue
            if chunk.get("usage"):
                yield {"usage": chunk["usage"]}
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
                    yield {"finish": choice["finish_reason"]}


# --- the engine ----------------------------------------------------------------------------


class Backends:
    """The models a thread can run on: `local` (the MLX thread server) and, when PARLEY_GATEWAY_URL
    is set, `gateway:<model>` for each model the gateway serves. One client per backend, reused."""

    def __init__(self, settings, local_url: str):
        self.s = settings
        self.local_url = local_url
        self._models: dict[str, ThreadModel] = {}
        self._gateway: ThreadModel | None = None
        self._prices: dict[str, tuple[float, float]] | None = None
        self.transport = None  # tests: an httpx transport standing in for the servers

    @property
    def gateway_host(self) -> str:
        # In Compose an http (or on-the-Mac) gateway's URL points at the relay; the override passes
        # the real host so the picker and badges name where the text actually goes.
        from urllib.parse import urlsplit
        if getattr(self.s, "gateway_host", ""):
            return self.s.gateway_host
        return (urlsplit(self.s.gateway_url).hostname or "") if self.s.gateway_url else ""

    def _gw(self, model: str = "") -> ThreadModel:
        host_header = ""
        if getattr(self.s, "gateway_host", ""):
            from urllib.parse import urlsplit
            port = urlsplit(self.s.gateway_url).port
            host = f"[{self.s.gateway_host}]" if ":" in self.s.gateway_host else self.s.gateway_host
            host_header = host if port in (None, 80) else f"{host}:{port}"
        return ThreadModel(self.s.gateway_url, model=model, api_key=self.s.gateway_api_key,
                           proxy=self.s.gateway_proxy, remote=True, label=model,
                           max_window=self.s.gateway_max_window, transport=self.transport,
                           host_header=host_header)

    def get(self, spec: str) -> ThreadModel:
        """The client for a backend spec. KeyError if the spec names a backend that isn't configured."""
        if spec in self._models:
            return self._models[spec]
        if spec == LOCAL and self.s.threads_local:
            m = ThreadModel(self.local_url, label=Path(self.s.thread_model).name or LOCAL, transport=self.transport)
        elif spec.startswith(GATEWAY) and self.s.gateway_url and spec[len(GATEWAY):]:
            m = self._gw(spec[len(GATEWAY):])
        else:
            raise KeyError(spec)
        self._models[spec] = m
        return m

    async def gateway_models(self) -> list[str]:
        """The gateway's models: PARLEY_GATEWAY_MODELS if set, else what it lists. [] when unreachable."""
        if not self.s.gateway_url:
            return []
        if self.s.gateway_models:
            return list(self.s.gateway_models)
        if self._gateway is None:
            self._gateway = self._gw()
        try:
            return await self._gateway.list_models()
        except (httpx.HTTPError, ValueError, KeyError, TypeError, AttributeError):
            return [self.s.gateway_model] if self.s.gateway_model else []

    async def check(self) -> dict:
        """The gateway as parleyd reaches it (through gateway-relay): for `parley status`."""
        if not self.s.gateway_url:
            return {"configured": False, "ok": False, "detail": "not configured"}
        if self._gateway is None:
            self._gateway = self._gw()
        host = self.gateway_host
        try:
            n = len(await self._gateway.list_models())
        except httpx.HTTPStatusError as exc:
            code = exc.response.status_code
            why = "key refused (PARLEY_GATEWAY_API_KEY)" if code in (401, 403) else f"HTTP {code}"
            return {"configured": True, "ok": False, "detail": f"{host}: {why}"}
        except (httpx.HTTPError, ValueError, KeyError, TypeError, AttributeError) as exc:
            return {"configured": True, "ok": False, "detail": f"{host}: {type(exc).__name__}"}
        return {"configured": True, "ok": True, "detail": f"{host}: {n} models"}

    async def prices(self) -> dict[str, tuple[float, float]]:
        """Per-model prices the gateway reports, in dollars per million input and output tokens.
        LiteLLM's /model/info carries input_cost_per_token and output_cost_per_token; a gateway
        without that endpoint, or a model without prices, is simply left out."""
        if not self.s.gateway_url:
            return {}
        if self._prices is None:
            if self._gateway is None:
                self._gateway = self._gw()
            found: dict[str, tuple[float, float]] = {}
            try:
                r = await self._gateway._client.get(f"{self._gateway.url}/model/info", timeout=5.0)
                if r.status_code >= 500 or r.status_code in (401, 403, 429):
                    return {}  # transient or a key problem: not cached, try again next time
                for m in r.json().get("data", []) if r.status_code == 200 else []:
                    info = m.get("model_info") or {}
                    i, o = info.get("input_cost_per_token"), info.get("output_cost_per_token")
                    if m.get("model_name") and isinstance(i, (int, float)) and isinstance(o, (int, float)):
                        found.setdefault(m["model_name"], (i * 1e6, o * 1e6))
            except (httpx.HTTPError, ValueError, AttributeError):
                return {}  # not cached: try again next time the picker opens
            self._prices = found
        return self._prices

    async def choices(self) -> list[dict]:
        """Local first, then the gateway's models. `cost` is what the picker shows next to each one."""
        out = []
        if self.s.threads_local:
            out.append({"spec": LOCAL, "label": self.get(LOCAL).label, "remote": False, "host": "",
                        "cost": "free · stays on this Mac"})
        names = await self.gateway_models()
        prices = await self.prices() if names else {}
        for name in names:
            p = prices.get(name)
            cost = f"${p[0]:.2f} in / ${p[1]:.2f} out per 1M tokens" if p else "price not listed by the gateway"
            out.append({"spec": GATEWAY + name, "label": name, "remote": True, "host": self.gateway_host, "cost": cost})
        return out

    async def default(self) -> str | None:
        """New threads run locally when a local thread model exists; otherwise on the gateway."""
        if self.s.threads_local:
            return LOCAL
        # Never a gateway model the developer didn't name: nothing goes out unchosen.
        return GATEWAY + self.s.gateway_model if self.s.gateway_model else None

    async def close(self) -> None:
        for m in [*self._models.values(), *([self._gateway] if self._gateway else [])]:
            await m.close()


@dataclass
class Pending:
    folder: str
    path: str
    future: asyncio.Future
    request_id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])


class Engine:
    """Runs turns. One turn at a time per thread; a permission request pauses the turn."""

    def __init__(self, store: Store, model, granted_fn, speak_summary=None):
        self.store = store
        # A Backends (each thread runs on its own backend), or one model for every thread (tests, bench).
        self.model = model
        self.granted_fn = granted_fn          # () -> list[Path], read fresh each turn
        self.speak_summary = speak_summary    # async (reply, model) -> str | None: the reply's spoken line
        self.pending: dict[str, Pending] = {}
        self.locks: dict[str, asyncio.Lock] = {}

    def model_for(self, thread: Thread):
        return self.model.get(thread.model) if isinstance(self.model, Backends) else self.model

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
        try:
            model = self.model_for(thread)
        except KeyError:
            yield Event("error", {"message": f"this thread's model ({thread.model}) isn't configured; pick another with ctrl+g"})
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
            step_t0 = time.monotonic()
            thinking_s = 0.0  # this step's thinking time: to its last reasoning delta, kept in the turn's meta
            try:
                async for d in model.stream(msgs, tools=use_tools, thinking=True,
                                                 max_tokens=settings.thinking_budget + settings.reply_tokens):
                    if "reasoning" in d:
                        reasoning += d["reasoning"]
                        thinking_s = round(time.monotonic() - step_t0, 1)
                        yield Event("thinking", {"delta": d["reasoning"], "tokens": tokens(reasoning),
                                                 "elapsed": thinking_s})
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
                    async for d in model.stream(msgs, tools=use_tools, thinking=False, max_tokens=settings.reply_tokens):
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
                self.store.add(thread_id, Turn(0, "assistant", content.strip(), reasoning, calls,
                                               meta={"thinking_s": thinking_s} if reasoning else {}))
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
            label = getattr(model, "label", "")
            reply = self.store.add(thread_id, Turn(0, "assistant", content.strip(), reasoning,
                                                   meta={"capped": capped, "model": label,
                                                         **({"thinking_s": thinking_s} if reasoning else {})}))
            said = None
            if self.speak_summary is not None and reply.content:
                said = await self.speak_summary(reply.content, model)
            if said:
                self.store.update_meta(thread_id, reply.n, said=said)
                yield Event("summary", {"turn": reply.n, "text": said})
            usage = result.get("usage") or {}
            yield Event("done", {"turn": reply.n, "capped": capped, "steps": steps, "model": label,
                                 "seconds": round(time.monotonic() - started, 1),
                                 "context_tokens": usage.get("prompt_tokens") or sum(tokens(json.dumps(m)) for m in msgs),
                                 "window": thread.window})
            return


CONCLUSION_PROMPT = (
    "Write a short hand-off note (under 100 words) for the developer to paste into their main coding "
    "session. First state what was decided in this conversation, each decision with its file:line "
    "evidence. A decision is anything the developer stated or agreed to (\"let's keep X\", \"go with Y\", "
    "\"yes, do that\"). Take decisions only from what was said here; never invent one. If nothing was decided, start with \"No decision yet.\" and give the key findings "
    "instead. End with anything still open, if there is something. Plain sentences: no greeting, "
    "no headings, no markdown lists."
)


CONCLUSION_BUDGET = 6000  # tokens of dialogue; the whole thread window ran the 9B out of GPU memory
DEAD_MLX = "generation thread died"


def conclusion_dialogue(turns: list[Turn], budget_tokens: int = CONCLUSION_BUDGET) -> str:
    """What was said in the thread, newest kept: the developer's and the model's own words only.
    Tool results and repo snapshots stay out; the replies already cite the file:line they found."""
    said = [f"{'Developer' if t.role == 'user' else 'Assistant'}: {t.content.strip()}"
            for t in turns if t.role in ("user", "assistant") and (t.content or "").strip()]
    out: list[str] = []
    used = 0
    for line in reversed(said):
        n = tokens(line)
        if used + n > budget_tokens:
            if not out:  # one reply bigger than the budget: keep its end
                out.append("…" + line[-budget_tokens * 3:])
            break
        out.append(line)
        used += n
    return "\n\n".join(reversed(out))


async def conclusion(model: ThreadModel, thread: Thread, turns: list[Turn]) -> str:
    """One short completion, no tools, no thinking: the hand-off note `ctrl+y` copies to the clipboard."""
    dialogue = conclusion_dialogue(turns)
    if not dialogue:
        raise LLMError("nothing has been said in this thread yet")
    try:
        return await model.chat(CONCLUSION_PROMPT, f"The conversation:\n\n{dialogue}", max_tokens=400, timeout=180.0)
    except LLMError as exc:
        if DEAD_MLX in str(exc):
            raise LLMError("the MLX thread server crashed (out of GPU memory?); run: parley restart mlx-thread") from exc
        raise
