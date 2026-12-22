"""The spool: one JSON file per job, and the rules for which job is spoken next.

Layout under the spool folder:
    tmp/    jobs being written (then renamed into queue/, so readers never see half a file)
    queue/  waiting jobs, named <epoch_ms>-<session>.json, so sorted order is arrival order
    bad/    files that failed to parse

What gets said next is decided by plan(): staleness, per-session coalescing,
notify priority and the backlog roll-up (rules in docs/design.md, "Multi-session
queueing").
"""

from __future__ import annotations

import json
import os
import re
import time
from dataclasses import dataclass, field
from pathlib import Path

KINDS = ("stop", "notify")
_SAFE = re.compile(r"[^A-Za-z0-9_-]")


def now_ms() -> int:
    return int(time.time() * 1000)


@dataclass
class Job:
    ts: int
    session: str
    repo: str
    kind: str
    cwd: str = ""
    transcript_path: str = ""
    text: str = ""
    tmux: dict[str, str] = field(default_factory=dict)  # where the session runs, for the TUI's callback
    path: Path | None = field(default=None, compare=False, repr=False)

    @property
    def id(self) -> str:
        return self.path.stem if self.path else f"{self.ts}-{self.session}"

    def to_json(self) -> str:
        return json.dumps(
            {
                "ts": self.ts,
                "session": self.session,
                "repo": self.repo,
                "kind": self.kind,
                "cwd": self.cwd,
                "transcript_path": self.transcript_path,
                "text": self.text,
                "tmux": self.tmux,
            }
        )

    @classmethod
    def from_file(cls, path: Path) -> "Job":
        data = json.loads(path.read_text())
        job = cls(
            ts=int(data["ts"]),
            session=str(data["session"]),
            repo=str(data["repo"]),
            kind=str(data["kind"]),
            cwd=str(data.get("cwd", "")),
            transcript_path=str(data.get("transcript_path", "")),
            text=str(data.get("text", "")),
            tmux={str(k): str(v) for k, v in data["tmux"].items()} if isinstance(data.get("tmux"), dict) else {},
            path=path,
        )
        if job.kind not in KINDS:
            raise ValueError(f"unknown kind {job.kind!r}")
        return job


class Spool:
    def __init__(self, root: Path, ttl_s: int = 90, notify_ttl_s: int = 600, max_backlog: int = 4):
        self.root = root
        self.max_backlog = max_backlog
        self.tmp = root / "tmp"
        self.queue = root / "queue"
        self.bad = root / "bad"
        self.ttl_ms = {"stop": ttl_s * 1000, "notify": notify_ttl_s * 1000}
        for d in (self.tmp, self.queue, self.bad):
            d.mkdir(parents=True, exist_ok=True)

    def add(self, job: Job) -> Job:
        """Write a job atomically: tmp/ first, then rename into queue/."""
        if job.kind not in KINDS:
            raise ValueError(f"unknown kind {job.kind!r}")
        session = _SAFE.sub("_", job.session)[:64] or "unknown"
        name = f"{job.ts:013d}-{session}.json"
        tmp = self.tmp / name
        tmp.write_text(job.to_json())
        final = self.queue / name
        n = 1
        while final.exists():  # same ms, same session: keep both
            # "~" is outside _SAFE and sorts after ".json", so the later job stays later.
            final = self.queue / f"{job.ts:013d}-{session}~{n:04d}.json"
            n += 1
        os.replace(tmp, final)
        job.path = final
        return job

    def pending(self) -> list[Path]:
        return sorted(self.queue.glob("*.json"))

    def pending_jobs(self) -> list[Job]:
        """Every parseable waiting job, in arrival order; touches nothing."""
        return self._load(apply=False)

    def remove(self, job: Job) -> None:
        if job.path:
            job.path.unlink(missing_ok=True)

    def _load(self, apply: bool) -> list[Job]:
        """Parse every waiting job in arrival order. With apply, unparseable files move to bad/."""
        jobs = []
        for path in self.pending():
            try:
                jobs.append(Job.from_file(path))
            except (OSError, ValueError, KeyError, TypeError) as exc:
                if apply and path.exists():
                    os.replace(path, self.bad / path.name)
                    print(f"parleyd: bad job file {path.name}: {exc}", flush=True)
        return jobs

    def select(
        self, now: int | None = None, exclude: set[Path] | None = None, apply: bool = True,
        aged_from: int = 0,
    ) -> tuple["Pick | None", list[tuple[Job, str]]]:
        """Decide what to say next (see plan()). With apply, dropped jobs are deleted.

        exclude: job files already in flight, left out of the decision (used to peek ahead).
        aged_from: epoch ms the last hold ended (see plan()).
        """
        now = now_ms() if now is None else now
        jobs = [j for j in self._load(apply) if not exclude or j.path not in exclude]
        pick, drops = plan(jobs, now, self.ttl_ms, self.max_backlog, aged_from)
        if apply:
            for job, _ in drops:
                self.remove(job)
        return pick, drops


@dataclass
class Pick:
    """What to speak next: one job, or a roll-up line covering several stop jobs."""

    jobs: list[Job]
    rollup: bool = False

    @property
    def id(self) -> str:
        return f"rollup-{self.jobs[0].id}" if self.rollup else self.jobs[0].id


def plan(
    jobs: list[Job], now: int, ttl_ms: dict[str, int], max_backlog: int, aged_from: int = 0
) -> tuple[Pick | None, list[tuple[Job, str]]]:
    """The queue rules, as a pure function of the waiting jobs (oldest first).

    1. Staleness: a job older than its kind's TTL is dropped. Time spent held doesn't count:
       a job's age runs from when it arrived or when the last hold ended (aged_from),
       whichever is later, so lines that waited out a thread or replay get a full TTL after it.
    2. Coalescing, per session: only the newest stop survives; a notify that arrived
       before that stop is answered and dropped; of the notifies left, only the newest survives.
    3. Priority: notify jumps ahead of stop (oldest notify first).
    4. Backlog: if more than max_backlog stops remain, one roll-up line covers them all.
    Otherwise the oldest stop is next.

    Returns (pick or None, [(dropped job, reason)]).
    """
    drops: list[tuple[Job, str]] = []
    live = []
    for job in jobs:
        if now - max(job.ts, aged_from) > ttl_ms[job.kind]:
            drops.append((job, "stale"))
        else:
            live.append(job)

    # Positions in arrival order, not timestamps: a notify that arrived in the same
    # millisecond as its session's stop but after it (a "~0001" file) is not answered.
    newest_stop: dict[str, int] = {}
    newest_notify: dict[str, int] = {}
    for i, job in enumerate(live):  # arrival order, so later wins
        (newest_stop if job.kind == "stop" else newest_notify)[job.session] = i

    kept = []
    for i, job in enumerate(live):
        stop_at = newest_stop.get(job.session, -1)
        if job.kind == "stop" and i != stop_at:
            drops.append((job, "superseded"))
        elif job.kind == "notify" and i < stop_at:
            drops.append((job, "answered"))
        elif job.kind == "notify" and i != newest_notify[job.session]:
            drops.append((job, "superseded"))
        else:
            kept.append(job)

    notifies = [j for j in kept if j.kind == "notify"]
    stops = [j for j in kept if j.kind == "stop"]
    if notifies:
        return Pick([notifies[0]]), drops
    if len(stops) > max_backlog:
        return Pick(stops, rollup=True), drops
    if stops:
        return Pick([stops[0]]), drops
    return None, drops


def rollup_line(jobs: list[Job], max_names: int = 5) -> str:
    """'6 sessions finished: api, web, dotfiles, infra, notes and 1 more.'

    Repos are de-duplicated in arrival order; at most max_names are named.
    """
    repos = list(dict.fromkeys(j.repo for j in jobs))
    if len(repos) > max_names:
        shown = repos[:max_names] + [f"{len(repos) - max_names} more"]
    else:
        shown = repos
    names = shown[0] if len(shown) == 1 else ", ".join(shown[:-1]) + " and " + shown[-1]
    noun = "session" if len(jobs) == 1 else "sessions"
    return f"{len(jobs)} {noun} finished: {names}."
