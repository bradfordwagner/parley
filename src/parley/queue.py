"""The spool: one JSON file per job, and the rules for which job is spoken next.

Layout under the spool folder:
    tmp/    jobs being written (then renamed into queue/, so readers never see half a file)
    queue/  waiting jobs, named <epoch_ms>-<session>.json, so sorted order is arrival order
    bad/    files that failed to parse

M2 rules: oldest first, and drop a job whose age exceeds its TTL when it reaches
the front. Coalescing, notify priority and the backlog roll-up come in M3.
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
            path=path,
        )
        if job.kind not in KINDS:
            raise ValueError(f"unknown kind {job.kind!r}")
        return job


class Spool:
    def __init__(self, root: Path, ttl_s: int = 90, notify_ttl_s: int = 600):
        self.root = root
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

    def remove(self, job: Job) -> None:
        if job.path:
            job.path.unlink(missing_ok=True)

    def peek(self, exclude: Path | None = None, now: int | None = None) -> Job | None:
        """The next live job after `exclude`, without dropping or moving anything."""
        now = now_ms() if now is None else now
        for path in self.pending():
            if path == exclude:
                continue
            try:
                job = Job.from_file(path)
            except (OSError, ValueError, KeyError, TypeError):
                continue
            if now - job.ts <= self.ttl_ms[job.kind]:
                return job
        return None

    def next_job(self, now: int | None = None) -> tuple[Job | None, list[Job]]:
        """Return (oldest live job, jobs dropped as stale on the way). Bad files move to bad/."""
        now = now_ms() if now is None else now
        dropped: list[Job] = []
        for path in self.pending():
            try:
                job = Job.from_file(path)
            except (OSError, ValueError, KeyError, TypeError) as exc:
                if path.exists():
                    os.replace(path, self.bad / path.name)
                    print(f"parleyd: bad job file {path.name}: {exc}", flush=True)
                continue
            if now - job.ts > self.ttl_ms[job.kind]:
                self.remove(job)
                dropped.append(job)
                continue
            return job, dropped
        return None, dropped
