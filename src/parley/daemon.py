"""parleyd: the only speaker. Takes jobs from the spool and hands one line at a time to the player.

M2 path per job: strip -> plain-trim line -> player speaks it with `say`.
The summary model (M4) and Kokoro (M5) slot in later; the HTTP contract stays.

Endpoints (see "Player protocol" in docs/design.md):
    POST /enqueue        from parley-hook; writes a job file
    GET  /next           long-poll from parley-player; 200 with an item, 204 when idle
    POST /played/{id}    from parley-player; ok | say | failed
    GET  /health
"""

from __future__ import annotations

import asyncio
import fcntl
import json
import math
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException, Response
from pydantic import BaseModel

from .config import Settings
from .queue import Job, Spool, now_ms
from .strip import fallback_line, strip

LONG_POLL_S = 25.0
TRANSCRIPT_TAIL_BYTES = 2 * 1024 * 1024  # read only the end of a transcript; they grow to tens of MB


class EnqueueBody(BaseModel):
    session: str
    repo: str
    kind: Literal["stop", "notify"]
    cwd: str = ""
    transcript_path: str = ""
    text: str = ""


class PlayedBody(BaseModel):
    status: Literal["ok", "say", "failed"]


@dataclass
class Item:
    job: Job
    text: str
    handed_at: float

    def payload(self) -> dict:
        return {
            "id": self.job.id,
            "repo": self.job.repo,
            "kind": self.job.kind,
            "text": self.text,
            "audio_url": "",  # empty until Kokoro (M5): the player speaks text with `say`
        }


def last_assistant_text(transcript_path: str) -> str:
    """Newest assistant text in a Claude Code transcript (JSONL); '' if none or unreadable."""
    try:
        with open(transcript_path, "rb") as fh:
            size = fh.seek(0, os.SEEK_END)
            start = max(0, size - TRANSCRIPT_TAIL_BYTES)
            fh.seek(start)
            lines = fh.read().decode(errors="replace").splitlines()
    except OSError:
        return ""
    if start > 0 and lines:
        lines = lines[1:]  # first line is cut mid-entry
    lines = lines[-400:]
    for line in reversed(lines):
        try:
            entry = json.loads(line)
        except ValueError:
            continue
        if not isinstance(entry, dict) or entry.get("type") != "assistant":
            continue
        message = entry.get("message")
        content = (message.get("content") if isinstance(message, dict) else None) or []
        if isinstance(content, str):
            parts = [content]
        else:
            parts = [c.get("text", "") for c in content if isinstance(c, dict) and c.get("type") == "text"]
        text = "\n".join(p for p in parts if p)
        if text:
            return text
    return ""


def spoken_line(job: Job) -> str:
    """The sentence to speak for a job, starting with the repo name; '' if nothing speakable."""
    if job.kind == "notify":
        clause = strip(job.text)
        for mark in ",.;:":
            clause = clause.split(mark, 1)[0]
        clause = clause.strip()
        return f"{job.repo} needs you: {clause}" if clause else f"{job.repo} needs you"
    text = job.text or last_assistant_text(job.transcript_path)
    return fallback_line(job.repo, text)


class Daemon:
    def __init__(self, settings: Settings):
        self.settings = settings
        self.spool = Spool(settings.spool, settings.ttl, settings.notify_ttl)
        self.wake = asyncio.Event()
        self.inflight: Item | None = None
        self.lock = asyncio.Lock()
        self.stopping = False

    def stop(self) -> None:
        """Release any waiting long-poll so shutdown doesn't wait for it."""
        self.stopping = True
        self.wake.set()

    def log(self, job: Job, path: str, extra: str = "") -> None:
        latency = (now_ms() - job.ts) / 1000
        print(f"parleyd: {job.repo} {job.kind} {path} {latency:.2f}s {extra}".rstrip(), flush=True)

    def enqueue(self, body: EnqueueBody) -> Job:
        job = self.spool.add(Job(ts=now_ms(), **body.model_dump()))
        self.wake.set()
        return job

    def _take(self) -> Item | None:
        while True:
            job, dropped = self.spool.next_job()
            for d in dropped:
                self.log(d, "dropped", "stale")
            if job is None:
                return None
            text = spoken_line(job)
            if text:
                return Item(job, text, time.monotonic())
            self.spool.remove(job)
            self.log(job, "dropped", "nothing speakable")

    async def next_item(self, timeout: float = LONG_POLL_S) -> Item | None:
        deadline = time.monotonic() + timeout
        while not self.stopping:
            async with self.lock:
                if self.inflight is None:
                    self.inflight = self._take()
                if self.inflight is not None:
                    # A player that restarts mid-line gets the same item again.
                    return self.inflight
                self.wake.clear()
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return None
            try:
                await asyncio.wait_for(self.wake.wait(), remaining)
            except TimeoutError:
                return None
        return None

    async def played(self, item_id: str, status: str) -> bool:
        async with self.lock:
            if self.inflight is None or self.inflight.job.id != item_id:
                return False
            job = self.inflight.job
            self.spool.remove(job)
            self.inflight = None
            self.log(job, "trim+" + status)
        self.wake.set()
        return True


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or Settings.from_env()
    daemon = Daemon(settings)

    app = FastAPI(title="parleyd")
    app.state.daemon = daemon

    @app.get("/health")
    async def health() -> dict:
        return {"ok": True, "queued": len(daemon.spool.pending())}

    @app.post("/enqueue", status_code=202)
    async def enqueue(body: EnqueueBody) -> dict:
        job = daemon.enqueue(body)
        return {"id": job.id}

    @app.get("/next")
    async def next_(wait: float = LONG_POLL_S):
        if not math.isfinite(wait):
            wait = LONG_POLL_S
        item = await daemon.next_item(min(max(wait, 0.0), 60.0))
        if item is None:
            # 503 while shutting down so the player backs off instead of re-polling at once.
            return Response(status_code=503 if daemon.stopping else 204)
        return item.payload()

    @app.post("/played/{item_id}")
    async def played(item_id: str, body: PlayedBody) -> dict:
        if not await daemon.played(item_id, body.status):
            raise HTTPException(404, "not the item in flight")
        return {"ok": True}

    return app


def _single_instance(settings: Settings):
    """Exclusive lock on the data folder; a second parleyd exits."""
    settings.data.mkdir(parents=True, exist_ok=True)
    fh = open(settings.data / "parleyd.lock", "a+")  # not "w": don't wipe the holder's pid
    try:
        fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        print(f"parleyd: already running (lock held on {settings.data})", file=sys.stderr)
        sys.exit(1)
    fh.seek(0)
    fh.truncate()
    fh.write(str(os.getpid()))
    fh.flush()
    return fh


def main() -> None:
    import uvicorn

    class Server(uvicorn.Server):
        def handle_exit(self, sig, frame):  # Ctrl-C / SIGTERM
            try:
                asyncio.get_running_loop().call_soon_threadsafe(app.state.daemon.stop)
            except RuntimeError:
                app.state.daemon.stop()
            super().handle_exit(sig, frame)

    settings = Settings.from_env()
    lock = _single_instance(settings)  # noqa: F841  (held for the process lifetime)
    host = "0.0.0.0" if Path("/.dockerenv").exists() else "127.0.0.1"
    print(f"parleyd: listening on {host}:{settings.port}, data in {settings.data}", flush=True)
    app = create_app(settings)
    Server(uvicorn.Config(app, host=host, port=settings.port, log_level="warning", timeout_graceful_shutdown=3)).run()


if __name__ == "__main__":
    main()
