"""parleyd: the only speaker. Takes jobs from the spool and hands one line at a time to the player.

Path per job: strip -> plain-trim line -> Kokoro mp3 (+ word timings) -> player.
If Kokoro is down the item has no audio_url and the player speaks the text with
`say`; the job is never lost. The summary model (M4) slots in before Kokoro.

Endpoints (see "Player protocol" in docs/design.md):
    POST /enqueue        from parley-hook; writes a job file
    GET  /next           long-poll from parley-player; 200 with an item, 204 when idle
    GET  /audio/{id}     the clip for the item in flight
    POST /played/{id}    from parley-player; ok | say | failed
    GET  /history[/{id}[/audio|/timings]], POST /history/{id}/full   played lines (replay TUI)
    POST /history/clear  delete the lines with these ids, and their clips (TUI)
    POST /hold, /release, /replay/{id}                                 replay control (TUI)
    GET  /health
"""

from __future__ import annotations

import asyncio
import fcntl
import hashlib
import json
import math
import os
import re
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Response
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel

from . import roots, voice_models
from .config import Settings
from .history import History, clip_id
from .queue import Job, Pick, Spool, now_ms, rollup_line
from .strip import fallback_line, strip
from .llm import LLMError, MLXChat
from .summarize import summarize, summarize_reply
from . import sections as sections_mod
from . import threads as threads_mod
from .tts import DOWN_FOR_S, Kokoro, TTSError

DOWN_NOTE = f"{DOWN_FOR_S:.0f} s"

LONG_POLL_S = 25.0
HOLD_S = 30.0  # a hold lapses unless the TUI renews it, so a crashed TUI can't silence parley
LOG_MAX_BYTES = 1_000_000  # each file in ~/.parley/logs is trimmed to its last ~1 MB, hourly
FULL_CHARS = 4000  # the "full message" replay reads at most this much of the stripped message
REMOTE_SUMMARY_TIMEOUT_S = 30.0  # a gateway model gets longer than the local 4B's few seconds
TRANSCRIPT_TAIL_BYTES = 2 * 1024 * 1024  # read only the end of a transcript; they grow to tens of MB


class EnqueueBody(BaseModel):
    session: str
    repo: str
    kind: Literal["stop", "notify"]
    cwd: str = ""
    transcript_path: str = ""
    text: str = ""
    tmux: dict[str, str] = {}


class NewThreadBody(BaseModel):
    history_id: str = ""
    repo: str = ""
    cwd: str = ""
    user_rules: str = ""          # ~/.parley/thread.md, read by the TUI on the host
    window_hint: int | None = None  # the host's view of the local model's window (see models.thread_window)
    model: str = ""               # backend: local | gateway:<model>; empty: the default


class ClearBody(BaseModel):
    ids: list[str]                # history lines to delete


class VoiceBody(BaseModel):
    voice: str                    # a voice of the running model, as GET /voice lists them


class ModelBody(BaseModel):
    model: str                    # local | gateway:<model>
    window_hint: int | None = None


class MessageBody(BaseModel):
    text: str = ""
    regenerate: bool = False
    settings: dict = {}


class PermissionBody(BaseModel):
    request_id: str
    answer: Literal["granted", "once", "never"]


class ReseedBody(BaseModel):
    user_rules: str | None = None


class SpeakPart(BaseModel):
    kind: Literal["said", "section", "section_summary"]
    n: int = 0


class SpeakBody(BaseModel):
    history_id: str = ""
    thread_id: str = ""
    turn: int = 0
    parts: list[SpeakPart]
    voice_speed: float | None = None  # the TUI's voice-speed setting; None keeps PARLEY_VOICE_SPEED


class SampleBody(BaseModel):
    voice: str
    text: str


class AnnounceBody(BaseModel):
    text: str
    voice_speed: float | None = None


class PlayedBody(BaseModel):
    status: Literal["ok", "say", "failed"]


@dataclass
class Item:
    """One spoken line: a single job, or a roll-up covering several stop jobs."""

    pick: Pick
    text: str
    handed_at: float
    audio: Path | None = None  # mp3 from the voice server; None means the player uses `say`
    voice: str = voice_models.KOKORO  # the model that made it, for history and the log
    via: str = "trim"          # how the line was written: "model" (summary model) or "trim"

    @property
    def id(self) -> str:
        return self.pick.id

    @property
    def jobs(self) -> list[Job]:
        return self.pick.jobs

    @property
    def kind(self) -> str:
        return "rollup" if self.pick.rollup else self.jobs[0].kind

    @property
    def repo(self) -> str:
        return "" if self.pick.rollup else self.jobs[0].repo

    def payload(self) -> dict:
        return {
            "id": self.id,
            "repo": self.repo,
            "kind": self.kind,
            "text": self.text,
            "audio_url": f"/audio/{self.id}" if self.audio else "",
        }


@dataclass
class ReplayItem:
    """A history line queued by the TUI; played ahead of live lines, never recorded again."""

    data: dict

    def payload(self) -> dict:
        return {"id": self.data["id"], "repo": "", "kind": "replay", "text": self.data["text"],
                "audio_url": self.data["audio_url"], "history_id": self.data["history_id"]}


@dataclass
class Prepared:
    """A line made ready ahead of time: its final words, how they were made, and its clip."""

    text: str
    via: str
    audio: Path | None
    model_failed: bool = False  # the summary model was unreachable or slow
    tts_failed: bool = False    # the voice server was unreachable or failed
    voice: str = ""             # the voice model asked for the clip (a switch may come before it plays)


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


def line_for(pick: Pick) -> str:
    """The sentence for a pick: the roll-up line, or the single job's line."""
    return rollup_line(pick.jobs) if pick.rollup else spoken_line(pick.jobs[0])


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


class GatewayFirst:
    """Summaries from the gateway model the developer picked as parley's model, and from the local
    summary model when the gateway fails (down, slow, key refused). Local never leaks anything."""

    def __init__(self, remote, local: MLXChat | None):
        self.remote, self.local = remote, local  # local None: no local fallback (busy being the thread model)

    @property
    def down(self) -> bool:
        # The retry rules only need to know whether the fallback is worth trying.
        return self.local is None or self.local.down

    async def chat(self, system: str, user: str, *, max_tokens: int = 60, timeout: float = 4.0,
                   thinking: bool = False) -> str:
        # A failed gateway is skipped for a while (kept on its client, which Backends reuses), so a
        # hung or unreachable gateway doesn't cost every live line its full timeout first.
        if time.monotonic() >= getattr(self.remote, "down_until", 0.0):
            try:
                return await self.remote.chat(system, user, max_tokens=max_tokens,
                                              timeout=max(timeout, REMOTE_SUMMARY_TIMEOUT_S), thinking=thinking)
            except LLMError as exc:
                self.remote.down_until = time.monotonic() + DOWN_FOR_S
                print(f"parleyd: gateway summary failed, using the local model ({exc})", flush=True)
        if self.local is None:
            raise LLMError("gateway unavailable and the local model is busy with threads", skipped=True)
        return await self.local.chat(system, user, max_tokens=max_tokens, timeout=timeout, thinking=thinking)


class Daemon:
    def __init__(self, settings: Settings, tts: Kokoro | None = None, llm: MLXChat | None = None):
        self.settings = settings
        self.spool = Spool(settings.spool, settings.ttl, settings.notify_ttl, settings.max_backlog)
        self.tts = tts if tts is not None else Kokoro(settings.tts_url, settings.voice, settings.voice_speed, settings.lead_in)
        self.llm = llm if llm is not None else MLXChat(settings.summary_url, settings.model)
        self.audio_dir = settings.audio
        self.audio_dir.mkdir(parents=True, exist_ok=True)
        # Lines prepared ahead of time (summary, then clip), by item id (a job id, or
        # rollup-<id>): the line in flight and the next one. Each entry keeps the
        # plain-trim line it was started for, since a stop job's text is read from its
        # transcript and can change between prefetch and take.
        self.synth: dict[str, tuple[str, asyncio.Task[Prepared]]] = {}
        self.wake = asyncio.Event()
        self.inflight: Item | None = None
        self.lock = asyncio.Lock()
        self.stopping = False
        self.muted_file = settings.data / "muted"  # survives restarts
        self.model_file = settings.data / "model"  # parley's model (local, or gateway:<name>); survives restarts
        self.voice_file = settings.data / "voice"  # the Kokoro voice picked in the TUI; survives restarts
        self.qwen_voice_file = settings.data / "voice-qwen"  # and the Qwen one: each model keeps its own
        self.default_voice = self.tts.voice
        picked = self.picked_voice(self.voice_file)
        if picked:
            self.tts.voice = picked
        self.history = History(settings.data)
        self.history.prune(settings.history_days)
        # A line handed out when parleyd stopped never reported back: its job is still queued (it plays
        # again or is dropped), so its provisional history row must not stay as a line that played.
        for job in self.spool.pending_jobs():
            self.history.delete(job.id, f"rollup-{job.id}")
        # Threads. On the 16 GB tier one server does both jobs, so threads talk to the summary URL.
        # A thread runs on the local model or, opt-in, a model behind an AI gateway (Backends).
        self.threads_shared = bool(settings.thread_model) and settings.thread_model == settings.model
        self.thread_store = threads_mod.Store(settings.data)
        self.thread_store.prune(settings.thread_days)
        self.prune_clips()
        self.backends = threads_mod.Backends(settings, settings.summary_url if self.threads_shared else settings.thread_url)
        self.engine = threads_mod.Engine(self.thread_store, self.backends, self.granted, self.thread_summary)
        self._pruned_at = time.monotonic()
        self.held_until = 0.0              # live lines wait while held (replay in the TUI)
        self.hold_end_ms = 0               # epoch ms the hold ends or ended; waiting jobs age from here
        self.replays: list[dict] = []      # replay items waiting for the player
        self.background: set[asyncio.Task] = set()  # readings being made after /speak returned
        self.speak_gen = 0                 # bumped by release(): stops a reading being queued
        self.section_said: dict[tuple[str, int], str] = {}  # history section summaries, by (id, n)
        self.clearing: set[str] = set()    # history lines being deleted: their clips go first, then the rows
        self._replay_n = 0

    def prune_clips(self, now: float | None = None) -> int:
        """Section and thread clips (h-*, t-*) age out with history and threads."""
        now = now or time.time()
        n = 0
        for prefix, days in (("h-", self.settings.history_days), ("t-", self.settings.thread_days)):
            for p in self.audio_dir.glob(f"{prefix}*"):
                try:
                    if p.stat().st_mtime < now - days * 86400:
                        p.unlink()
                        n += 1
                except OSError:
                    pass
        return n

    def granted(self) -> list[Path]:
        try:
            return roots.granted(self.settings.home)
        except roots.RootError as exc:
            print(f"parleyd: ignoring granted folders: {exc}", flush=True)
            return []

    def picked_voice(self, file: Path) -> str:
        """The voice picked in the TUI, or "" when none (the model's default speaks)."""
        try:
            v = file.read_text().strip()
        except OSError:
            return ""
        return v if re.fullmatch(r"[A-Za-z0-9_.+-]{1,64}", v) else ""

    @property
    def voice_model(self) -> str:
        """The model in the voice slot. `parley voice` changes it on the host, so it is read each time."""
        return voice_models.picked(self.settings.data)

    @property
    def voice(self) -> str:
        """The voice that speaks: each model has its own pick and its own default."""
        if self.voice_model == voice_models.KOKORO:
            return self.tts.voice
        return self.picked_voice(self.qwen_voice_file) or voice_models.QWEN_VOICE

    @property
    def voice_default(self) -> str:
        return self.default_voice if self.voice_model == voice_models.KOKORO else voice_models.QWEN_VOICE

    def set_voice(self, name: str) -> None:
        if self.voice_model == voice_models.KOKORO:
            self.tts.voice, file = name, self.voice_file
        else:
            file = self.qwen_voice_file
        if name == self.voice_default:  # remember nothing, so a changed default follows
            file.unlink(missing_ok=True)
        else:
            file.write_text(name + "\n")

    def voice_tag(self) -> str:
        """What sets a clip's voice apart in its cache key: nothing for Kokoro's default voice."""
        model, voice = self.voice_model, self.voice
        if model == voice_models.KOKORO:
            return "" if voice == self.default_voice else f"-{voice}"
        return f"-{model}-{voice}"

    @property
    def model_spec(self) -> str:
        """parley's model: `local`, or `gateway:<name>` once the developer picks one (ctrl+g in the TUI).
        It makes the live lines and history summaries, and new threads start on it."""
        try:
            return self.model_file.read_text().strip() or threads_mod.LOCAL
        except OSError:
            return threads_mod.LOCAL

    def summarizer(self):
        """The client for live lines and history summaries: the picked gateway model (falling back to
        local), or the local summary model."""
        spec = self.model_spec
        if spec.startswith(threads_mod.GATEWAY):
            try:
                return GatewayFirst(self.backends.get(spec), self.llm)
            except KeyError:
                pass  # the gateway was removed from the config: local again
        return self.llm

    async def thread_default(self) -> str | None:
        """The model a new thread starts on: parley's model when that is a gateway model, else the
        local thread model (or, on a Mac without one, the gateway's default)."""
        spec = self.model_spec
        # Only while the gateway still offers it: unreachable or delisted, new threads start locally.
        if spec.startswith(threads_mod.GATEWAY) and spec in {c["spec"] for c in await self.backends.choices()}:
            return spec
        return await self.backends.default()

    async def spoken_summary(self, text: str) -> str:
        """A history section's spoken line, from parley's model; the local one is skipped while it is
        busy being the thread model."""
        llm = self.summarizer()
        if llm is self.llm:
            return await summarize_reply(None if self.threads_shared else llm, text)
        if self.threads_shared:
            llm = GatewayFirst(llm.remote, None)  # the gateway, but no fallback onto the busy shared server
        return await summarize_reply(llm, text)  # GatewayFirst gives the gateway its longer timeout itself

    async def thread_summary(self, text: str, model) -> str:
        """A thread reply's (or section's) spoken line, from the model the thread runs on, so a thread
        on a stronger gateway model is summarized by that model too."""
        return await summarize_reply(model, text, timeout=30.0)

    @property
    def muted(self) -> bool:
        return self.muted_file.exists()

    def set_muted(self, on: bool) -> None:
        if on:
            self.muted_file.touch()
        else:
            self.muted_file.unlink(missing_ok=True)
            self.wake.set()

    def flush(self) -> int:
        """Delete every waiting job (not the line in flight) and its prepared clip."""
        busy = {j.path for j in self.inflight.jobs} if self.inflight else set()
        n = 0
        for path in self.spool.pending():
            if path in busy:
                continue
            path.unlink(missing_ok=True)
            self._discard_audio(path.stem)
            n += 1
        self._prune_synth({self.inflight.id} if self.inflight else set())
        return n

    def _drop_while_muted(self) -> None:
        """Muted: jobs still arrive (the hook doesn't know), and are dropped as they reach the front."""
        while True:
            pick, dropped = self.spool.select(aged_from=self.hold_end_ms)
            for job, reason in dropped:
                self._discard_audio(job.id)
                self.log(job, "dropped", reason)
            if pick is None:
                return
            for job in pick.jobs:
                self.spool.remove(job)
                self._discard_audio(job.id)
                self.log(job, "dropped", "muted")
            self._discard_audio(pick.id)

    def stop(self) -> None:
        """Release any waiting long-poll so shutdown doesn't wait for it."""
        self.stopping = True
        self.wake.set()

    def log(self, job: Job, path: str, extra: str = "") -> None:
        latency = (now_ms() - job.ts) / 1000
        print(f"parleyd: {job.repo} {job.kind} {path} {latency:.2f}s {extra}".rstrip(), flush=True)

    def log_item(self, item: Item, path: str, extra: str = "") -> None:
        if item.pick.rollup:
            latency = (now_ms() - item.jobs[0].ts) / 1000
            repos = ",".join(dict.fromkeys(j.repo for j in item.jobs))
            print(f"parleyd: rollup({len(item.jobs)}: {repos}) {path} {latency:.2f}s {extra}".rstrip(), flush=True)
        else:
            self.log(item.jobs[0], path, extra)

    def enqueue(self, body: EnqueueBody) -> Job:
        job = self.spool.add(Job(ts=now_ms(), **body.model_dump()))
        if self.inflight is not None and not self.muted:
            self._prefetch_next()  # a line queued while one plays is ready when it ends
        self.wake.set()
        return job

    # --- audio -------------------------------------------------------------

    def _audio_path(self, job_id: str) -> Path:
        return self.audio_dir / f"{job_id}.mp3"

    def cached_clip(self, key: str, tag: str | None = None) -> bool:
        """Is there a clip for `key`, in the voice `tag` (voice_tag) asks for? A switch in the middle of
        a reading leaves clips under the old voice's keys; they serve that reading, not the next one."""
        try:
            made_by = json.loads(self._audio_path(key).with_suffix(".json").read_text()).get("voice")
        except (OSError, ValueError):
            return False
        # Clips from before this was kept don't say. And while another voice speaks, remaking is no better.
        return tag is None or made_by in (None, tag) or self.voice_tag() != tag

    async def _synthesize(self, job_id: str, text: str, speed: float | None = None, voice: str | None = None) -> Path | None:
        made_by = self.voice_tag()
        if voice is None and self.voice_model != voice_models.KOKORO:
            voice = self.voice
        try:
            kw = {k: v for k, v in (("speed", speed), ("voice", voice)) if v is not None}
            speech = await self.tts.speak(text, **kw)
        except TTSError as exc:
            if not exc.skipped:  # log the failure once, not every line while the server stays down
                print(f"parleyd: {self.voice_model} unavailable, using say for {DOWN_NOTE} ({exc})", flush=True)
            return None
        except Exception as exc:  # noqa: BLE001  a cached task that raises would wedge /next forever
            print(f"parleyd: synthesis failed, using say ({type(exc).__name__}: {exc})", flush=True)
            return None
        path = self._audio_path(job_id)
        try:
            path.write_bytes(speech.audio)
            path.with_suffix(".json").write_text(json.dumps({"text": text, "timings": speech.timings, "voice": made_by}))
        except OSError as exc:
            print(f"parleyd: cannot write clip, using say ({exc})", flush=True)
            path.unlink(missing_ok=True)
            path.with_suffix(".json").unlink(missing_ok=True)
            return None
        return path

    async def _prepare(self, key: str, pick: Pick, fallback: str, known: Prepared | None = None) -> Prepared:
        """Summary model first (stop jobs only), then Kokoro. Each step falls back on its own.

        known: an earlier attempt whose summary worked; only the clip is redone.
        """
        text, via, model_down = fallback, "trim", False
        if known is not None:
            text, via = known.text, known.via
        elif not pick.rollup and pick.jobs[0].kind == "stop":
            job = pick.jobs[0]
            source = job.text or last_assistant_text(job.transcript_path)
            llm = self.summarizer()
            line, via, err = await summarize(llm, job.repo, source, self.settings.summary_timeout)
            if err is not None:
                # Only a server marked down is worth retrying at take; a slow one (timeout)
                # would cost the listener another full timeout before this line plays.
                model_down = llm.down
                if not err.skipped:  # log once, not every line while the model stays down
                    print(f"parleyd: summary model unavailable, using plain trim ({err})", flush=True)
            text = line or fallback
        voice = self.voice_model
        audio = await self._synthesize(key, text)
        return Prepared(text, via, audio, model_failed=model_down, tts_failed=audio is None, voice=voice)

    def _worth_retrying(self, p: Prepared) -> Prepared | None | bool:
        """For a finished prefetch: False to keep it; True to redo all; a Prepared to redo only the clip.

        A failed step is retried only if its server isn't currently marked down, so a
        stopped model or Kokoro never costs a second attempt per line.
        """
        model_retry = p.model_failed and not self.llm.down
        tts_retry = p.tts_failed and not self.tts.down
        if model_retry:
            return True
        if tts_retry:
            return p  # keep the summary, redo the clip
        return False

    def _start_synth(self, key: str, fallback: str, pick: Pick, known: Prepared | None = None) -> asyncio.Task[Prepared]:
        entry = self.synth.get(key)
        if entry is not None and entry[0] == fallback:
            return entry[1]
        if entry is not None:
            self._discard_audio(key)  # started for an older version of the line
        task = asyncio.create_task(self._prepare(key, pick, fallback, known))
        self.synth[key] = (fallback, task)
        return task

    def _discard_audio(self, key: str) -> None:
        """Forget a line's clip: cancel synthesis if running, delete files. Clips that never play don't pile up."""
        entry = self.synth.pop(key, None)
        if entry is not None and not entry[1].done():
            entry[1].cancel()
        path = self._audio_path(key)
        path.unlink(missing_ok=True)
        path.with_suffix(".json").unlink(missing_ok=True)

    def _prefetch_next(self) -> None:
        """Start synthesizing the line after the one in flight, so there's no gap between lines."""
        busy = {j.path for j in self.inflight.jobs} if self.inflight else set()
        pick, _ = self.spool.select(exclude=busy, apply=False, aged_from=self.hold_end_ms)
        if pick is not None:
            # Not skipped when pick.id is already cached: a roll-up keeps its id while
            # its line grows, and _start_synth restarts only when the text changed.
            text = line_for(pick)
            if text:
                self._start_synth(pick.id, text, pick)

    def _prune_synth(self, keep: set[str]) -> None:
        """Drop prefetched clips whose line will no longer be spoken (e.g. a roll-up whose jobs changed)."""
        for key in [k for k in self.synth if k not in keep]:
            self._discard_audio(key)

    # --- queue ---------------------------------------------------------------

    def _take(self) -> Item | None:
        while True:
            pick, dropped = self.spool.select(aged_from=self.hold_end_ms)
            for job, reason in dropped:
                self._discard_audio(job.id)
                self.log(job, "dropped", reason)
            if pick is None:
                self._prune_synth(set())
                return None
            waiting = {j.id for j in pick.jobs} | {p.stem for p in self.spool.pending()}
            self._prune_synth(waiting | {pick.id})
            text = line_for(pick)
            if text:
                return Item(pick, text, time.monotonic())
            job = pick.jobs[0]  # only a single job can be unspeakable; a roll-up always has words
            self.spool.remove(job)
            self._discard_audio(job.id)  # a prefetch may have started while it was speakable
            self.log(job, "dropped", "nothing speakable")

    async def next_item(self, timeout: float = LONG_POLL_S) -> Item | None:
        deadline = time.monotonic() + timeout
        while not self.stopping:
            async with self.lock:
                if self.replays:
                    return ReplayItem(self.replays.pop(0))
                # Held (a replay in the TUI): live lines wait in the queue.
                if not self.held and self.inflight is None and self.muted:
                    self._drop_while_muted()
                if not self.held and self.inflight is None and not self.muted:
                    item = self._take()
                    if item is not None:
                        cached = self.synth.get(item.id)
                        known = None
                        if cached is not None and cached[1].done():
                            retry = True if cached[1].cancelled() else self._worth_retrying(cached[1].result())
                            if retry is not False:
                                # The prefetch fell back (model or Kokoro unavailable) or was cancelled,
                                # and that server may be back: try again, keeping a good summary.
                                # A summary made for an older version of the line is not kept.
                                if isinstance(retry, Prepared) and cached[0] == item.text:
                                    known = retry
                                self._discard_audio(item.id)
                        # Shielded: a cancelled request must not cancel the shared task and leave it cached.
                        task = self._start_synth(item.id, item.text, item.pick, known)
                        try:
                            prepared = await asyncio.shield(task)
                        except asyncio.CancelledError:
                            current = asyncio.current_task()
                            if current is not None and current.cancelling():
                                raise  # this request itself is being cancelled
                            # Preparation was cancelled under us: plain trim with say, retry next time.
                            self.synth.pop(item.id, None)
                            prepared = Prepared(item.text, "trim", None, model_failed=True, tts_failed=True)
                        item.text, item.via, item.audio = prepared.text, prepared.via, prepared.audio
                        item.voice = prepared.voice or self.voice_model
                        self.inflight = item
                        # Shown in history while it plays; played() settles the voice, or drops a failure.
                        self._record(item, item.voice if item.audio is not None else "say")
                        self._prefetch_next()
                if self.inflight is not None and not self.held:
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

    # --- hold and replay (the TUI) ------------------------------------------------

    @property
    def held(self) -> bool:
        return time.monotonic() < self.held_until

    def _drop_stale(self) -> None:
        """Drop jobs already past their TTL, so a hold starting now can't give them a fresh one."""
        busy = {j.path for j in self.inflight.jobs} if self.inflight else set()
        _, dropped = self.spool.select(exclude=busy, apply=False, aged_from=self.hold_end_ms)
        for job, reason in dropped:
            if reason != "stale":
                continue  # coalescing is left to _take
            self.spool.remove(job)
            self._discard_audio(job.id)
            self.log(job, "dropped", reason)

    def hold(self) -> None:
        """Pause live lines; renewed by the TUI every few seconds, lapses after HOLD_S."""
        if not self.held:
            self._drop_stale()  # held time doesn't count, but time before the hold does
        self.held_until = time.monotonic() + HOLD_S
        self.hold_end_ms = now_ms() + int(HOLD_S * 1000)  # a lapsed hold ended here

    def release(self) -> None:
        if self.held:  # a release with no hold active (or after it lapsed) must not reset ages
            self.hold_end_ms = now_ms()
        self.held_until = 0.0
        self.replays.clear()
        self.speak_gen += 1  # clips still being made for a reading are not queued after this
        self.wake.set()

    def replay(self, entry_id: str, audio_url: str, text: str) -> str:
        self._replay_n += 1
        rid = f"replay-{self._replay_n}"
        self.replays.append({"id": rid, "history_id": entry_id, "audio_url": audio_url, "text": text})
        self.wake.set()
        return rid

    def _original(self, item: "Item") -> str:
        if item.pick.rollup:
            return "\n".join(f"{j.repo}: {j.text}".strip() for j in item.jobs)
        job = item.jobs[0]
        return job.text or (last_assistant_text(job.transcript_path) if job.kind == "stop" else "")

    def _record(self, item: "Item", voice: str) -> None:
        job = item.jobs[0]
        try:
            before = self.history.get(item.id)  # recorded at hand-out: keep when it started
            self.history.record(
                id=item.id, repo=item.repo or "parley", session=job.session, kind=item.kind, via=item.via,
                voice=voice, text=item.text, original=self._original(item),
                played_at=before.played_at if before else None,
                audio=item.audio if voice != "say" and item.audio and item.audio.exists() else None,
                # A roll-up covers several sessions, so it has no one folder or transcript.
                cwd="" if item.pick.rollup else job.cwd,
                transcript_path="" if item.pick.rollup else job.transcript_path,
                tmux={} if item.pick.rollup else job.tmux,
            )
            if time.monotonic() - self._pruned_at > 3600:
                trim_logs(self.settings.logs)  # first: it handles its own errors, so a failed prune can't skip it
                self.history.prune(self.settings.history_days)
                self.thread_store.prune(self.settings.thread_days)
                self.prune_clips()
                self._pruned_at = time.monotonic()
        except Exception as exc:  # noqa: BLE001  history must never stop the queue
            print(f"parleyd: could not record history ({type(exc).__name__}: {exc})", flush=True)

    async def played(self, item_id: str, status: str) -> bool:
        if item_id.startswith("replay-"):
            return True  # replays are already history
        async with self.lock:
            if self.inflight is None or self.inflight.id != item_id:
                return False
            item, had_audio = self.inflight, self.inflight.audio is not None
            for job in item.jobs:
                self.spool.remove(job)
                if item.pick.rollup:
                    self._discard_audio(job.id)  # a single-line prefetch for a job the roll-up covered
            self.inflight = None
            self.synth.pop(item.id, None)
            if status != "ok":
                self._discard_audio(item.id)  # kept only when played; history (M7) uses it
            voice = {"ok": item.voice, "say": "say", "failed": "failed"}[status]
            if status in ("ok", "say"):
                self._record(item, voice)
            else:
                try:
                    self.history.delete(item.id)  # recorded at hand-out, but it never played
                except Exception as exc:  # noqa: BLE001  history must never stop the queue
                    print(f"parleyd: could not drop history row ({type(exc).__name__}: {exc})", flush=True)
            self.log_item(item, f"{item.via}+{voice}", "" if had_audio or status != "say" else f"({item.voice} down)")
        self.wake.set()
        return True


def create_app(settings: Settings | None = None, tts: Kokoro | None = None, llm: MLXChat | None = None) -> FastAPI:
    settings = settings or Settings.from_env()
    daemon = Daemon(settings, tts, llm)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        yield
        for _, task in daemon.synth.values():  # don't let pending synthesis hit a closed client
            task.cancel()
        for task in list(daemon.background):
            task.cancel()
        await daemon.tts.close()
        await daemon.llm.close()
        await daemon.backends.close()
        daemon.history.close()
        daemon.thread_store.close()

    app = FastAPI(title="parleyd", lifespan=lifespan)
    app.state.daemon = daemon

    @app.get("/health")
    async def health() -> dict:
        # Ask the voice server itself: the 15 s "skip it" window after a failure says nothing
        # about whether it is up now. An answer also ends that window.
        tts_up, model_up = await asyncio.gather(daemon.tts.ping(), daemon.llm.ping())
        return {
            "ok": True,
            "queued": len(daemon.spool.pending()),
            "tts": "up" if tts_up else "down",
            "voice_model": daemon.voice_model,
            "model": "up" if model_up else "down",
            "muted": daemon.muted,
            "parley_model": daemon.model_spec,
        }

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

    # --- history ---------------------------------------------------------------------

    def _entry_or_404(entry_id: str):
        entry = daemon.history.get(entry_id)
        if entry is None or entry_id in daemon.clearing:
            raise HTTPException(404, "no such history entry")
        return entry

    @app.get("/history")
    async def history(repo: str | None = None, q: str | None = None, limit: int = 100,
                      cwd: str | None = None, under: str | None = None,
                      through: str | None = None) -> list[dict]:
        entries = daemon.history.list(repo=repo, query=q, limit=limit, cwd=cwd, under=under, through=through)
        counts = daemon.thread_store.counts([e.id for e in entries])
        return [{**e.summary(), "threads": counts.get(e.id, 0)} for e in entries]

    @app.post("/history/clear")
    async def history_clear(body: ClearBody) -> dict:
        """Delete these lines and their clips. The line being spoken stays: the player still needs
        its clip, and /played would record it again. Threads keep their own copy of what they need."""
        async with daemon.lock:
            busy = daemon.inflight.id if daemon.inflight else None
            lines = daemon.history.clips([i for i in body.ids if i != busy and i not in daemon.clearing])
            daemon.clearing |= lines.keys()  # no new clips for them from here on
        try:
            # In a thread: thousands of clips take seconds, and the hook gives /enqueue half a second.
            # Files before rows: if this stops half way, the lines are still listed and can be cleared again.
            await asyncio.to_thread(daemon.history.unlink_lines, lines)
            daemon.history.delete(*lines)
            daemon.section_said = {k: v for k, v in daemon.section_said.items() if k[0] not in lines}
        finally:
            daemon.clearing -= lines.keys()
        return {"cleared": len(lines)}

    def _keep_clip(entry_id: str, key: str) -> None:
        """After a clip was made for a line: 404, without the clip, if the line was cleared meanwhile."""
        if daemon.history.get(entry_id) is None or entry_id in daemon.clearing:
            daemon._discard_audio(key)
            raise HTTPException(404, "no such history entry")

    @app.get("/history/{entry_id}")
    async def history_entry(entry_id: str) -> dict:
        from dataclasses import asdict
        return asdict(_entry_or_404(entry_id))

    # One synthesis per clip at a time: the TUI asks for timings, the replay and mpv's
    # audio fetch of the same clip together, and they must not write the same file at once.
    synth_locks: dict[str, asyncio.Lock] = {}
    drafting: set[str] = set()  # threads with a conclusion on the way: one at a time

    def _synth_lock(key: str) -> asyncio.Lock:
        return synth_locks.setdefault(key, asyncio.Lock())

    async def _clip_for(entry):
        """The entry's clip; made now (and saved) if it was spoken with say or the file is gone."""
        async with _synth_lock(entry.id):
            entry = _entry_or_404(entry.id)  # another request may have made it, or cleared the line
            path = daemon.history.audio_path(entry)
            if path is not None:
                return path, entry.timings or []
            made = await daemon._synthesize(entry.id, entry.text)
            if made is None:
                raise HTTPException(503, "the voice server is unavailable, so this line has no clip yet")
            _keep_clip(entry.id, entry.id)
            timings = json.loads(made.with_suffix(".json").read_text())["timings"]
            daemon.history.set_audio(entry.id, made, timings)
            return made, timings

    @app.get("/history/{entry_id}/audio")
    async def history_audio(entry_id: str):
        path, _ = await _clip_for(_entry_or_404(entry_id))
        return FileResponse(path, media_type="audio/mpeg")

    @app.get("/history/{entry_id}/timings")
    async def history_timings(entry_id: str) -> dict:
        entry = _entry_or_404(entry_id)
        _, timings = await _clip_for(entry)
        return {"text": entry.text, "timings": timings}

    def _full_text(entry) -> str:
        return strip(entry.original, limit=FULL_CHARS) or entry.text

    @app.post("/history/{entry_id}/full")
    async def history_full(entry_id: str) -> dict:
        """The full stripped message (not just the one-liner), synthesized once and cached."""
        entry = _entry_or_404(entry_id)
        key = f"{entry.id}.full"
        meta_path = daemon._audio_path(key).with_suffix(".json")  # written last, so the clip is whole
        async with _synth_lock(key):
            if not daemon.cached_clip(key, daemon.voice_tag()):
                made = await daemon._synthesize(key, _full_text(entry))
                if made is None and not meta_path.exists():  # another voice's clip is better than none
                    raise HTTPException(503, "the voice server is unavailable")
                _keep_clip(entry.id, key)
        meta = json.loads(meta_path.read_text())
        return {"text": meta["text"], "timings": meta["timings"], "audio_url": f"/history/{entry.id}/full/audio"}

    @app.get("/history/{entry_id}/full/audio")
    async def history_full_audio(entry_id: str):
        path = daemon._audio_path(f"{_entry_or_404(entry_id).id}.full")
        if not path.with_suffix(".json").exists():  # still being written
            raise HTTPException(404, "POST /history/{id}/full first")
        return FileResponse(path, media_type="audio/mpeg")

    # --- threads -----------------------------------------------------------------------

    def _threads_on() -> None:
        if not daemon.settings.threads_on:
            raise HTTPException(409, "threads are off (PARLEY_THREAD_MODEL, and no PARLEY_GATEWAY_URL)")

    async def _backend_or_409(spec: str) -> threads_mod.ThreadModel:
        """The client for a backend the picker offers; 409 for anything else."""
        if spec == threads_mod.LOCAL and daemon.settings.threads_local:
            return daemon.backends.get(spec)  # no need to ask the gateway (slow or unreachable) for this
        if spec not in {c["spec"] for c in await daemon.backends.choices()}:
            raise HTTPException(409, f"no such thread model: {spec}")
        return daemon.backends.get(spec)

    def _thread_or_404(thread_id: str) -> threads_mod.Thread:
        t = daemon.thread_store.get(thread_id)
        if t is None:
            raise HTTPException(404, "no such thread")
        return t

    def _ask_for(cwd: str, granted: list[Path]) -> dict | None:
        """The folder to ask about when a thread's session folder isn't granted (None if granted or not grantable)."""
        if not cwd or roots.inside(cwd, granted) is not None:
            return None
        # In Compose an ungranted folder isn't mounted, so it can't be seen here: don't require
        # it to exist (the TUI checks it, and finds the git repo, on the host before granting).
        folder = roots.repo_root(cwd) or Path(os.path.realpath(cwd))
        try:
            roots.validate(folder, must_exist=False)
        except roots.RootError:
            return None
        return {"folder": str(folder), "name": folder.name, "parent": str(folder.parent),
                "why": "the session ran there; the thread needs it for repo tools"}

    def _model_out(spec: str) -> dict:
        """How the TUI shows a thread's model: its label, and whether (and where) it is remote."""
        try:
            m = daemon.backends.get(spec)
        except KeyError:
            return {"label": spec.removeprefix(threads_mod.GATEWAY), "remote": spec.startswith(threads_mod.GATEWAY),
                    "host": "", "missing": True}
        return {"label": m.label, "remote": m.remote, "host": daemon.backends.gateway_host if m.remote else "",
                "missing": False}

    def _layers_out(context: list[dict]) -> list[dict]:
        return [{k: c[k] for k in ("name", "source", "tokens")} for c in context]

    @app.post("/threads")
    async def new_thread(body: NewThreadBody) -> dict:
        _threads_on()
        heard = original = cwd = transcript = ""
        repo = body.repo
        if body.history_id:
            entry = _entry_or_404(body.history_id)
            heard, original, cwd, transcript, repo = entry.text, entry.original, entry.cwd, entry.transcript_path, entry.repo
        elif body.cwd:
            cwd = body.cwd
            repo = repo or Path(cwd).name
        else:
            raise HTTPException(422, "give a history_id, or a cwd for a blank repo thread")
        granted = daemon.granted()
        spec = body.model or await daemon.thread_default()
        if not spec:
            raise HTTPException(503, "no thread model to start on: set PARLEY_GATEWAY_MODEL, or pick a gateway model with ctrl+g on the history screen")
        model = await _backend_or_409(spec)
        window = await model.window(body.window_hint if not model.remote else None)
        context = await asyncio.to_thread(
            threads_mod.build_context, granted=granted, window=window, heard=heard, original=original,
            repo=repo, cwd=cwd, transcript_path=transcript, user_rules=body.user_rules)
        t = daemon.thread_store.create(repo=repo or "parley", history_id=body.history_id, heard=heard, cwd=cwd,
                                       transcript_path=transcript, window=window, context=context, model=spec)
        return {**t.summary(), **_model_out(t.model), "context": _layers_out(t.context), "permission": _ask_for(cwd, granted)}

    @app.get("/thread-models")
    async def thread_models() -> dict:
        """What a thread can run on: the local model and the gateway's models (remote ones say so)."""
        _threads_on()
        return {"models": await daemon.backends.choices(), "default": await daemon.thread_default()}

    async def _parley_model_out() -> dict:
        spec = daemon.model_spec
        thread = Path(settings.thread_model).name if settings.threads_local else "off"
        local = {"spec": threads_mod.LOCAL, "remote": False, "host": "", "cost": "free · stays on this Mac",
                 "label": f"{Path(settings.model).name} lines · {thread} threads"}
        choices = [local] + [c for c in await daemon.backends.choices() if c["remote"]]
        out = local if spec == threads_mod.LOCAL else {**_model_out(spec), "spec": spec}
        return {"model": spec, "label": out["label"], "remote": out["remote"], "host": out["host"],
                "missing": out.get("missing", False), "models": choices}

    def _voice_out(info: dict) -> dict:
        return {"model": daemon.voice_model, "voice": daemon.voice, "default": daemon.voice_default,
                "voices": sorted(info), "info": info}

    @app.get("/voice")
    async def get_voice() -> dict:
        """The voice that speaks, and the voices its model offers with their ratings (empty when it is down)."""
        try:
            info = await daemon.tts.voices_info()
        except TTSError:
            info = {}
        return _voice_out(info)

    @app.put("/voice")
    async def set_voice(body: VoiceBody) -> dict:
        """Pick the voice for every clip made from now on (live lines, replays of full messages, threads).
        Clips already played keep the voice they had."""
        try:
            info = await daemon.tts.voices_info()
        except TTSError as exc:
            raise HTTPException(409, f"{daemon.voice_model} can't list its voices: {exc}") from exc
        if body.voice not in info:
            raise HTTPException(409, f"{daemon.voice_model} has no voice {body.voice!r}")
        daemon.set_voice(body.voice)
        return _voice_out(info)

    @app.get("/gateway")
    async def gateway_check() -> dict:
        """Whether parleyd reaches the gateway through gateway-relay (`parley status`)."""
        return await daemon.backends.check()

    @app.get("/model")
    async def parley_model() -> dict:
        """parley's model: what makes live lines and history summaries, and what new threads start on."""
        return await _parley_model_out()

    @app.put("/model")
    async def set_parley_model(body: ModelBody) -> dict:
        """Pick parley's model. A gateway model sends every session's text there from the next line on."""
        if body.model != threads_mod.LOCAL:
            if not settings.gateway_url:
                raise HTTPException(409, "no AI gateway configured (PARLEY_GATEWAY_URL)")
            await _backend_or_409(body.model)
        daemon.model_file.write_text(body.model + "\n")
        return await _parley_model_out()

    @app.put("/threads/{thread_id}/model")
    async def thread_set_model(thread_id: str, body: ModelBody) -> dict:
        """Switch the model that answers this thread's next turn (escalate to the gateway, or back)."""
        _threads_on()
        t = _thread_or_404(thread_id)
        if daemon.engine.locks.get(thread_id, asyncio.Lock()).locked():
            raise HTTPException(409, "this thread is answering; switch when it is done")
        model = await _backend_or_409(body.model)
        window = await model.window(body.window_hint if not model.remote else None)
        if daemon.engine.locks.get(thread_id, asyncio.Lock()).locked():  # a turn started while we asked
            raise HTTPException(409, "this thread is answering; switch when it is done")
        # A seed sized for a bigger window (a gateway's) would overflow the smaller one on every turn.
        context = threads_mod.refit_context(t.context, window) if window < t.window else None
        t = daemon.thread_store.set_model(thread_id, body.model, window, context)
        if t is None:  # deleted while the window was being read
            raise HTTPException(404, "no such thread")
        return {**t.summary(), **_model_out(t.model)}

    @app.get("/threads")
    async def list_threads(repo: str | None = None, history_id: str | None = None, q: str | None = None,
                           limit: int = 100) -> list[dict]:
        return daemon.thread_store.list(repo=repo, history_id=history_id, query=q, limit=limit)

    @app.get("/threads/{thread_id}")
    async def get_thread(thread_id: str) -> dict:
        t = _thread_or_404(thread_id)
        return {**t.summary(), **_model_out(t.model), "context": _layers_out(t.context),
                "turns": [x.to_dict() for x in daemon.thread_store.turns(thread_id)],
                "permission": _ask_for(t.cwd, daemon.granted()),
                "busy": daemon.engine.locks.get(thread_id, asyncio.Lock()).locked()}

    @app.delete("/threads/{thread_id}")
    async def delete_thread(thread_id: str) -> dict:
        if not daemon.thread_store.delete(thread_id):
            raise HTTPException(404, "no such thread")
        return {"deleted": True}

    @app.post("/threads/{thread_id}/messages")
    async def thread_message(thread_id: str, body: MessageBody):
        _threads_on()
        _thread_or_404(thread_id)
        settings = threads_mod.TurnSettings.from_dict(body.settings)

        async def events():
            try:
                async for ev in daemon.engine.turn(thread_id, body.text, settings, regenerate=body.regenerate):
                    yield ev.json() + "\n"
            except Exception as exc:  # noqa: BLE001  report, don't drop the stream silently
                yield threads_mod.Event("error", {"message": f"{type(exc).__name__}: {exc}"[:300]}).json() + "\n"

        return StreamingResponse(events(), media_type="application/x-ndjson")

    @app.post("/threads/{thread_id}/permission")
    async def thread_permission(thread_id: str, body: PermissionBody) -> dict:
        if not daemon.engine.answer(thread_id, body.request_id, body.answer):
            raise HTTPException(404, "no such pending request")
        return {"ok": True}

    @app.get("/threads/{thread_id}/context")
    async def thread_context(thread_id: str) -> dict:
        t = _thread_or_404(thread_id)
        reseeds = [x.to_dict() for x in daemon.thread_store.turns(thread_id) if x.role == "context"]
        return {"window": t.window, "layers": t.context, "reseeds": reseeds,
                "system_tokens": threads_mod.tokens(threads_mod.system_text(t.context))}

    @app.post("/threads/{thread_id}/reseed")
    async def thread_reseed(thread_id: str, body: ReseedBody) -> dict:
        t = _thread_or_404(thread_id)
        layers = await asyncio.to_thread(
            threads_mod.build_context, granted=daemon.granted(), window=t.window, cwd=t.cwd,
            transcript_path=t.transcript_path, user_rules=body.user_rules or "")
        seed = [x for x in layers if x.name in ("transcript", "git")]
        text = "\n\n".join(f"## {x.name} ({x.source})\n{x.text}" for x in seed) or "(nothing new: no transcript or granted repo)"
        turn = daemon.thread_store.add(thread_id, threads_mod.Turn(0, "context", text, meta={"layers": [x.to_dict() for x in seed]}))
        return {"turn": turn.n, "tokens": threads_mod.tokens(text)}

    @app.post("/threads/{thread_id}/conclusion")
    async def thread_conclusion(thread_id: str) -> dict:
        _threads_on()
        t = _thread_or_404(thread_id)
        if thread_id in drafting:
            raise HTTPException(409, "a conclusion is already being drafted for this thread")
        drafting.add(thread_id)
        try:
            text = await threads_mod.conclusion(daemon.engine.model_for(t), t, daemon.thread_store.turns(thread_id))
        except LLMError as exc:
            raise HTTPException(503, str(exc)[:300]) from None
        except KeyError:  # model_for: the thread's backend was removed from the config
            raise HTTPException(409, f"this thread's model ({t.model}) isn't configured; pick another with ctrl+g") from None
        except Exception as exc:  # noqa: BLE001
            raise HTTPException(503, f"the thread model isn't answering ({type(exc).__name__})") from None
        finally:
            drafting.discard(thread_id)
        return {"text": text}

    # --- sections and spoken clips (history pane and threads) ---------------------------

    def _reply_or_404(thread_id: str, turn: int) -> threads_mod.Turn:
        _thread_or_404(thread_id)
        for t in daemon.thread_store.turns(thread_id):
            if t.n == turn and t.role == "assistant" and t.content:
                return t
        raise HTTPException(404, "no such reply")

    def _sections(text: str) -> list[sections_mod.Section]:
        return sections_mod.split(text)

    def _section_or_404(secs: list[sections_mod.Section], n: int) -> sections_mod.Section:
        if not 1 <= n <= len(secs):
            raise HTTPException(404, "no such section")
        return secs[n - 1]

    @app.get("/history/{entry_id}/sections")
    async def history_sections(entry_id: str) -> dict:
        entry = _entry_or_404(entry_id)
        secs = _sections(entry.original)
        return {"said": entry.text, "sections": [
            {**x.to_dict(), "said": daemon.section_said.get((entry.id, x.n), "")} for x in secs]}

    @app.get("/threads/{thread_id}/turns/{turn}/sections")
    async def thread_sections(thread_id: str, turn: int) -> dict:
        t = _reply_or_404(thread_id, turn)
        said = t.meta.get("sections_said", {})
        return {"said": t.meta.get("said", ""), "sections": [
            {**x.to_dict(), "said": said.get(str(x.n), "")} for x in _sections(t.content)]}

    @app.post("/history/{entry_id}/sections/{n}/summary")
    async def history_section_summary(entry_id: str, n: int) -> dict:
        entry = _entry_or_404(entry_id)
        sec = _section_or_404(_sections(entry.original), n)
        key = (entry.id, n)
        if key not in daemon.section_said:
            text = await daemon.spoken_summary(sec.text)
            _entry_or_404(entry_id)  # cleared meanwhile: keep nothing of it
            daemon.section_said[key] = text
        return {"text": daemon.section_said[key]}

    @app.post("/threads/{thread_id}/turns/{turn}/sections/{n}/summary")
    async def thread_section_summary(thread_id: str, turn: int, n: int) -> dict:
        t = _reply_or_404(thread_id, turn)
        sec = _section_or_404(_sections(t.content), n)
        said = dict(t.meta.get("sections_said", {}))
        if str(n) not in said:
            try:
                model = daemon.engine.model_for(_thread_or_404(thread_id))
            except KeyError:
                model = None  # its backend is gone: read the first sentence
            text = await summarize_reply(model, sec.text, timeout=30.0)
            # Re-read: the background summaries and an `s` press may finish other sections meanwhile.
            said = {**_reply_or_404(thread_id, turn).meta.get("sections_said", {}), str(n): text}
            daemon.thread_store.update_meta(thread_id, turn, sections_said=said)
        return {"text": said[str(n)]}

    _CLIP_KEY = re.compile(r"^[A-Za-z0-9_.-]{1,160}$")

    async def _clip(key: str, text: str, speed: float | None = None, voice: str | None = None,
                    entry_id: str | None = None, tag: str | None = None) -> Path | None:
        """A cached clip with timings (audio/<key>.mp3 + .json), made once. `entry_id`: the history line it is from;
        `tag`: the voice its key was planned for."""
        path = daemon._audio_path(key)
        async with _synth_lock(key):
            if daemon.cached_clip(key, tag):
                return path
            made = await daemon._synthesize(key, text, speed, voice)
            if made is not None and entry_id:
                _keep_clip(entry_id, key)
            return made

    @app.get("/clips/{key}")
    async def clip_audio(key: str):
        path = daemon._audio_path(key)
        if not _CLIP_KEY.match(key) or not path.with_suffix(".json").exists():
            raise HTTPException(404, "no such clip")
        return FileResponse(path, media_type="audio/mpeg")

    @app.get("/clips/{key}/timings")
    async def clip_timings(key: str) -> dict:
        path = daemon._audio_path(key).with_suffix(".json")
        if not _CLIP_KEY.match(key) or not path.exists():
            raise HTTPException(404, "no such clip")
        return json.loads(path.read_text())

    def _speech_plan(body: SpeakBody):
        """What a reading is made of: (history entry or None, [(clip key, part, section)], words(part, section), voice speed, voice tag).
        /speak plays it; /prepare makes the same clips ahead of time, so the keys must match."""
        entry = None
        if body.history_id:
            entry = _entry_or_404(body.history_id)
            prefix, said, text = f"h-{clip_id(entry.id)}", entry.text, entry.original
            section_summary = history_section_summary
            ids = (entry.id,)
        elif body.thread_id:
            t = _reply_or_404(body.thread_id, body.turn)
            # Regenerate reuses turn numbers, so the key carries the reply's hash: a new answer
            # never plays the old answer's cached clips.
            digest = hashlib.sha1(t.content.encode()).hexdigest()[:8]
            prefix, said, text = f"t-{body.thread_id}-{body.turn}-{digest}", t.meta.get("said", ""), t.content
            section_summary = thread_section_summary
            ids = (body.thread_id, body.turn)
        else:
            raise HTTPException(422, "give a history_id, or a thread_id and turn")
        secs = _sections(text)
        speed = None
        if body.voice_speed is not None and math.isfinite(body.voice_speed):
            speed = round(min(2.0, max(0.5, body.voice_speed)), 2)
        vs = "" if speed is None else f"-v{speed:g}"  # a different voice speed is a different clip
        voice_tag = daemon.voice_tag()
        vs += voice_tag  # and so is a different voice, or voice model
        plan = []
        for part in body.parts:
            if part.kind == "said":
                plan.append((f"{prefix}-said{vs}", part, None))
            else:
                _section_or_404(secs, part.n)
                tag = "s" if part.kind == "section" else "ss"
                plan.append((f"{prefix}-{tag}{part.n}{vs}", part, secs[part.n - 1]))

        async def words(part: SpeakPart, sec) -> str:
            if part.kind == "said":
                return said or (secs[0].spoken if secs else "")
            if part.kind == "section":
                return sec.spoken
            return (await section_summary(*ids, part.n))["text"]

        return entry, plan, words, speed, voice_tag

    @app.post("/prepare")
    async def prepare(body: SpeakBody) -> dict:
        """Make section summaries and their clips ahead of time, without playing anything
        (the thread screen's background summaries). Summaries are kept; a clip that Kokoro
        can't make is left for /speak to try again."""
        if not body.parts or any(p.kind != "section_summary" for p in body.parts):
            raise HTTPException(422, "prepare takes section_summary parts")
        entry, plan, words, speed, tag = _speech_plan(body)
        out = []
        for key, part, sec in plan:
            text = await words(part, sec)
            clip = bool(text) and await _clip(key, text, speed, entry_id=entry.id if entry else None, tag=tag) is not None
            out.append({"n": part.n, "text": text, "clip": clip})
        return {"sections": out}

    @app.post("/speak")
    async def speak(body: SpeakBody) -> dict:
        """Queue clips to read aloud, in order: a spoken line, whole sections or section summaries.

        The first clip is made before this returns; the rest are made and queued behind it,
        unless the TUI releases the hold (Esc) first. Live lines wait meanwhile.
        """
        if not body.parts:
            raise HTTPException(422, "nothing to speak")
        entry, plan, words, speed, tag = _speech_plan(body)

        # A new reading replaces the one before: its clips still being made are not queued,
        # and those already queued are dropped (a permission announcement stays).
        daemon.speak_gen += 1
        daemon.replays[:] = [r for r in daemon.replays if r["history_id"] == "announce"]
        gen = daemon.speak_gen
        daemon.hold()

        async def make(key, part, sec) -> dict | None:
            if part.kind == "said" and body.history_id:
                # The line as it was played: the history clip (made now if it was spoken with say).
                try:
                    await _clip_for(entry)
                except HTTPException:
                    return None
                return {"key": key, "kind": "said", "n": 0, "audio_url": f"/history/{entry.id}/audio",
                        "timings_url": f"/history/{entry.id}/timings", "text": entry.text}
            try:
                spoken = await words(part, sec)
                if not spoken or await _clip(key, spoken, speed, entry_id=entry.id if entry else None, tag=tag) is None:
                    return None
            except HTTPException:  # the line was cleared meanwhile
                return None
            return {"key": key, "kind": part.kind, "n": part.n, "audio_url": f"/clips/{key}",
                    "timings_url": f"/clips/{key}/timings", "text": spoken}

        first = await make(*plan[0])
        if first is None:
            raise HTTPException(503, "the voice server is unavailable, or there is nothing to say")
        if daemon.speak_gen != gen:
            return {"clips": []}  # released (Esc) or replaced while the first clip was being made
        daemon.replay(body.history_id or f"thread-{body.thread_id}", first["audio_url"], first["text"])

        async def rest() -> None:
            for step in plan[1:]:
                clip = await make(*step)
                if daemon.speak_gen != gen:
                    return  # released (Esc): stop reading
                if clip is not None:
                    daemon.hold()
                    daemon.replay(body.history_id or f"thread-{body.thread_id}", clip["audio_url"], clip["text"])

        if len(plan) > 1:
            task = asyncio.create_task(rest())
            daemon.background.add(task)
            task.add_done_callback(daemon.background.discard)
        later = [{"key": k, "kind": p.kind, "n": p.n, "audio_url": f"/clips/{k}", "timings_url": f"/clips/{k}/timings"}
                 for k, p, _ in plan[1:]]
        return {"clips": [first] + later}

    @app.post("/announce")
    async def announce(body: AnnounceBody) -> dict:
        """Speak one line now, ahead of live lines (a permission request). Holds the queue."""
        text = " ".join(body.text.split())[:300]
        if not text:
            raise HTTPException(422, "nothing to say")
        # a different voice is a different clip (the same words are announced every time)
        key = "t-announce-" + hashlib.sha1(f"{daemon.voice_model}\n{daemon.voice}\n{text}".encode()).hexdigest()[:12]
        if await _clip(key, text) is None:
            raise HTTPException(503, "the voice server is unavailable")
        daemon.hold()
        daemon.replay("announce", f"/clips/{key}", text)
        return {"audio_url": f"/clips/{key}", "timings_url": f"/clips/{key}/timings", "text": text}

    @app.post("/sample")
    async def sample(body: SampleBody) -> dict:
        """Speak a line in one voice, ahead of live lines, without picking it (the voice popup's sample).
        Holds the queue; the TUI releases it when the popup closes."""
        text = " ".join(body.text.split())[:300]
        if not text:
            raise HTTPException(422, "nothing to say")
        try:
            info = await daemon.tts.voices_info()
        except TTSError as exc:
            raise HTTPException(503, f"{daemon.voice_model} can't list its voices: {exc}") from exc
        if body.voice not in info:
            raise HTTPException(409, f"{daemon.voice_model} has no voice {body.voice!r}")
        key = "t-sample-" + hashlib.sha1(f"{daemon.voice_model}\n{body.voice}\n{text}".encode()).hexdigest()[:12]
        if await _clip(key, text, voice=body.voice) is None:
            raise HTTPException(503, "the voice server is unavailable")
        daemon.hold()
        daemon.replay("announce", f"/clips/{key}", text)
        return {"audio_url": f"/clips/{key}", "text": text}

    # --- replay control (the TUI) ---------------------------------------------------

    @app.post("/hold")
    async def hold() -> dict:
        daemon.hold()
        return {"held_for": HOLD_S}

    @app.post("/release")
    async def release() -> dict:
        daemon.release()
        return {"held": False}

    @app.post("/replay/{entry_id}")
    async def replay(entry_id: str, full: bool = False) -> dict:
        entry = _entry_or_404(entry_id)
        if full:
            info = await history_full(entry_id)
            url, text = info["audio_url"], info["text"]
        else:
            await _clip_for(entry)
            url, text = f"/history/{entry.id}/audio", entry.text
        daemon.hold()
        return {"id": daemon.replay(entry.id, url, text)}

    @app.get("/audio/{item_id}")
    async def audio(item_id: str):
        item = daemon.inflight
        if item is None or item.id != item_id or item.audio is None or not item.audio.exists():
            raise HTTPException(404, "no clip for that item")
        return FileResponse(item.audio, media_type="audio/mpeg")

    @app.post("/mute")
    async def mute() -> dict:
        daemon.set_muted(True)
        return {"muted": True}

    @app.post("/unmute")
    async def unmute() -> dict:
        daemon.set_muted(False)
        return {"muted": False}

    @app.post("/flush")
    async def flush() -> dict:
        async with daemon.lock:
            return {"flushed": daemon.flush()}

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


def trim_logs(folder: Path, max_bytes: int = LOG_MAX_BYTES) -> list[str]:
    """Cut each *.log in folder to its last ~max_bytes, at a line start, in place.

    In place (not a new file) so a process appending to it (launchd's redirect, or parleyd's
    own O_APPEND handle) keeps writing to the same file, at its new end.
    """
    trimmed = []
    for path in sorted(folder.glob("*.log")) if folder.is_dir() else []:
        try:
            if path.stat().st_size <= max_bytes:
                continue
            with open(path, "r+b") as fh:
                # One byte more than kept, so a cut that lands on a line start keeps that line.
                fh.seek(-(max_bytes + 1), os.SEEK_END)
                tail = fh.read()
                cut = tail.find(b"\n")
                tail = tail[cut + 1:] if cut != -1 else tail[1:]
                tail += fh.read()  # lines another process appended while this one read
                fh.seek(0)
                fh.write(tail)
                fh.truncate()
            trimmed.append(path.name)
        except OSError:
            continue
    return trimmed


_ANSI = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")


class _StampedFile:
    """A log file that stamps each line; stdout and stderr share one, so a line is stamped once."""

    def __init__(self, fh):
        self.fh = fh
        self._line_start = True

    def write(self, s: str) -> None:
        out = []
        for part in _ANSI.sub("", s).splitlines(keepends=True):
            if self._line_start:
                out.append(time.strftime("%Y-%m-%dT%H:%M:%S%z "))
            out.append(part)
            self._line_start = part.endswith("\n")
        self.fh.write("".join(out))

    def flush(self) -> None:
        self.fh.flush()


class _Tee:
    """A stream that writes to the console and to a stamped log file."""

    def __init__(self, console, file: _StampedFile):
        self.console, self.file = console, file

    def write(self, s: str) -> int:
        try:
            self.console.write(s)
        except Exception:  # noqa: BLE001  logging must never stop parleyd
            pass
        try:
            self.file.write(s)
        except Exception:  # noqa: BLE001
            pass
        return len(s)

    def flush(self) -> None:
        for stream in (self.console, self.file):
            try:
                stream.flush()
            except Exception:  # noqa: BLE001
                pass

    def __getattr__(self, name):
        return getattr(self.console, name)


def log_to_file(settings: Settings) -> Path | None:
    """Copy stdout and stderr to ~/.parley/logs/parleyd.log, so drop reasons outlive the container."""
    try:
        settings.logs.mkdir(parents=True, exist_ok=True)
        trim_logs(settings.logs)
        path = settings.logs / "parleyd.log"
        fh = open(path, "a", buffering=1, encoding="utf-8")
    except OSError as exc:
        print(f"parleyd: not logging to a file ({exc})", file=sys.stderr, flush=True)
        return None
    stamped = _StampedFile(fh)
    sys.stdout = _Tee(sys.stdout, stamped)
    sys.stderr = _Tee(sys.stderr, stamped)
    return path


def check_roots(settings: Settings) -> list[Path]:
    """Every folder granted to threads, checked; exits if any line of ~/.parley/roots fails."""
    try:
        return roots.granted(settings.home)
    except roots.RootError as exc:
        sys.exit(f"parleyd: refusing to start: {exc}")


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
    log_to_file(settings)  # before anything prints, and before uvicorn picks up sys.stderr
    granted = check_roots(settings)
    lock = _single_instance(settings)  # noqa: F841  (held for the process lifetime)
    host = "0.0.0.0" if Path("/.dockerenv").exists() else "127.0.0.1"
    print(f"parleyd: listening on {host}:{settings.port}, data in {settings.data}, "
          f"{len(granted)} granted folder{'s' if len(granted) != 1 else ''}", flush=True)
    app = create_app(settings)
    Server(uvicorn.Config(app, host=host, port=settings.port, log_level="warning", timeout_graceful_shutdown=3)).run()


if __name__ == "__main__":
    main()
