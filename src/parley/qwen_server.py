"""Qwen3-TTS behind the part of Kokoro-FastAPI's API that parley uses.

`parley-service voice` runs this in place of Kokoro, on the same port, from ~/.parley/qwen
(mlx-audio on the Mac's GPU). parleyd talks to both servers the same way:

    GET  /health                 200 {"voice_model": "qwen-0.6b"} once the model is loaded, 503 before
    GET  /v1/audio/voices        the model's speakers
    POST /dev/captioned_speech   {"input", "voice", "speed"} -> {"audio": base64 mp3, "timestamps": [...]}

Word timings come from a second small model, Qwen3-ForcedAligner; if it fails on a clip, the clip
goes out without them and parleyd estimates. Nothing here reaches the network: the models load
from ~/.parley/models by path. Only the standard library is imported until the model loads, so
the tests run without MLX.
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import queue
import re
import select
import shutil
import socket
import subprocess
import sys
import threading
import traceback
from concurrent.futures import Future
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from . import voice_models

RATE = 24_000          # Qwen3-TTS's sample rate; clips are mono 16-bit
CHUNK_CHARS = 300      # about 20 s of speech: a live line waits for at most one chunk of a long reading
CHUNK_GAP_S = 0.15     # between chunks, where a sentence ends
MP3_KBPS = 128         # what Kokoro-FastAPI sends, and what tts.estimate_timings assumes
CACHE_BYTES = 2 * 2**30  # MLX keeps freed buffers; without a limit they grew past 10 GB
MAX_BODY = 1_000_000
MIN_SPEED, MAX_SPEED = 0.25, 4.0  # what Kokoro-FastAPI takes, so PARLEY_VOICE_SPEED works for either
_PAUSE = re.compile(r"^\[pause:(\d+(?:\.\d+)?)s\]")  # parley's lead-in, as Kokoro-FastAPI spells it
_SENTENCE = re.compile(r"(?<=[.!?;:])\s+")
# Speakers by the language they were recorded in; the two English ones suit parley's lines.
LANGUAGES = {
    "aiden": "English", "ryan": "English", "ono_anna": "Japanese", "sohee": "Korean",
    "vivian": "Chinese", "serena": "Chinese", "uncle_fu": "Chinese", "dylan": "Chinese", "eric": "Chinese",
}

Span = tuple[str, float, float]  # word, start, end (seconds)


def split_lead_in(text: str) -> tuple[float, str]:
    m = _PAUSE.match(text)
    return (min(float(m[1]), 5.0), text[m.end():].strip()) if m else (0.0, text.strip())


def chunks(text: str, limit: int = CHUNK_CHARS) -> list[str]:
    """Whole sentences packed up to `limit` characters; a longer sentence is cut between words."""
    out: list[str] = []
    cur = ""
    for sentence in _SENTENCE.split(text.strip()):
        pieces, line = [], ""
        for word in sentence.split():
            if line and len(line) + 1 + len(word) > limit:
                pieces.append(line)
                line = word
            else:
                line = f"{line} {word}" if line else word
        if line:
            pieces.append(line)
        for piece in pieces:
            if cur and len(cur) + 1 + len(piece) > limit:
                out.append(cur)
                cur = piece
            else:
                cur = f"{cur} {piece}" if cur else piece
    if cur:
        out.append(cur)
    return out


def spans_ok(spans: list[Span], seconds: float) -> bool:
    """Usable for click-to-seek: present, in order, inside the clip."""
    starts = [s for _, s, _ in spans]
    return bool(spans) and starts == sorted(starts) and all(0 <= s <= e <= seconds + 0.5 for _, s, e in spans)


def with_punctuation(text: str, spans: list[Span]) -> list[Span]:
    """The aligner returns bare words; put back the text's own spelling ("review" -> "review.")."""
    words = [w for w in text.split() if any(c.isalnum() or c == "'" for c in w)]
    return [(w, s, e) for w, (_, s, e) in zip(words, spans)] if len(words) == len(spans) else spans


def silence(seconds: float) -> bytes:
    return b"\0\0" * round(seconds * RATE)


def encode(pcm: bytes, speed: float) -> bytes:
    """mp3 through ffmpeg, at `speed` without changing the pitch (Qwen has no speed of its own)."""
    steps = [0.5, speed / 0.5] if speed < 0.5 else [speed]  # one atempo goes no lower than 0.5
    tempo = ["-af", ",".join(f"atempo={x:g}" for x in steps)] if abs(speed - 1.0) > 1e-6 else []
    r = subprocess.run(
        ["ffmpeg", "-v", "error", "-f", "s16le", "-ar", str(RATE), "-ac", "1", "-i", "pipe:0", *tempo,
         "-codec:a", "libmp3lame", "-b:a", f"{MP3_KBPS}k", "-f", "mp3", "pipe:1"],
        input=pcm, capture_output=True, timeout=60)
    if r.returncode != 0 or not r.stdout:
        raise RuntimeError(f"ffmpeg: {r.stderr.decode(errors='replace').strip()[:300]}")
    return r.stdout


class Qwen:
    """The speech model and the aligner. Load and use it on one thread: MLX streams belong to it."""

    def __init__(self, home: Path, name: str):
        import mlx.core as mx
        from mlx_audio.stt.utils import load_model as load_aligner
        from mlx_audio.tts.utils import load_model as load_speech

        mx.set_cache_limit(CACHE_BYTES)
        self.speech = load_speech(voice_models.snapshot(home, voice_models.MODELS[name]))
        self.aligner = load_aligner(voice_models.snapshot(home, voice_models.ALIGNER))
        self.voices = [v.lower() for v in self.speech.get_supported_speakers()]
        self.say("Warm up.", voice_models.QWEN_VOICE)

    def say(self, text: str, voice: str) -> tuple[bytes, list[Span]]:
        import numpy as np

        # 12.5 tokens are a second of audio. This is about three times normal speech, so only a
        # take that lost the plot reaches it; sampling differs each time, so try once more.
        cap = max(200, 3 * len(text))
        for _ in range(2):
            parts = list(self.speech.generate_custom_voice(
                text=text, speaker=voice, language="english", max_tokens=cap))
            if parts and sum(p.token_count for p in parts) < cap:
                break
        else:
            raise RuntimeError("the model produced no usable speech")
        audio = np.concatenate([np.asarray(p.audio, dtype=np.float32).reshape(-1) for p in parts])
        pcm = (np.clip(audio, -1.0, 1.0) * 32767).astype("<i2").tobytes()
        return pcm, self.align(audio, text)

    def align(self, audio, text: str) -> list[Span]:
        import numpy as np
        from mlx_audio.utils import resample_audio

        try:
            wav = np.asarray(resample_audio(audio, RATE, 16_000), dtype=np.float32)
            spans = [(i.text, float(i.start_time), float(i.end_time))
                     for i in self.aligner.generate(wav, text, language="English")]
        except Exception as exc:  # noqa: BLE001  a clip without timings is still a clip
            print(f"qwen: no word timings ({type(exc).__name__}: {exc})", flush=True)
            return []
        return with_punctuation(text, spans) if spans_ok(spans, len(audio) / RATE) else []


class Worker(threading.Thread):
    """Runs the model on its own thread, one chunk at a time, first come first served.

    A reading asks for its next chunk only when it has the last one, so a live line that arrives
    meanwhile gets in between."""

    def __init__(self, load):
        super().__init__(daemon=True)
        self.load = load  # () -> an object with .voices and .say(text, voice)
        self.voices: list[str] = []
        self.ready = threading.Event()
        self.jobs: queue.Queue = queue.Queue()

    def run(self) -> None:
        try:
            model = self.load()
        except BaseException:  # noqa: BLE001
            traceback.print_exc()
            os._exit(1)  # no model, no server: `parley voice` notices, and goes back
        self.voices = model.voices
        self.ready.set()
        while True:
            text, voice, done = self.jobs.get()
            if not done.set_running_or_notify_cancel():
                continue
            try:
                done.set_result(model.say(text, voice))
            except Exception as exc:  # noqa: BLE001  one bad clip must not end the server
                done.set_exception(exc)

    def say(self, text: str, voice: str) -> tuple[bytes, list[Span]]:
        done: Future = Future()
        self.jobs.put((text, voice, done))
        return done.result()


def speak(worker: Worker, text: str, voice: str, speed: float, gone=lambda: False) -> dict | None:
    """The reply for one clip; None if the client left before it was done."""
    lead, text = split_lead_in(text)
    # Tempo applies to the whole clip, so the lead-in is stretched first to come out as asked.
    pcm = [silence(lead * speed)]
    at = lead * speed
    words: list[Span] = []
    timed = True
    for n, chunk in enumerate(chunks(text)):
        if gone():
            return None
        if n:
            pcm.append(silence(CHUNK_GAP_S))
            at += CHUNK_GAP_S
        audio, spans = worker.say(chunk, voice)
        timed = timed and bool(spans)
        words += [(w, at + s, at + e) for w, s, e in spans]
        pcm.append(audio)
        at += len(audio) / 2 / RATE
    mp3 = encode(b"".join(pcm), speed)
    return {
        "audio": base64.b64encode(mp3).decode(),
        "audio_format": "audio/mpeg",
        # One chunk without timings would leave a hole: give none, and parleyd estimates them all.
        "timestamps": [{"word": w, "start_time": round(s / speed, 3), "end_time": round(e / speed, 3)}
                       for w, s, e in words] if timed else [],
    }


class Handler(BaseHTTPRequestHandler):
    server: "Server"

    def log_message(self, *args) -> None:  # requests are in parleyd's log; errors are printed below
        pass

    def reply(self, status: int, body: dict) -> None:
        raw = json.dumps(body).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def client_gone(self) -> bool:
        """parleyd gave up (a timeout, a stop): don't spend the GPU on the rest."""
        try:
            return bool(select.select([self.connection], [], [], 0)[0]) and not self.connection.recv(1, socket.MSG_PEEK)
        except OSError:
            return True

    def do_GET(self) -> None:
        w = self.server.worker
        if self.path == "/health":
            ok = w.ready.is_set()
            self.reply(200 if ok else 503, {"status": "healthy" if ok else "loading", "voice_model": self.server.name})
        elif self.path == "/v1/audio/voices":
            self.reply(200, {"voices": [{"id": v, "language": LANGUAGES.get(v, "")} for v in w.voices]})
        else:
            self.reply(404, {"detail": "not found"})

    def do_POST(self) -> None:
        if self.path != "/dev/captioned_speech":
            self.reply(404, {"detail": "not found"})
            return
        w = self.server.worker
        if not w.ready.is_set():
            self.reply(503, {"detail": "the model is loading"})
            return
        try:
            size = int(self.headers.get("Content-Length") or 0)
            if not 0 < size <= MAX_BODY:
                raise ValueError("bad length")
            body = json.loads(self.rfile.read(size))
            text, speed = str(body["input"]), float(body.get("speed") or 1.0)
            if not MIN_SPEED <= speed <= MAX_SPEED:  # also refuses nan
                raise ValueError(f"speed must be {MIN_SPEED:g} to {MAX_SPEED:g}")
            if not split_lead_in(text)[1]:
                raise ValueError("nothing to say")
        except (ValueError, KeyError, TypeError) as exc:
            self.reply(422, {"detail": f"{type(exc).__name__}: {exc}"})
            return
        # A Kokoro voice can arrive while the switch is under way: speak it in the default one.
        voice = str(body.get("voice") or "").lower()
        voice = voice if voice in w.voices else voice_models.QWEN_VOICE
        try:
            out = speak(w, text, voice, speed, self.client_gone)
        except Exception as exc:  # noqa: BLE001  reported to parleyd, which falls back to say
            print(f"qwen: {type(exc).__name__}: {exc}", flush=True)
            self.reply(500, {"detail": f"{type(exc).__name__}: {exc}"[:300]})
            return
        if out is not None:
            try:
                self.reply(200, out)
            except OSError:
                pass  # left just now


class Server(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, port: int, name: str, worker: Worker):
        super().__init__(("127.0.0.1", port), Handler)
        self.name, self.worker = name, worker


def main() -> None:
    p = argparse.ArgumentParser(prog="parley.qwen_server")
    p.add_argument("model", choices=[n for n in voice_models.MODELS if n != voice_models.KOKORO])
    p.add_argument("--port", type=int, required=True)
    a = p.parse_args()
    home = Path(os.environ.get("PARLEY_HOME") or Path.home() / ".parley")
    if not shutil.which("ffmpeg"):
        sys.exit("qwen: ffmpeg is missing (brew install ffmpeg)")
    worker = Worker(lambda: Qwen(home, a.model))
    server = Server(a.port, a.model, worker)  # binds first: a taken port fails before the model loads
    worker.start()
    print(f"qwen: {a.model} on 127.0.0.1:{a.port}", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
