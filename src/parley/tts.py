"""TTS client: one sentence in, an mp3 plus word timings out.

Uses Kokoro-FastAPI's /dev/captioned_speech (OpenAI-style speech with word
timestamps). parley's Qwen server (qwen_server.py) answers the same calls on the same
port, so this client talks to whichever one runs. When the server is unreachable the client says so quickly and stays
"down" for a short while, so a stopped server costs one timeout, not one per line.
"""

from __future__ import annotations

import base64
import re
import time
from dataclasses import dataclass

import httpx

TIMEOUT_S = 15.0       # synthesis of one sentence; MPS warm-up can take a few seconds
CONNECT_TIMEOUT_S = 1.0
DOWN_FOR_S = 15.0      # after a failure, skip Kokoro for this long, then try again
_PAUSE_TAG = re.compile(r"\[pause:[^\]]*\]", re.IGNORECASE)


@dataclass
class Speech:
    audio: bytes                      # mp3
    timings: list[dict]               # [{"word", "start", "end"}], seconds


def synth_timeout(text: str) -> float:
    """15 s covers one sentence; a full message (up to 4,000 characters) needs longer: Qwen makes
    roughly 45 characters of speech a second on an M1 Max."""
    return max(TIMEOUT_S, len(text) / 20)


class TTSError(Exception):
    def __init__(self, message: str, skipped: bool = False):
        super().__init__(message)
        self.skipped = skipped  # True when Kokoro wasn't even tried because it is marked down


class Kokoro:
    def __init__(self, url: str, voice: str = "af_heart", speed: float = 1.0, lead_in: float = 0.35):
        self.url = url.rstrip("/")
        self.voice = voice
        self.speed = speed
        # Silence before the first word (Kokoro pause tag): Kokoro starts speech at the very
        # first sample, and the opening "<repo>:" came out swallowed. Its timings include it.
        self.lead_in = max(0.0, lead_in)
        self._down_until = 0.0
        self._client = httpx.AsyncClient(timeout=httpx.Timeout(TIMEOUT_S, connect=CONNECT_TIMEOUT_S))

    @property
    def down(self) -> bool:
        return time.monotonic() < self._down_until

    async def ping(self) -> bool:
        """True if the server answers its /health right now (short timeout; for /health only)."""
        try:
            r = await self._client.get(f"{self.url}/health", timeout=0.5)
        except httpx.HTTPError:
            return False
        if r.status_code != 200:
            return False
        self._down_until = 0.0  # back: `parley voice` asks /health after a switch, so the next line uses it
        return True

    async def voices_info(self) -> dict[str, dict]:
        """The voices Kokoro has (`GET /v1/audio/voices`) with what it says about each (its
        `overall_grade`, `target_quality`, `training_duration`); raises TTSError if it can't say."""
        try:
            r = await self._client.get(f"{self.url}/v1/audio/voices", timeout=3)
            r.raise_for_status()
            return parse_voices(r.json()["voices"])
        except (httpx.HTTPError, ValueError, KeyError, TypeError) as exc:
            raise TTSError(f"{type(exc).__name__}: {exc}") from exc

    async def voices(self) -> list[str]:
        return sorted(await self.voices_info())

    def _with_lead_in(self, text: str) -> str:
        text = " ".join(_PAUSE_TAG.sub(" ", text).split())  # only parley adds pauses
        return f"[pause:{self.lead_in:.2f}s]{text}" if self.lead_in > 0 else text

    async def close(self) -> None:
        await self._client.aclose()

    async def speak(self, text: str, speed: float | None = None, voice: str | None = None) -> Speech:
        """Synthesize text (in `voice`, or the current one); raises TTSError if Kokoro is down, slow or returns junk."""
        if self.down:
            raise TTSError("kokoro marked down", skipped=True)
        try:
            r = await self._client.post(
                f"{self.url}/dev/captioned_speech",
                json={
                    "model": "kokoro",
                    "input": self._with_lead_in(text),
                    "voice": voice or self.voice,
                    "speed": self.speed if speed is None else speed,
                    "response_format": "mp3",
                    "stream": False,
                },
                timeout=httpx.Timeout(synth_timeout(text), connect=CONNECT_TIMEOUT_S),
            )
            r.raise_for_status()
            data = r.json()
            audio = base64.b64decode(data["audio"])
            if not audio:
                raise ValueError("empty audio")
        except (httpx.HTTPError, ValueError, KeyError, TypeError) as exc:
            self._down_until = time.monotonic() + DOWN_FOR_S
            raise TTSError(f"{type(exc).__name__}: {exc}") from exc
        self._down_until = 0.0
        timings = parse_timings(data.get("timestamps") if isinstance(data, dict) else None)
        return Speech(audio=audio, timings=timings or estimate_timings(text, len(audio)))


def parse_voices(raw: object) -> dict[str, dict]:
    """Voice name -> its ratings, from Kokoro-FastAPI's list: objects with an `id` (this release),
    or plain names (no ratings). Qwen's voices have a `language` and no ratings."""
    if not isinstance(raw, list):
        raise ValueError("voices is not a list")
    out: dict[str, dict] = {}
    for v in raw:
        if isinstance(v, str) and v:
            out[v] = {}
        elif isinstance(v, dict) and isinstance(v.get("id"), str) and v["id"]:
            out[v["id"]] = {k: v[k] for k in ("overall_grade", "target_quality", "training_duration", "language") if isinstance(v.get(k), str)}
    return out


def parse_timings(raw: object) -> list[dict]:
    """Kokoro's word timestamps; [] if missing or malformed (the caller then estimates them)."""
    if not isinstance(raw, list):
        return []
    try:
        return [
            {"word": t["word"], "start": float(t["start_time"]), "end": float(t["end_time"])}
            for t in raw
            if isinstance(t, dict) and "word" in t
        ]
    except (KeyError, TypeError, ValueError):
        return []


def estimate_timings(text: str, audio_bytes: int, kbps: int = 128) -> list[dict]:  # Kokoro-FastAPI mp3 is 128 kbps
    """Fallback timings: share the clip's length across words by character count."""
    words = text.split()
    if not words:
        return []
    duration = audio_bytes * 8 / (kbps * 1000)
    total = sum(len(w) for w in words)
    out, t = [], 0.0
    for w in words:
        d = duration * len(w) / total
        out.append({"word": w, "start": round(t, 3), "end": round(t + d, 3)})
        t += d
    return out
