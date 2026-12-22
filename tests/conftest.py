"""Shared test doubles."""

from __future__ import annotations

import asyncio

import pytest

from parley.llm import LLMError
from parley.tts import Speech, TTSError


@pytest.fixture(autouse=True)
def _not_in_tmux(monkeypatch):
    """A TUI under test must not tag the pane pytest runs in."""
    monkeypatch.delenv("TMUX_PANE", raising=False)


class FakeTTS:
    """Stands in for Kokoro. up=False behaves like a stopped Kokoro."""

    def __init__(self, up: bool = True, delay: float = 0.0):
        self.up = up
        self.delay = delay
        self.calls: list[str] = []
        self.voice = "af_heart"
        self.voices_used: list[str] = []
        self.voice_names = ["af_heart", "af_bella", "am_adam", "bf_emma", "bm_george"]

    async def voices_info(self) -> dict:
        if not self.up:
            raise TTSError("connection refused")
        return {n: ({"overall_grade": "A", "target_quality": "A", "training_duration": "H hours"} if n == "af_heart" else {})
                for n in self.voice_names}

    @property
    def down(self) -> bool:
        return not self.up

    async def speak(self, text: str, speed: float | None = None, voice: str | None = None) -> Speech:
        self.calls.append(text)
        self.voices_used.append(voice or self.voice)
        if self.delay:
            await asyncio.sleep(self.delay)
        if not self.up:
            raise TTSError("connection refused")
        return Speech(audio=b"ID3fake-mp3:" + text.encode(), timings=[{"word": w, "start": i, "end": i + 1} for i, w in enumerate(text.split())])

    async def ping(self) -> bool:
        return self.up

    async def close(self) -> None:
        pass


class FakeLLM:
    """Stands in for the MLX summary server. up=False behaves like a stopped server.

    reply: a fixed answer, or a function of (system, user) -> answer.
    """

    def __init__(self, up: bool = False, reply=None, delay: float = 0.0):
        self.up = up
        self.reply = reply
        self.delay = delay
        self.calls: list[str] = []

    @property
    def down(self) -> bool:
        return not self.up

    async def chat(self, system: str, user: str, **kwargs) -> str:
        self.calls.append(user)
        if self.delay:
            await asyncio.sleep(self.delay)
        if not self.up:
            raise LLMError("connection refused")
        return self.reply(system, user) if callable(self.reply) else (self.reply or "")

    async def ping(self) -> bool:
        return self.up

    async def close(self) -> None:
        pass
