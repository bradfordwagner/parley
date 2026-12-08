"""Shared test doubles."""

from __future__ import annotations

import asyncio

from parley.tts import Speech, TTSError


class FakeTTS:
    """Stands in for Kokoro. up=False behaves like a stopped Kokoro."""

    def __init__(self, up: bool = True, delay: float = 0.0):
        self.up = up
        self.delay = delay
        self.calls: list[str] = []
        self.down = False

    async def speak(self, text: str) -> Speech:
        self.calls.append(text)
        if self.delay:
            await asyncio.sleep(self.delay)
        if not self.up:
            raise TTSError("connection refused")
        return Speech(audio=b"ID3fake-mp3:" + text.encode(), timings=[{"word": w, "start": i, "end": i + 1} for i, w in enumerate(text.split())])

    async def ping(self) -> bool:
        return self.up

    async def close(self) -> None:
        pass
