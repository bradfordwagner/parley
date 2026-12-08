"""Client for parley's local MLX model servers (OpenAI-style /v1/chat/completions).

Every model call in parley goes through here, so another runtime (Ollama, see the
Roadmap) only needs a different `thinking` switch, not changes elsewhere.
Like the TTS client, a failure marks the server down for a short while so a
stopped server costs one call, not one per line.
"""

from __future__ import annotations

import re
import time

import httpx

CONNECT_TIMEOUT_S = 0.5
DOWN_FOR_S = 15.0
_THINK = re.compile(r"<think>.*?</think>", re.DOTALL)


class LLMError(Exception):
    def __init__(self, message: str, skipped: bool = False):
        super().__init__(message)
        self.skipped = skipped  # True when the server wasn't tried because it is marked down


class MLXChat:
    def __init__(self, url: str, model: str):
        self.url = url.rstrip("/")
        self.model = model
        self._down_until = 0.0
        self._client = httpx.AsyncClient(timeout=httpx.Timeout(30.0, connect=CONNECT_TIMEOUT_S))

    @property
    def down(self) -> bool:
        return time.monotonic() < self._down_until

    async def ping(self) -> bool:
        try:
            return (await self._client.get(f"{self.url}/v1/models", timeout=0.5)).status_code == 200
        except httpx.HTTPError:
            return False

    async def close(self) -> None:
        await self._client.aclose()

    async def chat(
        self, system: str, user: str, *, max_tokens: int = 60, timeout: float = 4.0, thinking: bool = False
    ) -> str:
        """One completion. Raises LLMError when the server is down, slow or returns junk."""
        if self.down:
            raise LLMError("model server marked down", skipped=True)
        try:
            r = await self._client.post(
                f"{self.url}/v1/chat/completions",
                json={
                    # The server serves one model; "default_model" always means that one, so
                    # the client never asks it to load a different model.
                    "model": "default_model",
                    "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
                    "max_tokens": max_tokens,
                    "temperature": 0.0,
                    "stream": False,
                    # Qwen3.5's chat template reads this; mlx_lm.server passes it through.
                    "chat_template_kwargs": {"enable_thinking": thinking},
                },
                timeout=httpx.Timeout(timeout, connect=CONNECT_TIMEOUT_S),
            )
            r.raise_for_status()
            text = r.json()["choices"][0]["message"]["content"]
            if not isinstance(text, str):
                raise ValueError("no text in reply")
        except httpx.TimeoutException as exc:
            if isinstance(exc, httpx.ConnectTimeout):
                # Never reached the server: treat as down, like a refused connection.
                self._down_until = time.monotonic() + DOWN_FOR_S
                raise LLMError(f"cannot connect within {CONNECT_TIMEOUT_S:.1f} s") from exc
            # Slow, not down: don't skip the next line's attempt.
            raise LLMError(f"timed out after {timeout:.1f} s") from exc
        except (httpx.HTTPError, ValueError, KeyError, IndexError, TypeError) as exc:
            self._down_until = time.monotonic() + DOWN_FOR_S
            raise LLMError(f"{type(exc).__name__}: {exc}") from exc
        self._down_until = 0.0
        return _THINK.sub("", text).strip()
