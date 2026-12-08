"""M4 Done-when, against the real summary model (runs only where it is installed).

- Every sample message gives a model-written line of at most 20 words starting with the repo name.
- Killing the model server falls back cleanly to the plain-trim line.

Skipped when ~/.parley/mlx or the model isn't there (CI). Run locally with: uv run pytest -m model
"""

from __future__ import annotations

import asyncio
import os
import re
import subprocess
import time
from pathlib import Path

import httpx
import pytest

from parley import models
from parley.cli import _free_port, _samples
from parley.llm import LLMError, MLXChat
from parley.strip import fallback_line
from parley.summarize import summarize

HOME = Path(os.environ.get("PARLEY_HOME") or "~/.parley").expanduser()
SERVER = HOME / "mlx" / "bin" / "mlx_lm.server"
MODEL = models.in_use(HOME)
BAD = re.compile(r"`|https?://|(^|\s)[~.]?/\S|\b[\w-]+\.(py|ts|js|go|md|ya?ml|json)\b")

pytestmark = [
    pytest.mark.model,
    pytest.mark.skipif(
        not SERVER.exists() or MODEL not in models.downloaded(HOME),
        reason="summary model not installed (scripts/dev.sh mlx-install)",
    ),
]


@pytest.fixture(scope="module")
def server():
    port = _free_port()
    env = {**os.environ, "HF_HOME": str(models.models_dir(HOME)), "HF_HUB_OFFLINE": "1"}
    proc = subprocess.Popen(
        [str(SERVER), "--model", MODEL, "--host", "127.0.0.1", "--port", str(port)],
        env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    url = f"http://127.0.0.1:{port}"
    deadline = time.time() + 120
    while time.time() < deadline:
        assert proc.poll() is None, "model server exited during start-up"
        try:
            if httpx.get(f"{url}/v1/models", timeout=0.5).status_code == 200:
                break
        except httpx.HTTPError:
            time.sleep(0.2)
    yield proc, url
    proc.terminate()
    proc.wait(timeout=10)


def test_golden_lines(server):
    _, url = server

    async def run():
        llm = MLXChat(url, "default_model")
        try:
            await summarize(llm, "api", "Warm up.", timeout=60)
            return [(name, *(await summarize(llm, "api", text, timeout=10))) for name, text in _samples()]
        finally:
            await llm.close()

    results = asyncio.run(run())
    assert len(results) >= 10
    for name, line, via, err in results:
        assert via == "model" and err is None, f"{name}: fell back ({err})"
        assert line.startswith("api: "), f"{name}: {line}"
        assert len(line.split()) - 1 <= 20, f"{name}: {len(line.split()) - 1} words: {line}"
        assert not BAD.search(line), f"{name}: code or path in {line}"
        assert not re.search(r"\b(I|you)\b", line[5:], re.IGNORECASE), f"{name}: speaks as I/you: {line}"


def test_killing_the_server_falls_back_to_trim(server):
    proc, url = server
    text = "## Done\nAll 42 tests pass and the branch is ready for review."

    async def run():
        llm = MLXChat(url, "default_model")
        try:
            before = await summarize(llm, "api", text, timeout=10)
            proc.terminate()
            proc.wait(timeout=10)
            after = await summarize(llm, "api", text, timeout=4)
            again = await summarize(llm, "api", text, timeout=4)
            return before, after, again
        finally:
            await llm.close()

    before, after, again = asyncio.run(run())
    assert before[1] == "model"
    assert after == (fallback_line("api", text), "trim", after[2]) and isinstance(after[2], LLMError)
    assert again[1] == "trim" and again[2].skipped  # marked down: no second attempt per line
