"""Regenerate the README screenshots in docs/img/ (SVG, straight from the real TUI).

    uv run python scripts/screenshots.py

Runs parleyd in-process with scripted stand-ins for the models and Kokoro, the real
player against tests/fake_mpv.py, and drives `parley tui` headless. Nothing is
downloaded and no model runs: every spoken line and thread reply below is scripted,
so the pictures are the same on every run. The sessions are made up.
"""

from __future__ import annotations

import asyncio
import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

import httpx
import uvicorn

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "docs" / "img"
sys.path.insert(0, str(ROOT / "tests"))

from conftest import FakeTTS  # noqa: E402

from parley.config import Settings  # noqa: E402
from parley.daemon import create_app  # noqa: E402
from parley.llm import LLMError  # noqa: E402
from parley.mpv import MPV  # noqa: E402
from parley.tui import ParleyTUI  # noqa: E402
from parley.tui_thread import ThreadScreen  # noqa: E402

SIZE = (132, 38)

# What each made-up Claude Code session said when it finished (oldest first), and the
# line the summary model turns it into.
SESSIONS = [
    ("docs-site", "docs-site",
     "## Done\n\nThe broken links in the getting-started guide are fixed and the link checker passes.\n\n"
     "## Next\n\nThe search index still lists two removed pages; rebuilding it is a separate job.",
     "docs-site: broken links fixed, link checker passes; search index still needs a rebuild."),
    ("infra", "infra",
     "Claude needs your permission to use Bash",  # a permission prompt: spoken as-is, no model
     ""),
    ("web", "web",
     "## Dark mode\n\nThe settings page now follows the system theme and remembers an explicit choice.\n\n"
     "## Tests\n\nAdded three component tests; the full suite passes (214 tests).",
     "web: dark mode follows the system theme now, and all 214 tests pass."),
    ("api", "api",
     "## Summary\n\nThe flaky checkout test came from retries firing too fast: the client retried after "
     "200 ms with no jitter, so three workers hammered the mock at the same instant.\n\n"
     "## Fix\n\nRetries now back off exponentially with full jitter, capped at 5 seconds. "
     "The checkout test passed 50 runs in a row.\n\n"
     "## Still open\n\nThe payment client has its own retry loop with the same problem. "
     "I left it alone; it needs a decision on whether to share the helper.",
     "api: flaky checkout test fixed with jittered backoff; payment client has the same bug, needs a call."),
]

# One-sentence summaries of each section, read aloud on demand.
SECTIONS = {
    "The flaky checkout test came": "Retries fired every 200 milliseconds with no jitter, so workers collided.",
    "Retries now back off": "Backoff is exponential with full jitter now, and the test passed fifty runs.",
    "The payment client has": "The payment client repeats the same mistake and needs a decision.",
    "The broken links": "Links in the guide are fixed and the checker passes.",
    "The search index": "Two removed pages are still in the search index.",
    "The settings page": "Settings follow the system theme and remember your choice.",
    "Added three component tests": "Three new tests, and the full suite passes.",
}

THREAD_Q = "should the payment client reuse the new retry helper?"
THREAD_REPLY = (
    "## Short answer\n\n"
    "Yes. The payment client's loop (payments/client.py:41) retries on a fixed 250 ms sleep, the same "
    "pattern that made checkout flaky. `retry_with_backoff` in retry.py already takes the retryable "
    "exceptions as an argument, so the payment client can pass its own.\n\n"
    "## What changes\n\n"
    "- Replace the `for attempt in range(3)` loop with one `retry_with_backoff(...)` call.\n"
    "- Keep the idempotency key on every attempt; the helper doesn't touch headers.\n"
    "- The cap of 5 s fits inside the 30 s request budget set in settings.py.\n\n"
    "## Risk\n\n"
    "Low. The session's transcript shows the same change ran clean in checkout for 50 runs."
)
THREAD_SAID = "Yes: swap the payment client's fixed sleep for the shared helper and keep the idempotency key."
THREAD_SECTIONS = {
    "Yes. The payment client": "The payment loop sleeps a fixed 250 milliseconds; the helper fits as is.",
    "Replace the": "One helper call replaces the loop, and the idempotency key stays.",
    "Low. The session": "Low risk: the same change already held for fifty runs.",
}


def summary_reply(system: str, user: str) -> str:
    if all(key in user for key in THREAD_SECTIONS):  # the whole thread reply, not one section
        return THREAD_SAID
    for _, _, text, line in SESSIONS:
        if line and user.strip()[:40] in text or line and text.split("\n")[-1][:40] in user:
            return line
    for table in (SECTIONS, THREAD_SECTIONS):
        for key, line in table.items():
            if key in user:
                return line
    raise LLMError("no scripted line")  # parley falls back to the first sentence


class ScriptedLLM:
    """The summary model, scripted."""

    down = False

    async def chat(self, system: str, user: str, **kwargs) -> str:
        return summary_reply(system, user)

    async def ping(self) -> bool:
        return True

    async def close(self) -> None:
        pass


class ScriptedThreadModel:
    """The thread model, scripted: think, read two files, answer."""

    label = "Qwen3.5-9B"
    remote = False

    def __init__(self):
        self.scripts = [
            [{"reasoning": "The user wants to know if the payment client should share the helper. "
                           "Read the helper first, then the payment client's loop."},
             {"call": ("read_file", {"path": "retry.py"})}],
            [{"reasoning": "Helper takes retry_on. Now the payment loop."},
             {"call": ("read_file", {"path": "payments/client.py"})}],
            [{"content": THREAD_REPLY}],
        ]

    async def stream(self, messages, *, tools, thinking, max_tokens):
        script = self.scripts.pop(0) if self.scripts else [{"content": "Done."}]
        calls = []
        for d in script:
            if "call" in d:
                name, args = d["call"]
                calls.append({"id": f"id{len(calls)}", "type": "function", "function": {"name": name, "arguments": json.dumps(args)}})
            elif "reasoning" in d:
                for word in d["reasoning"].split(" "):  # stream it, so "thought for" shows a real time
                    await asyncio.sleep(0.06)
                    yield {"reasoning": word + " "}
            else:
                yield d
        yield {"tool_calls": calls, "finish": "tool_calls" if calls else "stop", "usage": {"prompt_tokens": 6120}}

    async def chat(self, system, user, **kw):
        return summary_reply(system, user)

    async def window(self, hint=None):
        return hint or 32_768

    async def close(self):
        pass


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def make_repo(host: Path) -> Path:
    repo = host / "src" / "api"
    (repo / ".git").mkdir(parents=True)
    (repo / "payments").mkdir()
    (repo / "retry.py").write_text(
        '"""Retries with exponential backoff and full jitter."""\n\n'
        "import random\nimport time\n\nBASE = 0.2\nCAP = 5.0\n\n\n"
        "def retry_with_backoff(fn, retry_on=(ConnectionError,), attempts=5):\n"
        "    for n in range(attempts):\n        try:\n            return fn()\n"
        "        except retry_on:\n            if n == attempts - 1:\n                raise\n"
        "            time.sleep(random.uniform(0, min(CAP, BASE * 2 ** n)))\n")
    (repo / "payments" / "client.py").write_text(
        "import time\n\n\nclass PaymentClient:\n" + "    ...\n" * 34 +
        "    def charge(self, req):\n        for attempt in range(3):\n            try:\n"
        "                return self._post(req)\n            except ConnectionError:\n"
        "                time.sleep(0.25)\n        raise PaymentUnavailable()\n")
    return repo


async def wait_for(cond, timeout=20.0):
    end = asyncio.get_running_loop().time() + timeout
    while not cond():
        if asyncio.get_running_loop().time() > end:
            raise TimeoutError("screenshot step timed out")
        await asyncio.sleep(0.05)


def shot(app, name: str) -> None:
    app.save_screenshot(filename=f"{name}.svg", path=str(OUT))
    print(f"wrote docs/img/{name}.svg")


async def drive(settings: Settings, sock: Path) -> None:
    app = ParleyTUI(settings, mpv=MPV(sock))
    async with app.run_test(size=SIZE) as pilot:
        await wait_for(lambda: len(app.entries) == len(SESSIONS) and app.mpv.connected)
        await wait_for(lambda: app.selected and app.selected["repo"] == "api" and app.doc.get("said") and app.doc.get("said").timings)
        # Every section gets its spoken summary in the background; wait so the pane shows them.
        await wait_for(lambda: all(b.said for b in app.doc.blocks if b.kind == "section"), timeout=30)

        # 1. History: replaying the newest line, paused mid-sentence on a highlighted word.
        await pilot.press("enter")
        await wait_for(lambda: app.reader.started and app.mpv.properties.get("time-pos"))
        # Pause and land mid-sentence (fake_mpv has no "cycle", so set pause directly).
        await app.mpv.command("set_property", "pause", True)
        await app.mpv.command("seek", 3.2, "absolute")
        await wait_for(lambda: app.doc.get("said").highlight is not None)
        await pilot.pause(0.5)
        shot(app, "history")
        await pilot.press("escape")
        await wait_for(lambda: not app.reader.active)

        # 2. A deep-dive thread on that line: thinking, read-only tool calls, an answer read aloud.
        await pilot.press("t")
        await wait_for(lambda: isinstance(app.screen, ThreadScreen) and app.screen.thread)
        screen = app.screen
        await pilot.press(*THREAD_Q)
        await pilot.press("enter")
        await wait_for(lambda: any(b.kind == "said" and b.turn for b in screen.doc.blocks), timeout=30)
        await wait_for(lambda: all(b.said for b in screen.doc.blocks if b.kind == "section"), timeout=30)
        await pilot.pause(0.5)
        screen.doc.focus()
        await pilot.press("G")
        await pilot.pause(0.3)
        shot(app, "thread")
        await pilot.press("escape")
        await wait_for(lambda: app.on_history())
        await pilot.press("q")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix="parley-shots-"))
    host = tmp / "hosthome"
    repo = make_repo(host)
    for name in ("web", "infra", "docs-site"):
        (host / "src" / name / ".git").mkdir(parents=True)
    os.environ["PARLEY_HOST_HOME"] = str(host)
    home = tmp / "home"
    home.mkdir()
    (home / "roots").write_text(f"{repo.resolve()}\n")
    port = free_port()
    settings = Settings(home=home, port=port, ttl=90, notify_ttl=600, thread_model="mlx-community/Qwen3.5-9B-MLX-8bit")
    app = create_app(settings, FakeTTS(), ScriptedLLM())
    model = ScriptedThreadModel()
    app.state.daemon.engine.model = model
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning"))
    threading.Thread(target=server.run, daemon=True).start()
    while not server.started:
        time.sleep(0.02)

    sock = Path(tempfile.mkdtemp(prefix="ps", dir="/tmp")) / "mpv.sock"
    bindir = tmp / "bin"
    bindir.mkdir()
    (bindir / "mpv").write_text(f'#!/bin/sh\nexec "{sys.executable}" "{ROOT / "tests/fake_mpv.py"}" "$@"\n')
    (bindir / "mpv").chmod(0o755)
    env = {**os.environ, "PATH": f"{bindir}:{os.environ['PATH']}", "PARLEY_PORT": str(port), "PARLEY_HOME": str(home),
           "PARLEY_MPV_SOCKET": str(sock), "FAKE_MPV_LOG": str(tmp / "mpv.log"), "FAKE_MPV_SECONDS": "4"}
    player = subprocess.Popen([str(Path(sys.executable).parent / "parley"), "player"], env=env)
    try:
        url = f"http://127.0.0.1:{port}"
        for i, (sid, name, text, _) in enumerate(SESSIONS):
            kind = "notify" if name == "infra" else "stop"
            httpx.post(f"{url}/enqueue", json={"session": sid, "repo": name, "kind": kind, "text": text,
                                               "cwd": str(host / "src" / name)})
            deadline = time.time() + 15
            while len(httpx.get(f"{url}/history").json()) <= i and time.time() < deadline:
                time.sleep(0.1)
        asyncio.run(drive(settings, sock))
    finally:
        server.should_exit = True
        player.terminate()
        try:
            player.wait(timeout=5)
        except subprocess.TimeoutExpired:
            player.kill()
        shutil.rmtree(tmp, ignore_errors=True)
        shutil.rmtree(sock.parent, ignore_errors=True)


if __name__ == "__main__":
    main()
