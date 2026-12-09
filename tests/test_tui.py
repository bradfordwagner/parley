"""M7 Done-when, end to end: parleyd + the real player + fake mpv, driven through the TUI.

Pick an earlier line, replay it, click a word to jump there, open the full message.
"""

from __future__ import annotations

import asyncio
import os
import socket
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

import httpx
import pytest
import uvicorn

from conftest import FakeLLM, FakeTTS
from parley.config import Settings
from parley.daemon import create_app
from parley.mpv import MPV
from parley.tui import ParleyTUI, current_word, transcript_markup

ROOT = Path(__file__).resolve().parent.parent


def test_transcript_markup_and_current_word():
    t = [{"word": "api", "start": 0.0, "end": 0.4}, {"word": ":", "start": 0.4, "end": 0.5},
         {"word": "done[x]", "start": 0.5, "end": 1.0}, {"word": ".", "start": 1.0, "end": 1.1}]
    m = transcript_markup(t, "api: done.", current=2)
    assert "[@click=app.seek_to(0.500)]" in m and "[reverse]" in m and "done\\[x]" in m
    assert current_word(t, 0.7) == 2 and current_word(t, 5) is None and current_word(t, None) is None
    assert transcript_markup([], "plain [text]", None) == "plain \\[text]"


def _free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.fixture
def stack(tmp_path):
    port = _free_port()
    home = tmp_path / "home"
    settings = Settings(home=home, port=port, ttl=90, notify_ttl=600)
    server = uvicorn.Server(uvicorn.Config(create_app(settings, FakeTTS(), FakeLLM()), host="127.0.0.1", port=port, log_level="warning"))
    threading.Thread(target=server.run, daemon=True).start()
    while not server.started:
        time.sleep(0.02)
    sock = Path(tempfile.mkdtemp(prefix="pt", dir="/tmp")) / "mpv.sock"
    bindir = tmp_path / "bin"
    bindir.mkdir()
    (bindir / "mpv").write_text(f'#!/bin/sh\nexec python3 "{ROOT / "tests/fake_mpv.py"}" "$@"\n')
    (bindir / "mpv").chmod(0o755)
    log = tmp_path / "mpv.log"
    env = {**os.environ, "PATH": f"{bindir}:{os.environ['PATH']}", "PARLEY_PORT": str(port), "PARLEY_HOME": str(home),
           "PARLEY_MPV_SOCKET": str(sock), "FAKE_MPV_LOG": str(log), "FAKE_MPV_SECONDS": "3.0"}
    player = subprocess.Popen([str(Path(sys.executable).parent / "parley"), "player"], env=env)
    # Two lines play live first, so there is history to replay.
    for sid, text in (("a", "## Done\nFixed the pager. Then refactored the helpers too."), ("b", "Second line.")):
        httpx.post(f"http://127.0.0.1:{port}/enqueue", json={"session": sid, "repo": "api", "kind": "stop", "text": text})
    deadline = time.time() + 10
    while time.time() < deadline + 10 and len(httpx.get(f"http://127.0.0.1:{port}/history").json()) < 2:
        time.sleep(0.1)
    yield settings, sock, log
    player.terminate()
    player.wait(timeout=5)
    server.should_exit = True


async def wait_for(cond, timeout=10.0):
    end = asyncio.get_running_loop().time() + timeout
    while not cond():
        assert asyncio.get_running_loop().time() < end, "timed out"
        await asyncio.sleep(0.05)


async def test_pick_replay_click_word_and_full_message(stack):
    settings, sock, log = stack
    app = ParleyTUI(settings, mpv=MPV(sock))
    async with app.run_test(size=(120, 30)) as pilot:
        await wait_for(lambda: len(app.entries) == 2 and app.mpv.connected)
        await pilot.press("j")  # the older line
        await wait_for(lambda: app.selected and app.selected["text"] == "api: Fixed the pager." and app.timings)

        await pilot.press("enter")  # replay it
        await wait_for(lambda: app.replaying and "start" in log.read_text().splitlines()[-1])
        assert log.read_text().splitlines()[-1].endswith("api: Fixed the pager.")
        await wait_for(lambda: app.highlight is not None)

        await app.action_seek_to(0.0)  # clicking a word seeks there
        await wait_for(lambda: (app.mpv.properties.get("time-pos") or 9) < 0.2)

        await wait_for(lambda: not app.replaying, timeout=15)  # clip ends: hold released
        r = httpx.post(f"http://127.0.0.1:{settings.port}/enqueue", json={"session": "c", "repo": "api", "kind": "stop", "text": "Live again."})
        assert r.status_code == 202

        await pilot.press("f")  # full message
        await wait_for(lambda: app.full and "refactored" in app.text)
        assert app.text == "Done. Fixed the pager. Then refactored the helpers too."
        await pilot.press("q")


async def test_replay_waits_for_live_line_and_is_not_cancelled_by_it(stack):
    """Enter pressed while a live line plays: the live line finishes, then the replay plays.

    Regression: the live line's end used to count as the replay's end, which released
    the hold and dropped the queued replay, while words were highlighted from the live
    line's position.
    """
    settings, sock, log = stack
    app = ParleyTUI(settings, mpv=MPV(sock))
    async with app.run_test(size=(120, 30)) as pilot:
        await wait_for(lambda: len(app.entries) == 2 and app.mpv.connected)
        await pilot.press("j")
        await wait_for(lambda: app.selected and app.selected["text"] == "api: Fixed the pager." and app.timings)
        n = len(log.read_text().splitlines())
        httpx.post(f"http://127.0.0.1:{settings.port}/enqueue",
                   json={"session": "live", "repo": "web", "kind": "stop", "text": "A live line arrives."})
        await wait_for(lambda: len(log.read_text().splitlines()) > n)  # the live line has started
        await pilot.press("enter")
        await wait_for(lambda: app.replaying)
        assert not app.replay_started and app.highlight is None  # not ours yet
        await wait_for(lambda: app.replay_started, timeout=15)
        starts = [line for line in log.read_text().splitlines() if line.startswith("start")]
        assert starts[-2].endswith("web: A live line arrives.") and starts[-1].endswith("api: Fixed the pager.")
        await wait_for(lambda: not app.replaying, timeout=15)  # released after the replay itself
        await pilot.press("q")


# --- review regressions ----------------------------------------------------------------


async def test_click_word_without_replay_starts_it(stack):
    settings, sock, log = stack
    app = ParleyTUI(settings, mpv=MPV(sock))
    async with app.run_test(size=(120, 30)) as pilot:
        await wait_for(lambda: len(app.entries) == 2 and app.mpv.connected)
        await wait_for(lambda: app.selected and app.timings)
        await app.action_seek_to(0.4)  # used to raise TypeError (awaiting a worker)
        await wait_for(lambda: app.replay_started, timeout=15)
        await pilot.press("q")


async def test_speed_keys_leave_live_lines_alone(stack):
    settings, sock, log = stack
    app = ParleyTUI(settings, mpv=MPV(sock))
    async with app.run_test(size=(120, 30)) as pilot:
        await wait_for(lambda: app.mpv.connected)
        await app.action_speed(1)
        await app.action_speed(1)
        await asyncio.sleep(0.2)
        assert float(await app.mpv.get("speed")) == 1.0
        await pilot.press("q")


async def test_enter_on_another_line_stops_the_current_replay(stack):
    settings, sock, log = stack
    app = ParleyTUI(settings, mpv=MPV(sock))
    async with app.run_test(size=(120, 30)) as pilot:
        await wait_for(lambda: len(app.entries) == 2 and app.mpv.connected)
        await pilot.press("enter")  # newest line
        await wait_for(lambda: app.replay_started)
        await pilot.press("j")
        await pilot.press("enter")  # the other line, while the first still plays
        await wait_for(lambda: app.replay_started and app.replay_url.endswith(f"/history/{app.entries[1]['id']}/audio"))
        lines = log.read_text().splitlines()
        assert lines[-1].endswith("api: Fixed the pager.")
        assert lines[-2].startswith("end")  # the first replay was stopped, not left playing
        await pilot.press("q")
