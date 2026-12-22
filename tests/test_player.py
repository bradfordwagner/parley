"""parley player pieces that don't need a running parleyd."""

from __future__ import annotations

import pytest

from parley import player as pl
from parley.config import Settings


@pytest.mark.parametrize("env, wait", [(None, "0.5"), ("1.2", "1.2")])
async def test_mpv_keeps_audio_device_awake(tmp_path, monkeypatch, env, wait):
    if env:
        monkeypatch.setenv("PARLEY_AUDIO_WAIT", env)
    else:
        monkeypatch.delenv("PARLEY_AUDIO_WAIT", raising=False)
    seen = {}

    class Popen:
        def __init__(self, args, **kw):
            seen["args"] = args

        def poll(self):
            return None

    monkeypatch.setattr(pl.shutil, "which", lambda name: "/usr/bin/" + name)
    monkeypatch.setattr(pl.subprocess, "Popen", Popen)
    p = pl.Player(Settings(home=tmp_path, port=1, ttl=90, notify_ttl=600))

    async def no_connect(timeout=0):
        raise pl.MPVError("no socket in this test")

    monkeypatch.setattr(pl.MPV, "connect", lambda self, timeout=0: no_connect())
    await p.ensure_mpv()
    assert f"--audio-wait-open={float(wait)}" in seen["args"] and "--audio-stream-silence=yes" in seen["args"]
    await p.http.aclose()


async def test_paused_replay_is_not_a_failure(tmp_path, monkeypatch):
    """Paused past PLAY_TIMEOUT_S: keep waiting instead of falling back to say."""
    import asyncio

    monkeypatch.setattr(pl, "PLAY_TIMEOUT_S", 0.1)
    p = pl.Player(Settings(home=tmp_path, port=1, ttl=90, notify_ttl=600))

    class FakeMPV:
        connected = True
        properties = {"pause": True}

        def __init__(self):
            self.calls = 0

        def drain_events(self):
            pass

        async def set(self, *a):
            pass

        async def command(self, *a):
            pass

        async def get(self, prop):
            return self.properties.get(prop)

        async def wait_event(self, *names, timeout=None):
            if "start-file" in names:
                return {"event": "start-file"}
            self.calls += 1
            if self.calls < 3:
                await asyncio.sleep(timeout)
                raise asyncio.TimeoutError
            return {"event": "end-file", "reason": "eof"}

        async def close(self):
            pass

    p.mpv = FakeMPV()

    async def ok():
        return True

    p.ensure_mpv = ok
    assert await p.play("http://127.0.0.1:1/history/x/audio") is True
    await p.http.aclose()


def test_live_speed_follows_tui_settings(tmp_path):
    from parley import tui_settings
    from parley.player import live_speed

    assert live_speed(tmp_path) == 1.0
    tui_settings.save(tmp_path, {**tui_settings.load(tmp_path), "playback_speed": 1.5})
    assert live_speed(tmp_path) == 1.0  # "normal" by default
    tui_settings.save(tmp_path, {**tui_settings.load(tmp_path), "live_speed": "playback"})
    assert live_speed(tmp_path) == 1.5


async def test_sigterm_cancels_the_player_and_its_callbacks():
    import asyncio
    import os
    import signal

    seen = []

    class Stub:
        async def run(self):
            async def callback():
                try:
                    await asyncio.sleep(30)
                except asyncio.CancelledError:
                    seen.append("callback")
                    raise

            task = asyncio.create_task(callback())
            await asyncio.sleep(0)
            os.kill(os.getpid(), signal.SIGTERM)
            await task

    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(asyncio.create_task(pl.serve(Stub())), 5)
    asyncio.get_running_loop().remove_signal_handler(signal.SIGTERM)
    assert seen == ["callback"]


@pytest.mark.parametrize("on, kind, runs", [(True, "stop", 1), (False, "stop", 0), (True, "replay", 0)])
async def test_callback_on_new_lines(tmp_path, monkeypatch, on, kind, runs):
    """The setting runs the callback once per live line, with the history record's folder and tmux."""
    import asyncio
    import json

    import httpx

    from parley import tui_settings

    tui_settings.save(tmp_path, {**tui_settings.load(tmp_path), "callback_new": on})
    record = {"id": "1-a", "repo": "api", "cwd": "/src/api", "kind": kind, "text": "api: done.", "session": "abc",
              "tmux": {"session": "work", "window": "api"}}

    def parleyd(request):
        if request.url.path == "/next":
            return httpx.Response(200, json={"id": "1-a", "kind": kind, "text": "api: done.", "audio_url": ""})
        return httpx.Response(200, json=record if request.url.path == "/history/1-a" else {})

    seen = []

    async def run(s, data):
        seen.append(json.loads(data))
        return ""

    monkeypatch.setattr(pl.callback, "run", run)
    p = pl.Player(Settings(home=tmp_path, port=1, ttl=90, notify_ttl=600, callback="on_line"))
    p.http = httpx.AsyncClient(transport=httpx.MockTransport(parleyd))

    async def said(text):
        return True

    p.say = said
    assert await p.once()
    assert await p.once()  # the same line handed out again (its report was lost) runs nothing more
    await asyncio.gather(*p.callbacks)
    assert len(seen) == runs
    if runs:
        assert seen[0]["event"] == "new" and seen[0]["dir"] == "/src/api" and seen[0]["tmux"]["session"] == "work"
    await p.http.aclose()
