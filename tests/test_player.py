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
