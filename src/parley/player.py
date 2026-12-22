"""`parley player`: the one voice on the host.

Long-polls parleyd for the next line, plays its clip through a single long-lived
mpv (IPC socket at ~/.parley/mpv.sock, shared with the replay TUI), falls back to
macOS `say` when there's no clip or mpv fails, and reports back. One loop means
lines never overlap. Containers on macOS can't reach the speakers, so this runs on
the host (launchd agent com.parley.player).
"""

from __future__ import annotations

import asyncio
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import httpx

from . import hooks
from .config import Settings
from .mpv import MPV, MPVError, socket_path

POLL_S = 25
PLAY_TIMEOUT_S = 600  # a clip longer than this is treated as stuck
HOOK_CHECK_S = 60  # how often to make sure Claude Code still has parley's hooks


def live_speed(home: Path) -> float:
    """Speed for a live line: 1.0, or the TUI's playback speed when its settings ask for that."""
    from . import tui_settings  # small and pure; no Textual import

    v = tui_settings.load(home)
    return float(v["playback_speed"]) if v["live_speed"] == "playback" else 1.0


class Player:
    def __init__(self, s: Settings):
        self.s = s
        self.base = f"http://127.0.0.1:{s.port}"
        self.sock = socket_path(s.home)
        self.proc: subprocess.Popen | None = None
        self.mpv = MPV(self.sock)
        self.http = httpx.AsyncClient(timeout=httpx.Timeout(POLL_S + 20, connect=2))
        self.audio_wait = float(os.environ.get("PARLEY_AUDIO_WAIT") or 0.5)

    # --- mpv ------------------------------------------------------------------------

    async def ensure_mpv(self) -> bool:
        if self.mpv.connected and self.proc and self.proc.poll() is None:
            return True
        await self.mpv.close()
        if self.proc and self.proc.poll() is None:
            self.proc.terminate()
        mpv_bin = shutil.which("mpv")
        if not mpv_bin:
            return False
        self.sock.parent.mkdir(parents=True, exist_ok=True)
        self.sock.unlink(missing_ok=True)
        self.proc = subprocess.Popen(
            [mpv_bin, "--idle=yes", "--no-video", "--no-terminal", "--keep-open=no",
             # Audio devices (USB DACs especially) drop the first few hundred ms while they
             # wake up, which cut off the opening "<repo>:". Wait after opening the device,
             # and feed it silence while open so it doesn't fall asleep between lines.
             f"--audio-wait-open={self.audio_wait}", "--audio-stream-silence=yes",
             f"--input-ipc-server={self.sock}"],
            stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
        self.mpv = MPV(self.sock)
        try:
            await self.mpv.connect(timeout=10)
            await self.mpv.observe("time-pos", "pause", "speed", "duration")
            return True
        except MPVError as exc:
            print(f"parley-player: mpv didn't start ({exc})", file=sys.stderr, flush=True)
            return False

    async def play(self, url: str) -> bool:
        """Play one clip to the end. True if it played (or the TUI stopped it); False on error."""
        if not await self.ensure_mpv():
            return False
        try:
            self.mpv.drain_events()
            await self.mpv.set("pause", False)
            if not url.startswith((f"{self.base}/history/", f"{self.base}/clips/")):
                # Live lines at normal speed, unless the TUI's settings say "same as playback";
                # replays and thread clips keep the TUI's speed.
                await self.mpv.set("speed", live_speed(self.s.home))
            await self.mpv.command("loadfile", url, "replace")
            await self.mpv.wait_event("start-file", timeout=15)
            while True:
                try:
                    ev = await self.mpv.wait_event("end-file", timeout=PLAY_TIMEOUT_S)
                    break
                except asyncio.TimeoutError:
                    if not self.mpv.properties.get("pause"):
                        raise  # stuck; a replay paused in the TUI may wait as long as it likes
            return ev.get("reason") in ("eof", "stop", "quit")
        except (MPVError, asyncio.TimeoutError, OSError) as exc:
            print(f"parley-player: playback failed ({type(exc).__name__}: {exc})", file=sys.stderr, flush=True)
            await self.mpv.close()  # reconnect (and restart mpv if needed) next time
            return False

    # --- loop -----------------------------------------------------------------------

    async def say(self, text: str) -> bool:
        if not text or not shutil.which("say"):
            return False
        proc = await asyncio.create_subprocess_exec("say", "--", text)
        return await proc.wait() == 0

    async def once(self) -> bool:
        """Handle one /next poll. Returns False when parleyd isn't answering."""
        try:
            r = await self.http.get(f"{self.base}/next", params={"wait": POLL_S})
        except httpx.HTTPError:
            return False
        if r.status_code == 204:
            return True
        if r.status_code != 200:
            return False
        try:
            item = r.json()
            item_id = item["id"]
        except (ValueError, KeyError, TypeError):
            return False  # not parleyd on this port?
        text, audio_url = item.get("text", ""), item.get("audio_url", "")
        if audio_url and await self.play(self.base + audio_url):
            status = "ok"
        elif await self.say(text):
            status = "say"
        else:
            status = "failed"
        try:
            await self.http.post(f"{self.base}/played/{item_id}", json={"status": status}, timeout=5)
        except httpx.HTTPError:
            pass
        return True

    async def run(self) -> None:
        backoff = 0
        next_check = 0.0  # check at startup, then every HOOK_CHECK_S
        await self.ensure_mpv()
        while True:
            if time.monotonic() >= next_check:
                hooks.ensure(self.s.home)
                next_check = time.monotonic() + HOOK_CHECK_S
            if await self.once():
                backoff = 0
            else:
                backoff = min(backoff + 1, 10)
                await asyncio.sleep(backoff)

    async def close(self) -> None:
        await self.mpv.close()
        await self.http.aclose()
        if self.proc and self.proc.poll() is None:
            self.proc.terminate()


def main(s: Settings) -> None:
    player = Player(s)
    try:
        asyncio.run(player.run())
    except KeyboardInterrupt:
        pass
    finally:
        if player.proc and player.proc.poll() is None:
            player.proc.terminate()
        player.sock.unlink(missing_ok=True)
