"""Minimal asyncio client for mpv's JSON IPC socket (--input-ipc-server).

The player owns the single mpv process and is the only one that loads files; the
replay TUI connects to the same socket to pause, seek, change speed and follow the
playback position. mpv accepts several clients on one socket.
"""

from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path


def socket_path(home: Path) -> Path:
    """Where the player's mpv listens; PARLEY_MPV_SOCKET overrides (tests use a short /tmp path)."""
    return Path(os.environ.get("PARLEY_MPV_SOCKET") or home / "mpv.sock")


class MPVError(Exception):
    pass


class MPV:
    def __init__(self, path: Path):
        self.path = path
        self._reader: asyncio.StreamReader | None = None
        self._writer: asyncio.StreamWriter | None = None
        self._pending: dict[int, asyncio.Future] = {}
        self._next_id = 0
        self.events: asyncio.Queue[dict] = asyncio.Queue()
        self.properties: dict[str, object] = {}  # latest values of observed properties
        self._task: asyncio.Task | None = None

    @property
    def connected(self) -> bool:
        return self._writer is not None and not self._writer.is_closing()

    async def connect(self, timeout: float = 5.0) -> None:
        deadline = asyncio.get_running_loop().time() + timeout
        while True:
            try:
                self._reader, self._writer = await asyncio.open_unix_connection(str(self.path))
                break
            except OSError:
                if asyncio.get_running_loop().time() > deadline:
                    raise MPVError(f"mpv is not listening on {self.path}")
                await asyncio.sleep(0.1)
        self._task = asyncio.create_task(self._read())

    async def close(self) -> None:
        if self._task:
            self._task.cancel()
        if self._writer:
            self._writer.close()
        self._reader = self._writer = None
        for fut in self._pending.values():
            if not fut.done():
                fut.set_exception(MPVError("connection closed"))
        self._pending.clear()

    async def _read(self) -> None:
        assert self._reader is not None
        try:
            while line := await self._reader.readline():
                try:
                    msg = json.loads(line)
                except ValueError:
                    continue
                if "request_id" in msg and msg["request_id"] in self._pending:
                    fut = self._pending.pop(msg["request_id"])
                    if not fut.done():
                        fut.set_result(msg)
                elif "event" in msg:
                    if msg["event"] == "property-change":
                        self.properties[msg.get("name", "")] = msg.get("data")
                    await self.events.put(msg)
        finally:
            for fut in self._pending.values():
                if not fut.done():
                    fut.set_exception(MPVError("mpv went away"))
            self._pending.clear()
            if self._writer:
                self._writer.close()
            self._writer = None

    async def command(self, *args, timeout: float = 5.0):
        if not self.connected:
            raise MPVError("not connected")
        self._next_id += 1
        rid = self._next_id
        fut: asyncio.Future = asyncio.get_running_loop().create_future()
        self._pending[rid] = fut
        assert self._writer is not None
        self._writer.write(json.dumps({"command": list(args), "request_id": rid}).encode() + b"\n")
        await self._writer.drain()
        msg = await asyncio.wait_for(fut, timeout)
        if msg.get("error") not in (None, "success"):
            raise MPVError(f"{args[0]}: {msg['error']}")
        return msg.get("data")

    async def get(self, prop: str):
        return await self.command("get_property", prop)

    async def set(self, prop: str, value) -> None:
        await self.command("set_property", prop, value)

    async def observe(self, *props: str) -> None:
        for i, prop in enumerate(props, 1):
            await self.command("observe_property", i, prop)

    def drain_events(self) -> None:
        while not self.events.empty():
            self.events.get_nowait()

    async def wait_event(self, *names: str, timeout: float | None = None) -> dict:
        async def _wait():
            while True:
                ev = await self.events.get()
                if ev.get("event") in names:
                    return ev
        return await asyncio.wait_for(_wait(), timeout)
