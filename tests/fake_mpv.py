#!/usr/bin/env python3
"""A stand-in for mpv in tests: speaks just enough JSON IPC for parley's player and TUI.

loadfile fetches the URL (or reads the file), appends "start <t> <content>" to
$FAKE_MPV_LOG, "plays" for $FAKE_MPV_SECONDS (default 0.3), appends "end <t>", and
emits start-file / end-file. Properties time-pos, pause, speed and duration are kept
and reported to observers. seek, set_property and stop work.

It exits when the process that started it dies, so a killed player or test run
leaves nothing behind.
"""

import asyncio
import json
import os
import sys
import time
import urllib.request

PARENT = os.getppid()  # read first thing: a parent that dies later is then noticed
LOG = os.environ.get("FAKE_MPV_LOG")
SECONDS = float(os.environ.get("FAKE_MPV_SECONDS", "0.3"))

clients: set[asyncio.StreamWriter] = set()
props = {"path": None, "time-pos": None, "pause": False, "speed": 1.0, "duration": None, "idle-active": True}
observers: dict[asyncio.StreamWriter, dict[str, int]] = {}
current: asyncio.Task | None = None


def log(line: str) -> None:
    if LOG:
        with open(LOG, "a") as f:
            f.write(line + "\n")


async def emit(msg: dict) -> None:
    data = (json.dumps(msg) + "\n").encode()
    for w in list(clients):
        try:
            w.write(data)
            await w.drain()
        except (ConnectionError, RuntimeError):
            clients.discard(w)


async def set_prop(name, value):
    props[name] = value
    for w, names in list(observers.items()):
        if name in names:
            try:
                w.write((json.dumps({"event": "property-change", "id": names[name], "name": name, "data": value}) + "\n").encode())
                await w.drain()
            except (ConnectionError, RuntimeError):
                observers.pop(w, None)


async def play(url: str):
    try:
        if url.startswith("http"):
            body = urllib.request.urlopen(url, timeout=5).read()
        else:
            body = open(url, "rb").read()
    except Exception:
        await emit({"event": "end-file", "reason": "error"})
        return
    content = body.decode(errors="replace").removeprefix("ID3fake-mp3:")
    await emit({"event": "start-file"})
    await set_prop("idle-active", False)
    await set_prop("duration", SECONDS)
    log(f"start {time.time():.3f} {content}")
    pos, reason = 0.0, "eof"
    try:
        while pos < SECONDS:
            await asyncio.sleep(0.02)
            if not props["pause"]:
                pos += 0.02 * float(props["speed"] or 1)
                await set_prop("time-pos", round(pos, 3))
    except asyncio.CancelledError:
        reason = "stop"
    log(f"end {time.time():.3f}")
    await set_prop("idle-active", True)
    await emit({"event": "end-file", "reason": reason})


async def handle(reader, writer):
    global current
    clients.add(writer)
    observers[writer] = {}
    try:
        while line := await reader.readline():
            msg = json.loads(line)
            cmd, rid = msg.get("command", []), msg.get("request_id")
            data, err = None, "success"
            name = cmd[0] if cmd else ""
            if name == "loadfile":
                props["path"] = cmd[1]
                if current and not current.done():
                    current.cancel()
                current = asyncio.create_task(play(cmd[1]))
            elif name == "stop":
                if current and not current.done():
                    current.cancel()
            elif name == "get_property":
                data = props.get(cmd[1])
            elif name == "set_property":
                await set_prop(cmd[1], cmd[2])
            elif name == "cycle":
                await set_prop(cmd[1], not props[cmd[1]])
            elif name == "observe_property":
                observers[writer][cmd[2]] = cmd[1]
            elif name == "seek":
                await set_prop("time-pos", float(cmd[1]))
            else:
                err = "unknown command"
            writer.write((json.dumps({"request_id": rid, "error": err, "data": data}) + "\n").encode())
            await writer.drain()
    except (ConnectionError, ValueError):
        pass
    finally:
        clients.discard(writer)
        observers.pop(writer, None)
        writer.close()


async def main():
    sock = next(a.split("=", 1)[1] for a in sys.argv if a.startswith("--input-ipc-server="))
    if os.path.exists(sock):
        os.unlink(sock)
    server = await asyncio.start_unix_server(handle, path=sock)
    while PARENT != 1 and os.getppid() == PARENT:  # 1: orphaned before this file ran
        await asyncio.sleep(0.5)
    # No wait_closed() (nor "async with server"): since 3.12 it waits for every client to leave.
    server.close()


if __name__ == "__main__":
    asyncio.run(main())
