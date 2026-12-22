"""The mpv stand-in must not outlive whatever started it."""

from __future__ import annotations

import os
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path

FAKE = Path(__file__).resolve().parent / "fake_mpv.py"
START = "import subprocess, sys, time; print(subprocess.Popen(sys.argv[1:]).pid, flush=True); time.sleep(60)"


def alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


def wait_for(cond) -> None:
    end = time.time() + 10
    while not cond():
        assert time.time() < end, "timed out"
        time.sleep(0.05)


def test_exits_when_its_parent_is_killed():
    sock = Path(tempfile.mkdtemp(prefix="fm", dir="/tmp")) / "mpv.sock"  # unix socket paths must be short
    parent = subprocess.Popen([sys.executable, "-c", START, sys.executable, str(FAKE), f"--input-ipc-server={sock}"],
                              stdout=subprocess.PIPE, text=True)
    pid = int(parent.stdout.readline())
    client = socket.socket(socket.AF_UNIX)  # still connected when the parent dies, as the TUI can be
    try:
        wait_for(sock.exists)
        client.connect(str(sock))
        client.sendall(b'{"command": ["get_property", "pause"], "request_id": 1}\n')
        assert client.recv(1024)  # the server has taken the connection
        parent.kill()  # no chance to clean up, as with a killed player or test run
        parent.wait()
        wait_for(lambda: not alive(pid))
    finally:
        client.close()
        parent.kill()
        parent.stdout.close()
        if alive(pid):
            os.kill(pid, signal.SIGKILL)
        shutil.rmtree(sock.parent, ignore_errors=True)
