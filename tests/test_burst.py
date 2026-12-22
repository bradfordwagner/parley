"""M2 Done-when: three sessions finishing within a second are spoken one after
another, never overlapping.

Runs the real pieces: parleyd (uvicorn), host/parley-player and host/parley-hook,
with `say` replaced by a stub that logs start/end times and takes 0.3 s.
"""

from __future__ import annotations

import os
import sys
import tempfile
import shutil
import socket
import subprocess
import threading
import time
from pathlib import Path

import pytest
import uvicorn

from parley.config import Settings
from parley.daemon import create_app

from conftest import FakeLLM, FakeTTS

ROOT = Path(__file__).resolve().parent.parent
pytestmark = pytest.mark.skipif(
    not all(shutil.which(t) for t in ("bash", "jq", "curl", "git")), reason="needs bash, jq, curl, git"
)


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.mark.parametrize("kokoro_up", [False, True], ids=["say", "kokoro"])
def test_three_sessions_spoken_in_turn(tmp_path, kokoro_up):
    port = free_port()
    server = uvicorn.Server(
        uvicorn.Config(create_app(Settings(home=tmp_path / "home", port=port, ttl=90, notify_ttl=600), FakeTTS(up=kokoro_up), FakeLLM()),
                       host="127.0.0.1", port=port, log_level="warning")
    )
    threading.Thread(target=server.run, daemon=True).start()
    while not server.started:
        time.sleep(0.02)

    log = tmp_path / "say.log"
    stub = tmp_path / "bin"
    stub.mkdir()
    (stub / "say").write_text(
        "#!/bin/sh\n"
        f'perl -MTime::HiRes=time -e \'printf "start %.3f %s\\n", time, $ARGV[0]\' "$2" >> {log}\n'
        "sleep 0.3\n"
        f'perl -MTime::HiRes=time -e \'printf "end %.3f\\n", time\' >> {log}\n'
    )
    (stub / "say").chmod(0o755)
    # The fake mpv (tests/fake_mpv.py) speaks mpv's IPC and logs each clip's content.
    (stub / "mpv").write_text(f'#!/bin/sh\nexec python3 "{ROOT / "tests/fake_mpv.py"}" "$@"\n')
    (stub / "mpv").chmod(0o755)
    sock = Path(tempfile.mkdtemp(prefix="pm", dir="/tmp")) / "mpv.sock"  # unix socket paths must be short
    env = {
        **os.environ,
        "PATH": f"{stub}:{os.environ['PATH']}",
        "PARLEY_PORT": str(port),
        "PARLEY_HOME": str(tmp_path / "home"),
        "PARLEY_MPV_SOCKET": str(sock),
        "PARLEY_BIN": str(Path(sys.executable).parent / "parley"),
        "FAKE_MPV_LOG": str(log),
    }
    env.pop("CLAUDE_PROJECT_DIR", None)  # set inside a Claude Code session; would name every job after the checkout

    player = subprocess.Popen([str(ROOT / "host/parley-player")], env=env)
    try:
        repos = []
        hooks = []
        for name in ("api", "web", "dotfiles"):
            repo = tmp_path / name
            repo.mkdir()
            subprocess.run(["git", "init", "-q", str(repo)], check=True)
            repos.append(name)
            payload = f'{{"session_id":"{name}-1","cwd":"{repo}","last_assistant_message":"{name} finished."}}'
            hooks.append(subprocess.Popen([str(ROOT / "host/parley-hook"), "stop"], stdin=subprocess.PIPE, env=env))
            hooks[-1].stdin.write(payload.encode())
            hooks[-1].stdin.close()
        for h in hooks:
            assert h.wait(timeout=5) == 0

        deadline = time.time() + 10
        while time.time() < deadline and (not log.exists() or log.read_text().count("end ") < 3):
            time.sleep(0.05)
    finally:
        player.terminate()
        try:
            player.wait(timeout=5)
        finally:
            player.kill()  # no-op once it has exited
            server.should_exit = True

    events = [line.split(" ", 2) for line in log.read_text().splitlines()]
    kinds = [e[0] for e in events]
    assert kinds == ["start", "end"] * 3, kinds  # strictly alternating: never two at once
    spoken = [e[2] for e in events if e[0] == "start"]
    assert sorted(spoken) == sorted(f"{r}: {r} finished." for r in repos)
    times = [float(e[1]) for e in events]
    assert times == sorted(times)
