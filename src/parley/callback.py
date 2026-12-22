"""PARLEY_CALLBACK: run the user's own shell function for a line: selected in the TUI, or new (player).

The function is run by an interactive bash or zsh, so one defined in ~/.zshrc or
~/.bashrc is found. It gets the line as JSON, both as $1 and on stdin.
"""

from __future__ import annotations

import asyncio
import dataclasses
import json
import os
import signal
import tempfile

from . import tui_settings
from .config import Settings

TIMEOUT_S = 10.0


def configured(s: Settings) -> Settings:
    """`s` with the function to run: the settings panel's, else PARLEY_CALLBACK. Read each time,
    so a change applies to the next line without restarting the TUI or the player."""
    name = str(tui_settings.load(s.home)["callback"]).strip()
    return dataclasses.replace(s, callback=name) if name else s


def mark_player(s: Settings) -> None:
    """The player notes that it runs callbacks, and which PARLEY_CALLBACK it started with."""
    try:
        s.home.mkdir(parents=True, exist_ok=True)
        (s.home / "player.json").write_text(json.dumps({"pid": os.getpid(), "callback": s.callback}))
    except OSError:
        pass


def _player_mark(s: Settings) -> dict | None:
    """What the running player noted about itself; None if there is no such player."""
    try:
        mark = json.loads((s.home / "player.json").read_text())
        os.kill(int(mark["pid"]), 0)
    except (OSError, ValueError, KeyError, TypeError):
        return None
    return mark


def player_pid(s: Settings) -> int | None:
    """The running player that runs callbacks; None if there is none."""
    mark = _player_mark(s)
    return int(mark["pid"]) if mark else None


def player_needs_restart(s: Settings) -> str:
    """Why the running player won't run the callback on new lines as set now; "" if it will.

    A name from the settings panel is read for every line. A restart is only needed for a
    player started before callbacks existed, or before PARLEY_CALLBACK changed.
    """
    values = tui_settings.load(s.home)
    if not values["callback_new"] or not configured(s).callback:
        return ""
    mark = _player_mark(s)
    if mark is None:
        return "No running player supports callbacks yet."
    if not str(values["callback"]).strip() and mark.get("callback") != s.callback:
        return "PARLEY_CALLBACK changed since the player started."
    return ""


def payload(entry: dict, event: str) -> str:
    """The JSON handed to the callback. `event` is why it runs: enter or tab (selected in the TUI), or new (a live line)."""
    return json.dumps({
        "event": event,
        "id": entry.get("id", ""),
        "repo": entry.get("repo", ""),
        "dir": entry.get("cwd", ""),
        "kind": entry.get("kind", ""),
        "text": entry.get("text", ""),
        "claude_session": entry.get("session", ""),
        "tmux": entry.get("tmux"),  # null for a session outside tmux, and for roll-ups
    })


def _kill(pid: int) -> None:
    """Stop the shell and what it runs (it leads its own process group)."""
    try:
        os.killpg(pid, signal.SIGKILL)
    except ProcessLookupError:
        pass


async def run(s: Settings, data: str, timeout: float = TIMEOUT_S) -> str:
    """Run the callback once. Returns "" on success, else why it failed.

    Its own process session keeps the interactive shell away from the TUI's terminal.
    Output goes to ~/.parley/logs/callback.log.
    """
    shell = s.callback_shell or os.environ.get("SHELL") or "/bin/zsh"
    with tempfile.TemporaryFile() as stdin, tempfile.TemporaryFile() as out:
        stdin.write(data.encode())
        stdin.seek(0)
        try:
            # The command is the user's own setting; the data is only ever an argument.
            # `set +m`: an interactive shell may give each command its own process group,
            # which the kill below would miss.
            proc = await asyncio.create_subprocess_exec(
                shell, "-i", "-c", f'set +m; {s.callback} "$1"', "parley", data,
                stdin=stdin, stdout=out, stderr=out, start_new_session=True)
        except OSError as exc:
            return f"couldn't start {shell}: {exc.strerror}"
        try:
            code = await asyncio.wait_for(proc.wait(), timeout)
            error = f"exit {code}" if code else ""
        except TimeoutError:
            _kill(proc.pid)
            await proc.wait()
            error = f"still running after {timeout:g}s, stopped"
        except asyncio.CancelledError:  # the TUI is quitting: nothing would enforce the timeout
            _kill(proc.pid)
            raise
        out.seek(0)
        output = out.read()[-4000:]
    try:
        s.logs.mkdir(parents=True, exist_ok=True)
        with open(s.logs / "callback.log", "ab") as log:
            log.write(f"--- {s.callback}: {error or 'ok'}\n".encode() + output)
    except OSError:
        pass
    return error
