"""`parley goto`: a script moves an open `parley tui` to a session's line.

The CLI writes a request to ~/.parley/goto.json; the TUI watches that file, picks the
line and selects it. Inside tmux the TUI also notes the selected line on its own pane
(@parley_dir, @parley_pane), so a script can tell where it already is.
"""

from __future__ import annotations

import json
import os
import subprocess
import tempfile
from functools import cache
from pathlib import Path


def path(home: Path) -> Path:
    return home / "goto.json"


def write(home: Path, pane: str = "", folder: str = "", group: bool = False) -> None:
    """Write the request in one step, so the TUI never reads half of one."""
    request = {
        "pane": pane,
        "dir": os.path.abspath(os.path.expanduser(folder)) if folder else "",
        # Pane ids are only unique within one tmux server.
        "socket": os.environ.get("TMUX", "").split(",")[0] if pane else "",
        "group": group,  # show only the folder's lines: with dir, subfolders too
    }
    home.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=home, prefix="goto.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w") as f:
            json.dump(request, f)
        os.replace(tmp, path(home))
    finally:
        Path(tmp).unlink(missing_ok=True)


def stamp(home: Path) -> int | None:
    """When the request was last written; None if there is none."""
    try:
        return path(home).stat().st_mtime_ns
    except OSError:
        return None


def read(home: Path) -> dict | None:
    try:
        data = json.loads(path(home).read_text())
        request = {k: str(data.get(k) or "") for k in ("pane", "dir", "socket")}
        request["group"] = data.get("group") is True
    except (OSError, ValueError, AttributeError):
        return None
    return request if request["pane"] or request["dir"] else None


def _same(a: Path, b: str) -> bool:
    try:
        return os.path.samefile(a, b)
    except OSError:
        return False


def group_root(cwd: str, folder: str) -> str | None:
    """`cwd` or the parent of it that is `folder`, spelled as history has it; None if neither is.

    The request may spell the folder differently (case on macOS, a symlink), and parleyd
    compares the stored text.
    """
    if not cwd or not folder:
        return None
    real = os.path.realpath(folder)
    path = Path(cwd)
    return next((str(p) for p in (path, *path.parents)
                 if os.path.realpath(p) == real or _same(p, real)), None)


def match(entries: list[dict], request: dict) -> dict | None:
    """The line to select from `entries` (newest first): pane and folder, else folder, else pane.

    The folder beats the pane because tmux reuses pane ids after a server restart.
    """
    pane, socket = request["pane"], request["socket"]
    folder = os.path.realpath(request["dir"]) if request["dir"] else ""

    @cache
    def below(cwd: str) -> bool:
        real = Path(os.path.realpath(cwd))
        # samefile too: macOS ignores case, and $PWD keeps the case that was typed.
        return real.is_relative_to(folder) or any(_same(p, folder) for p in (real, *real.parents))

    def in_folder(entry: dict) -> bool:
        cwd = entry.get("cwd") or ""
        return bool(folder and cwd) and below(cwd)

    def in_pane(entry: dict) -> bool:
        tmux = entry.get("tmux") or {}
        if not pane or tmux.get("pane") != pane:
            return False
        return not socket or not tmux.get("socket") or tmux["socket"] == socket

    for wanted in (lambda e: in_pane(e) and in_folder(e), in_folder, in_pane):
        found = next((e for e in entries if wanted(e)), None)
        if found:
            return found
    return None


def _set_option(target: str, name: str, value: str) -> list[str]:
    if not value:
        return ["set-option", "-p", "-u", "-t", target, name]
    if value.endswith(";"):
        value = value[:-1] + "\\;"  # tmux reads a trailing ";" as the end of the command
    return ["set-option", "-p", "-t", target, name, value]


def tag_pane(folder: str = "", line_pane: str = "") -> None:
    """Note the selected line on the TUI's own tmux pane; empty values unset. No-op outside tmux."""
    own = os.environ.get("TMUX_PANE")
    if not own:
        return
    command = ["tmux", *_set_option(own, "@parley_dir", folder), ";", *_set_option(own, "@parley_pane", line_pane)]
    try:
        subprocess.run(command, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                       stderr=subprocess.DEVNULL, timeout=1)
    except (OSError, ValueError, subprocess.TimeoutExpired):
        pass
