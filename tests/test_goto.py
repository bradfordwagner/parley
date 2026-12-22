"""`parley goto`: the request file, which line it means, and the TUI pane's tmux options."""

from __future__ import annotations

import json
import os
import shutil
import subprocess

import pytest

from parley import cli, goto
from parley.history import History


def line(id, cwd="", pane="", socket="/s/a"):
    return {"id": id, "cwd": cwd, "tmux": {"pane": pane, "socket": socket} if pane else None}


def ask(pane="", folder="", socket="/s/a"):
    return {"pane": pane, "dir": folder, "socket": socket if pane else ""}


def test_match_order():
    entries = [line("pane-only", "/x", "%1"), line("folder-only", "/src/api/sub", "%2"), line("both", "/src/api", "%1")]
    pick = lambda r: (goto.match(entries, r) or {}).get("id")
    assert pick(ask("%1", "/src/api")) == "both"
    assert pick(ask("%9", "/src/api")) == "folder-only"  # newest in or below the folder
    assert pick(ask("%1", "/elsewhere")) == "pane-only"
    assert pick(ask(folder="/src")) == "folder-only"
    assert pick(ask("%2")) == "folder-only"
    assert pick(ask(folder="/src/ap")) is None  # a name prefix is not a folder
    assert pick(ask("%9")) is None


def test_pane_never_matches_another_tmux_server():
    entries = [line("other", "/x", "%1", "/s/b"), line("same", "/y", "%1")]
    assert goto.match(entries, ask("%1"))["id"] == "same"
    assert goto.match(entries[:1], ask("%1")) is None
    assert goto.match(entries[:1], ask("%1", "/x"))["id"] == "other"  # on the folder alone


def test_folder_matches_in_any_case_where_the_disk_ignores_case(tmp_path):
    (tmp_path / "Api" / "sub").mkdir(parents=True)
    if not (tmp_path / "api").exists():
        pytest.skip("case-sensitive filesystem")
    entries = [line("sub", str(tmp_path / "Api" / "sub"))]
    assert goto.match(entries, ask(folder=str(tmp_path / "api")))["id"] == "sub"


def test_group_root_is_spelled_as_history_has_it(tmp_path):
    (tmp_path / "api" / "sub").mkdir(parents=True)
    (tmp_path / "api-v2").mkdir()
    (tmp_path / "link").symlink_to(tmp_path / "api")
    api, sub = str(tmp_path / "api"), str(tmp_path / "api" / "sub")
    assert goto.group_root(sub, api) == api == goto.group_root(api, api)
    assert goto.group_root(sub, str(tmp_path / "link")) == api
    assert goto.group_root(str(tmp_path / "link" / "sub"), api) == str(tmp_path / "link")
    assert goto.group_root(str(tmp_path / "api-v2"), api) is None
    assert goto.group_root(sub, "") is None
    assert goto.group_root("/gone/api/sub", "/gone/api") == "/gone/api"  # deleted since


def test_history_under_a_folder(tmp_path):
    history = History(tmp_path)
    folders = ["/a/api", "/a/api/sub/deep", "/a/api-v2", "/a/API/sub", "/a/a_i", "/a/a_i/x", "/a/abi/x",
               "/a/100%", "/a/100%/x", "/a/1000/x", ""]
    for n, cwd in enumerate(folders):
        history.record(id=str(n), repo="api", session="s", kind="stop", via="trim", voice="say", text="t",
                       original="o", audio=None, cwd=cwd)
    under = lambda folder: sorted(e.cwd for e in history.list(under=folder))
    assert under("/a/api") == ["/a/api", "/a/api/sub/deep"] == under("/a/api/")
    assert under("/a/a_i") == ["/a/a_i", "/a/a_i/x"]
    assert under("/a/100%") == ["/a/100%", "/a/100%/x"]
    assert len(under("/")) == len(folders) - 1
    assert [e.cwd for e in history.list(cwd="/a/api")] == ["/a/api"]


def test_history_through_reaches_back_to_a_line(tmp_path):
    history = History(tmp_path)
    for n in range(10):
        history.record(id=str(n), repo="web" if n % 2 else "api", session="s", kind="stop", via="trim",
                       voice="say", text="t", original="o", audio=None, played_at=1000 + n)
    ids = lambda **kw: [e.id for e in history.list(limit=3, **kw)]
    assert ids(through="4") == ["9", "8", "7", "6", "5", "4"]
    assert ids(through="8") == ["9", "8", "7"]  # already there
    assert ids(through="2", repo="api") == ["8", "6", "4", "2"]
    assert ids(through="1", repo="api") == ["8", "6", "4"]  # filtered out: no reason to reach back
    assert ids(through="gone") == ["9", "8", "7"]


def test_cli_round_trip(tmp_path, monkeypatch):
    monkeypatch.setenv("PARLEY_HOME", str(tmp_path))
    monkeypatch.setenv("TMUX", "/private/tmp/tmux-1/default,123,0")
    monkeypatch.chdir(tmp_path)
    cli.main(["goto", "--pane", "%7", "--dir", "api"])
    assert goto.read(tmp_path) == {"pane": "%7", "dir": str(tmp_path / "api"), "socket": "/private/tmp/tmux-1/default",
                                  "group": False}
    cli.main(["goto", "--dir", "/src", "--group"])
    assert json.loads(goto.path(tmp_path).read_text()) == {"pane": "", "dir": "/src", "socket": "", "group": True}
    assert not list(tmp_path.glob("*.tmp"))
    for args in (["goto"], ["goto", "--group"]):  # --group alone names no line
        with pytest.raises(SystemExit) as exit_:
            cli.main(args)
        assert exit_.value.code == 2


@pytest.mark.skipif(not shutil.which("tmux"), reason="no tmux")
def test_pane_options_on_an_isolated_tmux(monkeypatch):
    server = ["tmux", "-L", f"parley-test-{os.getpid()}", "-f", "/dev/null"]

    def tmux(*args):
        return subprocess.run([*server, *args], capture_output=True, text=True, check=True).stdout.rstrip("\n")

    tmux("new-session", "-d")
    try:
        socket, pane = tmux("display-message", "-p", "#{socket_path} #{pane_id}").rsplit(" ", 1)
        monkeypatch.setenv("TMUX", f"{socket},1,0")
        monkeypatch.setenv("TMUX_PANE", pane)
        options = lambda: tmux("display-message", "-p", "-t", pane, "#{@parley_dir}|#{@parley_pane}")

        goto.tag_pane("/src/my api;", "%3")
        assert options() == "/src/my api;|%3"
        goto.tag_pane("/src/web", "")
        assert options() == "/src/web|"
        assert "@parley_pane" not in tmux("show-options", "-p", "-t", pane)
        goto.tag_pane()
        assert "@parley" not in tmux("show-options", "-p", "-t", pane)
    finally:
        subprocess.run([*server, "kill-server"], capture_output=True)
