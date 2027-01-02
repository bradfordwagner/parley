"""M7 Done-when, end to end: parleyd + the real player + fake mpv, driven through the TUI.

Pick an earlier line, replay it, click a word to jump there, open the full message.
"""

from __future__ import annotations

import asyncio
import json
import os
import socket
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

import httpx
import pytest
import uvicorn
from textual.widgets import ListView

from conftest import FakeLLM, FakeTTS
from parley import goto
from parley.config import Settings
from parley.daemon import create_app
from parley.history import History
from parley.mpv import MPV
from parley.tui import ParleyTUI, current_word, short_folder, transcript_markup
from parley.tui_thread import ConfirmModal, PermissionModal, ThreadScreen, ThreadsScreen
from test_threads import FakeModel

ROOT = Path(__file__).resolve().parent.parent


def test_transcript_markup_and_current_word():
    t = [{"word": "api", "start": 0.0, "end": 0.4}, {"word": ":", "start": 0.4, "end": 0.5},
         {"word": "done[x]", "start": 0.5, "end": 1.0}, {"word": ".", "start": 1.0, "end": 1.1}]
    m = transcript_markup(t, "api: done.", current=2, key="said")
    assert "[@click=app.seek_to(0.500,'said')]" in m and "[reverse]" in m and "done\\[x]" in m
    assert current_word(t, 0.7) == 2 and current_word(t, 5) is None and current_word(t, None) is None
    assert transcript_markup([], "plain [text]", None) == "plain \\[text]"


def _free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.fixture
def stack(tmp_path, monkeypatch):
    port = _free_port()
    home = tmp_path / "home"
    # A host home with one git repo, granted to threads (natively, parleyd reads ~/.parley/roots).
    host = tmp_path / "hosthome"
    repo = host / "src" / "api"
    (repo / ".git").mkdir(parents=True)
    (repo / "retry.py").write_text("BACKOFF = 0.2\n")
    (host / "src" / "notes").mkdir()
    monkeypatch.setenv("PARLEY_HOST_HOME", str(host))
    home.mkdir()
    (home / "roots").write_text(f"{repo.resolve()}\n")
    settings = Settings(home=home, port=port, ttl=90, notify_ttl=600, thread_model="mlx-community/Qwen3.5-9B-MLX-8bit")
    app = create_app(settings, FakeTTS(), FakeLLM())
    model = FakeModel()
    app.state.daemon.thread_model = app.state.daemon.engine.model = model
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning"))
    threading.Thread(target=server.run, daemon=True).start()
    while not server.started:
        time.sleep(0.02)
    sock = Path(tempfile.mkdtemp(prefix="pt", dir="/tmp")) / "mpv.sock"
    bindir = tmp_path / "bin"
    bindir.mkdir()
    (bindir / "mpv").write_text(f'#!/bin/sh\nexec python3 "{ROOT / "tests/fake_mpv.py"}" "$@"\n')
    (bindir / "mpv").chmod(0o755)
    log = tmp_path / "mpv.log"
    env = {**os.environ, "PATH": f"{bindir}:{os.environ['PATH']}", "PARLEY_PORT": str(port), "PARLEY_HOME": str(home),
           "PARLEY_MPV_SOCKET": str(sock), "FAKE_MPV_LOG": str(log), "FAKE_MPV_SECONDS": "3.0"}
    player = subprocess.Popen([str(Path(sys.executable).parent / "parley"), "player"], env=env)
    try:  # a setup that fails must still stop the player
        _play_two_lines(port, repo, host / "src" / "notes")
        yield settings, sock, log, model
    finally:
        player.terminate()
        try:
            player.wait(timeout=5)
        finally:
            player.kill()  # no-op once it has exited
            server.should_exit = True


def _play_two_lines(port, repo, notes):
    # Two lines play live first, so there is history to replay.
    for sid, text, cwd in (("a", "## Done\nFixed the pager. Then refactored the helpers too.", repo),
                           ("b", "Second line.", notes)):
        httpx.post(f"http://127.0.0.1:{port}/enqueue", json={"session": sid, "repo": "api", "kind": "stop", "text": text, "cwd": str(cwd)})
    deadline = time.time() + 20
    # A line is in history while it plays, so wait for both to finish (the spool empties on /played).
    while (len(httpx.get(f"http://127.0.0.1:{port}/history").json()) < 2
           or httpx.get(f"http://127.0.0.1:{port}/health").json()["queued"]):
        assert time.time() < deadline, "the two setup lines never finished playing"
        time.sleep(0.1)


async def wait_for(cond, timeout=10.0):
    end = asyncio.get_running_loop().time() + timeout
    while not cond():
        assert asyncio.get_running_loop().time() < end, "timed out"
        await asyncio.sleep(0.05)


async def test_pick_replay_click_word_and_read_the_full_message(stack):
    settings, sock, log, _ = stack
    app = ParleyTUI(settings, mpv=MPV(sock))
    async with app.run_test(size=(120, 30)) as pilot:
        await wait_for(lambda: len(app.entries) == 2 and app.mpv.connected)
        await pilot.press("j")  # the older line
        await wait_for(lambda: app.selected and app.selected["text"] == "api: Fixed the pager." and app.doc.get("said") and app.doc.get("said").timings)

        await pilot.press("enter")  # replay it
        await wait_for(lambda: app.reader.active and "start" in log.read_text().splitlines()[-1])
        assert log.read_text().splitlines()[-1].endswith("api: Fixed the pager.")
        await wait_for(lambda: app.doc.get("said").highlight is not None)
        assert app.doc.get("said").gutter == "p"

        await app.action_seek_to(0.0, "said")  # clicking a word seeks there
        await wait_for(lambda: (app.mpv.properties.get("time-pos") or 9) < 0.2)

        await wait_for(lambda: not app.reader.active, timeout=15)  # clip ends: hold released
        assert app.doc.get("said").gutter == "d"  # spoken
        r = httpx.post(f"http://127.0.0.1:{settings.port}/enqueue", json={"session": "c", "repo": "api", "kind": "stop", "text": "Live again."})
        assert r.status_code == 202

        await pilot.press("a")  # the full message, section by section
        await wait_for(lambda: log.read_text().splitlines()[-1].endswith("Done. Fixed the pager. Then refactored the helpers too."), timeout=15)
        await pilot.press("q")


async def test_history_pane_summarizes_the_shown_lines_sections_ahead(stack):
    """Background summaries on the history screen: the line you stop on gets each section's
    summary and MP3, with no key pressed; `off` leaves it to s and S."""
    from parley import tui_settings
    settings, sock, log, _ = stack
    app = ParleyTUI(settings, mpv=MPV(sock))
    async with app.run_test(size=(120, 30)) as pilot:
        await wait_for(lambda: len(app.entries) == 2 and app.mpv.connected)
        await pilot.press("j")
        await wait_for(lambda: app.selected and app.selected["text"] == "api: Fixed the pager.")
        await wait_for(lambda: app.doc.get("s1") is not None and app.doc.get("s1").said, timeout=15)
        hid = app.selected["id"]
        assert list((settings.home / "data" / "audio").glob(f"h-{hid}-ss1*.mp3"))
        await pilot.press("q")

    tui_settings.save(settings.home, {**tui_settings.load(settings.home), "background_summaries": "off"})
    app = ParleyTUI(settings, mpv=MPV(sock))
    async with app.run_test(size=(120, 30)) as pilot:
        await wait_for(lambda: len(app.entries) == 2 and app.mpv.connected)
        # the newer line, never summarized (parleyd keeps history summaries in memory)
        await wait_for(lambda: app.selected and app.selected["text"] == "api: Second line." and app.doc.get("s1") is not None)
        await asyncio.sleep(1.5)
        assert not app.doc.get("s1").said
        app.doc.focus()
        await pilot.press("S")  # on request it still runs
        await wait_for(lambda: app.doc.get("s1").said, timeout=15)
        await pilot.press("q")


async def test_replay_waits_for_live_line_and_is_not_cancelled_by_it(stack):
    """Enter pressed while a live line plays: the live line finishes, then the replay plays.

    Regression: the live line's end used to count as the replay's end, which released
    the hold and dropped the queued replay, while words were highlighted from the live
    line's position.
    """
    settings, sock, log, _ = stack
    app = ParleyTUI(settings, mpv=MPV(sock))
    async with app.run_test(size=(120, 30)) as pilot:
        await wait_for(lambda: len(app.entries) == 2 and app.mpv.connected)
        await pilot.press("j")
        await wait_for(lambda: app.selected and app.selected["text"] == "api: Fixed the pager." and app.doc.get("said").timings)
        n = len(log.read_text().splitlines())
        httpx.post(f"http://127.0.0.1:{settings.port}/enqueue",
                   json={"session": "live", "repo": "web", "kind": "stop", "text": "A live line arrives."})
        await wait_for(lambda: len(log.read_text().splitlines()) > n)  # the live line has started
        await pilot.press("enter")
        await wait_for(lambda: app.reader.active)
        assert not app.reader.started and app.doc.get("said").highlight is None  # not ours yet
        await wait_for(lambda: app.reader.started, timeout=15)
        starts = [line for line in log.read_text().splitlines() if line.startswith("start")]
        assert starts[-2].endswith("web: A live line arrives.") and starts[-1].endswith("api: Fixed the pager.")
        await wait_for(lambda: not app.reader.active, timeout=15)  # released after the replay itself
        await pilot.press("q")


# --- review regressions ----------------------------------------------------------------


async def test_click_word_without_replay_starts_it(stack):
    settings, sock, log, _ = stack
    app = ParleyTUI(settings, mpv=MPV(sock))
    async with app.run_test(size=(120, 30)) as pilot:
        await wait_for(lambda: len(app.entries) == 2 and app.mpv.connected)
        await wait_for(lambda: app.selected and app.doc.get("said") and app.doc.get("said").timings)
        await app.action_seek_to(0.4, "said")  # used to raise TypeError (awaiting a worker)
        await wait_for(lambda: app.reader.started, timeout=15)
        await pilot.press("q")


async def test_goto_moves_the_selection_without_playing_or_calling_back(stack, monkeypatch):
    settings, sock, log, _ = stack
    goto.write(settings.home, folder=str(settings.home))  # before the TUI started: ignored
    ran, tags = [], []
    monkeypatch.setattr(ParleyTUI, "run_callback", lambda self, entry, event: ran.append(event))
    monkeypatch.setattr(goto, "tag_pane", lambda folder="", pane="": tags.append(folder))
    app = ParleyTUI(settings, mpv=MPV(sock))
    async with app.run_test(size=(120, 30)) as pilot:
        await wait_for(lambda: len(app.entries) == 2 and app.mpv.connected)
        older = app.entries[1]
        await wait_for(lambda: app.selected and app.selected["id"] == app.entries[0]["id"])
        assert app.goto_request is None
        played = log.read_text()

        app.query, app.entries = "Second", []  # a search that hides the line asked for
        app.refresh_history()
        await wait_for(lambda: len(app.entries) == 1)
        goto.write(settings.home, folder=older["cwd"])
        await wait_for(lambda: app.selected["id"] == older["id"])
        assert app.query is None and app.query_one("#list", ListView).index == 1
        await wait_for(lambda: tags[-1:] == [older["cwd"]])  # tagged off the event loop

        goto.write(settings.home, folder="/no/such/folder")
        await wait_for(lambda: any("goto" in n.message for n in app._notifications))
        assert app.selected["id"] == older["id"] and app.goto_request is None

        await app.push_screen(ThreadsScreen())  # kept until the history screen is back
        goto.write(settings.home, folder=app.entries[0]["cwd"])
        await wait_for(lambda: app.goto_request is not None)
        await asyncio.sleep(0.5)
        assert app.selected["id"] == older["id"]
        await app.pop_screen()
        await wait_for(lambda: app.selected["id"] == app.entries[0]["id"])

        assert not ran and not app.reader.active and log.read_text() == played
        await pilot.press("q")
    assert tags[-1] == ""  # unset on quit


def test_short_folder():
    home = Path.home()
    assert short_folder(str(home)) == "~"
    assert short_folder(str(home / "src" / "api")) == "~/src/api"
    assert short_folder("/srv/api") == "/srv/api"


async def test_folder_group_from_the_b_key_and_from_goto(stack):
    settings, sock, log, _ = stack
    app = ParleyTUI(settings, mpv=MPV(sock))
    async with app.run_test(size=(120, 30)) as pilot:
        await wait_for(lambda: len(app.entries) == 2 and app.mpv.connected)
        newer, older = app.entries
        await wait_for(lambda: app.selected and app.selected["id"] == newer["id"])
        played = log.read_text()

        await pilot.press("b")
        await wait_for(lambda: [e["id"] for e in app.entries] == [newer["id"]] and "folder " in app.sub_title)
        await pilot.press("b")
        await wait_for(lambda: len(app.entries) == 2)

        await pilot.press("b")
        await wait_for(lambda: len(app.entries) == 1)
        goto.write(settings.home, folder=older["cwd"])  # without --group: the group gives way
        await wait_for(lambda: app.selected["id"] == older["id"] and len(app.entries) == 2)
        assert app.group_dir is None

        app.query, app.entries = "pager", []
        app.refresh_history()
        await wait_for(lambda: len(app.entries) == 1)
        goto.write(settings.home, folder=newer["cwd"], group=True)
        await wait_for(lambda: [e["id"] for e in app.entries] == [newer["id"]] and app.selected["id"] == newer["id"])
        assert app.group_dir == newer["cwd"] and app.query is None
        assert not app.reader.active and log.read_text() == played
        await pilot.press("q")


async def test_goto_group_takes_in_the_folders_below(stack):
    settings, sock, log, _ = stack
    app = ParleyTUI(settings, mpv=MPV(sock))
    async with app.run_test(size=(120, 30)) as pilot:
        await wait_for(lambda: len(app.entries) == 2 and app.mpv.connected)
        notes, api = app.entries
        root = str(Path(api["cwd"]).parent)  # src, holding api and notes
        httpx.post(f"http://127.0.0.1:{settings.port}/enqueue",
                   json={"session": "d", "repo": "src", "kind": "stop", "text": "At the root.", "cwd": root})
        await wait_for(lambda: len(app.entries) == 3, timeout=20)

        app.query, app.entries = "pager", []
        app.refresh_history()
        await wait_for(lambda: len(app.entries) == 1)
        goto.write(settings.home, folder=root, group=True)
        await wait_for(lambda: len(app.entries) == 3 and app.group_dir == root and "and below" in app.sub_title)

        goto.write(settings.home, folder=api["cwd"], group=True)  # siblings are out
        await wait_for(lambda: [e["id"] for e in app.entries] == [api["id"]])

        await pilot.press("b")
        await wait_for(lambda: len(app.entries) == 3)
        assert app.group_dir is None and not app.group_below
        await pilot.press("q")


async def test_goto_reaches_a_line_older_than_the_list(stack, monkeypatch):
    settings, sock, log, _ = stack
    monkeypatch.setattr("parley.tui.LIST_LIMIT", 1)
    older = httpx.get(f"http://127.0.0.1:{settings.port}/history").json()[1]
    app = ParleyTUI(settings, mpv=MPV(sock))
    async with app.run_test(size=(120, 30)) as pilot:
        await wait_for(lambda: len(app.entries) == 1 and app.mpv.connected)
        goto.write(settings.home, folder=older["cwd"])
        await wait_for(lambda: (app.selected or {}).get("id") == older["id"] and len(app.entries) == 2)
        app.refresh_history()  # it stays in the list
        await asyncio.sleep(0.5)
        assert app.selected["id"] == older["id"] and len(app.entries) == 2

        httpx.post(f"http://127.0.0.1:{settings.port}/enqueue",  # a new line goes on top of it
                   json={"session": "d", "repo": "src", "kind": "stop", "text": "Newer.", "cwd": "/elsewhere"})
        await wait_for(lambda: len(app.entries) == 3, timeout=20)
        lv = app.query_one("#list", ListView)
        await wait_for(lambda: lv.highlighted_child.entry["id"] == older["id"])
        assert [c.entry["id"] for c in lv.children] == [e["id"] for e in app.entries]
        assert [c.entry["id"] for c in lv.children if c.highlighted] == [older["id"]]

        await pilot.press("b")  # still in view in its folder
        await wait_for(lambda: [e["id"] for e in app.entries] == [older["id"]])
        await pilot.press("q")


async def test_a_recent_line_does_not_make_the_list_grow(stack, monkeypatch):
    settings, sock, log, _ = stack
    monkeypatch.setattr("parley.tui.LIST_LIMIT", 1)
    app = ParleyTUI(settings, mpv=MPV(sock))
    async with app.run_test(size=(120, 30)) as pilot:
        await wait_for(lambda: len(app.entries) == 1 and app.mpv.connected)
        newest = app.entries[0]
        goto.write(settings.home, folder=newest["cwd"])
        await wait_for(lambda: app.goto_stamp == goto.stamp(settings.home) and app.goto_request is None)
        assert app.keep_id is None

        await pilot.press("b", "b")
        await wait_for(lambda: app.group_dir is None and app.keep_id is None and len(app.entries) == 1)
        httpx.post(f"http://127.0.0.1:{settings.port}/enqueue",
                   json={"session": "d", "repo": "src", "kind": "stop", "text": "Newer.", "cwd": "/elsewhere"})
        await wait_for(lambda: app.entries[0]["id"] != newest["id"], timeout=20)
        assert len(app.entries) == 1
        await pilot.press("q")


async def test_gg_and_G_go_to_the_top_and_bottom_of_the_list(stack):
    settings, sock, log, _ = stack
    app = ParleyTUI(settings, mpv=MPV(sock))
    async with app.run_test(size=(120, 30)) as pilot:
        await wait_for(lambda: len(app.entries) == 2)
        lv = app.query_one("#list", ListView)
        await wait_for(lambda: lv.index == 0)
        await pilot.press("G")
        assert lv.index == 1
        await wait_for(lambda: app.selected["id"] == app.entries[1]["id"])
        await pilot.press("g")
        assert lv.index == 1  # one g waits for the second
        await pilot.press("g")
        assert lv.index == 0
        await pilot.press("q")


async def test_gg_and_G_scroll_back_to_a_line_that_is_already_selected(stack):
    settings, sock, log, _ = stack
    history = History(settings.data)
    for i in range(60):
        history.record(id=f"old-{i}", repo="api", session="s", kind="stop", via="trim", voice="say", text=f"Old {i}.",
                       original="", audio=None, played_at=time.time() - 1000 - i)
    history.close()
    app = ParleyTUI(settings, mpv=MPV(sock))
    async with app.run_test(size=(120, 30)) as pilot:
        await wait_for(lambda: len(app.entries) == 62)
        lv = app.query_one("#list", ListView)
        await wait_for(lambda: lv.index == 0 and lv.max_scroll_y > 0)
        lv.scroll_to(y=20, animate=False)  # the mouse wheel: the selection stays
        await wait_for(lambda: lv.scroll_y == 20)
        await pilot.press("g", "g")
        await wait_for(lambda: lv.scroll_y == 0)
        await pilot.press("G")
        await wait_for(lambda: lv.scroll_y == lv.max_scroll_y)
        lv.scroll_to(y=0, animate=False)
        await wait_for(lambda: lv.scroll_y == 0)
        await pilot.press("G")
        await wait_for(lambda: lv.scroll_y == lv.max_scroll_y)
        await pilot.press("q")


async def test_C_clears_the_filtered_list_after_a_yes(stack):
    settings, sock, log, _ = stack
    app = ParleyTUI(settings, mpv=MPV(sock))
    left = lambda: [e["text"] for e in httpx.get(f"http://127.0.0.1:{settings.port}/history").json()]  # noqa: E731
    async with app.run_test(size=(120, 30)) as pilot:
        await wait_for(lambda: len(app.entries) == 2 and app.mpv.connected)
        lv = app.query_one("#list", ListView)
        await wait_for(lambda: app.selected)
        app.query, app.entries = "pager", []
        app.refresh_history()
        await wait_for(lambda: len(app.entries) == 1)

        await pilot.press("C")
        await wait_for(lambda: isinstance(app.screen, ConfirmModal))
        assert "Clear 1 line matching 'pager'?" in app.screen.question
        await pilot.press("n")
        await wait_for(lambda: app.on_history())
        assert len(left()) == 2

        await pilot.press("C")
        await wait_for(lambda: isinstance(app.screen, ConfirmModal))
        await pilot.press("y")
        await wait_for(lambda: left() == ["api: Second line."])  # the line outside the search stays
        await wait_for(lambda: not app.entries and not lv.children and not app.doc.blocks)
        assert app.selected is None

        app.query = None
        app.refresh_history()
        await wait_for(lambda: len(app.entries) == 1 and app.selected)
        await pilot.press("C")
        await wait_for(lambda: isinstance(app.screen, ConfirmModal))
        await pilot.press("y")
        await wait_for(lambda: not left() and not lv.children)
        await wait_for(lambda: app.on_history())
        await pilot.press("C")
        await wait_for(lambda: any("Nothing to clear" in n.message for n in app._notifications))
        await pilot.press("G", "g", "g", "q")  # harmless on an empty list


async def test_C_asks_about_the_lines_it_read_and_never_over_another_screen(stack, monkeypatch):
    settings, sock, log, _ = stack
    app = ParleyTUI(settings, mpv=MPV(sock))
    async with app.run_test(size=(120, 30)) as pilot:
        await wait_for(lambda: len(app.entries) == 2 and app.selected)
        get, asked, go = app.http.get, asyncio.Event(), asyncio.Event()

        async def slow(url, **kw):
            r = await get(url, **kw)
            if (kw.get("params") or {}).get("limit") == 10_000:
                asked.set()
                await go.wait()
            return r

        monkeypatch.setattr(app.http, "get", slow)
        await pilot.press("C")
        await asyncio.wait_for(asked.wait(), 5)
        await pilot.press("r")  # the filter changes while the lines are being read
        assert app.repo_filter == "api"
        go.set()
        await wait_for(lambda: isinstance(app.screen, ConfirmModal))
        assert app.screen.question.startswith("Clear 2 lines? ")
        await pilot.press("n")
        await wait_for(lambda: app.on_history())

        asked.clear()
        go.clear()
        await pilot.press("C")
        await asyncio.wait_for(asked.wait(), 5)
        await pilot.press("slash")
        go.set()
        await wait_for(lambda: not any(w.group == "clear" and not w.is_finished for w in app.workers))
        await pilot.press("y")
        assert app.on_history() and app.query_one("#search").value == "y"
        await pilot.press("escape", "q")


async def test_a_thread_still_shows_what_was_heard_after_its_line_is_cleared(stack):
    settings, sock, log, _ = stack
    base = f"http://127.0.0.1:{settings.port}"
    line = httpx.get(f"{base}/history").json()[0]
    thread = httpx.post(f"{base}/threads", json={"history_id": line["id"]}, timeout=30).json()
    assert httpx.post(f"{base}/history/clear", json={"ids": [line["id"]]}).json() == {"cleared": 1}
    app = ParleyTUI(settings, mpv=MPV(sock))
    async with app.run_test(size=(120, 30)) as pilot:
        await wait_for(lambda: app.mpv.connected)
        await app.push_screen(ThreadScreen(thread_id=thread["id"]))
        await wait_for(lambda: app.screen.doc.blocks)
        assert [b.kind for b in app.screen.doc.blocks] == ["note"] and line["text"] in app.screen.doc.blocks[0].text
        await app.screen.query_one("#thead").remove()  # as when the app closes before /hold answers
        await app.screen._hold()
        await app.screen.query_one("#tdoc").remove()
        await app.screen.reload()


async def test_speed_keys_leave_live_lines_alone_and_are_remembered(stack):
    from parley import tui_settings
    settings, sock, log, _ = stack
    app = ParleyTUI(settings, mpv=MPV(sock))
    async with app.run_test(size=(120, 30)) as pilot:
        await wait_for(lambda: app.mpv.connected)
        await app.action_speed(1)
        await app.action_speed(1)
        await asyncio.sleep(0.2)
        assert float(await app.mpv.get("speed")) == 1.0
        assert tui_settings.load(settings.home)["playback_speed"] == 1.5
        await pilot.press("q")


async def test_enter_on_another_line_stops_the_current_replay(stack):
    settings, sock, log, _ = stack
    app = ParleyTUI(settings, mpv=MPV(sock))
    async with app.run_test(size=(120, 30)) as pilot:
        await wait_for(lambda: len(app.entries) == 2 and app.mpv.connected)
        await pilot.press("enter")  # newest line
        await wait_for(lambda: app.reader.started)
        await pilot.press("j")
        await pilot.press("enter")  # the other line, while the first still plays
        other = f"/history/{app.entries[1]['id']}/audio"
        await wait_for(lambda: app.reader.started and app.reader.clips and app.reader.clips[0]["audio_url"] == other, timeout=15)
        lines = log.read_text().splitlines()
        assert lines[-1].endswith("api: Fixed the pager.")
        assert lines[-2].startswith("end")  # the first replay was stopped, not left playing
        await pilot.press("q")


async def test_enter_or_tab_from_the_list_runs_the_callback(stack, tmp_path, monkeypatch):
    import dataclasses
    import json
    settings, sock, _, _ = stack
    monkeypatch.setenv("HOME", str(tmp_path))
    out = tmp_path / "picked"
    (tmp_path / ".bashrc").write_text(f'on_pick() {{ echo "$1" >> "{out}"; }}\n')
    settings = dataclasses.replace(settings, callback="on_pick", callback_shell="/bin/bash")
    app = ParleyTUI(settings, mpv=MPV(sock))
    picked = lambda: [json.loads(line) for line in out.read_text().splitlines()] if out.exists() else []
    async with app.run_test(size=(120, 30)) as pilot:
        await wait_for(lambda: len(app.entries) == 2 and app.mpv.connected and app.selected)
        await pilot.press("j")
        await wait_for(lambda: app.selected["text"] == "api: Fixed the pager.")
        await asyncio.sleep(0.5)
        assert not picked()  # moving through the list selects nothing
        await pilot.press("enter")
        await wait_for(lambda: len(picked()) == 1)
        await pilot.press("tab")  # list to pane
        await wait_for(lambda: len(picked()) == 2)
        await pilot.press("tab")  # back to the list
        await asyncio.sleep(0.5)
        assert [p["event"] for p in picked()] == ["enter", "tab"]
        assert picked()[0]["dir"].endswith("src/api") and picked()[0]["tmux"] is None
        app.query = "nothing matches this"
        app.entries = []
        app.refresh_history()
        await wait_for(lambda: "0 lines" in app.sub_title)
        await pilot.pause()
        await pilot.press("tab")  # an empty list has no line to select
        await asyncio.sleep(0.5)
        assert len(picked()) == 2
        await pilot.press("tab")
        await pilot.press("q")


async def test_callback_function_is_set_in_the_settings_panel(stack, tmp_path, monkeypatch):
    import dataclasses
    from parley import tui_settings
    settings, sock, _, _ = stack
    monkeypatch.setenv("HOME", str(tmp_path))
    out = tmp_path / "picked"
    (tmp_path / ".bashrc").write_text(f'mine() {{ echo ran >> "{out}"; }}\n')
    settings = dataclasses.replace(settings, callback_shell="/bin/bash")  # no PARLEY_CALLBACK
    app = ParleyTUI(settings, mpv=MPV(sock))
    async with app.run_test(size=(120, 40)) as pilot:
        await wait_for(lambda: len(app.entries) == 2 and app.mpv.connected and app.selected)
        await pilot.press("comma")
        await wait_for(lambda: "SettingsModal" in type(app.screen).__name__)
        for _ in range([r.key for r in tui_settings.ROWS].index("callback")):
            await pilot.press("j")
        await pilot.press("enter")
        await wait_for(lambda: "TextModal" in type(app.screen).__name__)
        await pilot.press(*"mine", "enter")
        await wait_for(lambda: "SettingsModal" in type(app.screen).__name__)
        await pilot.press("escape")  # save and close
        await wait_for(lambda: tui_settings.load(settings.home)["callback"] == "mine")
        await pilot.press("enter")
        await wait_for(out.exists)
        await pilot.press("q")


@pytest.mark.parametrize("answer, other, restarts", [
    ("y", None, 1), ("n", None, 0),
    ("", "/another/parley", 0),  # the agent is another copy's: nothing to offer, it would be skipped
])
async def test_a_stale_player_is_offered_a_restart(stack, monkeypatch, answer, other, restarts):
    from parley import control, tui_settings
    settings, sock, _, _ = stack
    (settings.home / "player.json").unlink(missing_ok=True)  # as a player from before callbacks
    tui_settings.save(settings.home, {**tui_settings.load(settings.home), "callback": "mine"})
    monkeypatch.setattr(control, "agent_installed", lambda name: True)  # never touch this Mac's launchd
    monkeypatch.setattr(control, "other_home", lambda name, s: other)
    app = ParleyTUI(settings, mpv=MPV(sock))
    done = []

    async def restart_player():
        assert not app.reader.active  # a reading is stopped first, or its hold would never lapse
        done.append(True)
        return True

    app.restart_player = restart_player
    async with app.run_test(size=(120, 40)) as pilot:
        await wait_for(lambda: len(app.entries) == 2 and app.mpv.connected)
        await pilot.press("comma")
        await wait_for(lambda: "SettingsModal" in type(app.screen).__name__)
        for _ in range([r.key for r in tui_settings.ROWS].index("callback_new")):
            await pilot.press("j")
        await pilot.press("h", "escape")  # on, save and close
        if answer:
            await wait_for(lambda: "ConfirmModal" in type(app.screen).__name__)
            app.reader.active = answer == "y"
            await pilot.press(answer)
        else:
            await wait_for(lambda: any("Restart the player" in n.message for n in app._notifications))
        await wait_for(lambda: "ConfirmModal" not in type(app.screen).__name__)
        await asyncio.sleep(0.5)
        assert len(done) == restarts
        await pilot.press("q")


async def test_restart_waits_for_the_new_player_not_for_matching_settings(tmp_path, monkeypatch):
    """A TUI whose PARLEY_CALLBACK differs from the player's still sees the restart finish."""
    from parley import callback

    s = Settings(home=tmp_path, port=1, ttl=90, notify_ttl=600, callback="only_in_this_shell")
    pids = iter([None, None, 42])  # the old player had no mark; the new one writes it after a while
    monkeypatch.setattr(callback, "player_pid", lambda settings: next(pids))

    class Done:
        async def wait(self):
            return 0

    async def spawn(*args, **kw):
        return Done()

    monkeypatch.setattr(asyncio, "create_subprocess_exec", spawn)
    assert await ParleyTUI(s).restart_player(timeout=2)


# --- M8: the parley pane and threads ---------------------------------------------------------


async def test_tab_moves_between_list_and_pane_and_vim_keys_fold(stack):
    settings, sock, log, _ = stack
    app = ParleyTUI(settings, mpv=MPV(sock))
    async with app.run_test(size=(120, 30)) as pilot:
        await wait_for(lambda: len(app.entries) == 2)
        await pilot.press("j")
        await wait_for(lambda: app.doc.get("s1") is not None)
        await pilot.press("tab")
        assert app.focused is app.doc and app.doc.cursor == "said"
        await pilot.press("j")
        assert app.doc.cursor == "s1"
        await pilot.press("h")
        assert app.doc.get("s1").folded
        await pilot.press("right")
        assert not app.doc.get("s1").folded
        await pilot.press("s")  # the section's spoken summary, shown and read
        await wait_for(lambda: app.doc.get("s1").show_said and app.doc.get("s1").said)
        await pilot.press("tab")
        assert app.focused is app.query_one("#list")
        await pilot.press("q")


async def test_Z_maximizes_the_active_pane_and_tab_swaps_it(stack):
    settings, sock, log, _ = stack
    app = ParleyTUI(settings, mpv=MPV(sock))
    async with app.run_test(size=(120, 30)) as pilot:
        await wait_for(lambda: len(app.entries) == 2)
        lst, right = app.query_one("#list"), app.query_one("#right")
        await pilot.press("Z")
        assert app.screen.maximized is lst and lst.region.width == 120
        await pilot.press("tab")
        assert app.focused is app.doc and app.screen.maximized is right
        await pilot.pause()
        assert right.region.width == 120 and app.query_one("#bar").region.height == 1
        await pilot.press("escape")  # Esc stops playback, the pane stays maximized
        assert app.screen.maximized is right
        await pilot.press("Z")
        assert app.screen.maximized is None
        await pilot.press("tab", "Z", "slash")  # search from a maximized list shows the box
        assert app.screen.maximized is right and app.focused is app.query_one("#search")
        await pilot.press("escape")  # closing it goes back to the list, still maximized
        assert app.screen.maximized is lst and app.focused is lst
        await pilot.press("q")


async def test_thread_from_a_line_answers_reads_its_summary_and_resumes(stack):
    settings, sock, log, model = stack
    model.scripts += [
        [{"reasoning": "check retry.py"}, {"call": ("read_file", {"path": "retry.py"})}],
        [{"content": "## Backoff\n\nIt starts at 0.2 s (retry.py:1)."}],
    ]
    app = ParleyTUI(settings, mpv=MPV(sock))
    async with app.run_test(size=(120, 40)) as pilot:
        await wait_for(lambda: len(app.entries) == 2 and app.mpv.connected)
        await pilot.press("j")
        await wait_for(lambda: app.selected and app.selected["text"] == "api: Fixed the pager.")
        await pilot.press("t")
        await wait_for(lambda: isinstance(app.screen, ThreadScreen) and app.screen.thread)
        screen = app.screen
        assert screen.held
        # The message the thread came from opens it: the line heard, then the full message.
        start = [(b.kind, b.text) for b in screen.doc.blocks if b.turn == 0]
        assert start[0] == ("said", "api: Fixed the pager.") and ("section", "## Done\nFixed the pager. Then refactored the helpers too.") in start
        await pilot.press(*"what bakcoff")
        await pilot.press("alt+backspace")  # Option+Backspace deletes the word on the left
        assert screen.query_one("#ask").value == "what "
        await pilot.press(*"backoff?")
        await pilot.press("enter")
        await wait_for(lambda: any(b.kind == "said" and b.turn for b in screen.doc.blocks), timeout=15)
        kinds = [b.kind for b in screen.doc.blocks if b.turn]
        assert kinds[:3] == ["user", "thinking", "tool"] and "section" in kinds
        tool = next(b for b in screen.doc.blocks if b.kind == "tool")
        assert "BACKOFF = 0.2" in tool.data["result"]
        await wait_for(lambda: app.reader.started, timeout=15)  # the summary is read aloud
        said = next(b for b in screen.doc.blocks if b.kind == "said" and b.turn)
        assert said.gutter == "p"
        assert screen.doc.cursor == said.key  # the cursor waits on the new reply
        # Background summaries: every section, the starting block's too, gets its summary and clip.
        await wait_for(lambda: all(b.said for b in screen.doc.blocks if b.kind == "section"), timeout=30)
        clips = {p.name for p in (settings.home / "data" / "audio").glob("*-ss*.mp3")}
        assert any(n.startswith("h-") for n in clips) and any(n.startswith("t-") for n in clips), clips
        # zz centres the block under the cursor and stops following.
        screen.doc.focus()
        await pilot.press("g", "z", "z")
        assert not screen.doc.following
        await pilot.press("escape")
        await wait_for(lambda: app.on_history())
        await wait_for(lambda: any(e.get("threads") == 1 for e in app.entries))
        await pilot.press("t")  # the line has a thread now: offer it
        await wait_for(lambda: len(app.screen_stack) == 2)
        assert "PickerModal" in type(app.screen).__name__
        await pilot.press("escape")
        await pilot.press("q")


async def test_thread_on_an_ungranted_folder_asks_loudly(stack):
    settings, sock, log, model = stack
    app = ParleyTUI(settings, mpv=MPV(sock))
    async with app.run_test(size=(120, 40)) as pilot:
        await wait_for(lambda: len(app.entries) == 2 and app.mpv.connected)
        await wait_for(lambda: app.selected and app.selected["text"] == "api: Second line.")  # ran in src/notes
        await pilot.press("t")
        await wait_for(lambda: isinstance(app.screen, PermissionModal), timeout=15)
        await wait_for(lambda: any("requesting permission to read the notes folder" in x for x in log.read_text().splitlines()), timeout=15)
        await pilot.press("o")  # this thread only, without repo tools
        await wait_for(lambda: isinstance(app.screen, ThreadScreen) and app.screen.thread)
        assert [x["name"] for x in app.screen.thread["context"]] == ["parley thread prompt", "heard + full message"]
        await pilot.press("escape")
        await pilot.press("q")


async def test_settings_panel_saves_to_the_parley_folder(stack):
    from parley import tui_settings
    settings, sock, log, _ = stack
    app = ParleyTUI(settings, mpv=MPV(sock))
    async with app.run_test(size=(120, 40)) as pilot:
        await pilot.press("comma")
        await wait_for(lambda: "SettingsModal" in type(app.screen).__name__)
        await pilot.press("l")  # playback speed up one step
        for _ in range([r.key for r in tui_settings.ROWS].index("tool_steps")):
            await pilot.press("j")
        await pilot.press("h")
        await pilot.press("escape")
        await wait_for(lambda: app.on_history())
        saved = tui_settings.load(settings.home)
        assert saved["playback_speed"] == 1.25 and saved["tool_steps"] == 7
        await pilot.press("q")


async def test_voice_setting_is_a_tree_with_a_pinnable_quote_and_applies_at_once(stack):
    from parley import tui_settings, voices
    settings, sock, log, _ = stack
    url = f"http://127.0.0.1:{settings.port}/voice"
    app = ParleyTUI(settings, mpv=MPV(sock))
    async with app.run_test(size=(120, 40)) as pilot:
        await pilot.press("comma")
        await wait_for(lambda: "SettingsModal" in type(app.screen).__name__)
        await pilot.press("j", "j", "enter")  # the voice row
        await wait_for(lambda: "VoiceModal" in type(app.screen).__name__)
        m = app.screen
        assert ("af", "af_heart") in m.rows and ("bm", "bm_george") not in m.rows  # the current group is open
        while m.rows[m.i] != ("bm", None):
            await pilot.press("j")
        await pilot.press("l")  # expand British male
        await pilot.press("j")
        assert m.rows[m.i] == ("bm", "bm_george")
        await pilot.press("space")  # sample: speaks the quote in this voice, picks nothing
        quote_now = voices.QUOTES[m.q][0]
        await wait_for(lambda: log.exists() and quote_now in log.read_text())
        assert httpx.get(url).json()["voice"] == "af_heart" and m.sampling == "bm_george"
        paused = {}
        async def is_paused():
            paused["v"] = await app.mpv.get("pause")
            return paused["v"]
        await pilot.press("space")  # again: pauses the sample
        for _ in range(100):
            if await is_paused():
                break
            await asyncio.sleep(0.05)
        assert paused["v"] is True
        await pilot.press("space")  # and again: resumes it
        for _ in range(100):
            if not await is_paused():
                break
            await asyncio.sleep(0.05)
        assert paused["v"] is False
        await pilot.press("greater_than_sign", "p")  # step the quote, pin it
        pinned = voices.QUOTES[m.q][0]
        assert m.pinned == pinned
        await pilot.press("enter")
        await wait_for(lambda: "SettingsModal" in type(app.screen).__name__)
        # applied right away: parleyd answers with it before the settings panel is even closed
        await wait_for(lambda: httpx.get(url).json()["voice"] == "bm_george")
        await pilot.press("escape")
        await wait_for(lambda: app.on_history())
        saved = tui_settings.load(settings.home)
        assert saved["voice"] == "bm_george" and saved["voice_quote"] == pinned
        await pilot.press("q")
    # a new TUI applies the saved voice to parleyd even if parleyd forgot it, and opens on the pinned quote
    httpx.put(url, json={"voice": "af_heart"})
    app2 = ParleyTUI(settings, mpv=MPV(sock))
    async with app2.run_test(size=(120, 40)) as pilot:
        await wait_for(lambda: httpx.get(url).json()["voice"] == "bm_george")
        await pilot.press("comma")
        await wait_for(lambda: "SettingsModal" in type(app2.screen).__name__)
        await pilot.press("j", "j", "enter")
        await wait_for(lambda: "VoiceModal" in type(app2.screen).__name__)
        assert voices.QUOTES[app2.screen.q][0] == pinned and app2.screen.pinned == pinned
        await pilot.press("escape", "escape", "q")


async def test_voice_model_row_switches_when_the_panel_closes(stack, monkeypatch):
    from parley import tui_settings, voice_models
    settings, sock, _, _ = stack
    ran = []

    class Proc:
        returncode = 0

        def __init__(self, cmd, stdout, start_new_session, **kw):
            assert start_new_session and stdout != subprocess.PIPE  # quitting the TUI leaves it running
            ran.append(cmd)
            voice_models.pick(settings.data, cmd[-1])  # what the real command does, after the restart
            stdout.write(b"stopping Kokoro ...\nvoice model: Qwen3-TTS 0.6B\n")
            stdout.flush()

        def poll(self):
            return self.returncode

    real = subprocess.Popen
    monkeypatch.setattr(subprocess, "Popen", lambda cmd, **kw: Proc(cmd, **kw) if "voice" in cmd else real(cmd, **kw))
    app = ParleyTUI(settings, mpv=MPV(sock))
    async with app.run_test(size=(120, 40)) as pilot:
        said = []
        monkeypatch.setattr(app, "notify", lambda message, **kw: said.append(message))
        await pilot.press("comma")
        await wait_for(lambda: "SettingsModal" in type(app.screen).__name__)
        await pilot.press("j", "enter")
        await wait_for(lambda: "PickerModal" in type(app.screen).__name__)
        await pilot.press("j", "enter")  # Qwen 0.6B
        await wait_for(lambda: "SettingsModal" in type(app.screen).__name__)
        assert app.screen.values["voice_model"] == "qwen-0.6b" and ran == []  # not before the panel closes
        await pilot.press("escape")
        await wait_for(lambda: "ConfirmModal" in type(app.screen).__name__)  # not installed: ask first
        assert ran == []
        await pilot.press("y")
        await wait_for(lambda: said and said[-1] == "voice model: Qwen3-TTS 0.6B")
        assert ran[0][1:] == ["-m", "parley.cli", "voice", "qwen-0.6b"]
        # the pick is parley's file, not the TUI's settings; each model keeps its own voice
        assert "voice_model" not in json.loads((settings.home / "settings.json").read_text())
        await pilot.press("comma")
        await wait_for(lambda: "SettingsModal" in type(app.screen).__name__)
        assert app.screen.values["voice_model"] == "qwen-0.6b" and app.screen.voice_key == "voice_qwen"
        await pilot.press("escape")
        await wait_for(lambda: app.on_history())
        assert len(ran) == 1  # closing again switches nothing
        await pilot.press("q")
    assert tui_settings.voice_key("kokoro") == "voice"


def test_fuzzy_score_matches_like_fzf():
    from parley.tui_thread import fuzzy_score
    assert fuzzy_score("", "anything") == 0
    assert fuzzy_score("cls", "claude-sonnet") is not None
    assert fuzzy_score("slc", "claude-sonnet") is None  # letters must come in order
    assert fuzzy_score("son 4", "GATEWAY claude-sonnet-4") is not None
    assert fuzzy_score("son 9", "GATEWAY claude-sonnet-4") is None  # every term must match
    assert fuzzy_score("Son", "claude-sonnet") is None  # an uppercase letter turns case on
    assert fuzzy_score("son", "claude-sonnet") > fuzzy_score("son", "s-o-n")  # a run beats scattered letters


async def test_model_picker_filters_as_you_type():
    from textual.app import App
    from parley.tui_thread import PickerModal
    options = [("local", "  LOCAL  qwen3.5-4b"), ("gateway:gpt-x", "  GATEWAY gpt-x"),
               ("gateway:claude-sonnet", "✓ GATEWAY claude-sonnet")]
    picked = []

    class Host(App):
        def on_mount(self) -> None:
            self.push_screen(PickerModal("model", options, search=True), picked.append)

    app = Host()
    async with app.run_test() as pilot:
        await pilot.pause()
        await pilot.press(*"sonn")
        await pilot.pause()
        assert [i.name for i in app.screen.query("ListItem")] == ["gateway:claude-sonnet"]
        await pilot.press("backspace", "backspace", "backspace", "backspace", *"gat")
        await pilot.pause()
        assert len(app.screen.query("ListItem")) == 2
        await pilot.press("down", "enter")
    assert picked == ["gateway:claude-sonnet"]


def test_render_survives_trailing_backslash():
    """Model text ending in a backslash must not swallow the tag after it."""
    from textual.markup import to_content

    from parley.tui_doc import Block, render

    for text in ["run this \\", "C:\\path\\\\", "line one \\\nline two"]:
        for kind in ("stream", "user", "note", "said", "section"):
            b = Block(key="k", kind=kind, text=text)
            plain = to_content(render(b)).plain
            assert text.split("\n")[0] in plain
    b = Block(key="k", kind="tool", data={"name": "grep", "args": {"p": "a\\"}, "result": "x\\\ny\\", "refused": False}, open=True)
    to_content(render(b))
    b = Block(key="k", kind="thinking", text="think \\", open=True)
    to_content(render(b))


async def test_picker_moves_with_j_and_k():
    """j/k move the cursor in the plain picker; with the filter box they are typed."""
    from textual.app import App
    from textual.widgets import Input
    from parley.tui_thread import PickerModal
    options = [("a", "new thread"), ("b", "thread one"), ("c", "thread two")]
    picked = []

    class Host(App):
        def on_mount(self) -> None:
            self.push_screen(PickerModal("threads on this line", options), picked.append)

    app = Host()
    async with app.run_test() as pilot:
        await pilot.pause()
        await pilot.press("j", "j", "k", "enter")
    assert picked == ["b"]

    class Search(App):
        def on_mount(self) -> None:
            self.push_screen(PickerModal("model", [("kimi", "kimi"), ("jamba", "jamba")], search=True))

    app = Search()
    async with app.run_test() as pilot:
        await pilot.pause()
        await pilot.press("k")
        await pilot.pause()
        assert app.screen.query_one("#filter", Input).value == "k"


def test_thinking_shows_its_saved_time_or_none():
    from parley.tui_doc import Block, render

    assert "thought for 1.4 s" in render(Block("k", "thinking", "hm", data={"seconds": 1.4}))
    old = render(Block("k", "thinking", "hm", data={"seconds": None}))  # saved before times were kept
    assert "thought" in old and "0.0" not in old and " for " not in old


def test_markdown_renders_and_never_breaks_markup():
    from textual.markup import to_content

    from parley.tui_doc import md_markup
    text = "# Plan\nUse **bold**, `uv run` and [docs](https://x.io).\n- item\n```bash\necho [b]x[/b] \\\n```\nC:\\dir\\"
    c = to_content(md_markup(text))
    assert c.plain.splitlines() == [
        "Plan", "Use bold, uv run and docs https://x.io.", "• item",
        "╭─ bash", "│ echo [b]x[/b] \\\u200b", "╰─", "C:\\dir\\\u200b"]
    # A stream cut mid-fence still renders: the rest is code.
    to_content(md_markup("```python\ndef f(x):\n    return '[/]'"))


async def test_word_input_keeps_its_place_on_focus_and_undoes():
    """Tabbing back into the input keeps the cursor (no select-all), and ctrl+z / ctrl+shift+z step
    through edits a word at a time, including the clear after Enter."""
    from textual.app import App, ComposeResult
    from textual.widgets import Button
    from textual.widgets.input import Selection
    from parley.tui_thread import WordInput

    class Host(App):
        def compose(self) -> ComposeResult:
            yield WordInput(id="ask")
            yield Button("other")

        def on_input_submitted(self, event: WordInput.Submitted) -> None:
            event.input.value = ""

    app = Host()
    async with app.run_test() as pilot:
        box = app.query_one(WordInput)
        box.focus()
        await pilot.press(*"hello world", "left", "left")
        await pilot.pause()
        app.query_one(Button).focus()
        await pilot.pause()
        box.focus()
        await pilot.pause()
        assert box.selection == Selection.cursor(9)
        await pilot.press("X")
        assert box.value == "hello worXld"

        await pilot.press("ctrl+z")
        assert (box.value, box.cursor_position) == ("hello world", 9)
        await pilot.press("ctrl+z")
        assert box.value == "hello "
        await pilot.press("ctrl+z", "ctrl+z")
        assert box.value == ""
        await pilot.press("ctrl+shift+z", "ctrl+shift+z", "alt+z")
        assert box.value == "hello world"

        await pilot.press("enter")
        assert box.value == ""
        await pilot.press("ctrl+z")
        assert box.value == "hello world"
        await pilot.press("end", "!")
        await pilot.press("ctrl+shift+z")  # a new edit drops the redo steps
        assert box.value == "hello world!"

        await pilot.press(*["backspace"] * 7)  # "world!" then the space: two words deleted
        assert box.value == "hello"
        await pilot.press("ctrl+z")
        assert box.value == "hello "
        await pilot.press("ctrl+z")
        assert box.value == "hello world!"
        await pilot.press("home", "delete", "delete")
        assert box.value == "llo world!"
        await pilot.press("ctrl+z")
        assert (box.value, box.cursor_position) == ("hello world!", 0)

        # Letters typed before a run of the same letter are still one word.
        box.value = "ab"
        box.cursor_position = 1
        await pilot.press("b", "b", "b")
        assert box.value == "abbbb"
        await pilot.press("ctrl+z")
        assert box.value == "ab"


async def test_all_threads_screen_moves_with_j_and_k():
    """T lists every thread with the first one highlighted; j/k move like the arrow keys, even with
    the main screen's own j/k bound on the app."""
    import httpx
    from textual.app import App
    from textual.widgets import ListView
    from parley.tui_thread import ThreadsScreen
    rows = [{"id": f"t{i}", "repo": "r", "title": f"q{i}", "updated_at": 1765400000, "turns": 1} for i in range(3)]

    class Host(App):
        BINDINGS = [("j", "bell"), ("k", "bell")]

        def __init__(self) -> None:
            super().__init__()
            self.http = httpx.AsyncClient(transport=httpx.MockTransport(lambda _r: httpx.Response(200, json=rows)),
                                          base_url="http://parleyd")

        def on_mount(self) -> None:
            self.push_screen(ThreadsScreen())

    app = Host()
    async with app.run_test() as pilot:
        await pilot.pause()
        lv = app.screen.query_one("#threads", ListView)
        assert lv.index == 0
        await pilot.press("j", "j")
        assert lv.index == 2
        await pilot.press("k")
        assert lv.index == 1
        await pilot.press("down", "up", "up")
        assert lv.index == 0


async def test_summary_bar_keeps_room_for_100_percent():
    """The bar's PercentageStatus is a Label too; the note's `width: auto` once squeezed it to "10"."""
    from textual.app import App
    from parley.tui_doc import SummaryBar

    class BarApp(App):
        def compose(self):
            yield SummaryBar()

    app = BarApp()
    async with app.run_test(size=(120, 3)) as pilot:
        bar = app.query_one(SummaryBar)
        bar.start(2)
        await pilot.pause()  # laid out at "0%": the width it once kept
        bar.advance()
        bar.advance()
        bar.note("summarized 2/2 sections ")
        await pilot.pause()
        assert app.query_one("#percentage").region.width >= len("100%")
