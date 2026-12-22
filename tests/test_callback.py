"""PARLEY_CALLBACK: the user's shell function, run with the selected line as JSON."""

from __future__ import annotations

import asyncio
import json
import shutil

import pytest

from parley import callback
from parley.config import Settings
from parley.history import History
from parley.queue import Job, Spool

ENTRY = {"id": "1-a", "repo": "api", "cwd": "/src/my api", "kind": "stop", "session": "abc",
         "text": "api: it's \"done\"; $(touch pwned) `id`",
         "tmux": {"session": "work", "window": "api", "window_index": "2", "pane": "%7", "socket": "/tmp/s"}}


def settings(tmp_path, command, shell):
    return Settings(home=tmp_path, port=1, ttl=90, notify_ttl=600, callback=command, callback_shell=shell)


def test_payload():
    data = json.loads(callback.payload(ENTRY, "enter"))
    assert data["dir"] == "/src/my api" and data["event"] == "enter" and data["claude_session"] == "abc"
    assert data["tmux"]["session"] == "work" and data["tmux"]["window"] == "api"
    assert json.loads(callback.payload({"id": "x"}, "tab"))["tmux"] is None


@pytest.mark.parametrize("shell,rc", [("bash", ".bashrc"), ("zsh", ".zshrc")])
async def test_runs_a_function_from_the_shells_rc_file(tmp_path, monkeypatch, shell, rc):
    path = shutil.which(shell)
    if not path:
        pytest.skip(f"no {shell}")
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.delenv("ZDOTDIR", raising=False)
    monkeypatch.chdir(tmp_path)
    (tmp_path / rc).write_text('on_pick() { printf %s "$1" > "$HOME/arg"; cat > "$HOME/stdin"; }\n')
    data = callback.payload(ENTRY, "enter")

    assert await callback.run(settings(tmp_path, "on_pick", path), data) == ""
    assert (tmp_path / "arg").read_text() == data == (tmp_path / "stdin").read_text()
    assert not (tmp_path / "pwned").exists()  # the data is never read as shell code


async def test_failure_and_timeout_are_reported_and_logged(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    bash = shutil.which("bash")
    assert await callback.run(settings(tmp_path, "nope_not_a_function", bash), "{}") == "exit 127"
    assert "stopped" in await callback.run(settings(tmp_path, "sleep 5; :", bash), "{}", timeout=0.5)
    assert "nope_not_a_function: exit 127" in (tmp_path / "logs" / "callback.log").read_text()
    assert "couldn't start" in await callback.run(settings(tmp_path, "x", "/no/such/shell"), "{}")


@pytest.mark.parametrize("shell,rc", [("bash", ".bashrc"), ("zsh", ".zshrc")])
@pytest.mark.parametrize("how", ["timeout", "cancel"])
async def test_stopping_the_callback_stops_what_it_runs(tmp_path, monkeypatch, shell, rc, how):
    path = shutil.which(shell)
    if not path:
        pytest.skip(f"no {shell}")
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.delenv("ZDOTDIR", raising=False)
    (tmp_path / rc).write_text(
        'on_pick() { sh -c \': > "$HOME/started"; sleep 2; : > "$HOME/late"\'; echo done; }\n')
    s = settings(tmp_path, "on_pick", path)

    task = asyncio.create_task(callback.run(s, "{}", timeout=1 if how == "timeout" else 30))
    async with asyncio.timeout(10):
        while not (tmp_path / "started").exists():
            await asyncio.sleep(0.05)
    if how == "cancel":
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    else:
        assert "stopped" in await task
    await asyncio.sleep(2.5)
    assert not (tmp_path / "late").exists()


def test_tmux_travels_from_job_to_history(tmp_path):
    spool = Spool(tmp_path / "spool")
    job = spool.add(Job(ts=1, session="s", repo="api", kind="stop", tmux=ENTRY["tmux"]))
    assert Job.from_file(job.path).tmux == ENTRY["tmux"]

    history = History(tmp_path)
    for id, tmux in (("a", ENTRY["tmux"]), ("b", {})):
        history.record(id=id, repo="api", session="s", kind="stop", via="trim", voice="say", text="t",
                       original="o", audio=None, tmux=tmux)
    assert history.get("a").summary()["tmux"] == ENTRY["tmux"]
    assert history.get("b").tmux is None


def test_player_needs_restart_only_when_stale(tmp_path):
    from parley import tui_settings

    def save(**values):
        tui_settings.save(tmp_path, {**tui_settings.load(tmp_path), **values})

    s = settings(tmp_path, "from_env", "")
    assert callback.player_needs_restart(s) == ""  # not run on new lines: nothing to restart
    save(callback_new=True)
    assert "supports" in callback.player_needs_restart(s)  # a player from before callbacks
    callback.mark_player(s)
    assert callback.player_needs_restart(s) == ""
    changed = settings(tmp_path, "other", "")
    assert "PARLEY_CALLBACK changed" in callback.player_needs_restart(changed)
    save(callback="typed")  # the panel's name is read per line: no restart
    assert callback.player_needs_restart(changed) == ""
