import json
import shlex

import pytest

from parley import hooks


@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.delenv("PARLEY_ENSURE_HOOKS", raising=False)
    (tmp_path / "bin").mkdir()
    (tmp_path / "bin" / "parley-hook").touch()
    return tmp_path


def commands(settings, event):
    return [h["command"] for g in json.loads(settings.read_text())["hooks"][event] for h in g["hooks"]]


def test_restores_missing_hooks_and_keeps_others(home):
    settings = home / "settings.json"
    before = {"model": "x", "hooks": {"Stop": [{"matcher": "", "hooks": [{"type": "command", "command": "other"}]}]}}
    settings.write_text(json.dumps(before))
    assert hooks.ensure(home, settings) == ["Stop", "Notification"]
    assert commands(settings, "Stop") == ["other", f"{home}/bin/parley-hook stop"]
    assert commands(settings, "Notification") == [f"{home}/bin/parley-hook notify"]
    assert json.loads(settings.read_text())["model"] == "x"
    assert json.loads((home / "settings.json.bak-parley").read_text()) == before
    assert hooks.ensure(home, settings) == []


def test_creates_a_missing_file(home):
    settings = home / "claude" / "settings.json"
    assert hooks.ensure(home, settings) == ["Stop", "Notification"]


def test_keeps_checkout_hooks(home):
    settings = home / "settings.json"
    checkout = home / "src" / "parley-hook"
    checkout.parent.mkdir()
    checkout.touch()
    group = [{"hooks": [{"type": "command", "command": f"{checkout} stop"}]}]
    settings.write_text(json.dumps({"hooks": {"Stop": group, "Notification": group}}))
    assert hooks.ensure(home, settings) == []


def test_symlink_stays_a_symlink(home):
    real = home / "dotfiles.json"
    real.write_text("{}")
    link = home / "settings.json"
    link.symlink_to(real)
    assert hooks.ensure(home, link)
    assert link.is_symlink() and "parley-hook" in real.read_text()


@pytest.mark.parametrize("text", ["{not json", "[]", '{"hooks": {"Stop": ["x"]}}'])
def test_leaves_a_file_it_cannot_read(home, text):
    settings = home / "settings.json"
    settings.write_text(text)
    assert hooks.ensure(home, settings) == []
    assert settings.read_text() == text


def test_off_or_not_installed(home, monkeypatch):
    settings = home / "settings.json"
    assert hooks.ensure(home / "elsewhere", settings) == []
    monkeypatch.setenv("PARLEY_ENSURE_HOOKS", "off")
    assert hooks.ensure(home, settings) == []
    assert not settings.exists()


def test_quotes_a_hook_path_with_spaces(home):
    spaced = home / "my parley"
    (spaced / "bin").mkdir(parents=True)
    (spaced / "bin" / "parley-hook").touch()
    settings = home / "settings.json"
    assert hooks.ensure(spaced, settings)
    assert shlex.split(commands(settings, "Stop")[0]) == [f"{spaced}/bin/parley-hook", "stop"]


def test_null_hooks_counts_as_missing(home):
    settings = home / "settings.json"
    settings.write_text('{"hooks": null}')
    assert hooks.ensure(home, settings) == ["Stop", "Notification"]


def test_keeps_the_mode_and_leaves_no_temp_file(home):
    settings = home / "settings.json"
    settings.write_text("{}")
    settings.chmod(0o600)
    assert hooks.ensure(home, settings)
    assert settings.stat().st_mode & 0o777 == 0o600
    assert not list(home.glob("*tmp*"))


def test_symlink_loop_does_not_raise(home):
    settings = home / "settings.json"
    settings.symlink_to(settings)
    assert hooks.ensure(home, settings) == []


def test_replaces_a_hook_whose_script_is_gone(home):
    settings = home / "settings.json"
    group = {"matcher": "", "hooks": [{"type": "command", "command": "/gone/host/parley-hook stop"},
                                      {"type": "command", "command": "other"}]}
    alone = {"matcher": "", "hooks": [{"type": "command", "command": "/gone/host/parley-hook notify"}]}
    settings.write_text(json.dumps({"hooks": {"Stop": [group], "Notification": [alone]}}))
    assert hooks.ensure(home, settings) == ["Stop", "Notification"]
    assert commands(settings, "Stop") == ["other", f"{home}/bin/parley-hook stop"]
    assert commands(settings, "Notification") == [f"{home}/bin/parley-hook notify"]


@pytest.mark.parametrize("command", ["parley-hook stop", "$NOPE/parley-hook stop", "sh -c 'x parley-hook"])
def test_keeps_a_hook_it_cannot_judge(home, command):
    settings = home / "settings.json"
    group = [{"hooks": [{"type": "command", "command": command}]}]
    settings.write_text(json.dumps({"hooks": {"Stop": group, "Notification": group}}))
    assert hooks.ensure(home, settings) == []
