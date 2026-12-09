"""Model downloads through an SSH bastion (PARLEY_BASTION): one tunnel, closed at exit."""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from parley import bastion, cli, models


@pytest.fixture
def home(tmp_path, monkeypatch) -> Path:
    monkeypatch.delenv("PARLEY_BASTION", raising=False)
    bastion._tunnel.clear()
    yield tmp_path
    bastion._tunnel.clear()


class FakeRun:
    def __init__(self, ssh_rc=0, socksio=True):
        self.calls: list[list[str]] = []
        self.ssh_rc, self.socksio = ssh_rc, socksio

    def __call__(self, cmd, **kw):
        self.calls.append(list(cmd))
        rc = 0
        if cmd[0] == "ssh" and "-D" in cmd:
            rc = self.ssh_rc
        elif cmd[1:] == ["-c", "import socksio"]:
            rc = 0 if self.socksio else 1
        return subprocess.CompletedProcess(cmd, rc, "", "")


@pytest.fixture
def run(monkeypatch):
    fake = FakeRun()
    monkeypatch.setattr(bastion.subprocess, "run", fake)
    closers = []
    monkeypatch.setattr(bastion.atexit, "register", lambda fn, *a: closers.append((fn, a)))
    fake.closers = closers
    return fake


def ssh_opens(run):
    return [c for c in run.calls if c[0] == "ssh" and "-D" in c]


def test_no_bastion_changes_nothing(home, run):
    assert bastion.proxy_env(home, Path("/py")) == {}
    assert run.calls == []


def test_tunnel_opens_once_and_proxies_downloads(home, run, monkeypatch):
    monkeypatch.setenv("PARLEY_BASTION", "me@jump.example.com")
    env = bastion.proxy_env(home, Path("/py"))
    again = bastion.proxy_env(home, Path("/py"))
    assert env == again and len(ssh_opens(run)) == 1  # two models, one sign-in
    cmd = ssh_opens(run)[0]
    assert cmd[-2:] == ["--", "me@jump.example.com"] and "ExitOnForwardFailure=yes" in cmd
    bind = cmd[cmd.index("-D") + 1]
    assert bind.startswith("127.0.0.1:")  # never listens beyond this Mac
    assert env["HTTPS_PROXY"] == env["https_proxy"] == f"socks5h://{bind}"
    assert env["HF_HUB_DISABLE_XET"] == "1"


def test_tunnel_is_closed_at_exit(home, run, monkeypatch):
    monkeypatch.setenv("PARLEY_BASTION", "jump")
    bastion.proxy_env(home, Path("/py"))
    (fn, args), = run.closers
    fn(*args)
    assert run.calls[-1][:2] == ["ssh", "-S"] and run.calls[-1][-3:] == ["exit", "--", "jump"]
    assert bastion._tunnel == {}


def test_bastion_from_the_env_file(home, run):
    models.write_env(home, {"PARLEY_BASTION": "jump"})
    assert bastion.proxy_env(home, Path("/py"))
    assert ssh_opens(run)[0][-1] == "jump"


@pytest.mark.parametrize("bad", ["-oProxyCommand=x", "me@host other"])
def test_option_like_destination_is_refused(home, run, monkeypatch, bad):
    monkeypatch.setenv("PARLEY_BASTION", bad)
    with pytest.raises(SystemExit, match="PARLEY_BASTION"):
        bastion.proxy_env(home, Path("/py"))
    assert ssh_opens(run) == []


def test_failed_ssh_stops_with_a_hint(home, run, monkeypatch):
    run.ssh_rc = 255
    monkeypatch.setenv("PARLEY_BASTION", "jump")
    with pytest.raises(SystemExit, match="ssh jump true"):
        bastion.proxy_env(home, Path("/py"))
    assert bastion._tunnel == {}


def test_socks_support_is_added_when_missing(home, run, monkeypatch):
    run.socksio = False
    monkeypatch.setenv("PARLEY_BASTION", "jump")
    monkeypatch.setattr(bastion.shutil, "which", lambda name: "/bin/uv")
    bastion.proxy_env(home, Path("/mlx/bin/python"))
    assert ["/bin/uv", "pip", "install", "-q", "--python", "/mlx/bin/python", bastion.SOCKSIO] in run.calls


def test_download_uses_the_tunnel(home, monkeypatch):
    py = home / "mlx" / "bin" / "python"
    py.parent.mkdir(parents=True)
    py.touch()
    monkeypatch.setattr(cli, "_mlx", lambda h: home / "mlx")
    monkeypatch.setattr(cli.bastion, "proxy_env", lambda h, p: {"HTTPS_PROXY": "socks5h://127.0.0.1:1"})
    seen = []
    monkeypatch.setattr(cli.subprocess, "run", lambda cmd, **kw: seen.append(kw["env"]))
    cli._download(home, "org/model")
    assert seen[0]["HTTPS_PROXY"] == "socks5h://127.0.0.1:1" and seen[0]["HF_HOME"] == str(home / "models")
