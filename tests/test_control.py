"""parley start/stop/status/mute logic with launchctl, Docker and HTTP mocked (runs anywhere)."""

from __future__ import annotations

import pytest

from parley import control
from parley.config import Settings


@pytest.fixture
def s(tmp_path, monkeypatch):
    monkeypatch.setattr(control, "LAUNCH_AGENTS", tmp_path / "LaunchAgents")
    (tmp_path / "LaunchAgents").mkdir()
    monkeypatch.setenv("PARLEY_REPO", str(tmp_path))
    return Settings(home=tmp_path / "home", port=7777, ttl=90, notify_ttl=600)


class Fake:
    """Records launchctl/compose calls; tracks loaded agents, container state and health."""

    def __init__(self, monkeypatch, docker=True, healthy=(), containers=None):
        self.calls = []
        self.loaded = set()
        self.healthy = set(healthy)
        self.containers = containers or {}
        monkeypatch.setattr(control, "docker_up", lambda: docker)
        monkeypatch.setattr(control, "containers", lambda: dict(self.containers))
        monkeypatch.setattr(control, "healthy", lambda name, s: name in self.healthy)
        monkeypatch.setattr(control, "agent_loaded", lambda n: n in self.loaded)
        monkeypatch.setattr(control, "agent_pid", lambda n: 100 if n in self.loaded else None)
        monkeypatch.setattr(control, "agent_start", self.agent_start)
        monkeypatch.setattr(control, "agent_stop", self.agent_stop)
        monkeypatch.setattr(control, "compose", self.compose)
        monkeypatch.setattr(control, "_wait_healthy", lambda names, s, timeout=90: [])
        monkeypatch.setattr(control, "health_json", lambda s: {})

    def agent_start(self, n):
        self.calls.append(("start", n))
        self.loaded.add(n)

    def agent_stop(self, n):
        self.calls.append(("stop", n))
        self.loaded.discard(n)

    def compose(self, *args, **kw):
        self.calls.append(("compose", args[0]))
        if args[0] == "up":
            self.containers = {"parleyd": "running", "forwarder": "running"}
            self.healthy.add("daemon")
        elif args[0] == "stop":
            self.containers = {"parleyd": "exited", "forwarder": "exited"}
            self.healthy.discard("daemon")


def install(s, *names):
    for n in names:
        (control.LAUNCH_AGENTS / f"com.parley.{n}.plist").write_text("")


def test_start_order_and_stop_reverse(s, monkeypatch):
    install(s, "kokoro", "mlx-summary", "player")
    f = Fake(monkeypatch)
    control.start(list(control.COMPONENTS), s)
    assert f.calls == [("start", "kokoro"), ("start", "mlx-summary"), ("compose", "up"), ("start", "player")]
    f.calls.clear()
    control.stop(list(control.COMPONENTS), s)
    assert f.calls == [("stop", "player"), ("compose", "stop"), ("stop", "mlx-summary"), ("stop", "kokoro")]


def test_start_refuses_without_docker(s, monkeypatch):
    Fake(monkeypatch, docker=False)
    with pytest.raises(SystemExit) as e:
        control.start(["daemon"], s)
    assert "Docker" in str(e.value)


def test_start_refuses_while_dev_run_owns_the_port(s, monkeypatch):
    Fake(monkeypatch, healthy={"daemon"}, containers={})
    with pytest.raises(SystemExit) as e:
        control.start(["daemon"], s)
    assert "development" in str(e.value)


def test_start_skips_service_running_outside_launchd(s, monkeypatch, capsys):
    install(s, "kokoro")
    f = Fake(monkeypatch, healthy={"kokoro"})
    control.start(["kokoro"], s)
    assert ("start", "kokoro") not in f.calls
    assert "outside launchd" in capsys.readouterr().out


def test_start_skips_pieces_not_installed(s, monkeypatch, capsys):
    f = Fake(monkeypatch)
    control.start(["kokoro"], s)
    assert f.calls == [] and "not installed" in capsys.readouterr().out


def test_status_exit_code(s, monkeypatch):
    install(s, "kokoro", "mlx-summary", "player")
    f = Fake(monkeypatch)
    with pytest.raises(SystemExit) as e:
        control.cmd_status(None, s)
    assert e.value.code == 1  # nothing running
    control.start(list(control.COMPONENTS), s)
    f.healthy |= {"kokoro", "mlx-summary"}
    with pytest.raises(SystemExit) as e:
        control.cmd_status(None, s)
    assert e.value.code == 0


def test_unknown_piece_rejected():
    with pytest.raises(SystemExit):
        control._pieces("ollama")


def test_mute_and_say_post_to_parleyd(s, monkeypatch, capsys):
    sent = []
    monkeypatch.setattr(control, "_post", lambda s, path, payload=None: sent.append((path, payload)) or {"flushed": 2})
    control.cmd_mute(None, s)
    control.cmd_flush(None, s)

    class A:
        text = ["hello", "there"]

    control.cmd_say(A, s)
    assert [p for p, _ in sent] == ["/mute", "/flush", "/enqueue"]
    assert sent[2][1]["text"] == "hello there"
    assert "flushed 2 waiting lines" in capsys.readouterr().out


# --- review regressions ----------------------------------------------------------------


def test_compose_failure_shows_dockers_error(s, monkeypatch):
    import subprocess

    install(s, "player")
    f = Fake(monkeypatch)

    def broken(*args, **kw):
        if args[0] == "up":
            raise subprocess.CalledProcessError(1, ["docker", "compose", "up"], output="", stderr="Bind for 127.0.0.1:7777 failed: port is already allocated")
        return f.compose(*args, **kw)

    monkeypatch.setattr(control, "compose", broken)
    with pytest.raises(SystemExit) as e:
        control.start(["daemon"], s)
    assert "port is already allocated" in str(e.value)


def test_control_commands_use_port_from_env_file(tmp_path, monkeypatch):
    from parley import cli, models

    monkeypatch.setenv("PARLEY_HOME", str(tmp_path))
    monkeypatch.delenv("PARLEY_PORT", raising=False)
    models.write_env(tmp_path, {"PARLEY_PORT": "7788"})
    seen = {}
    monkeypatch.setattr(control, "cmd_status", lambda args, s: seen.setdefault("port", s.port))
    cli.main(["status"])
    assert seen["port"] == 7788
