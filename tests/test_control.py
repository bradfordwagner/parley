"""parley start/stop/status/mute logic with launchctl, Docker and HTTP mocked (runs anywhere)."""

from __future__ import annotations

import subprocess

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
        return subprocess.CompletedProcess(["docker", "compose", *args], 0, "", "")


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


# --- M8: thread server and granted folders -------------------------------------------------


@pytest.mark.parametrize("thread, summary, want", [
    ("", "", "off"), ("off", "", "off"),
    ("mlx-community/Qwen3.5-4B-MLX-4bit", "", "shared"),  # 16 GB tier: same model as the default summary
    ("m/x", "m/x", "shared"),
    ("mlx-community/Qwen3.5-9B-MLX-8bit", "mlx-community/Qwen3.5-4B-MLX-4bit", "own"),
])
def test_thread_server_mode(monkeypatch, thread, summary, want):
    monkeypatch.setenv("PARLEY_THREAD_MODEL", thread)
    monkeypatch.setenv("PARLEY_MODEL", summary)
    assert control.thread_server() == want


def test_thread_server_starts_after_summary_when_it_has_its_own_model(s, monkeypatch):
    monkeypatch.setenv("PARLEY_THREAD_MODEL", "mlx-community/Qwen3.5-9B-MLX-8bit")
    install(s, "kokoro", "mlx-summary", "mlx-thread", "player")
    f = Fake(monkeypatch)
    control.start(list(control.COMPONENTS), s)
    assert f.calls == [("start", "kokoro"), ("start", "mlx-summary"), ("start", "mlx-thread"),
                       ("compose", "up"), ("start", "player")]


def test_thread_server_skipped_and_healthy_when_off(s, monkeypatch, capsys):
    monkeypatch.setenv("PARLEY_THREAD_MODEL", "off")
    install(s, "kokoro", "mlx-summary", "mlx-thread", "player")
    f = Fake(monkeypatch)
    control.start(["mlx-thread"], s)
    assert f.calls == [] and "threads are off" in capsys.readouterr().out
    row = next(r for r in control.rows(s) if r.name == "mlx-thread")
    assert row.healthy and row.detail == "threads off"  # off doesn't fail `parley status`


def test_compose_adds_the_mount_override_when_present(s, monkeypatch, tmp_path):
    seen = []
    monkeypatch.setattr(control.subprocess, "run", lambda cmd, **kw: seen.append(cmd))
    monkeypatch.setenv("PARLEY_HOME", str(s.home))
    control.compose("ps")
    assert str(control.roots.override_path(s.home)) not in seen[-1]
    s.home.mkdir(parents=True)
    control.roots.override_path(s.home).write_text("services: {}\n")
    control.compose("ps")
    assert seen[-1][2:6] == ["-f", str(tmp_path / "compose.yaml"), "-f", str(control.roots.override_path(s.home))]


def test_roots_add_writes_mounts_and_recreates_parleyd(s, monkeypatch, tmp_path, capsys):
    home = tmp_path / "hosthome"
    (home / "src" / "api").mkdir(parents=True)
    monkeypatch.setenv("PARLEY_HOST_HOME", str(home))
    f = Fake(monkeypatch, containers={"parleyd": "running"})
    control.cmd_roots(type("A", (), {"action": "add", "folder": str(home / "src" / "api")})(), s)
    assert ("compose", "up") in f.calls
    assert str((home / "src" / "api").resolve()) in control.roots.override_path(s.home).read_text()
    f.calls.clear()
    control.cmd_roots(type("A", (), {"action": "add", "folder": str(home / "src" / "api")})(), s)
    assert f.calls == [] and "already granted" in capsys.readouterr().out
    with pytest.raises(SystemExit, match="inside your home"):
        control.cmd_roots(type("A", (), {"action": "add", "folder": str(tmp_path)})(), s)
    control.cmd_roots(type("A", (), {"action": "rm", "folder": str(home / "src" / "api")})(), s)
    assert "src/api" not in control.roots.override_path(s.home).read_text()


def test_roots_add_says_so_when_parleyd_could_not_be_recreated(s, monkeypatch, tmp_path):
    home = tmp_path / "hosthome"
    (home / "src" / "api").mkdir(parents=True)
    monkeypatch.setenv("PARLEY_HOST_HOME", str(home))
    Fake(monkeypatch, containers={"parleyd": "running"})
    monkeypatch.setattr(control, "compose", lambda *a, **kw: subprocess.CompletedProcess(a, 1, "", "port in use"))
    with pytest.raises(RuntimeError, match="port in use"):
        control.apply_roots(s, quiet=True)
    with pytest.raises(SystemExit, match="port in use"):
        control.cmd_roots(type("A", (), {"action": "add", "folder": str(home / "src" / "api")})(), s)


# --- storage --------------------------------------------------------------------------


def test_storage_lists_what_could_be_deleted(s):
    s.audio.mkdir(parents=True)
    (s.data / "history.db").write_bytes(b"x" * 100)
    (s.audio / "a.mp3").write_bytes(b"x" * 50)
    (s.audio / "a.json").write_bytes(b"x" * 10)
    (s.home / "logs").mkdir()
    (s.home / "logs" / "kokoro.log").write_bytes(b"x" * 2048)
    blob = s.home / "models" / "hub" / "blobs" / "b"
    blob.parent.mkdir(parents=True)
    blob.write_bytes(b"x" * 1000)
    snap = s.home / "models" / "hub" / "snapshots"
    snap.mkdir()
    (snap / "w").symlink_to(blob)  # counted once, through the blob; the link is a few bytes
    rows = {name: (n, note) for name, n, note in control.storage(s)}
    assert rows["audio"][0] == 60 and rows["audio"][1].startswith("1 MP3 with timings, oldest ")
    assert rows["history db"][0] == 100
    assert rows["logs"] == (2048, "largest kokoro.log 2.0 KB; trimmed to 1 MB each, hourly")
    assert 1000 <= rows["required"][0] < 2000


def test_storage_on_an_empty_home(s):
    rows = {name: (n, note) for name, n, note in control.storage(s)}
    assert rows["audio"] == (0, "0 MP3s with timings; kept 7 days (threads 30)")
    assert rows["logs"] == (0, "")
