"""parley start/stop/status/mute logic with launchctl, Docker and HTTP mocked (runs anywhere)."""

from __future__ import annotations

import plistlib
import subprocess
from argparse import Namespace
from pathlib import Path

import pytest

from parley import control, voice_models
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
        (control.LAUNCH_AGENTS / f"{control._label(n)}.plist").write_bytes(plist(s.home, n))


def plist(home, service):
    return plistlib.dumps({"ProgramArguments": [f"{home}/bin/parley-service", service],
                           "EnvironmentVariables": {"PARLEY_HOME": str(home)}})


def test_start_order_and_stop_reverse(s, monkeypatch):
    install(s, "voice", "mlx-summary", "player")
    f = Fake(monkeypatch)
    control.start(list(control.COMPONENTS), s)
    assert f.calls == [("start", "voice"), ("start", "mlx-summary"), ("compose", "up"), ("start", "player")]
    f.calls.clear()
    control.stop(list(control.COMPONENTS), s)
    assert f.calls == [("stop", "player"), ("compose", "stop"), ("stop", "mlx-summary"), ("stop", "voice")]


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
    install(s, "voice")
    f = Fake(monkeypatch, healthy={"voice"})
    control.start(["voice"], s)
    assert ("start", "voice") not in f.calls
    assert "outside launchd" in capsys.readouterr().out


def test_start_skips_pieces_not_installed(s, monkeypatch, capsys):
    f = Fake(monkeypatch)
    control.start(["voice"], s)
    assert f.calls == [] and "not installed" in capsys.readouterr().out


def test_status_exit_code(s, monkeypatch):
    install(s, "voice", "mlx-summary", "player")
    f = Fake(monkeypatch)
    with pytest.raises(SystemExit) as e:
        control.cmd_status(None, s)
    assert e.value.code == 1  # nothing running
    control.start(list(control.COMPONENTS), s)
    f.healthy |= {"voice", "mlx-summary"}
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
    install(s, "voice", "mlx-summary", "mlx-thread", "player")
    f = Fake(monkeypatch)
    control.start(list(control.COMPONENTS), s)
    assert f.calls == [("start", "voice"), ("start", "mlx-summary"), ("start", "mlx-thread"),
                       ("compose", "up"), ("start", "player")]


def test_thread_server_skipped_and_healthy_when_off(s, monkeypatch, capsys):
    monkeypatch.setenv("PARLEY_THREAD_MODEL", "off")
    install(s, "voice", "mlx-summary", "mlx-thread", "player")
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


# --- the voice slot ------------------------------------------------------------------------


class Slot(Fake):
    """The voice agent alone: what answers on its port follows the pick, unless `broken`."""

    def __init__(self, monkeypatch, s, broken=()):
        real = control.healthy
        super().__init__(monkeypatch)
        self.s, self.broken, self.running = s, set(broken), ""
        monkeypatch.setattr(control, "healthy", lambda n, s: real(n, s) if n == "voice" else n in self.healthy)
        monkeypatch.setattr(control, "voice_running", lambda s: self.running)
        monkeypatch.setattr(control, "_wait_healthy", lambda names, s, timeout=90: [n for n in names if not control.healthy(n, s)])

    def agent_start(self, n):
        assert not self.running, "a second voice server beside the first"
        super().agent_start(n)
        model = voice_models.picked(self.s.data)
        self.running = "" if model in self.broken else model

    def agent_stop(self, n):
        super().agent_stop(n)
        self.running = ""


def test_switching_stops_one_voice_server_before_it_starts_the_other(s, monkeypatch, capsys):
    install(s, "voice")
    f = Slot(monkeypatch, s)
    f.agent_start("voice")
    f.calls.clear()
    control.switch_voice("qwen-0.6b", s)
    assert f.calls == [("stop", "voice"), ("start", "voice")] and f.running == "qwen-0.6b"
    control.switch_voice("qwen-0.6b", s)  # again: nothing to do
    assert len(f.calls) == 2 and "already running" in capsys.readouterr().out
    control.switch_voice("kokoro", s)
    assert f.running == "kokoro" and len(f.calls) == 4


def test_a_voice_that_does_not_start_puts_the_old_one_back(s, monkeypatch):
    install(s, "voice")
    f = Slot(monkeypatch, s, broken={"qwen-1.7b"})
    f.agent_start("voice")
    with pytest.raises(SystemExit, match="didn't start.*back on Kokoro$"):
        control.switch_voice("qwen-1.7b", s)
    assert f.running == "kokoro" and voice_models.picked(s.data) == "kokoro"


def test_a_voice_server_that_will_not_stop_is_never_doubled(s, monkeypatch):
    install(s, "voice")
    f = Slot(monkeypatch, s)
    f.agent_start("voice")
    monkeypatch.setattr(control, "agent_stop", lambda n: None)
    f.calls.clear()
    with pytest.raises(SystemExit, match="didn't stop"):
        control.switch_voice("qwen-0.6b", s)
    assert f.calls == [] and voice_models.picked(s.data) == "kokoro"


def test_switching_needs_the_updated_service_first(s, monkeypatch):
    install(s, "voice")
    (control.LAUNCH_AGENTS / "com.parley.kokoro.plist").write_bytes(plist(s.home, "kokoro"))  # before Qwen
    f = Slot(monkeypatch, s)
    f.agent_start("voice")
    f.calls.clear()
    with pytest.raises(SystemExit, match="install-host.sh"):
        control.switch_voice("qwen-0.6b", s)
    assert f.calls == [] and f.running == "kokoro" and voice_models.picked(s.data) == "kokoro"


def test_switching_a_stopped_parley_only_keeps_the_choice(s, monkeypatch, capsys):
    install(s, "voice")
    f = Slot(monkeypatch, s)
    control.switch_voice("qwen-0.6b", s)
    assert f.calls == [] and voice_models.picked(s.data) == "qwen-0.6b"
    assert "parley start" in capsys.readouterr().out


def test_a_stopped_parley_from_before_qwen_keeps_its_pick(s, monkeypatch):
    install(s, "voice")
    (control.LAUNCH_AGENTS / "com.parley.kokoro.plist").write_bytes(plist(s.home, "kokoro"))
    f = Slot(monkeypatch, s)
    with pytest.raises(SystemExit, match="install-host.sh"):  # else the next `parley start` never gets healthy
        control.switch_voice("qwen-0.6b", s)
    assert f.calls == [] and voice_models.picked(s.data) == "kokoro"


def test_a_trial_copy_never_touches_the_installed_parleys_voice(s, monkeypatch, tmp_path, capsys):
    install(s, "voice")
    f = Slot(monkeypatch, s)
    f.agent_start("voice")
    f.calls.clear()
    trial = Settings(home=tmp_path / "trial", port=7877, ttl=90, notify_ttl=600)
    monkeypatch.setattr(control, "voice_running", lambda s: "")
    control.switch_voice("qwen-0.6b", trial)
    assert f.calls == [] and voice_models.picked(s.data) == "kokoro"
    assert voice_models.picked(trial.data) == "qwen-0.6b"
    out = capsys.readouterr().out
    assert f"belongs to the parley in {s.home}" in out and "parley start" not in out  # which would skip it
    assert "PARLEY_KOKORO_PORT" in out  # dev.sh would use the server already on the port
    monkeypatch.setattr(control, "voice_running", lambda s: "qwen-0.6b")
    control.switch_voice("qwen-0.6b", trial)
    assert capsys.readouterr().out.endswith("In use\n")


def test_a_trial_copy_never_stops_or_starts_the_installed_parleys_agents(s, monkeypatch, tmp_path, capsys):
    install(s, "voice", "mlx-summary", "player")
    f = Fake(monkeypatch, docker=False)
    waited = []
    monkeypatch.setattr(control, "_wait_healthy", lambda names, s, timeout=90: waited.extend(names) or [])
    trial = Settings(home=tmp_path / "trial", port=7877, ttl=90, notify_ttl=600)
    agents = ["voice", "mlx-summary", "player"]
    for loaded in (set(agents), set()):
        f.loaded = set(loaded)
        for name in agents:
            control.stop([name], trial)
            control.start([name], trial)
            control.cmd_restart(Namespace(piece=name), trial)
        assert f.calls == [] and waited == [] and f.loaded == loaded
    assert f"skip voice: it belongs to the parley in {s.home}" in capsys.readouterr().out

    f.loaded = set(agents)
    state = {r.name: (r.runs_as, r.running) for r in control.rows(trial)}
    assert [state[n] for n in agents] == [("not installed", False)] * 3  # not the installed one's pid
    monkeypatch.setattr(control, "voice_running", lambda s: "qwen-0.6b")
    f.healthy = {"mlx-summary"}  # the same ports as the installed one's
    detail = {r.name: r.detail for r in control.rows(trial)}
    assert "but qwen-0.6b is running)" in detail["voice"]  # no restart offered: it would be skipped
    assert str(s.home) in detail["mlx-summary"]

    (control.LAUNCH_AGENTS / "com.parley.kokoro.plist").rename(tmp_path / "away")  # no agent at all: a dev run
    detail = {r.name: r.detail for r in control.rows(s)}
    assert "but qwen-0.6b is running)" in detail["voice"]
    (tmp_path / "away").rename(control.LAUNCH_AGENTS / "com.parley.kokoro.plist")
    detail = {r.name: r.detail for r in control.rows(s)}
    assert "but qwen-0.6b is running: parley restart voice)" in detail["voice"]

    control.stop(["voice"], s)  # the parley it belongs to still can
    assert f.calls == [("stop", "voice")]


def test_an_agent_that_does_not_name_its_home_can_still_be_stopped(s, monkeypatch):
    f = Fake(monkeypatch)
    for content in (None, b"not a plist", plistlib.dumps(["no", "dict"]), plistlib.dumps({"EnvironmentVariables": "x"})):
        if content is not None:
            (control.LAUNCH_AGENTS / "com.parley.kokoro.plist").write_bytes(content)
        f.calls, f.loaded = [], {"voice"}
        control.stop(["voice"], s)
        assert f.calls == [("stop", "voice")]

        f.calls, f.loaded = [], {"voice"}  # nor does a switch take it for a stopped parley
        with pytest.raises(SystemExit, match="install-host.sh"):
            control.switch_voice("qwen-0.6b", s)
        assert f.calls == [] and voice_models.picked(s.data) == "kokoro"


def test_a_home_reached_through_a_symlink_is_the_same_parley(s, monkeypatch, tmp_path):
    s.home.mkdir()
    (tmp_path / "link").symlink_to(s.home)
    install(s, "voice")
    f = Fake(monkeypatch)
    control.start(["voice"], Settings(home=tmp_path / "link", port=7777, ttl=90, notify_ttl=600))
    assert f.calls == [("start", "voice")]


def test_a_home_spelled_another_way_is_the_same_parley(s, monkeypatch, tmp_path):
    """macOS ignores case in file names: two spellings, one folder."""
    s.home.mkdir()
    install(s, "voice")
    other = tmp_path / "other"  # not "HOME": on a Mac that is the same folder already
    other.mkdir()
    trial = Settings(home=other, port=7777, ttl=90, notify_ttl=600)
    assert control.other_home("voice", trial) == s.home.resolve()
    monkeypatch.setattr(Path, "samefile", lambda a, b: True)
    assert control.other_home("voice", trial) is None


def test_the_shipped_agent_is_recognised(s):
    shipped = (Path(__file__).resolve().parent.parent / "host" / "com.parley.kokoro.plist").read_text()
    (control.LAUNCH_AGENTS / "com.parley.kokoro.plist").write_text(
        shipped.replace("@PARLEY_HOME@", str(s.home)).replace("@HOME@", "/h").replace("@PATH@", "/bin"))
    assert control._agent_home("voice") == s.home.resolve() and control._voice_agent_current()


@pytest.mark.parametrize("status, body, want", [
    (200, {"status": "healthy"}, "kokoro"),  # Kokoro-FastAPI doesn't name a model
    (200, {"status": "healthy", "voice_model": "qwen-0.6b"}, "qwen-0.6b"),
    (503, {"status": "loading", "voice_model": "qwen-0.6b"}, ""),
])
def test_voice_health_is_about_the_picked_model(s, monkeypatch, status, body, want):
    import httpx

    monkeypatch.setattr(control, "_get", lambda url, timeout=1.0: httpx.Response(status, json=body))
    assert control.voice_running(s) == want
    for model in voice_models.MODELS:
        voice_models.pick(s.data, model)
        assert control.healthy("voice", s) is (model == want)


def test_kokoro_still_names_the_voice_piece(s):
    assert control._pieces("kokoro") == ["voice"]
    assert control._label("voice") == "com.parley.kokoro"  # one agent, whatever it runs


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
