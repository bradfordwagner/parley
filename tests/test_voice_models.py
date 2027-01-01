"""The voice slot's registry, the pick file, and how host/parley-service reads it."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

import pytest

from parley import cli, control, voice_models

ROOT = Path(__file__).resolve().parent.parent


def test_pick_survives_and_an_unknown_name_means_kokoro(tmp_path):
    data = tmp_path / "data"
    assert voice_models.picked(data) == "kokoro"
    voice_models.pick(data, "qwen-0.6b")
    assert voice_models.picked(data) == "qwen-0.6b"
    voice_models.path(data).write_text("something-newer\n")
    assert voice_models.picked(data) == "kokoro"
    with pytest.raises(ValueError):
        voice_models.pick(data, "something-newer")


def install(home: Path, name: str) -> None:
    py = voice_models.python(home, name)
    py.parent.mkdir(parents=True, exist_ok=True)
    py.write_text("")
    for m in (voice_models.MODELS[name], voice_models.ALIGNER):
        voice_models.snapshot(home, m).mkdir(parents=True, exist_ok=True)


def test_half_a_download_is_not_installed(tmp_path):
    install(tmp_path, "qwen-0.6b")
    assert not voice_models.installed(tmp_path, "qwen-0.6b")  # the folder is there, the download never finished
    voice_models.mark_installed(tmp_path, "qwen-0.6b")
    assert voice_models.installed(tmp_path, "qwen-0.6b")
    assert not voice_models.installed(tmp_path, "qwen-1.7b") and not voice_models.installed(tmp_path, "kokoro")
    (tmp_path / "qwen" / "qwen-0.6b.ok").write_text("an older revision\n")
    assert not voice_models.installed(tmp_path, "qwen-0.6b")


@pytest.mark.parametrize("picked, want", [
    (None, "kokoro"), ("kokoro", "kokoro"), ("qwen-0.6b", "qwen-0.6b"), ("qwen-1.7b", "qwen-1.7b"), ("junk; rm", "kokoro"),
])
def test_parley_service_runs_the_picked_voice_and_only_that(tmp_path, picked, want):
    home = tmp_path / "home"
    log = tmp_path / "ran"
    for model in ("kokoro", "qwen-0.6b"):
        py = voice_models.python(home, model)
        py.parent.mkdir(parents=True)
        py.write_text(f'#!/bin/sh\necho "{model} $*" >>"{log}"\n')
        py.chmod(0o755)
    if picked:
        (home / "data").mkdir()
        (home / "data" / "voice-model").write_text(picked + "\n")
    env = {k: v for k, v in os.environ.items() if not k.startswith("PARLEY_")}
    r = subprocess.run(["bash", str(ROOT / "host" / "parley-service"), "voice"], capture_output=True, text=True,
                       env={**env, "PARLEY_HOME": str(home), "PARLEY_KOKORO_PORT": "18890"})
    assert r.returncode == 0, r.stderr
    ran = log.read_text().splitlines()
    assert len(ran) == 1 and "--port 18890" in ran[0]
    assert ("api.src.main:app" in ran[0]) if want == "kokoro" else (f"parley.qwen_server {want} " in ran[0])


def test_voice_command_lists_then_installs_before_it_switches(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("PARLEY_HOME", str(tmp_path))
    done = []
    monkeypatch.setattr(cli, "_install_voice", lambda name, s: done.append(("install", name)))
    monkeypatch.setattr(control, "switch_voice", lambda name, s: done.append(("switch", name)))
    cli.main(["voice"])
    out = capsys.readouterr().out
    assert "* kokoro" in out and "not installed (3.3 GB)" in out and done == []
    cli.main(["voice", "qwen-0.6b"])
    assert done == [("install", "qwen-0.6b"), ("switch", "qwen-0.6b")]


def test_a_failed_install_leaves_the_voice_alone(tmp_path, monkeypatch):
    monkeypatch.setenv("PARLEY_HOME", str(tmp_path))
    monkeypatch.setenv("PARLEY_REPO", str(ROOT))
    monkeypatch.setattr(cli.shutil, "which", lambda name: "/usr/bin/" + name)
    switched = []
    monkeypatch.setattr(control, "switch_voice", lambda name, s: switched.append(name))

    def fail(cmd, **kw):
        raise subprocess.CalledProcessError(1, cmd)

    monkeypatch.setattr(cli.subprocess, "run", fail)
    with pytest.raises(SystemExit, match="the voice is unchanged"):
        cli.main(["voice", "qwen-0.6b"])
    assert switched == [] and not voice_models.installed(tmp_path, "qwen-0.6b")


def test_a_half_installed_runtime_is_installed_again(tmp_path, monkeypatch):
    monkeypatch.setenv("PARLEY_HOME", str(tmp_path))
    monkeypatch.setenv("PARLEY_REPO", str(ROOT))
    monkeypatch.setattr(cli.shutil, "which", lambda name: "/usr/bin/" + name)
    monkeypatch.setattr(control, "switch_voice", lambda name, s: None)
    py = voice_models.python(tmp_path, "qwen-0.6b")
    py.parent.mkdir(parents=True)
    py.write_text("")  # the environment was made, its packages never were
    ran = []
    monkeypatch.setattr(cli.subprocess, "run", lambda cmd, **kw: ran.append(cmd))
    cli.main(["voice", "qwen-0.6b"])
    assert ran[0][1:] == ["qwen-install"] and len(ran) == 3


def test_only_one_switch_at_a_time(tmp_path, monkeypatch):
    monkeypatch.setenv("PARLEY_HOME", str(tmp_path))
    monkeypatch.setattr(voice_models, "installed", lambda home, name: True)
    done = []

    def switch(name, s):
        done.append(name)
        if len(done) == 1:
            with pytest.raises(SystemExit, match="still running"):
                cli.main(["voice", "kokoro"])

    monkeypatch.setattr(control, "switch_voice", switch)
    cli.main(["voice", "qwen-0.6b"])
    assert done == ["qwen-0.6b"]
    cli.main(["voice", "kokoro"])  # free again
    assert done == ["qwen-0.6b", "kokoro"]
