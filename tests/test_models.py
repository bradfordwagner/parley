"""models.py and the parley CLI pieces that don't need the real model."""

from __future__ import annotations

import subprocess

import pytest

from parley import cli, models


def test_env_round_trip_with_awkward_values(tmp_path):
    models.write_env(tmp_path, {"PARLEY_MODEL": "/Users/me/my models/q 4b", "PARLEY_X": "a'b\"c$d"})
    assert models.read_env(tmp_path) == {"PARLEY_MODEL": "/Users/me/my models/q 4b", "PARLEY_X": "a'b\"c$d"}
    # and the shell sees the same values when it sources the file
    out = subprocess.run(
        ["bash", "-c", f'. "{tmp_path}/env"; printf "%s|%s" "$PARLEY_MODEL" "$PARLEY_X"'],
        capture_output=True, text=True, check=True,
    ).stdout
    assert out == "/Users/me/my models/q 4b|a'b\"c$d"


def test_write_env_merges(tmp_path):
    models.write_env(tmp_path, {"PARLEY_MODEL": "a/b"})
    models.write_env(tmp_path, {"PARLEY_THREAD_MODEL": "off"})
    assert models.read_env(tmp_path) == {"PARLEY_MODEL": "a/b", "PARLEY_THREAD_MODEL": "off"}


@pytest.mark.parametrize("gb, summary", [(8, "mlx-community/Qwen3.5-2B-4bit"), (16, models.DEFAULT_SUMMARY), (64, models.DEFAULT_SUMMARY)])
def test_recommend(gb, summary):
    assert models.recommend(gb).summary == summary


def test_recommend_thread_tiers():
    assert models.recommend(8).thread == "off"
    assert models.recommend(32).thread == "mlx-community/Qwen3.5-9B-MLX-4bit"


def test_downloaded_counts_symlinked_snapshot_once(tmp_path):
    d = tmp_path / "models/hub/models--org--name"
    (d / "blobs").mkdir(parents=True)
    (d / "blobs/abc").write_bytes(b"x" * 1000)
    snap = d / "snapshots/rev"
    snap.mkdir(parents=True)
    (snap / "model.safetensors").symlink_to(d / "blobs/abc")
    (snap / "copy.safetensors").symlink_to(d / "blobs/abc")
    assert models.downloaded(tmp_path) == {"org/name": 1000}


def test_models_use_saves_absolute_local_path(tmp_path, monkeypatch):
    local = tmp_path / "mymodel"
    local.mkdir()
    monkeypatch.setenv("PARLEY_HOME", str(tmp_path / "home"))
    monkeypatch.chdir(tmp_path)
    (tmp_path / "home/mlx/bin").mkdir(parents=True)
    (tmp_path / "home/mlx/bin/python").write_text("")  # local folders need no download
    cli.main(["models", "use", "--summary", "./mymodel"])
    assert models.read_env(tmp_path / "home")["PARLEY_MODEL"] == str(local.resolve())


@pytest.mark.parametrize("name", ["gpt-4o", "https://api.example.com/v1", "org/name/extra"])
def test_models_use_rejects_non_local_names(tmp_path, monkeypatch, name):
    monkeypatch.setenv("PARLEY_HOME", str(tmp_path))
    with pytest.raises(SystemExit):
        cli.main(["models", "use", "--summary", name])


def test_bench_without_samples_exits_cleanly(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("PARLEY_HOME", str(tmp_path))
    (tmp_path / "mlx/bin").mkdir(parents=True)
    (tmp_path / "mlx/bin/mlx_lm.server").write_text("")
    monkeypatch.setattr(cli, "SAMPLES", tmp_path / "nowhere")
    with pytest.raises(SystemExit) as exc:
        cli.main(["bench", str(tmp_path)])  # a local folder counts as downloaded
    assert "sample" in str(exc.value).lower()


def test_thread_window_from_config_capped_by_memory(tmp_path):
    from parley import models

    snap = tmp_path / "models" / "hub" / "models--org--m" / "snapshots" / "abc"
    snap.mkdir(parents=True)
    (snap / "config.json").write_text('{"text_config": {"max_position_embeddings": 262144}}')
    assert models.model_context(tmp_path, "org/m") == 262144
    assert models.thread_window(tmp_path, "org/m", memory_gb=64) == 32_768
    assert models.thread_window(tmp_path, "org/m", memory_gb=16) == 16_384
    small = tmp_path / "local"
    small.mkdir()
    (small / "config.json").write_text('{"max_position_embeddings": 8192}')
    assert models.thread_window(tmp_path, str(small), memory_gb=64) == 8192
    assert models.thread_window(tmp_path, "org/missing", memory_gb=64) == 32_768
