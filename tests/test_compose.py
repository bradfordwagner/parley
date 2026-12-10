"""compose.yaml resolves paths from PARLEY_HOME (skipped where docker compose isn't available)."""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
pytestmark = pytest.mark.skipif(shutil.which("docker") is None, reason="needs docker compose")


def config(env: dict) -> str:
    r = subprocess.run(
        ["docker", "compose", "-f", str(ROOT / "compose.yaml"), "config"],
        env={**os.environ, **env}, capture_output=True, text=True,
    )
    if r.returncode != 0:
        pytest.skip(f"docker compose config unavailable: {r.stderr.strip()[:80]}")
    return r.stdout


# HOME stays real: the docker CLI finds its context (e.g. Colima's socket) under it.
HOME = os.environ["HOME"]


def test_default_home():
    out = config({"PARLEY_HOME": ""})
    assert f"{HOME}/.parley/data" in out


def test_custom_parley_home():
    out = config({"PARLEY_HOME": "/Volumes/x/parley"})
    assert "/Volumes/x/parley/data" in out and f"{HOME}/.parley/data" not in out


def test_forwarder_is_the_only_published_port():
    out = config({})
    assert out.count("published:") == 1 and "host_ip: 127.0.0.1" in out


def test_thread_port_is_forwarded_and_url_goes_through_the_forwarder():
    out = config({})
    assert "PARLEY_THREAD_URL: http://forwarder:8892" in out
    assert "TCP-LISTEN:8892" in out and "TCP:host.docker.internal:8892" in out
    assert f"PARLEY_HOST_HOME: {HOME}" in out


def test_override_adds_read_only_mounts(tmp_path):
    from parley import roots
    folder = Path(HOME)  # any real folder works for `config`; validation is tested elsewhere
    override = tmp_path / "compose.override.yaml"
    override.write_text(roots.override_yaml([folder / "x$y"]))
    r = subprocess.run(
        ["docker", "compose", "-f", str(ROOT / "compose.yaml"), "-f", str(override), "config"],
        capture_output=True, text=True,
    )
    if r.returncode != 0:
        pytest.skip(f"docker compose config unavailable: {r.stderr.strip()[:80]}")
    # `config` prints `$` re-escaped as `$$`; unescaped, Compose would have cut the path at `$y`.
    assert f"source: {HOME}/x$$y" in r.stdout and "read_only: true" in r.stdout


def test_proxy_ca_is_a_build_arg():
    pem = "-----BEGIN CERTIFICATE-----\nTUlJQ3Rlc3Q=\n-----END CERTIFICATE-----"
    assert "PARLEY_CA_PEM: TUlJ" not in config({})
    out = config({"PARLEY_CA_PEM": pem})
    assert "PARLEY_CA_PEM:" in out and "TUlJQ3Rlc3Q=" in out


def test_logs_folder_is_mounted_for_parleyd_log():
    out = config({"PARLEY_HOME": ""})
    assert f"source: {HOME}/.parley/logs" in out and f"target: {HOME}/.parley/logs" in out
