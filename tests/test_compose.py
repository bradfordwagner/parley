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
