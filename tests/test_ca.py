"""A TLS-inspecting proxy's CA (PARLEY_CA_CERT): host/parley-ca and models.ca_env agree."""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

import pytest

from parley import control, models

ROOT = Path(__file__).resolve().parent.parent
PEM = "-----BEGIN CERTIFICATE-----\nTUlJQ3Rlc3Q=\n-----END CERTIFICATE-----"  # no trailing newline, on purpose


def sh(home: Path, script: str, **env: str) -> subprocess.CompletedProcess:
    """Run bash with host/parley-ca sourced; PARLEY_CA_CERT comes only from **env."""
    base = {k: v for k, v in os.environ.items() if k != "PARLEY_CA_CERT"}
    return subprocess.run(
        ["bash", "-c", f'. "{ROOT}/host/parley-ca"; {script}', "sh", str(home)],
        env={**base, **env}, capture_output=True, text=True,
    )


@pytest.fixture
def pem(tmp_path) -> Path:
    p = tmp_path / "proxy-ca.pem"
    p.write_text(PEM)
    return p


def test_no_ca_means_no_variables(tmp_path):
    assert models.ca_env(tmp_path) == {}
    r = sh(tmp_path, 'parley_ca_build "$1" && parley_ca_env "$1" && echo "[${SSL_CERT_FILE:-}${PARLEY_CA_PEM:-}]"')
    assert r.returncode == 0 and r.stdout.strip() == "[]"


def test_build_writes_bundle_with_system_roots_then_the_ca(tmp_path, pem):
    r = sh(tmp_path, 'parley_ca_build "$1" && parley_ca_env "$1" && env', PARLEY_CA_CERT=str(pem))
    assert r.returncode == 0, r.stderr
    bundle = tmp_path / "certs" / "ca-bundle.pem"
    text = bundle.read_text()
    assert text.count("BEGIN CERTIFICATE") > 1 and text.rstrip().endswith(PEM)
    assert "-----END CERTIFICATE----------BEGIN" not in text  # roots and CA kept on separate lines
    for var in models.CA_VARS:
        assert f"{var}={bundle}" in r.stdout
    assert "HF_HUB_DISABLE_XET=1" in r.stdout
    # Python sees the same files and the same variables as the shell.
    env = models.ca_env(tmp_path)
    assert env["SSL_CERT_FILE"] == str(bundle) and env["PARLEY_CA_PEM"] == PEM and env["HF_HUB_DISABLE_XET"] == "1"


def test_tilde_path_is_expanded(tmp_path, pem):
    home = tmp_path / "home"
    home.mkdir()
    shutil.copy(pem, home / "proxy-ca.pem")
    r = sh(tmp_path, 'parley_ca_build "$1"', PARLEY_CA_CERT="~/proxy-ca.pem", HOME=str(home))
    assert r.returncode == 0, r.stderr
    assert (tmp_path / "certs" / "parley-ca.crt").read_text() == PEM


@pytest.mark.parametrize("content", [None, "not a certificate\n"])
def test_bad_ca_fails_and_keeps_nothing_half_written(tmp_path, content):
    src = tmp_path / "ca.pem"
    if content is not None:
        src.write_text(content)
    r = sh(tmp_path, 'parley_ca_build "$1"', PARLEY_CA_CERT=str(src))
    assert r.returncode != 0 and "PARLEY_CA_CERT" in r.stderr
    assert not (tmp_path / "certs" / "parley-ca.crt").exists()
    assert not (tmp_path / "certs" / "parley-ca.crt.tmp").exists()


def test_unsetting_the_ca_removes_the_bundle(tmp_path, pem):
    assert sh(tmp_path, 'parley_ca_build "$1"', PARLEY_CA_CERT=str(pem)).returncode == 0
    assert sh(tmp_path, 'parley_ca_build "$1"').returncode == 0
    assert models.ca_env(tmp_path) == {}
    assert not (tmp_path / "certs" / "ca-bundle.pem").exists()


def test_env_survives_set_e_with_a_half_configured_folder(tmp_path):
    (tmp_path / "certs").mkdir()
    (tmp_path / "certs" / "ca-bundle.pem").write_text(PEM)  # parley-ca.crt missing
    r = sh(tmp_path, 'set -euo pipefail; parley_ca_env "$1"; echo "ok[${SSL_CERT_FILE:-}]"')
    assert r.returncode == 0 and r.stdout.strip() == "ok[]"


def test_compose_passes_the_ca_to_the_image_build(tmp_path, pem, monkeypatch):
    assert sh(tmp_path, 'parley_ca_build "$1"', PARLEY_CA_CERT=str(pem)).returncode == 0
    seen = []
    monkeypatch.setenv("PARLEY_HOME", str(tmp_path))
    monkeypatch.setattr(control.subprocess, "run", lambda cmd, **kw: seen.append(kw["env"]))
    control.compose("build")
    assert seen[-1]["PARLEY_CA_PEM"] == PEM and seen[-1]["SSL_CERT_FILE"].endswith("ca-bundle.pem")


@pytest.mark.parametrize("script", ["host/parley-service", "scripts/dev.sh"])
def test_multi_line_ca_pem_survives_loading_the_env_file(tmp_path, script):
    # parley_ca_env exports PARLEY_CA_PEM (several lines); dev.sh and parley-service, started
    # from a shell that has it, keep their caller's PARLEY_* while sourcing ~/.parley/env.
    (tmp_path / "env").write_text("export PARLEY_VOICE=from_file\n")
    env = {**os.environ, "PARLEY_HOME": str(tmp_path), "PARLEY_CA_PEM": PEM}
    r = subprocess.run(["bash", str(ROOT / script), "no-such-command"], env=env, capture_output=True, text=True)
    assert "unexpected EOF" not in r.stderr and "matching" not in r.stderr, r.stderr
    assert "parley-service" in (r.stdout + r.stderr) or "dev.sh" in (r.stdout + r.stderr)
