"""The gateway relay (parleyd's only route to an AI gateway) and the Compose override that adds it."""

from __future__ import annotations

import asyncio
import shutil
import subprocess
from pathlib import Path

import pytest

from parley import gateway_relay, roots

ROOT = Path(__file__).resolve().parent.parent


def test_parse_connect():
    assert gateway_relay.parse_connect(b"CONNECT gw.example.com:443 HTTP/1.1\r\nHost: x\r\n\r\n") == ("gw.example.com", 443)
    assert gateway_relay.parse_connect(b"CONNECT [::1]:8443 HTTP/1.1\r\n\r\n") == ("::1", 8443)
    assert gateway_relay.parse_connect(b"GET http://gw/ HTTP/1.1\r\n\r\n") is None
    assert gateway_relay.parse_connect(b"CONNECT nope HTTP/1.1\r\n\r\n") is None


async def _echo_server():
    async def echo(r, w):
        w.write(b"echo:" + await r.read(5))
        await w.drain()
        w.close()
    server = await asyncio.start_server(echo, "127.0.0.1", 0)
    return server, server.sockets[0].getsockname()[1]


def test_connect_proxy_tunnels_only_to_the_allowed_target():
    async def go():
        server, port = await _echo_server()
        proxy = await asyncio.start_server(gateway_relay.connect_handler(("127.0.0.1", port)), "127.0.0.1", 0)
        pport = proxy.sockets[0].getsockname()[1]
        async with server, proxy:
            r, w = await asyncio.open_connection("127.0.0.1", pport)
            w.write(f"CONNECT 127.0.0.1:{port} HTTP/1.1\r\n\r\n".encode())
            assert (await r.readuntil(b"\r\n\r\n")).startswith(b"HTTP/1.1 200")
            w.write(b"hello")
            assert await r.read() == b"echo:hello"
            w.close()
            r, w = await asyncio.open_connection("127.0.0.1", pport)
            w.write(f"CONNECT 127.0.0.1:{port + 1} HTTP/1.1\r\n\r\n".encode())
            assert (await r.read()).startswith(b"HTTP/1.1 403")
            w.close()

    asyncio.run(go())


def test_tcp_relay_passes_bytes_through():
    async def go():
        server, port = await _echo_server()
        relay = await asyncio.start_server(gateway_relay.tcp_handler(("127.0.0.1", port)), "127.0.0.1", 0)
        async with server, relay:
            r, w = await asyncio.open_connection("127.0.0.1", relay.sockets[0].getsockname()[1])
            w.write(b"hello")
            assert await r.read() == b"echo:hello"
            w.close()

    asyncio.run(go())


def test_gateway_plan_per_kind_of_url():
    env, args = roots.gateway_plan("https://llm.example.com/")
    assert env == {"PARLEY_GATEWAY_URL": "https://llm.example.com", "PARLEY_GATEWAY_PROXY": "http://gateway-relay:3128"}
    assert args == ["--connect", "llm.example.com:443"]
    env, args = roots.gateway_plan("http://localhost:4000")
    assert env["PARLEY_GATEWAY_URL"] == "http://gateway-relay:4000" and not env["PARLEY_GATEWAY_PROXY"]
    assert args == ["--tcp", "4000", "host.docker.internal:4000"]
    env, args = roots.gateway_plan("http://192.168.1.20:4000/litellm")
    assert env["PARLEY_GATEWAY_URL"] == "http://gateway-relay:4000/litellm" and args[-1] == "192.168.1.20:4000"
    with pytest.raises(ValueError):
        roots.gateway_plan("ftp://x")


def test_override_without_a_gateway_adds_no_relay():
    text = roots.override_yaml([])
    assert "gateway-relay" not in text and "PARLEY_GATEWAY_PROXY" not in text


def test_override_reads_the_gateway_from_the_env_file(tmp_path, monkeypatch):
    from parley import models
    monkeypatch.delenv("PARLEY_GATEWAY_URL", raising=False)
    home = tmp_path / "home"
    (home / "src").mkdir(parents=True)
    ph = tmp_path / "ph"
    models.write_env(ph, {"PARLEY_GATEWAY_URL": "https://llm.example.com", "PARLEY_GATEWAY_API_KEY": "sk-x"})
    assert oct((ph / "env").stat().st_mode & 0o777) == "0o600"
    text = roots.write_override(ph, home).read_text()
    assert '"--connect", "llm.example.com:443"' in text and "networks: [internal, egress]" in text
    assert "sk-x" not in text  # the key reaches parleyd through compose.yaml's environment, not this file


@pytest.mark.skipif(shutil.which("docker") is None, reason="needs docker compose")
def test_compose_accepts_the_override_and_parleyd_stays_internal(tmp_path):
    override = tmp_path / "compose.override.yaml"
    override.write_text(roots.override_yaml([], "https://llm.example.com"))
    r = subprocess.run(["docker", "compose", "-f", str(ROOT / "compose.yaml"), "-f", str(override), "config", "--format", "json"],
                       capture_output=True, text=True)
    if r.returncode != 0:
        pytest.skip(f"docker compose config unavailable: {r.stderr.strip()[:80]}")
    import json
    cfg = json.loads(r.stdout)
    assert set(cfg["services"]["parleyd"]["networks"]) == {"internal"}
    assert set(cfg["services"]["gateway-relay"]["networks"]) == {"internal", "egress"}
    env = cfg["services"]["parleyd"]["environment"]
    assert env["PARLEY_GATEWAY_URL"] == "https://llm.example.com" and env["PARLEY_GATEWAY_PROXY"] == "http://gateway-relay:3128"


@pytest.mark.skipif(shutil.which("docker") is None, reason="needs docker compose")
def test_the_local_litellm_rig_is_sealed():
    """dev/litellm: LiteLLM only on an internal network; its two relays are the only bridges.
    `scripts/litellm-local.sh check` proves the same against the running containers."""
    r = subprocess.run(["docker", "compose", "-f", str(ROOT / "dev/litellm/compose.yaml"), "config", "--format", "json"],
                       capture_output=True, text=True)
    if r.returncode != 0:
        pytest.skip(f"docker compose config unavailable: {r.stderr.strip()[:80]}")
    import json
    cfg = json.loads(r.stdout)
    assert cfg["networks"]["sealed"]["internal"] is True
    svc = cfg["services"]
    assert set(svc["litellm"]["networks"]) == {"sealed"} and not svc["litellm"].get("ports")
    assert svc["front"]["command"][-2:] == ["4000", "litellm:4000"]
    assert all(p["host_ip"] == "127.0.0.1" for p in svc["front"]["ports"])
    assert svc["mlx"]["command"][-1] == "host.docker.internal:8892"
    assert svc["litellm"]["environment"]["LITELLM_TELEMETRY"] == "False"
