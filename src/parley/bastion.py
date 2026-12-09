"""Model downloads through an SSH bastion (PARLEY_BASTION), for networks that block Hugging Face.

Install time only: parley opens `ssh -D` to the bastion (a SOCKS proxy on 127.0.0.1), points
the Hugging Face client at it, and closes it when the command exits. The bastion needs no
software, only SSH with TCP forwarding allowed. TLS runs end to end from this Mac, through
the tunnel, so a TLS-inspecting proxy on the local network never sees these downloads.
Nothing at runtime uses the bastion: the model servers run with HF_HUB_OFFLINE=1.
"""

from __future__ import annotations

import atexit
import os
import shutil
import socket
import subprocess
import sys
import tempfile
from pathlib import Path

from . import models

SOCKSIO = "socksio==1.0.0"  # SOCKS support for the Hugging Face client (httpx2); pinned
_tunnel: dict[str, str] = {}


def destination(home: Path) -> str:
    """The configured bastion (an ssh destination or ~/.ssh/config alias), or ""."""
    dest = (os.environ.get("PARLEY_BASTION") or models.read_env(home).get("PARLEY_BASTION") or "").strip()
    if dest.startswith("-") or any(c.isspace() for c in dest):
        sys.exit(f"parley: PARLEY_BASTION must be an ssh destination like user@host (got {dest!r})")
    return dest


def proxy_env(home: Path, python: Path) -> dict[str, str]:
    """Environment for a download through the bastion; {} when none is configured.

    The tunnel opens once per process (ssh may ask for a password or a second factor)
    and closes at exit.
    """
    dest = destination(home)
    if not dest:
        return {}
    if not _tunnel:
        _ensure_socks(python, home)
        _tunnel.update(_open(dest))
    return dict(_tunnel)


def _ensure_socks(python: Path, home: Path) -> None:
    if subprocess.run([str(python), "-c", "import socksio"], capture_output=True).returncode == 0:
        return
    uv = shutil.which("uv")
    if not uv:
        sys.exit("parley: PARLEY_BASTION needs uv to add SOCKS support to the MLX environment")
    print(f"adding SOCKS support ({SOCKSIO}) to {python.parent.parent} ...")
    # Straight from PyPI, before the tunnel: behind a TLS-inspecting proxy uv needs its CA.
    env = {**os.environ, **models.ca_env(home)}
    subprocess.run([uv, "pip", "install", "-q", "--python", str(python), SOCKSIO], check=True, env=env)


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def _open(dest: str) -> dict[str, str]:
    port = _free_port()
    # One control socket per process, in a short private folder: a fixed path would let a
    # second parley delete a running tunnel's socket (leaving that ssh behind), and a long
    # PARLEY_HOME could pass the 104-byte limit on a Unix socket path.
    control = Path(tempfile.mkdtemp(prefix="parley-ssh-")) / "ctl"
    print(f"opening an SSH tunnel to {dest} for the download ...")
    # -f returns once authenticated and the SOCKS port is bound (ExitOnForwardFailure),
    # -M -S keep a control socket so the tunnel can be closed exactly.
    r = subprocess.run([
        "ssh", "-f", "-N", "-M", "-S", str(control), "-o", "ControlPersist=no",
        "-o", "ExitOnForwardFailure=yes", "-o", "ServerAliveInterval=30",
        "-D", f"127.0.0.1:{port}", "--", dest,
    ])
    if r.returncode != 0:
        shutil.rmtree(control.parent, ignore_errors=True)
        sys.exit(f"parley: could not open an SSH tunnel to {dest} (PARLEY_BASTION); check: ssh {dest} true")
    atexit.register(_close, dest, control)
    url = f"socks5h://127.0.0.1:{port}"  # socks5h: the bastion resolves names too
    env = {}
    for name in ("HTTPS_PROXY", "HTTP_PROXY", "ALL_PROXY"):
        env[name] = env[name.lower()] = url  # lowercase wins in some clients: set both
    env["NO_PROXY"] = env["no_proxy"] = "localhost,127.0.0.1"
    # hf_xet (Rust) would not use the SOCKS proxy: fetch over plain HTTPS through the tunnel.
    env["HF_HUB_DISABLE_XET"] = "1"
    return env


def _close(dest: str, control: Path) -> None:
    subprocess.run(["ssh", "-S", str(control), "-O", "exit", "--", dest], capture_output=True)
    shutil.rmtree(control.parent, ignore_errors=True)
    _tunnel.clear()
