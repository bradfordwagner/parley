"""Folders thread tools may read: ~/.parley/roots, one absolute path per line.

The list grows only when you grant a permission request in the TUI or run
`parley roots add`. Every folder is checked here, the same way, wherever it is
written or read: parleyd refuses to start if a line fails, so a hand-edited file
can't widen what threads see. Each granted folder is bind-mounted read-only into
parleyd through ~/.parley/compose.override.yaml (generated here), at the same
absolute path as on the host. The container can't see ~/.parley/roots itself
(only ~/.parley/data is mounted), so the override also hands it the list in
PARLEY_GRANTED_ROOTS; `granted()` reads that, or the file when run natively. The mount is the hard boundary; `inside()` is the
second one, applied to every tool path after symlinks are resolved.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

# Never granted, nor anything inside them (relative to $HOME).
SENSITIVE = (".ssh", ".gnupg", ".aws", ".config", ".parley", ".claude", "Library")


class RootError(ValueError):
    """A folder that may not be granted; the message says why, in plain words."""


def host_home() -> Path:
    """The host's $HOME. Inside the container HOME is not the host's, so Compose passes it."""
    return Path(os.environ.get("PARLEY_HOST_HOME") or Path.home()).resolve()


def _within(child: Path, parent: Path) -> bool:
    """`child` is `parent` or inside it, ignoring case: macOS folders are case-insensitive,
    so ~/LIBRARY is ~/Library and realpath does not fix the case."""
    c, p = str(child).casefold(), str(parent).casefold().rstrip("/")
    return c == p or c.startswith(p + "/")


def validate(folder: str | Path, home: Path | None = None, must_exist: bool = True) -> Path:
    """The folder's real path if it may be granted, else RootError.

    `must_exist=False` is for parleyd in Compose deciding what to *ask* for: a folder that
    isn't granted isn't mounted there, so it can't be seen. Granting (on the host) always
    checks that it exists."""
    home = (home or host_home()).resolve()
    raw = str(folder)
    if not raw.strip():
        raise RootError("empty folder name")
    if "\n" in raw or "\r" in raw:
        raise RootError("folder names may not contain line breaks")
    path = Path(raw).expanduser()
    if not path.is_absolute():
        raise RootError(f"{raw} is not an absolute path")
    real = Path(os.path.realpath(path))
    if must_exist and not real.is_dir():
        raise RootError(f"{raw} does not exist or is not a folder")
    if str(real).casefold() == str(home).casefold() or not _within(real, home):
        raise RootError(f"{raw} is not inside your home folder ({home})")
    for name in SENSITIVE:
        if _within(real, home / name):
            raise RootError(f"{raw} is inside ~/{name}, which threads may never read")
    return real


def path(home: Path) -> Path:
    """The roots file under PARLEY_HOME."""
    return home / "roots"


def read(parley_home: Path) -> list[str]:
    """The lines as written (blank lines and # comments skipped), unchecked."""
    try:
        text = path(parley_home).read_text()
    except FileNotFoundError:
        return []
    return [ln.strip() for ln in text.splitlines() if ln.strip() and not ln.strip().startswith("#")]


def load(parley_home: Path, home: Path | None = None) -> list[Path]:
    """Every granted folder, checked. Raises RootError naming the first bad line."""
    out: list[Path] = []
    for line in read(parley_home):
        try:
            real = validate(line, home)
        except RootError as exc:
            raise RootError(f"{path(parley_home)}: {exc}") from None
        if real not in out:
            out.append(real)
    return out


def granted(parley_home: Path, home: Path | None = None) -> list[Path]:
    """The granted folders as parleyd sees them: PARLEY_GRANTED_ROOTS (in Compose) or the file."""
    raw = os.environ.get("PARLEY_GRANTED_ROOTS")
    if raw is None:
        return load(parley_home, home)
    try:
        lines = json.loads(raw)
        if not isinstance(lines, list) or not all(isinstance(x, str) for x in lines):
            raise ValueError
    except ValueError:
        raise RootError("PARLEY_GRANTED_ROOTS is not a JSON list of folders") from None
    out: list[Path] = []
    for line in lines:
        real = validate(line, home)
        if real not in out:
            out.append(real)
    return out


def _write(parley_home: Path, folders: list[Path]) -> None:
    p = path(parley_home)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".tmp")
    tmp.write_text(
        "# Folders parley threads may read (read-only). Managed by `parley roots` and the TUI.\n"
        + "".join(f"{f}\n" for f in folders)
    )
    tmp.replace(p)


def add(parley_home: Path, folder: str | Path, home: Path | None = None) -> tuple[Path, bool]:
    """Grant a folder. Returns (its real path, whether the list changed)."""
    real = validate(folder, home)
    current = load(parley_home, home)
    if real in current:
        return real, False
    _write(parley_home, current + [real])
    return real, True


def remove(parley_home: Path, folder: str | Path) -> bool:
    """Revoke a folder (by the path as granted, or one that resolves to it). True if removed."""
    raw = Path(str(folder)).expanduser()
    targets = {str(raw), os.path.realpath(raw)}
    kept = [Path(ln) for ln in read(parley_home) if ln not in targets and os.path.realpath(ln) not in targets]
    if len(kept) == len(read(parley_home)):
        return False
    _write(parley_home, kept)
    return True


def inside(candidate: str | Path, folders: list[Path]) -> Path | None:
    """The real path of `candidate` if it lands inside a granted folder (symlinks followed), else None."""
    real = Path(os.path.realpath(Path(str(candidate)).expanduser()))
    for root in folders:
        root = Path(os.path.realpath(root))  # compare real paths on both sides (/var vs /private/var)
        if real == root or root in real.parents:
            return real
    return None


def repo_root(folder: str | Path) -> Path | None:
    """The git work tree containing `folder` (nearest parent with .git), without running git."""
    p = Path(os.path.realpath(Path(str(folder)).expanduser()))
    for candidate in (p, *p.parents):
        if (candidate / ".git").exists():
            return candidate
    return None


def _compose_str(value: str) -> str:
    # JSON strings are valid YAML; `$` is doubled so Compose doesn't interpolate it.
    return json.dumps(value.replace("$", "$$"))


RELAY = "gateway-relay"
_ON_THE_MAC = {"localhost", "127.0.0.1", "::1", "host.docker.internal"}


def gateway_plan(url: str) -> tuple[dict[str, str], list[str]]:
    """How parleyd in Compose reaches an AI gateway: (its env, the relay's arguments).

    https: parleyd keeps the real URL and tunnels through the relay's CONNECT proxy, so TLS and
    the certificate check run end to end against the real hostname (a gateway on the Mac is
    dialled through host.docker.internal). http: parleyd talks to the relay, which passes the
    port through to the gateway; PARLEY_GATEWAY_HOST keeps the real host for the TUI."""
    from urllib.parse import urlsplit, urlunsplit
    u = urlsplit(url)
    if u.scheme not in ("http", "https") or not u.hostname:
        raise ValueError(f"PARLEY_GATEWAY_URL must be an http(s) URL, got {url!r}")
    host = u.hostname
    port = u.port or (443 if u.scheme == "https" else 80)
    on_mac = host in _ON_THE_MAC
    target = "host.docker.internal" if on_mac else host
    if u.scheme == "https":
        args = ["--connect", f"{host}:{port}"]
        if on_mac:
            args += ["--dial", f"{target}:{port}"]
        return {"PARLEY_GATEWAY_URL": url.rstrip("/"), "PARLEY_GATEWAY_PROXY": f"http://{RELAY}:3128"}, args
    inside = urlunsplit((u.scheme, f"{RELAY}:{port}", u.path, "", "")).rstrip("/")
    return ({"PARLEY_GATEWAY_URL": inside, "PARLEY_GATEWAY_PROXY": "", "PARLEY_GATEWAY_HOST": host},
            ["--tcp", str(port), f"{target}:{port}"])


def override_yaml(folders: list[Path], gateway_url: str = "") -> str:
    """Compose override: one read-only bind per granted folder, at the same path; and, when an
    AI gateway is configured, the relay that is parleyd's only route to it."""
    listed = _compose_str(json.dumps([str(f) for f in folders]))
    lines = [
        "# Generated by parley from ~/.parley/roots and PARLEY_GATEWAY_URL. Do not edit; use `parley roots`.",
        "services:",
        "  parleyd:",
        "    environment:",
        f"      PARLEY_GRANTED_ROOTS: {listed}",
    ]
    relay_args: list[str] = []
    if gateway_url:
        env, relay_args = gateway_plan(gateway_url)
        lines += [f"      {k}: {_compose_str(v)}" for k, v in env.items()]
    if not folders:
        lines.append("    volumes: []")
    else:
        lines.append("    volumes:")
        for f in folders:
            s = _compose_str(str(f))
            lines.append(f"      - {{type: bind, source: {s}, target: {s}, read_only: true}}")
    if relay_args:
        cmd = ", ".join(_compose_str(a) for a in ["/app/.venv/bin/python", "-m", "parley.gateway_relay", *relay_args])
        lines += [
            f"  {RELAY}:",
            "    # Opt-in: threads on an AI gateway. Reaches only the gateway's host and port.",
            "    image: parley/parleyd:local",
            "    pull_policy: never",
            "    restart: unless-stopped",
            "    networks: [internal, egress]",
            "    extra_hosts:",
            '      - "host.docker.internal:host-gateway"',
            f"    command: [{cmd}]",
        ]
    return "\n".join(lines) + "\n"


def _gateway_url(parley_home: Path) -> str:
    """PARLEY_GATEWAY_URL from the environment, else ~/.parley/env (the TUI may not have it loaded)."""
    if os.environ.get("PARLEY_GATEWAY_URL"):
        return os.environ["PARLEY_GATEWAY_URL"].strip()
    from . import models
    return models.read_env(parley_home).get("PARLEY_GATEWAY_URL", "").strip()


def override_path(parley_home: Path) -> Path:
    return parley_home / "compose.override.yaml"


def write_override(parley_home: Path, home: Path | None = None) -> Path:
    """Regenerate compose.override.yaml from the roots file. Returns its path."""
    p = override_path(parley_home)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".tmp")
    tmp.write_text(override_yaml(load(parley_home, home), _gateway_url(parley_home)))
    tmp.replace(p)
    return p
