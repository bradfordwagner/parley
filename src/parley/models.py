"""Hardware detection, model tiers, and the downloaded-model list (see "Choosing models").

Memory decides which models fit; memory bandwidth decides how fast they run, so
the tier is only a starting point and `parley bench` measures the rest.
"""

from __future__ import annotations

import json
import os
import platform
import shlex
import subprocess
from dataclasses import dataclass
from pathlib import Path

DEFAULT_SUMMARY = "mlx-community/Qwen3.5-4B-MLX-4bit"


@dataclass(frozen=True)
class Tier:
    min_gb: int
    summary: str
    thread: str  # "off" disables threads
    note: str = ""


# Lowest tier first; the highest tier whose min_gb fits is recommended.
TIERS = [
    Tier(0, "mlx-community/Qwen3.5-2B-4bit", "off", "threads off"),
    Tier(16, DEFAULT_SUMMARY, DEFAULT_SUMMARY, "one shared 4B server"),
    Tier(24, DEFAULT_SUMMARY, "mlx-community/Qwen3.5-9B-MLX-4bit"),
    Tier(64, DEFAULT_SUMMARY, "mlx-community/Qwen3.5-9B-MLX-8bit", "larger thread models are bench candidates"),
]

# Smaller and larger summary models worth comparing with `parley bench`.
SUMMARY_CANDIDATES = [
    "mlx-community/Qwen3.5-2B-4bit",
    DEFAULT_SUMMARY,
    "mlx-community/Qwen3.5-9B-MLX-4bit",
]


@dataclass(frozen=True)
class Machine:
    chip: str
    memory_gb: int


def _sysctl(name: str) -> str:
    try:
        return subprocess.run(["sysctl", "-n", name], capture_output=True, text=True, timeout=2).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return ""


def detect() -> Machine:
    if platform.system() == "Darwin":
        chip = _sysctl("machdep.cpu.brand_string") or platform.machine()
        mem = int(_sysctl("hw.memsize") or 0)
    else:
        chip = platform.processor() or platform.machine()
        mem = 0
        try:
            for line in Path("/proc/meminfo").read_text().splitlines():
                if line.startswith("MemTotal:"):
                    mem = int(line.split()[1]) * 1024
        except OSError:
            pass
    return Machine(chip=chip, memory_gb=round(mem / 2**30))


def recommend(memory_gb: int) -> Tier:
    return [t for t in TIERS if memory_gb >= t.min_gb][-1]


def models_dir(home: Path) -> Path:
    return home / "models"  # HF_HOME


def downloaded(home: Path) -> dict[str, int]:
    """{repo id: bytes on disk} for models in ~/.parley/models (Hugging Face cache layout)."""
    hub = models_dir(home) / "hub"
    out = {}
    for d in sorted(hub.glob("models--*--*")) if hub.is_dir() else []:
        repo = d.name[len("models--") :].replace("--", "/", 1)
        # Snapshot files are symlinks into the blob or xet stores; count each real file once.
        real = {f.resolve() for f in (d / "snapshots").rglob("*") if f.is_file()}
        out[repo] = sum(r.stat().st_size for r in real if r.exists())
    return out


def env_path(home: Path) -> Path:
    return home / "env"


CA_VARS = ("SSL_CERT_FILE", "REQUESTS_CA_BUNDLE", "CURL_CA_BUNDLE", "GIT_SSL_CAINFO", "PIP_CERT")


def ca_env(home: Path) -> dict[str, str]:
    """Variables that make downloads trust PARLEY_CA_CERT (a TLS-inspecting proxy's CA).

    The installer writes the two files (host/parley-ca); this mirrors its parley_ca_env.
    Empty when no CA is configured, so nothing changes then.
    """
    certs = home / "certs"
    bundle, ca = certs / "ca-bundle.pem", certs / "parley-ca.crt"
    if not (bundle.is_file() and ca.is_file()):
        return {}
    # hf_xet (Hugging Face's Xet transfer) trusts only the macOS keychain: use plain HTTPS.
    return {
        **dict.fromkeys(CA_VARS, str(bundle)),
        "HF_HUB_DISABLE_XET": "1",
        "PARLEY_CA_PEM": ca.read_text().rstrip("\n"),  # as the shell's $(cat) gives it: same build arg, no rebuild
    }


def read_env(home: Path) -> dict[str, str]:
    out = {}
    p = env_path(home)
    if p.exists():
        for line in p.read_text().splitlines():
            line = line.strip().removeprefix("export ").strip()
            if "=" in line and not line.startswith("#"):
                k, v = line.split("=", 1)
                try:
                    parts = shlex.split(v)  # values are shell-quoted by write_env
                except ValueError:
                    parts = [v.strip()]
                out[k.strip()] = parts[0] if parts else ""
    return out


def write_env(home: Path, updates: dict[str, str]) -> Path:
    """Merge PARLEY_* settings into ~/.parley/env (sourced by scripts/dev.sh and the launchd agents)."""
    env = read_env(home) | updates
    p = env_path(home)
    p.parent.mkdir(parents=True, exist_ok=True)
    lines = ["# parley settings, written by `parley models use`; edit freely"]
    # Shell-quoted: scripts/dev.sh sources this file.
    lines += [f"export {k}={shlex.quote(v)}" for k, v in sorted(env.items())]
    # May hold PARLEY_GATEWAY_API_KEY: owner-only before the key is written, not after.
    p.touch(mode=0o600, exist_ok=True)
    p.chmod(0o600)
    p.write_text("\n".join(lines) + "\n")
    return p


def in_use(home: Path) -> str:
    return os.environ.get("PARLEY_MODEL") or read_env(home).get("PARLEY_MODEL") or DEFAULT_SUMMARY


def window_cap(memory_gb: int) -> int:
    """How much context a thread may use on this Mac: the KV cache grows with it."""
    return 16_384 if memory_gb < 24 else 32_768


def model_context(home: Path, model: str) -> int | None:
    """max_position_embeddings from a downloaded model's config.json (a repo id or a local folder)."""
    local = Path(model).expanduser()
    if local.is_dir():
        configs = [local / "config.json"]
    else:
        d = models_dir(home) / "hub" / ("models--" + model.replace("/", "--"))
        configs = sorted((d / "snapshots").glob("*/config.json")) if d.is_dir() else []
    for c in configs:
        try:
            cfg = json.loads(c.read_text())
        except (OSError, ValueError):
            continue
        for section in (cfg, cfg.get("text_config") or {}):
            n = section.get("max_position_embeddings")
            if isinstance(n, int) and n > 0:
                return n
    return None


def thread_window(home: Path, model: str, memory_gb: int | None = None) -> int:
    """The window hint the TUI sends for a local thread model: the model's own limit, capped by memory."""
    cap = window_cap(detect().memory_gb if memory_gb is None else memory_gb)
    own = model_context(home, model) if model else None
    return min(cap, own) if own else cap
