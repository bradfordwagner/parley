"""Settings from PARLEY_* environment variables (full table in docs/design.md)."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


def _float(name: str, default: float) -> float:
    raw = os.environ.get(name, "").strip()
    return float(raw) if raw else default


def _in_container() -> bool:
    return Path("/.dockerenv").exists()


def _int(name: str, default: int) -> int:
    raw = os.environ.get(name, "").strip()
    return int(raw) if raw else default


@dataclass(frozen=True)
class Settings:
    home: Path
    port: int
    ttl: int
    notify_ttl: int
    max_backlog: int = 4
    tts_url: str = ""
    voice: str = "af_heart"
    voice_speed: float = 1.0
    lead_in: float = 0.35
    summary_url: str = ""
    model: str = "mlx-community/Qwen3.5-4B-MLX-4bit"
    summary_timeout: float = 4.0
    history_days: float = 7.0
    thread_url: str = ""
    thread_model: str = ""  # "off" disables threads; empty means not chosen yet
    thread_days: float = 30.0
    # Optional AI gateway (an OpenAI-compatible proxy such as LiteLLM) for threads only.
    gateway_url: str = ""          # empty: no gateway, nothing leaves the machine
    gateway_api_key: str = ""
    gateway_model: str = ""        # where threads start without a local thread model; empty: pick with Ctrl+G
    gateway_models: tuple[str, ...] = ()  # offered in the model picker; empty: whatever /v1/models lists
    gateway_proxy: str = ""        # set in Compose: the relay parleyd reaches the gateway through
    gateway_host: str = ""         # set in Compose when gateway_url points at the relay: the real host
    gateway_max_window: int = 131_072

    callback: str = ""        # shell function the TUI runs when a line is selected; empty: off
    callback_shell: str = ""  # the shell that defines it; empty: $SHELL

    @property
    def threads_local(self) -> bool:
        """A local thread model is configured (its own server, or shared with summaries)."""
        return self.thread_model not in ("", "off")

    @property
    def threads_on(self) -> bool:
        return self.threads_local or bool(self.gateway_url)

    @property
    def data(self) -> Path:
        return self.home / "data"

    @property
    def spool(self) -> Path:
        return self.data / "spool"

    @classmethod
    def from_env(cls) -> "Settings":
        home = Path(os.environ.get("PARLEY_HOME") or "~/.parley").expanduser()
        # Inside the container the host is host.docker.internal; run natively it is 127.0.0.1.
        host = "host.docker.internal" if _in_container() else "127.0.0.1"
        kokoro_port = _int("PARLEY_KOKORO_PORT", 8890)
        summary_port = _int("PARLEY_SUMMARY_PORT", 8891)
        thread_port = _int("PARLEY_THREAD_PORT", 8892)
        return cls(
            home=home,
            port=_int("PARLEY_PORT", 7777),
            ttl=_int("PARLEY_TTL", 90),
            notify_ttl=_int("PARLEY_NOTIFY_TTL", 600),
            max_backlog=_int("PARLEY_MAX_BACKLOG", 4),
            tts_url=(os.environ.get("PARLEY_TTS_URL") or f"http://{host}:{kokoro_port}").rstrip("/"),
            voice=os.environ.get("PARLEY_VOICE") or "af_heart",
            voice_speed=_float("PARLEY_VOICE_SPEED", 1.0),
            lead_in=_float("PARLEY_LEAD_IN", 0.35),
            summary_url=(os.environ.get("PARLEY_SUMMARY_URL") or f"http://{host}:{summary_port}").rstrip("/"),
            model=os.environ.get("PARLEY_MODEL") or "mlx-community/Qwen3.5-4B-MLX-4bit",
            summary_timeout=_float("PARLEY_SUMMARY_TIMEOUT", 4.0),
            history_days=_float("PARLEY_HISTORY_DAYS", 7.0),
            thread_url=(os.environ.get("PARLEY_THREAD_URL") or f"http://{host}:{thread_port}").rstrip("/"),
            thread_model=(os.environ.get("PARLEY_THREAD_MODEL") or "").strip(),
            thread_days=_float("PARLEY_THREAD_DAYS", 30.0),
            gateway_url=(os.environ.get("PARLEY_GATEWAY_URL") or "").strip().rstrip("/"),
            gateway_api_key=(os.environ.get("PARLEY_GATEWAY_API_KEY") or "").strip(),
            gateway_model=(os.environ.get("PARLEY_GATEWAY_MODEL") or "").strip(),
            gateway_models=tuple(m.strip() for m in (os.environ.get("PARLEY_GATEWAY_MODELS") or "").split(",") if m.strip()),
            gateway_proxy=(os.environ.get("PARLEY_GATEWAY_PROXY") or "").strip(),
            gateway_host=(os.environ.get("PARLEY_GATEWAY_HOST") or "").strip(),
            gateway_max_window=_int("PARLEY_GATEWAY_MAX_WINDOW", 131_072),
            callback=(os.environ.get("PARLEY_CALLBACK") or "").strip(),
            callback_shell=(os.environ.get("PARLEY_CALLBACK_SHELL") or "").strip(),
        )

    @property
    def audio(self) -> Path:
        return self.data / "audio"

    @property
    def logs(self) -> Path:
        return self.home / "logs"
