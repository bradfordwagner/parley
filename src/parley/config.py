"""Settings from PARLEY_* environment variables (full table in docs/design.md)."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


def _int(name: str, default: int) -> int:
    raw = os.environ.get(name, "").strip()
    return int(raw) if raw else default


@dataclass(frozen=True)
class Settings:
    home: Path
    port: int
    ttl: int
    notify_ttl: int

    @property
    def data(self) -> Path:
        return self.home / "data"

    @property
    def spool(self) -> Path:
        return self.data / "spool"

    @classmethod
    def from_env(cls) -> "Settings":
        home = Path(os.environ.get("PARLEY_HOME") or "~/.parley").expanduser()
        return cls(
            home=home,
            port=_int("PARLEY_PORT", 7777),
            ttl=_int("PARLEY_TTL", 90),
            notify_ttl=_int("PARLEY_NOTIFY_TTL", 600),
        )
