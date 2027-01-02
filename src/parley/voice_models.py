"""The voice slot: which model speaks (Kokoro or Qwen3-TTS), and what each one needs.

One slot, one server: `parley-service voice` runs the picked model on PARLEY_KOKORO_PORT, so
switching (`parley voice`, or the TUI's settings panel) stops one server before it starts the
other. The pick is a file in ~/.parley/data because every side can read it there: the service
script, the CLI and the TUI on the host, and parleyd in its container.

Standard library only: the Qwen server imports this from its own Python environment.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

KOKORO = "kokoro"


@dataclass(frozen=True)
class VoiceModel:
    name: str
    label: str
    repo: str = ""        # Hugging Face repo; empty for Kokoro, which has its own installer
    revision: str = ""    # pinned commit; bump deliberately
    gb: float = 0.0       # download size, word-timing model included


MODELS = {m.name: m for m in (
    VoiceModel(KOKORO, "Kokoro", gb=1.3),
    VoiceModel("qwen-0.6b", "Qwen3-TTS 0.6B", "mlx-community/Qwen3-TTS-12Hz-0.6B-CustomVoice-8bit",
               "049ef77fe8816b536193c0c25f9a214d17921282", 3.3),
    VoiceModel("qwen-1.7b", "Qwen3-TTS 1.7B", "mlx-community/Qwen3-TTS-12Hz-1.7B-CustomVoice-8bit",
               "41d3337e8b7f2843a75841595fc14e4b9a7a4b96", 4.4),
)}
# Gives Qwen's clips their word timings (Kokoro reports its own).
ALIGNER = VoiceModel("aligner", "Qwen3-ForcedAligner 0.6B", "mlx-community/Qwen3-ForcedAligner-0.6B-8bit",
                     "0e1a68e91d815300c7c9754b2a7639378b23db15")

QWEN_VOICE = "aiden"  # Qwen's default; PARLEY_VOICE names a Kokoro voice


def path(data: Path) -> Path:
    return data / "voice-model"


def picked(data: Path) -> str:
    """The chosen voice model; Kokoro when nothing (or nothing known) is picked."""
    try:
        name = path(data).read_text().strip()
    except OSError:
        return KOKORO
    return name if name in MODELS else KOKORO


def pick(data: Path, name: str) -> None:
    if name not in MODELS:
        raise ValueError(f"no voice model {name!r}")
    data.mkdir(parents=True, exist_ok=True)
    tmp = path(data).with_suffix(".tmp")
    tmp.write_text(name + "\n")
    tmp.replace(path(data))


def snapshot(home: Path, m: VoiceModel) -> Path:
    """Where huggingface_hub puts this model's pinned files under ~/.parley/models (HF_HOME)."""
    return home / "models" / "hub" / ("models--" + m.repo.replace("/", "--")) / "snapshots" / m.revision


def python(home: Path, name: str) -> Path:
    """The Python of the environment the model's server runs in."""
    return home / "kokoro" / ".venv" / "bin" / "python" if name == KOKORO else home / "qwen" / "bin" / "python"


def _marker(home: Path, name: str) -> Path:
    return home / "qwen" / f"{name}.ok"


def _pins(name: str) -> str:
    return f"{MODELS[name].revision} {ALIGNER.revision}"


def mark_installed(home: Path, name: str) -> None:
    """Written after both downloads finished: a snapshot folder alone may be half a download."""
    _marker(home, name).write_text(_pins(name) + "\n")


def installed(home: Path, name: str) -> bool:
    if not python(home, name).exists():
        return False
    if name == KOKORO:
        return True
    try:
        done = _marker(home, name).read_text().strip() == _pins(name)
    except OSError:
        return False
    return done and snapshot(home, MODELS[name]).is_dir() and snapshot(home, ALIGNER).is_dir()
