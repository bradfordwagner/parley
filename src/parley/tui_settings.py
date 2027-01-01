"""The TUI's own settings: ~/.parley/settings.json, written by the `,` panel.

The TUI sends the thread ones with each request, so parleyd needs no restart; the
player reads `live_speed`, `playback_speed`, `callback` and `callback_new` before each live line.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from . import voice_models, voices

SPEEDS = [0.75, 1.0, 1.25, 1.5, 1.75, 2.0]


@dataclass(frozen=True)
class Row:
    key: str
    label: str
    group: str
    default: object
    choices: tuple = ()          # fixed choices (cycled), or
    lo: float = 0                # numeric range with a step
    hi: float = 0
    step: float = 0
    help: str = ""
    popup: bool = False          # Enter opens a picker (a text value; "" is the default)


ROWS = [
    Row("playback_speed", "playback speed", "Voice and reading", 1.0, choices=tuple(SPEEDS), help="0.75× to 2× · now · also [ ]"),
    Row("voice_model", "voice model", "Voice and reading", "", popup=True, help="enter to pick · one runs at a time"),
    Row("voice", "voice", "Voice and reading", "", popup=True, help="enter to pick · new clips"),
    Row("voice_quote", "voice quote", "Voice and reading", "", popup=True, help="enter to choose · random by default"),
    Row("voice_speed", "voice speed", "Voice and reading", 1.0, lo=0.5, hi=2.0, step=0.05, help="how the voice speaks · new clips"),
    Row("read_aloud", "read replies aloud", "Voice and reading", "summary first", choices=("off", "summary only", "summary first")),
    Row("follow", "follow the spoken word", "Voice and reading", True, choices=(True, False), help="scroll with it · f resumes"),
    Row("live_speed", "live lines speed", "Voice and reading", "normal", choices=("normal", "playback"), help="normal · same as playback"),
    Row("background_summaries", "summarize sections ahead", "Voice and reading", "local only",
        choices=("local only", "always", "off"), help="summary and MP3 per section · S runs it now"),
    Row("hold_live", "hold live lines in threads", "Voice and reading", True, choices=(True, False), help="queue waits while a thread is open"),
    Row("tool_steps", "tool steps per turn", "Thread model", 8, lo=1, hi=32, step=1, help="1 to 32"),
    Row("show_thinking", "show thinking", "Thread model", "live", choices=("live", "collapsed", "hidden")),
    Row("thinking_budget", "thinking budget", "Thread model", 4096, lo=256, hi=32768, step=256, help="tokens; then it must answer"),
    Row("reply_tokens", "reply length", "Thread model", 1536, lo=128, hi=8192, step=128, help="tokens"),
    Row("callback", "function", "Callback", "", popup=True, help="enter to type · empty: PARLEY_CALLBACK"),
    Row("callback_new", "run on new lines", "Callback", False, choices=(True, False), help="the player runs it"),
]
BY_KEY = {r.key: r for r in ROWS}


def path(home: Path) -> Path:
    return home / "settings.json"


def _valid(row: Row, value) -> bool:
    if row.popup:
        return isinstance(value, str)
    if row.choices:
        return value in row.choices
    return isinstance(value, (int, float)) and not isinstance(value, bool) and row.lo <= value <= row.hi


def load(home: Path) -> dict:
    """Every setting, with defaults for anything missing or invalid. Extra keys are kept."""
    try:
        raw = json.loads(path(home).read_text())
        if not isinstance(raw, dict):
            raw = {}
    except (OSError, ValueError):
        raw = {}
    out = dict(raw)
    for r in ROWS:
        if not _valid(r, raw.get(r.key)):
            out[r.key] = r.default
    if not isinstance(out.get("never_ask"), list):
        out["never_ask"] = []
    return out


def save(home: Path, values: dict) -> None:
    p = path(home)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".tmp")
    # The voice model is parley's, not the TUI's: ~/.parley/data/voice-model holds it.
    values = {k: v for k, v in values.items() if k != "voice_model"}
    tmp.write_text(json.dumps(values, indent=2, sort_keys=True) + "\n")
    tmp.replace(p)


def step(key: str, value, direction: int):
    """The next value for a row (← / →)."""
    r = BY_KEY[key]
    if r.popup:
        return value
    if r.choices:
        i = r.choices.index(value) if value in r.choices else r.choices.index(r.default)
        return r.choices[max(0, min(len(r.choices) - 1, i + direction))]
    new = round(value + direction * r.step, 2)
    new = max(r.lo, min(r.hi, new))
    return int(new) if isinstance(r.default, int) else new


def show(key: str, value) -> str:
    if key in ("playback_speed", "voice_speed"):
        return f"{float(value):g}×"
    if key == "voice_model":
        return value or voice_models.KOKORO
    if key == "voice":
        return voices.voice_label(value) if value else "default"
    if key == "callback":
        return (value if len(value) <= 15 else value[:14] + "…") if value else "default"
    if key == "voice_quote":
        i = voices.quote_index(value)
        return "random" if i is None else voices.QUOTES[i][0][:24].rstrip(" ,.") + "…"
    if isinstance(value, bool):
        return "on" if value else "off"
    if key == "live_speed":
        return "normal 1.0×" if value == "normal" else "same as playback"
    if key in ("thinking_budget", "reply_tokens"):
        return f"{value} tok"
    return str(value)


def voice_key(model: str) -> str:
    """Where the picked voice of a model is kept: their names differ, so each has its own."""
    return "voice" if model == voice_models.KOKORO else "voice_qwen"


def turn_settings(values: dict) -> dict:
    """What a thread turn sends to parleyd."""
    return {k: values[k] for k in ("tool_steps", "thinking_budget", "reply_tokens")}
