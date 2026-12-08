"""M1: stripper tests over synthetic assistant messages.

Samples live in tests/samples/*.md (synthetic, never real work). Each sample's
first line is an HTML comment holding the expected first sentence.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from parley.strip import fallback_line, first_sentence, strip

SAMPLES = sorted((Path(__file__).parent / "samples").glob("*.md"))

# What must never reach the voice.
BACKTICK = re.compile(r"`")
URL = re.compile(r"https?://|www\.", re.IGNORECASE)
PATHISH = re.compile(
    r"(^|\s)[~.]?/\S|\w/\w+/|\b[\w-]+\.(py|ya?ml|json|md|sh|ts|tsx|js|toml|go|rs|lock|txt)\b",
    re.IGNORECASE,
)


def _load(path: Path) -> tuple[str, str]:
    raw = path.read_text()
    m = re.match(r"<!--\s*expect:\s*(.*?)\s*-->\n", raw)
    assert m, f"{path.name}: first line must be <!-- expect: ... -->"
    return m.group(1), raw[m.end() :]


def test_enough_samples():
    assert len(SAMPLES) >= 10


@pytest.mark.parametrize("path", SAMPLES, ids=[p.stem for p in SAMPLES])
def test_no_code_paths_or_urls(path: Path):
    _, text = _load(path)
    out = strip(text)
    assert not BACKTICK.search(out), out
    assert not URL.search(out), out
    assert not PATHISH.search(out), out


@pytest.mark.parametrize("path", SAMPLES, ids=[p.stem for p in SAMPLES])
def test_first_sentence(path: Path):
    expected, text = _load(path)
    assert first_sentence(text) == expected


@pytest.mark.parametrize(
    "text, expected",
    [
        ("Ran `make` and it passed.", "Ran make and it passed."),
        ("Use `foo_bar` here.", "Use foo bar here."),
        ("Ran `uv run pytest -q` and it passed.", "Ran and it passed."),
        ("Use read/write mode.", "Use read write mode."),
        ("Keep foo_bar_baz intact.", "Keep foo_bar_baz intact."),
        ("This is **bold** and _italic_.", "This is bold and italic."),
        ("e.g. the parser broke. More.", "for example the parser broke."),
        ("Updated strip.py today.", "Updated today."),
        ("Edited ~/.zshrc and .gitignore.", "Edited."),
        ("Updated both imports in ./a/main.py and ~/b/cli.py.", "Updated both imports."),
        ("Turn it on. Then off.", "Turn it on."),
        ("See [the docs](https://example.com/x) now.", "See the docs now."),
        ("Done → shipped ✅. Next.", "Done, then shipped."),
    ],
)
def test_inline_rules(text: str, expected: str):
    assert first_sentence(text) == expected


def test_word_cap():
    text = " ".join(f"w{i}" for i in range(40)) + "."
    out = first_sentence(text)
    assert len(out.split()) == 25
    assert out.endswith(".")


def test_char_cap():
    assert len(strip("word " * 400)) <= 600


def test_empty_and_code_only():
    assert strip("") == ""
    assert fallback_line("api", "```py\nprint(1)\n```") == ""


def test_fallback_line():
    assert fallback_line("api", "## Done\n\nTests pass.") == "api: Done."
