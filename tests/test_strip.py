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
        ("Map a -> b now.", "Map a, then b now."),
        ("Tests pass -- ready for review.", "Tests pass -- ready for review."),
        ("Fixed lint, types, etc. Then pushed.", "Fixed lint, types, and so on."),
        ("Moved it to src/a/b. Next.", "Moved it."),
        ("Did you mean ./foo? Yes.", "Did you mean?"),
        ("CI is at https://ci.example.com/1. Done.", "CI is."),
        ("Hmm...then it worked. Next.", "Hmm...then it worked."),
        ("Check dir/File.PY now.", "Check now."),
        ("Visit example.com/docs now.", "Visit now."),
        ("Cloned git@github.com:me/repo.git now.", "Cloned now."),
        ("Edited src\\parley\\strip.py now.", "Edited now."),
        ("Results:\n-5 tests fail", "Results: -5 tests fail"),
    ],
)
def test_inline_rules(text: str, expected: str):
    assert first_sentence(text) == expected


@pytest.mark.parametrize(
    "text, expected",
    [
        ("Served at localhost:8080/health now.", "Served now."),
        ("Look in C:\\Users\\me\\file.txt now.", "Look now."),
        # Dates with slashes read as paths today; pinned so a change is noticed.
        ("Released on 12/08/2026. Next.", "Released."),
    ],
)
def test_review_followups(text: str, expected: str):
    assert first_sentence(text) == expected


# Known gaps from the M1 review, left unfixed on purpose. strict=True makes the
# test fail once one is fixed, so the marker gets removed with the fix.
@pytest.mark.xfail(strict=True, reason="product names ending in .js read as filenames")
def test_known_gap_product_names():
    assert first_sentence("Upgraded Node.js to 22.") == "Upgraded Node.js to 22."


@pytest.mark.xfail(strict=True, reason="abbreviations like Mr. end the sentence early")
def test_known_gap_honorifics():
    assert first_sentence("Ask Mr. Smith first. Then merge.") == "Ask Mr. Smith first."


@pytest.mark.xfail(strict=True, reason="comparison operators read as an HTML tag")
def test_known_gap_angle_brackets():
    assert first_sentence("Check a<b and c>d holds.") == "Check a<b and c>d holds."


@pytest.mark.xfail(strict=True, reason="four-space indented code blocks are not removed")
def test_known_gap_indented_code():
    assert "print" not in strip("Ran it:\n\n    print(1)\n\nDone.")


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


def test_bullets_after_raw_diff_survive():
    text = "diff --git a/x b/x\n--- a/x\n+++ b/x\n@@ -1 +1 @@\n-a\n+b\n\n- Updated tests\n- Bumped deps"
    assert strip(text) == "Updated tests. Bumped deps."


def test_fallback_line():
    assert fallback_line("api", "## Done\n\nTests pass.") == "api: Tests pass."


@pytest.mark.parametrize(
    "text, expected",
    [
        ("## Done\nUpdated `src/app.py` and ./README.md, see https://example.com → all green ✅. Next.", "Updated, then all green."),
        ("## Done", "Done."),  # heading only: still spoken
        ("## Done\n```sh\nmake\n```", "Done."),  # nothing speakable after it
        ("# Summary\n## Changes\nBumped the version.", "Bumped the version."),
        ("## Tests pass and the PR is ready\nDetails below.", "Tests pass and the PR is ready."),  # long heading kept
        ("Intro line.\n## Done\nMore.", "Intro line."),  # only leading titles are skipped
    ],
)
def test_short_leading_title_skipped(text: str, expected: str):
    assert first_sentence(text) == expected


def test_strip_keeps_title_by_default():
    assert strip("## Done\nTests pass.") == "Done. Tests pass."
