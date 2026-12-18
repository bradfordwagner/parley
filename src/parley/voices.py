"""Kokoro voices: names, the two-level picker (group, then voice) and the flavour text.

Kokoro names a voice `<language><gender>_<name>`: `af_heart` is American English, female,
"heart". The picker drills down: first the group (language and gender), then the voice.
"""

from __future__ import annotations

import random

LANGUAGES = {
    "a": "American English", "b": "British English", "e": "Spanish", "f": "French", "h": "Hindi",
    "i": "Italian", "j": "Japanese", "p": "Brazilian Portuguese", "z": "Mandarin Chinese",
}
GENDERS = {"f": "female", "m": "male"}

# Said when the voice picker opens; one at random.
QUOTES = [
    ("All we have to decide is what to do with the time that is given us.", "Gandalf"),
    ("Not all those who wander are lost.", "Bilbo's riddle, on Strider"),
    ("It's a dangerous business, Frodo, going out your door.", "Bilbo"),
    ("I will not say: do not weep; for not all tears are an evil.", "Gandalf"),
    ("Even the smallest person can change the course of the future.", "Galadriel"),
    ("My precious.", "Gollum"),
    ("One does not simply walk into Mordor.", "Boromir"),
    ("There is some good in this world, Mr. Frodo, and it's worth fighting for.", "Sam"),
    ("I'm going on an adventure!", "Bilbo"),
]


def quote(rng: random.Random | None = None) -> tuple[str, str]:
    """A (text, speaker) pair for the picker header."""
    return (rng or random).choice(QUOTES)


def group_of(voice: str) -> str:
    """`af_heart` -> `af`; anything that isn't `xx_name` is its own group, `other`."""
    prefix, sep, _ = voice.partition("_")
    return prefix if sep and len(prefix) == 2 and prefix[0] in LANGUAGES and prefix[1] in GENDERS else "other"


def group_label(group: str) -> str:
    if group == "other":
        return "Other voices"
    return f"{LANGUAGES[group[0]]}, {GENDERS[group[1]]}"


def voice_label(voice: str) -> str:
    """`af_heart` -> `heart`."""
    return voice.partition("_")[2] if group_of(voice) != "other" else voice


def groups(voices: list[str]) -> list[tuple[str, list[str]]]:
    """Voices grouped by language and gender, in Kokoro's language order (American first), each sorted."""
    by: dict[str, list[str]] = {}
    for v in sorted(voices):
        by.setdefault(group_of(v), []).append(v)
    order = {code: i for i, code in enumerate(LANGUAGES)}
    return sorted(by.items(), key=lambda kv: (kv[0] == "other", order.get(kv[0][0], 99), kv[0]))


def quote_index(pinned: str) -> int | None:
    """Where a pinned quote sits in QUOTES; None for "" (random) or a quote that is no longer there."""
    return next((i for i, (text, _) in enumerate(QUOTES) if text == pinned), None)


def rating(info: dict) -> str:
    """Kokoro's own rating of a voice, as markup: its overall grade (green A, yellow B, plain below),
    then target quality and training time. A voice Kokoro doesn't rate says so."""
    grade = info.get("overall_grade")
    if not grade:
        return "[dim]unrated[/dim]"
    color = {"A": "$success", "B": "$warning"}.get(grade[0], "")
    shown = f"[b {color}]{grade:<2}[/]" if color else f"[b]{grade:<2}[/b]"
    bits = [f"target {info['target_quality']}" if info.get("target_quality") else "",
            f"trained {info['training_duration']}" if info.get("training_duration") else ""]
    return f"{shown} [dim]{' · '.join(b for b in bits if b)}[/dim]"
