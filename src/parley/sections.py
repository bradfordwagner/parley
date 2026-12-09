"""Split a reply or a message into sections to read, summarize and dive into.

Rule (see the design doc, "The thread screen"): markdown headings first; without
headings, paragraphs. At most MAX_SECTIONS: when there are more, the shortest
neighbours are merged. A short text is one section. Code blocks stay with the
paragraph they belong to and are never split.

Both the history pane and the thread screen use this, through parleyd, so section
numbers always agree between what is shown and what is spoken.
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass

from .strip import strip

MAX_SECTIONS = 6
SHORT_WORDS = 60          # below this, the whole text is one section
SPOKEN_CHARS = 4000       # Kokoro's limit per clip (the full-message limit)

_HEADING = re.compile(r"^\s{0,3}#{1,6}\s+(.+?)\s*#*\s*$")
_FENCE = re.compile(r"^\s{0,3}(```|~~~)")


@dataclass
class Section:
    n: int          # 1-based, as shown: §1, §2, ...
    title: str      # the heading, or ""
    text: str       # markdown, as written
    spoken: str     # what Kokoro reads: stripped prose

    def to_dict(self) -> dict:
        return asdict(self)


def _blocks(text: str) -> list[tuple[str | None, list[str]]]:
    """[(heading or None, lines)] split at headings outside code fences."""
    blocks: list[tuple[str | None, list[str]]] = [(None, [])]
    fenced = False
    for line in text.splitlines():
        if _FENCE.match(line):
            fenced = not fenced
        m = None if fenced else _HEADING.match(line)
        if m:
            blocks.append((m.group(1).strip(), [line]))
        else:
            blocks[-1][1].append(line)
    return [(h, ls) for h, ls in blocks if h is not None or "\n".join(ls).strip()]


def _paragraphs(text: str) -> list[str]:
    """Paragraphs split at blank lines outside code fences; a fence joins the paragraph before it."""
    paras: list[list[str]] = [[]]
    fenced = False
    for line in text.splitlines():
        if _FENCE.match(line):
            if not fenced and paras[-1] == [] and len(paras) > 1:
                paras.pop()  # a code block belongs to the paragraph that introduces it
            fenced = not fenced
            paras[-1].append(line)
        elif not fenced and not line.strip():
            if paras[-1]:
                paras.append([])
        else:
            paras[-1].append(line)
    return ["\n".join(p).strip() for p in paras if "\n".join(p).strip()]


def _merge(parts: list[str], limit: int) -> list[str]:
    parts = list(parts)
    while len(parts) > limit:
        # Merge the shortest part into its shorter neighbour.
        i = min(range(len(parts)), key=lambda k: len(parts[k]))
        if i == 0:
            j = 1
        elif i == len(parts) - 1:
            j = i - 1
        else:
            j = i - 1 if len(parts[i - 1]) <= len(parts[i + 1]) else i + 1
        a, b = sorted((i, j))
        parts[a: b + 1] = [parts[a] + "\n\n" + parts[b]]
    return parts


def split(text: str) -> list[Section]:
    text = (text or "").strip()
    if not text:
        return []
    if len(strip(text, limit=100_000).split()) < SHORT_WORDS:
        parts = [text]
    else:
        blocks = _blocks(text)
        if sum(1 for h, _ in blocks if h is not None) >= 1 and len(blocks) > 1:
            parts = ["\n".join(ls).strip() for _, ls in blocks]
        else:
            parts = _paragraphs(text)
        parts = _merge([p for p in parts if p], MAX_SECTIONS)
    out = []
    for i, part in enumerate(parts, 1):
        first = part.splitlines()[0] if part else ""
        m = _HEADING.match(first)
        out.append(Section(i, m.group(1).strip() if m else "", part,
                           strip(part, limit=SPOKEN_CHARS) or (m.group(1).strip() if m else "")))
    return out
