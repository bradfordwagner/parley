"""Markdown, code and path stripper: turns an assistant message into speakable prose.

Pure functions, no model. Its output is both the fallback voice line and the
input to the summary model, so it must never contain code, paths or URLs.

    strip(text)                -> speakable prose, at most ~600 characters
    first_sentence(text)       -> first sentence of that prose, at most 25 words
    fallback_line(repo, text)  -> "<repo>: <first sentence>", or "" if nothing is left
"""

from __future__ import annotations

import re

MAX_CHARS = 600
MAX_WORDS = 25

_FENCE = re.compile(r"^\s*(```|~~~)")
_DIFF_LINE = re.compile(r"^(@@ |\+\+\+ |--- |diff --git |index [0-9a-f]+\.\.)")
_DIFF_BODY = re.compile(r"^[+-](?![-+\s]*$)(?!\d)\S")  # not "-5 tests fail"
_TABLE_ROW = re.compile(r"^\s*\|.*\|\s*$")
_HR = re.compile(r"^\s*([-*_])(\s*\1){2,}\s*$")
_HEADING = re.compile(r"^\s{0,3}#{1,6}\s+(.*?)\s*#*\s*$")
_BULLET = re.compile(r"^\s*(?:[-*+]|\d+[.)])\s+(?:\[[ xX]\]\s+)?")
_QUOTE = re.compile(r"^\s*>+\s?")

_IMAGE = re.compile(r"!\[[^\]]*\]\([^)]*\)")
_LINK = re.compile(r"\[([^\]]+)\]\([^)]*\)")
_AUTOLINK = re.compile(r"<(?:https?|ftp|mailto):[^>]*>")
# A URL never takes trailing sentence punctuation with it, so sentence ends survive.
_URL_END = r"[^\s.,;:!?'\"]"
_URL = re.compile(
    r"\b(?:https?|ftp)://\S*" + _URL_END
    + r"|\bwww\.\S*" + _URL_END
    + r"|\bgit@\S*" + _URL_END
    + r"|\blocalhost(?::\d+)?/\S*" + _URL_END
    + r"|\b(?:[A-Za-z0-9-]+\.)+(?:com|org|net|io|dev|app|ai|co|gov|edu)(?::\d+)?/\S*" + _URL_END
)
_INLINE_CODE = re.compile(r"`+([^`]*)`+")
_HTML_TAG = re.compile(r"</?[A-Za-z][^>]*>")

_EXT = (
    r"py|pyi|ya?ml|json|jsonl|md|sh|bash|zsh|js|mjs|cjs|ts|tsx|jsx|go|rs|toml|txt|lock|"
    r"cfg|ini|conf|env|sql|html?|css|scss|rb|java|kt|swift|c|h|cc|cpp|hpp|lua|j2|tf|"
    r"plist|xml|csv|log|db|mp3|wav|png|jpe?g|svg|pdf|dockerfile"
)
# Path-shaped tokens: absolute, home, relative, or anything with two or more slashes.
_PATH = re.compile(
    r"(?<![\w/])(?:~|\.{1,2})?/[^\s,;:)\]]*[^\s,;:)\].?!]"  # /abs, ~/x, ./x, ../x
    r"|(?<![\w/])[\w.-]+(?:/[\w.-]+){2,}/?(?<!\.)"    # a/b/c (never eats a full stop)
    r"|(?<![\w/])[\w.-]+/[\w.-]+\.(?i:" + _EXT + r")\b"  # dir/file.py, dir/File.PY
    r"|(?<![\w\\])[A-Za-z]:\\[^\s,;:)\]]*[^\s,;:)\].?!]"  # C:\x\y
    r"|(?<![\w\\])[\w.-]+(?:\\[\w.-]+)+(?<!\.)"         # a\b\c
)
_FILENAME = re.compile(r"(?<![\w/])[\w-]+(?:\.[\w-]+)*\.(?:" + _EXT + r")\b", re.IGNORECASE)
_DOTFILE = re.compile(r"(?<![\w/.])\.[A-Za-z](?:[\w.-]*[\w-])?")  # not "...then"
_SLASH_WORDS = re.compile(r"\b(\w+)/(\w+)\b")
_EMPHASIS = re.compile(r"(?<![\w*])(\*{1,3}|_{1,3})(?=\S)(.+?)(?<=\S)\1(?![\w*])")
_ARROW = re.compile(r"\s*(?:[→⇒]|-{1,2}>|=>)\s*")  # "->", "-->"; a bare "--" is a dash
_SYMBOLS = re.compile(r"[←↔✅❌✓✗•·▶️⚠️🎉🚀]")
# Marks where code, a path or a URL was removed, so words left dangling
# around it ("in", "and") can go too. Never survives strip().
_GAP = "\x00"
_GAP_LEAD = re.compile(r"\b(?:in|into|to|from|at|of|on|under|with|see|and|or)\s*\x00", re.IGNORECASE)
_SPEAKABLE_CODE = re.compile(r"^[A-Za-z][A-Za-z0-9_-]{0,30}$")

_ABBREVIATIONS = {
    # "etc." and "approx." often end a sentence: keep its full stop there.
    r"\betc\.(?=\s+[A-Z0-9]|\s*$)": "and so on.",
    r"\bapprox\.(?=\s+[A-Z0-9]|\s*$)": "about.",
    r"\be\.g\.": "for example",
    r"\bi\.e\.": "that is",
    r"\betc\.": "and so on",
    r"\bvs\.": "versus",
    r"\bapprox\.": "about",
}
_SENTENCE_END = re.compile(r"(?<=[.!?])[\"')\]]*\s+(?=[A-Z0-9\"'(])")


def _speak_inline_code(match: re.Match[str]) -> str:
    """Keep a short single identifier (`pytest`, `parley-hook`) as words; drop anything else."""
    body = match.group(1).strip()
    if _SPEAKABLE_CODE.match(body):
        return re.sub(r"[_-]+", " ", body)
    return _GAP


def _end_clause(line: str) -> str:
    """Give a standalone line (heading, bullet) a full stop so it doesn't run into the next."""
    line = line.rstrip()
    if line and line[-1] not in ".!?:;,":
        line += "."
    return line


def _clean_inline(line: str) -> str:
    line = _IMAGE.sub("", line)
    line = _LINK.sub(r"\1", line)
    line = _AUTOLINK.sub(_GAP, line)
    line = _INLINE_CODE.sub(_speak_inline_code, line)
    line = _HTML_TAG.sub("", line)
    line = _URL.sub(_GAP, line)
    line = _PATH.sub(_GAP, line)
    line = _FILENAME.sub(_GAP, line)
    line = _DOTFILE.sub(_GAP, line)
    line = _SLASH_WORDS.sub(r"\1 \2", line)
    for _ in range(2):  # nested bold-in-italic
        line = _EMPHASIS.sub(r"\2", line)
    line = _ARROW.sub(", then ", line)
    line = _SYMBOLS.sub(" ", line)
    line = line.replace("`", "")
    return line


def strip(text: str, limit: int = MAX_CHARS, skip_title: bool = False) -> str:
    """Return speakable prose: no code, diffs, tables, URLs, paths or markdown markers.

    skip_title: drop short headings (3 words or fewer, like "## Done") that come
    before any other text, as long as some other text follows. A message that is
    only a heading still returns that heading.
    """
    out: list[str] = []
    held_title = ""
    in_fence = in_diff = diff_gap = False
    for raw in (text or "").splitlines():
        if _FENCE.match(raw):
            in_fence = not in_fence
            continue
        if in_fence:
            continue
        if _DIFF_LINE.match(raw):
            in_diff = True
            continue
        if in_diff:
            if raw == "":
                diff_gap = True
                continue
            # After a blank line, a markdown bullet ("- Updated tests") ends the diff.
            if raw[:1] in ("+", "-", " ", "\\") and not (diff_gap and _BULLET.match(raw)):
                diff_gap = False
                continue
        in_diff = diff_gap = False
        if _DIFF_BODY.match(raw):
            continue
        if _TABLE_ROW.match(raw) or _HR.match(raw):
            continue
        line = raw
        standalone = False
        if m := _HEADING.match(line):
            line, standalone = m.group(1), True
        elif _BULLET.match(line):
            line, standalone = _BULLET.sub("", line, count=1), True
        line = _QUOTE.sub("", line)
        line = _clean_inline(line).strip()
        if not line:
            continue
        if skip_title and not out and _HEADING.match(raw) and len(line.split()) <= 3:
            held_title = _end_clause(line)
            continue
        out.append(_end_clause(line) if standalone else line)

    if not out and held_title:
        out.append(held_title)
    prose = " ".join(out)
    prev = None
    while prev != prose:  # "imports in <gap> and <gap>." -> "imports."
        prev = prose
        prose = _GAP_LEAD.sub(_GAP, prose)
    prose = prose.replace(_GAP, " ")
    for pattern, words in _ABBREVIATIONS.items():
        prose = re.sub(pattern, words, prose, flags=re.IGNORECASE)
    prose = re.sub(r"\s+", " ", prose)
    prose = re.sub(r"\s+([,.;:!?])", r"\1", prose)   # "in ," -> "in,"
    prose = re.sub(r"([,;:])(?:\s*[,;:])+", r"\1", prose)  # ", ," -> ","
    prose = re.sub(r"\(\s*\)|\[\s*\]", "", prose)    # empty brackets left behind
    prose = re.sub(r"\s+([,.;:!?])", r"\1", prose)
    prose = re.sub(r"^[\s,.;:]+", "", prose).strip()
    if len(prose) > limit:
        cut = prose[:limit]
        prose = cut[: cut.rfind(" ")] if " " in cut else cut
    return prose


def first_sentence(text: str, max_words: int = MAX_WORDS) -> str:
    """First sentence of the stripped text, capped at max_words. Skips a short leading title."""
    prose = strip(text, skip_title=True)
    if not prose:
        return ""
    sentence = _SENTENCE_END.split(prose, maxsplit=1)[0].strip()
    words = sentence.split()
    if len(words) > max_words:
        sentence = " ".join(words[:max_words]).rstrip(",;:") + "."
    return sentence


def fallback_line(repo: str, text: str) -> str:
    """The plain-trim voice line: "<repo>: <first sentence>"; empty if nothing speakable remains."""
    sentence = first_sentence(text)
    return f"{repo}: {sentence}" if sentence else ""
