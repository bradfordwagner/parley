"""The summary model's spoken line, with guardrails and the plain-trim fallback.

    line = await summarize(llm, repo, text, timeout)   # -> (sentence, "model" | "trim")

The model sees only the stripped message (no code, paths or URLs, at most ~600
characters), so the prompt stays tiny. Its answer must be one short sentence that
starts with the repo name and contains no code or paths; otherwise it is stripped
again, and if that still fails the plain-trim line is used.
"""

from __future__ import annotations

import re

from .llm import LLMError
from .strip import fallback_line, first_sentence, strip

MAX_WORDS = 25  # longer than this is a ramble (the prompt asks for under 20)

SYSTEM = (
    "You write one short spoken status line about a coding assistant's message, for the "
    "developer who is listening. Reply with exactly one sentence under 20 words.\n"
    "- Start with: {repo}: \n"
    "- If the assistant finished work, say what it did, in past tense, without a subject: "
    "\"{repo}: Renamed the billing page and updated its links.\"\n"
    "- Only say what the message says; add nothing.\n"
    "- If it asks a question or needs approval, say so: "
    "\"{repo}: Asks whether to keep the old endpoint as a redirect.\" or "
    "\"{repo}: Needs approval to run the database migration.\"\n"
    "- Never use \"I\" or \"you\". No code, file names, paths, URLs, markdown or quotes."
)

_BAD = re.compile(r"`|https?://|www\.|(^|\s)[~.]?/\S|\b[\w-]+\.(py|ts|tsx|js|go|rs|md|ya?ml|json|toml|sh)\b", re.IGNORECASE)


def _words(line: str) -> int:
    return len(line.split())


def clean(repo: str, raw: str) -> str | None:
    """Normalize a model answer to '<repo>: sentence', or None if it can't be made safe."""
    line = raw.strip().strip('"').strip()
    if not line:
        return None
    # Drop the repo prefix the model wrote (any case, with or without the colon); add ours back.
    prefix = re.compile(rf"^\s*{re.escape(repo)}\s*[:,-]\s*", re.IGNORECASE)
    body = prefix.sub("", line)
    if _BAD.search(body) or _words(body) > MAX_WORDS or "\n" in body:
        body = first_sentence(body)  # re-strip: one sentence, no code or paths, capped
        if not body or _BAD.search(body) or _words(body) > MAX_WORDS:
            return None
    else:
        body = first_sentence(body) or body
    # Markdown around the prefix ("**api:** ...") only comes off with the strip above.
    body = prefix.sub("", body).strip()
    if not body:
        return None
    return f"{repo}: {body}"


async def summarize(llm, repo: str, text: str, timeout: float = 4.0) -> tuple[str, str, LLMError | None]:
    """(spoken line, 'model' or 'trim', the model error if it failed). Never raises; line '' if nothing speakable.

    A guardrail rejection is not an error: the model answered, just not usably.
    """
    stripped = strip(text)
    fallback = fallback_line(repo, text)
    if not stripped or llm is None:
        return fallback, "trim", None
    try:
        raw = await llm.chat(SYSTEM.format(repo=repo), stripped, max_tokens=60, timeout=timeout)
    except LLMError as exc:
        return fallback, "trim", exc
    line = clean(repo, raw)
    return (line, "model", None) if line else (fallback, "trim", None)


REPLY_SYSTEM = (
    "You turn a written answer into one short spoken sentence that tells the listener its main point. "
    "Under 20 words. No code, file names, paths, URLs, markdown or quotes. Don't start with \"The answer\"."
)


def _spoken(raw: str) -> str | None:
    line = first_sentence(raw.strip().strip('"').strip()) or ""
    if not line or _BAD.search(line) or _words(line) > MAX_WORDS:
        return None
    return line


async def summarize_reply(llm, text: str, timeout: float = 6.0) -> str:
    """The spoken line for a thread reply or one section: the summary model's sentence, else the
    first plain sentence of the text. '' if nothing speakable."""
    stripped = strip(text)
    if not stripped:
        return ""
    fallback = first_sentence(text) or ""  # from the original, so a leading heading is skipped
    if llm is None:
        return fallback
    try:
        raw = await llm.chat(REPLY_SYSTEM, stripped[:4000], max_tokens=60, timeout=timeout)
    except LLMError:
        return fallback
    return _spoken(raw) or fallback
