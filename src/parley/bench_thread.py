"""`parley bench --thread`: time thread models on real tool-using questions about a small repo.

Each candidate gets a temporary mlx_lm.server on a spare port. The same questions go
through the real thread engine (context layers, read-only tools, tool loop) against a
fixture repo made in a temporary folder, so the numbers include tool round trips.
"""

from __future__ import annotations

import asyncio
import subprocess
import tempfile
import time
from pathlib import Path

from . import threads
from .threads import Engine, Store, ThreadModel, TurnSettings

FILES = {
    "retry.py": (
        "import random\n\nBACKOFF = 0.2  # seconds before the first retry\nCAP = 5.0\nMAX_ATTEMPTS = 4\n\n\n"
        "def delays():\n    d = BACKOFF\n    for _ in range(MAX_ATTEMPTS - 1):\n"
        "        yield random.uniform(0, min(d, CAP))  # full jitter\n        d *= 2\n"
    ),
    "client.py": (
        "import httpx\n\nfrom retry import delays\n\nTIMEOUT = httpx.Timeout(5.0)\n\n\n"
        "def send(url, body):\n    return httpx.post(url, json=body, timeout=TIMEOUT)\n"
    ),
    "README.md": "# payments\n\nA small payments client with retries.\n",
}

# (question, a word the answer must contain)
QUESTIONS = [
    ("What is the initial backoff in this repo, in seconds? Read the code.", "0.2"),
    ("How many attempts does the retry make at most?", "4"),
    ("What timeout does client.py give httpx?", "5"),
    ("What did the most recent commit change? Use git.", "jitter"),
    ("Which file defines CAP, and what is its value?", "retry"),
]


def fixture_repo(root: Path) -> Path:
    repo = root / "payments"
    repo.mkdir()
    for name, text in FILES.items():
        (repo / name).write_text(text)
    git = ["git", "-c", "user.email=bench@example.com", "-c", "user.name=bench"]
    subprocess.run([*git, "init", "-q"], cwd=repo, check=True)
    subprocess.run([*git, "add", "."], cwd=repo, check=True)
    subprocess.run([*git, "commit", "-q", "-m", "retry: add full jitter to the backoff"], cwd=repo, check=True)
    return repo


async def run_questions(url: str, data: Path, repo: Path, verbose: bool = False) -> list[dict]:
    model = ThreadModel(url)
    store = Store(data)
    engine = Engine(store, model, lambda: [repo])
    rows = []
    try:
        for q, expect in QUESTIONS:
            ctx = threads.build_context(granted=[repo], window=32_768, cwd=str(repo))
            t = store.create(repo="payments", history_id="", heard="", cwd=str(repo), transcript_path="",
                             window=32_768, context=ctx)
            t0 = time.perf_counter()
            first = None
            calls = parsed = 0
            text = reasoning = ""
            error = ""
            async for ev in engine.turn(t.id, q, TurnSettings(tool_steps=6, thinking_budget=2048, reply_tokens=768)):
                if first is None and ev.type in ("thinking", "text", "tool_call"):
                    first = time.perf_counter() - t0
                if ev.type == "thinking":
                    reasoning += ev.data.get("delta", "")
                elif ev.type == "text":
                    text += ev.data.get("delta", "")
                elif ev.type == "tool_call":
                    calls += 1
                    parsed += bool(ev.data.get("name") in {x["function"]["name"] for x in threads.TOOLS}
                                   and isinstance(ev.data.get("args"), dict))
                elif ev.type == "error":
                    error = ev.data.get("message", "error")
            total = time.perf_counter() - t0
            answer = store.turns(t.id)[-1].content if store.turns(t.id) else ""
            gen_tokens = threads.tokens(reasoning + answer)
            rows.append({"q": q, "s": total, "first": first or total, "calls": calls, "parsed": parsed,
                         "answered": expect.lower() in answer.lower(), "tok_s": gen_tokens / total if total else 0,
                         "answer": answer, "error": error})
            if verbose:
                mark = "ok " if rows[-1]["answered"] else "MISS"
                print(f"    {mark} {total:5.1f}s {calls} tools  {q}\n         {' '.join(answer.split())[:160]}")
    finally:
        await model.close()
        store.close()
    return rows


def bench(url: str, verbose: bool = False) -> list[dict]:
    with tempfile.TemporaryDirectory(prefix="parley-bench-") as tmp:
        root = Path(tmp)
        repo = fixture_repo(root)
        data = root / "data"
        data.mkdir()
        return asyncio.run(run_questions(url, data, repo, verbose))
