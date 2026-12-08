"""M2 parleyd API: enqueue, long-poll /next, /played, line building."""

from __future__ import annotations

import asyncio
import json

import httpx
import pytest

from parley.config import Settings
from parley.daemon import create_app, last_assistant_text, spoken_line
from parley.queue import Job


@pytest.fixture
def app(tmp_path):
    return create_app(Settings(home=tmp_path, port=0, ttl=90, notify_ttl=600))


def client(app) -> httpx.AsyncClient:
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://t")


def body(session="s1", kind="stop", text="## Done\nTests pass in `pytest`.", repo="api"):
    return {"session": session, "repo": repo, "kind": kind, "cwd": "/x", "transcript_path": "", "text": text}


async def test_enqueue_next_played_roundtrip(app):
    async with client(app) as c:
        r = await c.post("/enqueue", json=body())
        assert r.status_code == 202
        item = (await c.get("/next?wait=1")).json()
        assert item["text"] == "api: Tests pass in pytest."
        assert item["audio_url"] == ""
        assert (await c.post(f"/played/{item['id']}", json={"status": "say"})).status_code == 200
        assert (await c.get("/health")).json()["queued"] == 0


async def test_one_item_in_flight_until_played(app):
    async with client(app) as c:
        await c.post("/enqueue", json=body("a", text="First."))
        await c.post("/enqueue", json=body("b", text="Second."))
        first = (await c.get("/next?wait=1")).json()
        again = (await c.get("/next?wait=1")).json()
        assert again["id"] == first["id"]  # a restarted player gets the same line
        await c.post(f"/played/{first['id']}", json={"status": "say"})
        second = (await c.get("/next?wait=1")).json()
        assert second["text"] == "api: Second."


async def test_played_wrong_id_is_404(app):
    async with client(app) as c:
        assert (await c.post("/played/nope", json={"status": "ok"})).status_code == 404


async def test_idle_long_poll_returns_204(app):
    async with client(app) as c:
        assert (await c.get("/next?wait=0.1")).status_code == 204


async def test_long_poll_wakes_on_enqueue(app):
    async with client(app) as c:
        waiter = asyncio.create_task(c.get("/next?wait=5"))
        await asyncio.sleep(0.1)
        await c.post("/enqueue", json=body(text="Woke up."))
        r = await asyncio.wait_for(waiter, 2)
        assert r.json()["text"] == "api: Woke up."


async def test_unspeakable_job_is_dropped(app):
    async with client(app) as c:
        await c.post("/enqueue", json=body("a", text="```\ncode only\n```"))
        await c.post("/enqueue", json=body("b", text="Real line."))
        item = (await c.get("/next?wait=1")).json()
        assert item["text"] == "api: Real line."


async def test_bad_kind_rejected(app):
    async with client(app) as c:
        assert (await c.post("/enqueue", json=body(kind="shout"))).status_code == 422


def test_notify_line():
    job = Job(ts=0, session="s", repo="api", kind="notify", text="Claude needs your permission to use Bash, then more")
    assert spoken_line(job) == "api needs you: Claude needs your permission to use Bash"
    assert spoken_line(Job(ts=0, session="s", repo="api", kind="notify")) == "api needs you"


def test_transcript_fallback(tmp_path):
    t = tmp_path / "t.jsonl"
    lines = [
        {"type": "assistant", "message": {"content": [{"type": "text", "text": "Old turn."}]}},
        "garbage",
        {"type": "user", "message": {"content": "hi"}},
        {"type": "assistant", "message": {"content": [{"type": "tool_use", "name": "Bash"}]}},
        {"type": "assistant", "message": {"content": [{"type": "text", "text": "New turn."}]}},
        "[1, 2]",  # valid JSON but not an entry: skipped, not a crash
        {"type": "assistant", "message": "not an object"},
    ]
    t.write_text("\n".join(x if isinstance(x, str) else json.dumps(x) for x in lines))
    assert last_assistant_text(str(t)) == "New turn."
    job = Job(ts=0, session="s", repo="api", kind="stop", transcript_path=str(t))
    assert spoken_line(job) == "api: New turn."
    assert last_assistant_text(str(tmp_path / "missing")) == ""


def test_transcript_fallback_reads_only_the_tail(tmp_path, monkeypatch):
    import parley.daemon as d

    monkeypatch.setattr(d, "TRANSCRIPT_TAIL_BYTES", 200)
    t = tmp_path / "t.jsonl"
    old = json.dumps({"type": "assistant", "message": {"content": [{"type": "text", "text": "x" * 500}]}})
    new = json.dumps({"type": "assistant", "message": {"content": [{"type": "text", "text": "Tail turn."}]}})
    t.write_text(old + "\n" + new + "\n")
    assert last_assistant_text(str(t)) == "Tail turn."


async def test_next_returns_503_while_stopping(app):
    app.state.daemon.stop()
    async with client(app) as c:
        assert (await c.get("/next?wait=1")).status_code == 503
