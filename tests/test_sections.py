"""Splitting replies and messages into sections, and reading them aloud."""

from __future__ import annotations

import asyncio
import json

import httpx

from parley import sections

LONG = " ".join(["word"] * 70)


def test_short_text_is_one_section():
    s = sections.split("## Done\n\nTests pass.")
    assert len(s) == 1 and s[0].n == 1 and s[0].title == "Done" and s[0].spoken


def test_headings_split_and_code_fences_do_not():
    text = f"Intro {LONG}.\n\n## Backoff\n\nIt doubles.\n\n```py\n# not a heading\nx = 1\n```\n\n## Risk\n\nThe timeout."
    s = sections.split(text)
    assert [x.title for x in s] == ["", "Backoff", "Risk"]
    assert "# not a heading" in s[1].text and "x = 1" not in s[1].spoken  # code isn't read aloud


def test_paragraphs_without_headings_and_code_joins_its_paragraph():
    text = f"First {LONG}.\n\nSecond, with code:\n\n```\na\n\nb\n```\n\nThird."
    s = sections.split(text)
    assert len(s) == 3 and "```" in s[1].text and s[1].text.startswith("Second")


def test_at_most_six_sections_merging_the_shortest():
    text = "\n\n".join(f"Paragraph {i} " + ("long " * (30 if i % 2 else 3)) for i in range(10))
    s = sections.split(text)
    assert len(s) == sections.MAX_SECTIONS and [x.n for x in s] == list(range(1, 7))
    assert all(f"Paragraph {i}" in "\n".join(x.text for x in s) for i in range(10))


def test_empty():
    assert sections.split("  ") == []


# --- endpoints ---------------------------------------------------------------------------------


def app_with_entry(tmp_path):
    from conftest import FakeLLM, FakeTTS
    from parley.config import Settings
    from parley.daemon import create_app

    app = create_app(Settings(home=tmp_path, port=0, ttl=90, notify_ttl=600), FakeTTS(), FakeLLM())
    msg = f"## Summary\n\nDone {LONG}.\n\n## Detail\n\nMore detail here.\n\n## Next\n\nShip it."
    app.state.daemon.history.record(id="h1", repo="api", session="s", kind="stop", via="model", voice="kokoro",
                                    text="api: Done.", original=msg, audio=None)
    return app


def test_history_sections_summaries_and_reading_in_order(tmp_path):
    app = app_with_entry(tmp_path)
    d = app.state.daemon

    async def go():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://t") as c:
            secs = (await c.get("/history/h1/sections")).json()
            assert secs["said"] == "api: Done." and [x["title"] for x in secs["sections"]] == ["Summary", "Detail", "Next"]
            one = (await c.post("/history/h1/sections/2/summary")).json()["text"]
            assert one and (await c.get("/history/h1/sections")).json()["sections"][1]["said"] == one
            assert (await c.post("/history/h1/sections/9/summary")).status_code == 404
            r = (await c.post("/speak", json={"history_id": "h1", "parts": [
                {"kind": "said"}, {"kind": "section", "n": 2}, {"kind": "section", "n": 3}]})).json()
            assert [x["kind"] for x in r["clips"]] == ["said", "section", "section"] and r["clips"][0]["text"] == "api: Done."
            await asyncio.gather(*d.background)
            assert [x["audio_url"] for x in d.replays] == [x["audio_url"] for x in r["clips"]] and d.held
            t = (await c.get(r["clips"][1]["audio_url"] + "/timings")).json()
            assert t["text"] == "Detail. More detail here." and t["timings"]  # the heading is read too
            assert (await c.get("/clips/..%2Fhistory.db")).status_code == 404

    asyncio.run(go())


def test_release_stops_a_reading_being_queued(tmp_path):
    app = app_with_entry(tmp_path)
    d = app.state.daemon

    async def go():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://t") as c:
            await c.post("/speak", json={"history_id": "h1", "parts": [{"kind": "section", "n": n} for n in (1, 2, 3)]})
            await c.post("/release")
            await asyncio.gather(*d.background)
            assert d.replays == []

    asyncio.run(go())


def test_a_new_reading_replaces_the_one_before(tmp_path):
    app = app_with_entry(tmp_path)
    d = app.state.daemon

    async def go():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://t") as c:
            d.replay("announce", "/clips/t-announce-x", "parley is requesting permission")
            await c.post("/speak", json={"history_id": "h1", "parts": [{"kind": "section", "n": n} for n in (1, 2, 3)]})
            r = (await c.post("/speak", json={"history_id": "h1", "parts": [{"kind": "section", "n": 2}]})).json()
            await asyncio.gather(*d.background)
            assert [x["audio_url"] for x in d.replays] == ["/clips/t-announce-x", r["clips"][0]["audio_url"]]

    asyncio.run(go())


def test_release_while_the_first_clip_is_made_queues_nothing(tmp_path):
    app = app_with_entry(tmp_path)
    d = app.state.daemon
    made = d._synthesize

    async def esc_meanwhile(*args, **kw):
        d.release()  # Esc pressed while Kokoro works
        return await made(*args, **kw)

    d._synthesize = esc_meanwhile

    async def go():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://t") as c:
            r = (await c.post("/speak", json={"history_id": "h1", "parts": [{"kind": "section", "n": 1}]})).json()
            assert r["clips"] == [] and d.replays == []

    asyncio.run(go())

def test_thread_clips_and_section_clips_are_pruned(tmp_path):
    import os
    import time
    app = app_with_entry(tmp_path)
    d = app.state.daemon
    old = d.audio_dir / "t-abc-2-said.mp3"
    old.write_bytes(b"x")
    keep = d.audio_dir / "h-h1-s1.mp3"
    keep.write_bytes(b"x")
    os.utime(old, (time.time() - 40 * 86400,) * 2)
    assert d.prune_clips() == 1 and not old.exists() and keep.exists()
    json.dumps({})


def test_prepare_makes_summaries_and_clips_without_playing(tmp_path):
    """Background summaries: /prepare writes each section's summary and its MP3; nothing is queued,
    nothing is held, and a later /speak of the same summary reuses the clip."""
    app = app_with_entry(tmp_path)
    d = app.state.daemon

    async def go():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://t") as c:
            r = (await c.post("/prepare", json={"history_id": "h1", "parts": [
                {"kind": "section_summary", "n": 1}, {"kind": "section_summary", "n": 3}]})).json()
            assert [x["n"] for x in r["sections"]] == [1, 3] and all(x["text"] and x["clip"] for x in r["sections"])
            assert d.replays == [] and not d.held
            said = (await c.get("/history/h1/sections")).json()["sections"]
            assert said[0]["said"] == r["sections"][0]["text"] and said[1]["said"] == ""
            clips = sorted(p.name for p in d._audio_path("x").parent.glob("h-h1-ss*.mp3"))
            assert clips == ["h-h1-ss1.mp3", "h-h1-ss3.mp3"]
            spoken = (await c.post("/speak", json={"history_id": "h1", "parts": [{"kind": "section_summary", "n": 3}]})).json()
            assert spoken["clips"][0]["audio_url"] == "/clips/h-h1-ss3"
            bad = await c.post("/prepare", json={"history_id": "h1", "parts": [{"kind": "section", "n": 1}]})
            assert bad.status_code == 422
            assert (await c.post("/prepare", json={"history_id": "h1", "parts": [{"kind": "section_summary", "n": 9}]})).status_code == 404

    asyncio.run(go())
