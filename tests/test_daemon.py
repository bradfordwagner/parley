"""M2 parleyd API: enqueue, long-poll /next, /played, line building."""

from __future__ import annotations

import asyncio
import json

import httpx
import pytest

from parley.config import Settings
from parley.daemon import create_app, last_assistant_text, spoken_line
from parley.queue import Job

from conftest import FakeLLM, FakeTTS


@pytest.fixture
def app(tmp_path):
    # Kokoro down: M2 behaviour, every line spoken with say.
    return create_app(Settings(home=tmp_path, port=0, ttl=90, notify_ttl=600), FakeTTS(up=False), FakeLLM())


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


# --- M5: Kokoro -----------------------------------------------------------------


def kokoro_app(tmp_path, tts, llm=None):
    return create_app(Settings(home=tmp_path, port=0, ttl=90, notify_ttl=600), tts, llm or FakeLLM())


async def test_kokoro_clip_served_and_kept_when_played(tmp_path):
    tts = FakeTTS()
    app = kokoro_app(tmp_path, tts)
    async with client(app) as c:
        await c.post("/enqueue", json=body(text="Tests pass."))
        item = (await c.get("/next?wait=1")).json()
        assert item["audio_url"] == f"/audio/{item['id']}"
        clip = await c.get(item["audio_url"])
        assert clip.status_code == 200 and clip.headers["content-type"] == "audio/mpeg"
        assert clip.content == b"ID3fake-mp3:api: Tests pass."
        await c.post(f"/played/{item['id']}", json={"status": "ok"})
        assert (await c.get(item["audio_url"])).status_code == 404  # only the item in flight is served
    mp3 = tmp_path / "data/audio" / f"{item['id']}.mp3"
    assert mp3.exists()  # kept for replay history (M7)
    timings = json.loads(mp3.with_suffix(".json").read_text())
    assert timings["text"] == "api: Tests pass." and timings["timings"][0]["word"] == "api:"


async def test_kokoro_down_falls_back_to_say_without_losing_jobs(tmp_path):
    tts = FakeTTS(up=False)
    app = kokoro_app(tmp_path, tts)
    async with client(app) as c:
        for s in ("a", "b"):
            await c.post("/enqueue", json=body(s, text=f"Line {s}."))
        spoken = []
        for _ in range(2):
            item = (await c.get("/next?wait=1")).json()
            assert item["audio_url"] == ""
            spoken.append(item["text"])
            await c.post(f"/played/{item['id']}", json={"status": "say"})
        assert spoken == ["api: Line a.", "api: Line b."]
        tts.up = True  # Kokoro comes back: the next line uses it again
        await c.post("/enqueue", json=body("c", text="Line c."))
        item = (await c.get("/next?wait=1")).json()
        assert item["audio_url"]
    assert list((tmp_path / "data/audio").glob("*.mp3")) == [tmp_path / "data/audio" / f"{item['id']}.mp3"]


async def test_next_line_is_synthesized_while_current_plays(tmp_path):
    tts = FakeTTS()
    app = kokoro_app(tmp_path, tts)
    async with client(app) as c:
        await c.post("/enqueue", json=body("a", text="First."))
        await c.post("/enqueue", json=body("b", text="Second."))
        first = (await c.get("/next?wait=1")).json()
        await asyncio.sleep(0.05)
        assert tts.calls == ["api: First.", "api: Second."]  # second started before first was played
        await c.post(f"/played/{first['id']}", json={"status": "ok"})
        second = (await c.get("/next?wait=1")).json()
        assert second["audio_url"] and tts.calls == ["api: First.", "api: Second."]  # not synthesized twice


async def test_failed_play_discards_clip(tmp_path):
    app = kokoro_app(tmp_path, FakeTTS())
    async with client(app) as c:
        await c.post("/enqueue", json=body(text="Gone."))
        item = (await c.get("/next?wait=1")).json()
        await c.post(f"/played/{item['id']}", json={"status": "failed"})
    assert list((tmp_path / "data/audio").iterdir()) == []


async def test_stale_job_discards_prefetched_clip(tmp_path):
    app = kokoro_app(tmp_path, FakeTTS())
    daemon = app.state.daemon
    async with client(app) as c:
        await c.post("/enqueue", json=body("a", text="First."))
        await c.post("/enqueue", json=body("b", text="Second."))
        first = (await c.get("/next?wait=1")).json()
        await asyncio.sleep(0.05)
        daemon.spool.ttl_ms["stop"] = -1  # everything waiting is now stale
        await c.post(f"/played/{first['id']}", json={"status": "ok"})
        assert (await c.get("/next?wait=0.1")).status_code == 204
    assert [p.stem for p in (tmp_path / "data/audio").glob("*.mp3")] == [first["id"]]


async def test_unexpected_tts_error_falls_back_to_say(tmp_path):
    class BrokenTTS(FakeTTS):
        async def speak(self, text):
            raise RuntimeError("client closed")

    app = kokoro_app(tmp_path, BrokenTTS())
    async with client(app) as c:
        await c.post("/enqueue", json=body(text="Still spoken."))
        item = (await c.get("/next?wait=1")).json()
        assert item["audio_url"] == "" and item["text"] == "api: Still spoken."


def test_malformed_timestamps_are_estimated():
    from parley.tts import parse_timings

    assert parse_timings([{"word": "hi", "start_time": None, "end_time": 1}]) == []
    assert parse_timings("junk") == []
    assert parse_timings([{"word": "hi", "start_time": 0, "end_time": 0.5}]) == [{"word": "hi", "start": 0.0, "end": 0.5}]


async def test_health_reports_kokoro_state_live(tmp_path):
    tts = FakeTTS(up=True)
    app = kokoro_app(tmp_path, tts)
    async with client(app) as c:
        assert (await c.get("/health")).json()["tts"] == "up"
        tts.up = False
        assert (await c.get("/health")).json()["tts"] == "down"


# --- second M5 review: regressions ------------------------------------------------


async def test_prefetch_redone_when_line_changes(tmp_path):
    """A prefetched clip whose sentence changed (re-read transcript) is synthesized again."""
    t = tmp_path / "t.jsonl"

    def say_in_transcript(text):
        t.write_text(json.dumps({"type": "assistant", "message": {"content": [{"type": "text", "text": text}]}}))

    tts = FakeTTS()
    app = kokoro_app(tmp_path, tts)
    async with client(app) as c:
        await c.post("/enqueue", json=body("a", text="First."))
        say_in_transcript("Old line.")
        await c.post("/enqueue", json={**body("b", text=""), "transcript_path": str(t)})
        first = (await c.get("/next?wait=1")).json()
        await asyncio.sleep(0.05)
        assert "api: Old line." in tts.calls  # prefetched while A plays
        say_in_transcript("New line.")
        await c.post(f"/played/{first['id']}", json={"status": "ok"})
        second = (await c.get("/next?wait=1")).json()
        assert second["text"] == "api: New line."
        assert (await c.get(second["audio_url"])).content == b"ID3fake-mp3:api: New line."


async def test_enqueue_during_playback_prefetches(tmp_path):
    tts = FakeTTS()
    app = kokoro_app(tmp_path, tts)
    async with client(app) as c:
        await c.post("/enqueue", json=body("a", text="First."))
        await c.get("/next?wait=1")
        await c.post("/enqueue", json=body("b", text="Arrives mid-play."))
        await asyncio.sleep(0.05)
        assert tts.calls == ["api: First.", "api: Arrives mid-play."]


async def test_unspeakable_at_take_drops_prefetched_clip(tmp_path):
    t = tmp_path / "t.jsonl"
    t.write_text(json.dumps({"type": "assistant", "message": {"content": [{"type": "text", "text": "Speakable."}]}}))
    app = kokoro_app(tmp_path, FakeTTS())
    async with client(app) as c:
        await c.post("/enqueue", json=body("a", text="First."))
        await c.post("/enqueue", json={**body("b", text=""), "transcript_path": str(t)})
        first = (await c.get("/next?wait=1")).json()
        await asyncio.sleep(0.05)
        t.write_text(json.dumps({"type": "assistant", "message": {"content": [{"type": "text", "text": "```\ncode\n```"}]}}))
        await c.post(f"/played/{first['id']}", json={"status": "ok"})
        assert (await c.get("/next?wait=0.1")).status_code == 204
    assert [p.stem for p in (tmp_path / "data/audio").glob("*.mp3")] == [first["id"]]
    assert app.state.daemon.synth == {}


async def test_cancelled_synthesis_is_retried(tmp_path):
    tts = FakeTTS(delay=0.5)
    app = kokoro_app(tmp_path, tts)
    async with client(app) as c:
        await c.post("/enqueue", json=body(text="Retry me."))
        waiter = asyncio.create_task(c.get("/next?wait=2"))
        await asyncio.sleep(0.1)
        for _, task in list(app.state.daemon.synth.values()):
            task.cancel()
        r = await asyncio.wait_for(waiter, 5)
        assert r.status_code == 200 and r.json()["text"] == "api: Retry me."


def test_estimated_timings_match_kokoro_bitrate():
    from parley.tts import estimate_timings

    one_second_at_128k = 16000
    timings = estimate_timings("one two three four", one_second_at_128k)
    assert timings[-1]["end"] == pytest.approx(1.0, abs=0.01)


# --- M3: queue rules through the API ------------------------------------------------


async def test_rollup_through_api(tmp_path):
    app = kokoro_app(tmp_path, FakeTTS())
    async with client(app) as c:
        for r in ("api", "web", "dotfiles", "infra", "notes"):
            await c.post("/enqueue", json=body(r, repo=r, text=f"{r} done."))
        item = (await c.get("/next?wait=1")).json()
        assert item["kind"] == "rollup" and item["repo"] == ""
        # Same-millisecond arrivals from different sessions sort by session name, so check the set.
        assert item["text"].startswith("5 sessions finished: ")
        assert set(item["text"][21:-1].replace(" and ", ", ").split(", ")) == {"api", "web", "dotfiles", "infra", "notes"}
        assert (await c.get(item["audio_url"])).status_code == 200
        await c.post(f"/played/{item['id']}", json={"status": "ok"})
        assert (await c.get("/health")).json()["queued"] == 0
        assert (await c.get("/next?wait=0.1")).status_code == 204


async def test_notify_spoken_before_waiting_stops(tmp_path):
    app = kokoro_app(tmp_path, FakeTTS(up=False))
    async with client(app) as c:
        await c.post("/enqueue", json=body("a", repo="api", text="Done."))
        await c.post("/enqueue", json=body("b", repo="web", kind="notify", text="Claude needs your permission"))
        item = (await c.get("/next?wait=1")).json()
        assert item["text"] == "web needs you: Claude needs your permission"


async def test_coalesced_job_loses_its_prefetched_clip(tmp_path):
    tts = FakeTTS()
    app = kokoro_app(tmp_path, tts)
    async with client(app) as c:
        await c.post("/enqueue", json=body("x", text="Playing."))
        first = (await c.get("/next?wait=1")).json()
        await c.post("/enqueue", json=body("a", text="Old line from a."))
        await asyncio.sleep(0.05)  # prefetched while x plays
        await c.post("/enqueue", json=body("a", text="New line from a."))
        await c.post(f"/played/{first['id']}", json={"status": "ok"})
        second = (await c.get("/next?wait=1")).json()
        assert second["text"] == "api: New line from a."
    clips = sorted(p.stem for p in (tmp_path / "data/audio").glob("*.mp3"))
    assert clips == sorted([first["id"], second["id"]])  # the superseded prefetch is gone


async def test_rollup_discards_single_prefetches_of_covered_jobs(tmp_path):
    tts = FakeTTS()
    app = kokoro_app(tmp_path, tts)
    async with client(app) as c:
        await c.post("/enqueue", json=body("x", text="Playing."))
        first = (await c.get("/next?wait=1")).json()
        await c.post("/enqueue", json=body("a", repo="api", text="One."))
        await asyncio.sleep(0.05)  # single-line prefetch for a
        for r in ("b", "c", "d", "e"):
            await c.post("/enqueue", json=body(r, repo=r, text="Done."))
        await c.post(f"/played/{first['id']}", json={"status": "ok"})
        item = (await c.get("/next?wait=1")).json()
        assert item["kind"] == "rollup"
        await c.post(f"/played/{item['id']}", json={"status": "ok"})
    clips = sorted(p.stem for p in (tmp_path / "data/audio").glob("*.mp3"))
    assert clips == sorted([first["id"], item["id"]])


async def test_prefetched_rollup_redone_when_it_grows(tmp_path):
    tts = FakeTTS()
    app = kokoro_app(tmp_path, tts)
    async with client(app) as c:
        await c.post("/enqueue", json=body("x", text="Playing."))
        first = (await c.get("/next?wait=1")).json()
        for r in ("a", "b", "c", "d", "e"):
            await c.post("/enqueue", json=body(r, repo=r, text="Done."))
        await asyncio.sleep(0.05)
        assert any(t.startswith("5 sessions finished") for t in tts.calls)
        await c.post("/enqueue", json=body("f", repo="f", text="Done."))
        await asyncio.sleep(0.05)
        assert any(t.startswith("6 sessions finished") for t in tts.calls)  # redone while x still plays
        await c.post(f"/played/{first['id']}", json={"status": "ok"})
        item = (await c.get("/next?wait=1")).json()
        assert item["text"].startswith("6 sessions finished") and item["audio_url"]
        # The grown roll-up was synthesized once, ahead of time, not again at take.
        assert sum(t.startswith("6 sessions finished") for t in tts.calls) == 1


# --- M4: summary model in the pipeline ----------------------------------------------


async def test_model_line_spoken_and_logged_as_model(tmp_path, capsys):
    llm = FakeLLM(up=True, reply=lambda system, user: "api: Login tests are fixed and ready for review.")
    app = kokoro_app(tmp_path, FakeTTS(), llm)
    async with client(app) as c:
        await c.post("/enqueue", json=body(text="## Done\nFixed the flaky login test in `x.py`. More."))
        item = (await c.get("/next?wait=1")).json()
        assert item["text"] == "api: Login tests are fixed and ready for review."
        assert (await c.get(item["audio_url"])).content == b"ID3fake-mp3:api: Login tests are fixed and ready for review."
        await c.post(f"/played/{item['id']}", json={"status": "ok"})
    assert "parleyd: api stop model+kokoro" in capsys.readouterr().out


async def test_model_down_uses_trim_and_says_so_once(tmp_path, capsys):
    app = kokoro_app(tmp_path, FakeTTS(), FakeLLM(up=False))
    async with client(app) as c:
        for s in ("a", "b"):
            await c.post("/enqueue", json=body(s, text=f"Line {s}."))
            item = (await c.get("/next?wait=1")).json()
            assert item["text"] == f"api: Line {s}." and item["audio_url"]
            await c.post(f"/played/{item['id']}", json={"status": "ok"})
    out = capsys.readouterr().out
    assert out.count("trim+kokoro") == 2


async def test_notify_and_rollup_skip_the_model(tmp_path):
    llm = FakeLLM(up=True, reply="api: should not be used.")
    app = kokoro_app(tmp_path, FakeTTS(), llm)
    async with client(app) as c:
        await c.post("/enqueue", json=body("n", kind="notify", text="Claude needs your permission"))
        item = (await c.get("/next?wait=1")).json()
        assert item["text"] == "api needs you: Claude needs your permission"
        await c.post(f"/played/{item['id']}", json={"status": "ok"})
        for r in ("a", "b", "c", "d", "e"):
            await c.post("/enqueue", json=body(r, repo=r, text="Done."))
        item = (await c.get("/next?wait=1")).json()
        assert item["kind"] == "rollup"
    assert llm.calls == []


async def test_prefetch_with_model_down_is_redone_when_model_returns(tmp_path):
    llm = FakeLLM(up=False, reply="api: Summarized second line.")
    tts = FakeTTS()
    app = kokoro_app(tmp_path, tts, llm)
    async with client(app) as c:
        await c.post("/enqueue", json=body("a", text="First."))
        first = (await c.get("/next?wait=1")).json()
        await c.post("/enqueue", json=body("b", text="Second line, long version."))
        await asyncio.sleep(0.05)  # prefetched with the model down: plain trim
        llm.up = True
        await c.post(f"/played/{first['id']}", json={"status": "ok"})
        second = (await c.get("/next?wait=1")).json()
        assert second["text"] == "api: Summarized second line."


async def test_tts_retry_keeps_the_model_summary(tmp_path):
    llm = FakeLLM(up=True, reply="api: Summarized.")
    tts = FakeTTS(up=False)
    app = kokoro_app(tmp_path, tts, llm)
    async with client(app) as c:
        await c.post("/enqueue", json=body("a", text="First."))
        first = (await c.get("/next?wait=1")).json()
        await c.post("/enqueue", json=body("b", text="Second."))
        await asyncio.sleep(0.05)
        tts.up = True
        await c.post(f"/played/{first['id']}", json={"status": "say"})
        second = (await c.get("/next?wait=1")).json()
        assert second["audio_url"] and second["text"] == "api: Summarized."
    assert len(llm.calls) == 2  # one per line: the retry redid only the clip


async def test_summary_timeout_is_not_retried_at_take(tmp_path):
    """A slow model (timeout, not down) costs one attempt per line, not two."""
    from parley.llm import LLMError

    class SlowLLM(FakeLLM):
        async def chat(self, system, user, **kw):
            self.calls.append(user)
            raise LLMError("timed out after 4.0 s")  # not marked down

    llm = SlowLLM(up=True)
    app = kokoro_app(tmp_path, FakeTTS(), llm)
    async with client(app) as c:
        await c.post("/enqueue", json=body("a", text="First."))
        first = (await c.get("/next?wait=1")).json()
        await c.post("/enqueue", json=body("b", text="Second."))
        await asyncio.sleep(0.05)
        await c.post(f"/played/{first['id']}", json={"status": "ok"})
        second = (await c.get("/next?wait=1")).json()
        assert second["text"] == "api: Second."
    assert llm.calls.count("Second.") == 1


async def test_stale_summary_not_reused_when_line_changed(tmp_path):
    t = tmp_path / "t.jsonl"

    def transcript(text):
        t.write_text(json.dumps({"type": "assistant", "message": {"content": [{"type": "text", "text": text}]}}))

    llm = FakeLLM(up=True, reply=lambda system, user: f"api: Summary of {user.rstrip('.')}.")
    tts = FakeTTS(up=False)
    app = kokoro_app(tmp_path, tts, llm)
    async with client(app) as c:
        await c.post("/enqueue", json=body("a", text="First."))
        first = (await c.get("/next?wait=1")).json()
        transcript("Old message.")
        await c.post("/enqueue", json={**body("b", text=""), "transcript_path": str(t)})
        await asyncio.sleep(0.05)  # prefetched: model ok, Kokoro down
        transcript("New message.")
        tts.up = True
        await c.post(f"/played/{first['id']}", json={"status": "say"})
        second = (await c.get("/next?wait=1")).json()
        assert second["text"] == "api: Summary of New message."


# --- M6: mute and flush -------------------------------------------------------------


async def test_mute_drops_jobs_and_survives_restart(tmp_path, capsys):
    app = kokoro_app(tmp_path, FakeTTS())
    async with client(app) as c:
        assert (await c.post("/mute")).json() == {"muted": True}
        await c.post("/enqueue", json=body("a", text="Quiet please."))
        assert (await c.get("/next?wait=0.2")).status_code == 204
        assert (await c.get("/health")).json()["muted"] is True
        assert (await c.get("/health")).json()["queued"] == 0
    out = capsys.readouterr().out
    assert "api stop dropped" in out and out.rstrip().endswith("muted")
    app2 = kokoro_app(tmp_path, FakeTTS())  # a restarted parleyd stays muted
    async with client(app2) as c:
        assert (await c.get("/health")).json()["muted"] is True
        await c.post("/unmute")
        await c.post("/enqueue", json=body("b", text="Loud again."))
        assert (await c.get("/next?wait=1")).json()["text"] == "api: Loud again."


async def test_unmute_wakes_waiting_player(tmp_path):
    app = kokoro_app(tmp_path, FakeTTS())
    async with client(app) as c:
        await c.post("/mute")
        waiter = asyncio.create_task(c.get("/next?wait=3"))
        await asyncio.sleep(0.1)
        await c.post("/unmute")
        await c.post("/enqueue", json=body(text="Back."))
        r = await asyncio.wait_for(waiter, 2)
        assert r.json()["text"] == "api: Back."


async def test_flush_keeps_line_in_flight(tmp_path):
    app = kokoro_app(tmp_path, FakeTTS())
    async with client(app) as c:
        await c.post("/enqueue", json=body("a", text="Playing."))
        first = (await c.get("/next?wait=1")).json()
        for s in ("b", "c", "d"):
            await c.post("/enqueue", json=body(s, text="Waiting."))
        await asyncio.sleep(0.05)
        assert (await c.post("/flush")).json() == {"flushed": 3}
        assert (await c.post(f"/played/{first['id']}", json={"status": "ok"})).status_code == 200
        assert (await c.get("/next?wait=0.1")).status_code == 204
    assert [p.stem for p in (tmp_path / "data/audio").glob("*.mp3")] == [first["id"]]


async def test_no_prefetch_while_muted(tmp_path):
    llm = FakeLLM(up=True, reply="api: x.")
    tts = FakeTTS()
    app = kokoro_app(tmp_path, tts, llm)
    async with client(app) as c:
        await c.post("/enqueue", json=body("a", text="Playing."))
        first = (await c.get("/next?wait=1")).json()
        calls = len(tts.calls)
        await c.post("/mute")
        for s in ("b", "c"):
            await c.post("/enqueue", json=body(s, text="Unheard."))
        await asyncio.sleep(0.05)
        assert len(tts.calls) == calls and "Unheard." not in llm.calls
        await c.post(f"/played/{first['id']}", json={"status": "ok"})


# --- M7: history, hold, replay ------------------------------------------------------


async def play_one(c, sid, text, status="ok"):
    await c.post("/enqueue", json=body(sid, text=text))
    item = (await c.get("/next?wait=1")).json()
    await c.post(f"/played/{item['id']}", json={"status": status})
    return item


async def test_played_lines_are_recorded(tmp_path):
    app = kokoro_app(tmp_path, FakeTTS())
    async with client(app) as c:
        a = await play_one(c, "a", "## Done\nFirst line. With more detail after it.")
        b = await play_one(c, "b", "Second line.", status="say")
        hist = (await c.get("/history")).json()
        assert [h["id"] for h in hist] == [b["id"], a["id"]]  # newest first
        assert hist[1]["text"] == "api: First line." and hist[1]["has_audio"] and hist[1]["voice"] == "kokoro"
        assert not hist[0]["has_audio"] and hist[0]["voice"] == "say"
        entry = (await c.get(f"/history/{a['id']}")).json()
        assert "With more detail" in entry["original"] and entry["timings"][0]["word"] == "api:"
        assert (await c.get(f"/history/{a['id']}/audio")).content == b"ID3fake-mp3:api: First line."


async def test_line_is_in_history_while_it_plays(tmp_path):
    app = kokoro_app(tmp_path, FakeTTS())
    async with client(app) as c:
        await c.post("/enqueue", json=body("a", text="Playing now."))
        item = (await c.get("/next?wait=1")).json()
        hist = (await c.get("/history")).json()
        assert [h["id"] for h in hist] == [item["id"]] and hist[0]["text"] == "api: Playing now."
        started = hist[0]["played_at"]
        await c.post(f"/played/{item['id']}", json={"status": "say"})
        hist = (await c.get("/history")).json()
        assert [h["id"] for h in hist] == [item["id"]] and hist[0]["voice"] == "say"
        assert hist[0]["played_at"] == started  # keeps when it started


async def test_failed_line_leaves_no_history_row(tmp_path):
    app = kokoro_app(tmp_path, FakeTTS())
    async with client(app) as c:
        await c.post("/enqueue", json=body("a", text="Never plays."))
        item = (await c.get("/next?wait=1")).json()
        assert len((await c.get("/history")).json()) == 1
        await c.post(f"/played/{item['id']}", json={"status": "failed"})
        assert (await c.get("/history")).json() == []


async def test_restart_drops_the_row_of_a_line_that_never_finished(tmp_path):
    app = kokoro_app(tmp_path, FakeTTS())
    async with client(app) as c:
        await c.post("/enqueue", json=body("a", text="Cut off."))
        item = (await c.get("/next?wait=1")).json()
        assert [h["id"] for h in (await c.get("/history")).json()] == [item["id"]]
    app2 = kokoro_app(tmp_path, FakeTTS())  # parleyd restarted; the job is still queued
    async with client(app2) as c:
        assert (await c.get("/history")).json() == []


async def test_history_keeps_the_sessions_folder_and_transcript(tmp_path):
    app = kokoro_app(tmp_path, FakeTTS())
    async with client(app) as c:
        await c.post("/enqueue", json={**body("a", text="Done."), "cwd": "/w/api", "transcript_path": "/t/a.jsonl"})
        item = (await c.get("/next?wait=1")).json()
        await c.post(f"/played/{item['id']}", json={"status": "ok"})
        entry = (await c.get(f"/history/{item['id']}")).json()
        assert entry["cwd"] == "/w/api" and entry["transcript_path"] == "/t/a.jsonl"


async def test_failed_lines_are_not_recorded(tmp_path):
    app = kokoro_app(tmp_path, FakeTTS())
    async with client(app) as c:
        await play_one(c, "a", "Lost.", status="failed")
        assert (await c.get("/history")).json() == []


async def test_history_filters_and_search(tmp_path):
    app = kokoro_app(tmp_path, FakeTTS())
    async with client(app) as c:
        await c.post("/enqueue", json=body("a", repo="api", text="Fixed the pager."))
        i = (await c.get("/next?wait=1")).json(); await c.post(f"/played/{i['id']}", json={"status": "ok"})
        await c.post("/enqueue", json=body("w", repo="web", text="Renamed the page."))
        i = (await c.get("/next?wait=1")).json(); await c.post(f"/played/{i['id']}", json={"status": "ok"})
        assert [h["repo"] for h in (await c.get("/history?repo=web")).json()] == ["web"]
        assert [h["repo"] for h in (await c.get("/history?q=pager")).json()] == ["api"]


async def test_say_line_gets_a_clip_on_demand(tmp_path):
    tts = FakeTTS()
    app = kokoro_app(tmp_path, tts)
    async with client(app) as c:
        b = await play_one(c, "b", "Spoken with say.", status="say")
        r = await c.get(f"/history/{b['id']}/audio")
        assert r.status_code == 200 and r.content == b"ID3fake-mp3:api: Spoken with say."
        assert (await c.get(f"/history/{b['id']}/timings")).json()["timings"]
        tts.up = False
        assert (await c.get(f"/history/{b['id']}/audio")).status_code == 200  # cached now


async def test_full_message_synthesized_once(tmp_path):
    tts = FakeTTS()
    app = kokoro_app(tmp_path, tts)
    async with client(app) as c:
        a = await play_one(c, "a", "## Done\nFirst sentence. Second sentence with `code` in it.\n\n```\nx=1\n```")
        full = (await c.post(f"/history/{a['id']}/full")).json()
        assert full["text"] == "Done. First sentence. Second sentence with code in it."
        again = (await c.post(f"/history/{a['id']}/full")).json()
        assert again == full and tts.calls.count(full["text"]) == 1
        assert (await c.get(full["audio_url"])).content == b"ID3fake-mp3:" + full["text"].encode()


async def test_hold_pauses_live_lines_and_replay_goes_first(tmp_path):
    app = kokoro_app(tmp_path, FakeTTS())
    async with client(app) as c:
        a = await play_one(c, "a", "Earlier line.")
        await c.post("/hold")
        await c.post("/enqueue", json=body("b", text="Live line."))
        assert (await c.get("/next?wait=0.2")).status_code == 204  # held: live line waits
        await c.post(f"/replay/{a['id']}")
        r = (await c.get("/next?wait=1")).json()
        assert r["kind"] == "replay" and r["history_id"] == a["id"] and r["audio_url"] == f"/history/{a['id']}/audio"
        assert (await c.post(f"/played/{r['id']}", json={"status": "ok"})).status_code == 200
        assert len((await c.get("/history")).json()) == 1  # replays aren't recorded again
        await c.post("/release")
        assert (await c.get("/next?wait=1")).json()["text"] == "api: Live line."


async def test_hold_lapses_without_renewal(tmp_path, monkeypatch):
    import parley.daemon as d

    monkeypatch.setattr(d, "HOLD_S", 0.1)
    app = kokoro_app(tmp_path, FakeTTS())
    async with client(app) as c:
        await c.post("/hold")
        await c.post("/enqueue", json=body("b", text="Not stuck."))
        await asyncio.sleep(0.15)
        assert (await c.get("/next?wait=1")).json()["text"] == "api: Not stuck."


async def test_line_held_past_its_ttl_is_still_spoken(tmp_path):
    # A thread held the queue longer than the TTL: the line ages from the release, not its arrival.
    app = create_app(Settings(home=tmp_path, port=0, ttl=0.2, notify_ttl=600), FakeTTS(), FakeLLM())
    async with client(app) as c:
        await c.post("/hold")
        await c.post("/enqueue", json=body("b", text="Waited out the thread."))
        await asyncio.sleep(0.3)
        await c.post("/release")
        assert (await c.get("/next?wait=1")).json()["text"] == "api: Waited out the thread."


async def test_hold_does_not_revive_a_line_already_stale(tmp_path):
    # Nothing took the line before the hold (no player): it was stale before, and stays so.
    app = create_app(Settings(home=tmp_path, port=0, ttl=0.2, notify_ttl=600), FakeTTS(), FakeLLM())
    async with client(app) as c:
        await c.post("/enqueue", json=body("b", text="Too old."))
        await asyncio.sleep(0.3)
        await c.post("/hold")
        await c.post("/release")
        assert (await c.get("/next?wait=0.2")).status_code == 204


async def test_release_without_a_hold_does_not_reset_ages(tmp_path):
    app = create_app(Settings(home=tmp_path, port=0, ttl=0.2, notify_ttl=600), FakeTTS(), FakeLLM())
    async with client(app) as c:
        await c.post("/enqueue", json=body("b", text="Too old."))
        await asyncio.sleep(0.3)
        await c.post("/release")
        assert (await c.get("/next?wait=0.2")).status_code == 204


async def test_replay_full_message(tmp_path):
    app = kokoro_app(tmp_path, FakeTTS())
    async with client(app) as c:
        a = await play_one(c, "a", "One. Two.")
        await c.post(f"/replay/{a['id']}?full=true")
        r = (await c.get("/next?wait=1")).json()
        assert r["audio_url"] == f"/history/{a['id']}/full/audio" and r["text"] == "One. Two."


async def test_history_pruned_with_clips(tmp_path):
    import time as t

    from parley.history import History

    h = History(tmp_path)
    clip = tmp_path / "audio" / "old.mp3"
    clip.write_bytes(b"x"); clip.with_suffix(".json").write_text('{"timings": []}')
    (tmp_path / "audio" / "old.full.mp3").write_bytes(b"x")
    h.record(id="old", repo="api", session="s", kind="stop", via="trim", voice="kokoro", text="t", original="o",
             audio=clip, played_at=t.time() - 8 * 86400)
    h.record(id="new", repo="api", session="s", kind="stop", via="trim", voice="say", text="t", original="o", audio=None)
    assert h.prune(7) == 1
    assert [e.id for e in h.list()] == ["new"]
    assert list((tmp_path / "audio").iterdir()) == []


async def test_history_clear_deletes_the_lines_and_every_clip_of_theirs(tmp_path):
    app = kokoro_app(tmp_path, FakeTTS())
    audio = app.state.daemon.audio_dir
    async with client(app) as c:
        a = await play_one(c, "a", "First line.")
        b = await play_one(c, "b", "Second line.")
        mine = [f"{a['id']}.full", f"h-{a['id']}-said", f"h-{a['id']}-s1-v1.2", f"h-{a['id']}-ss2-v1.2-af_sky"]
        others = [f"h-{b['id']}-s1", f"h-{a['id']}-x-s1", "t-thread-1-abc-s1"]
        for stem in mine + others:
            for ext in ("mp3", "json"):
                (audio / f"{stem}.{ext}").write_text("{}")
        r = await c.post("/history/clear", json={"ids": [a["id"], "no-such-line"]})
        assert r.json() == {"cleared": 1}
        assert [h["id"] for h in (await c.get("/history")).json()] == [b["id"]]
        assert {p.name for p in audio.iterdir()} == {f"{s}.{x}" for s in [b["id"], *others] for x in ("mp3", "json")}


async def test_history_clear_finds_section_clips_of_an_id_with_other_characters(tmp_path):
    app = kokoro_app(tmp_path, FakeTTS())
    daemon = app.state.daemon
    line = "0000000000001-" + "s" * 64 + "~0001"  # same session and ms as another; too long for a clip name as it is
    async with client(app) as c:
        daemon.history.record(id=line, repo="api", session="s", kind="stop", via="trim", voice="say",
                              text="One.", original="One. Two.", audio=None)
        r = await c.post("/speak", json={"history_id": line, "parts": [{"kind": "section", "n": 1}]})
        assert (daemon.audio_dir / f"{r.json()['clips'][0]['key']}.mp3").exists()
        assert (await c.post("/history/clear", json={"ids": [line]})).json() == {"cleared": 1}
        assert list(daemon.audio_dir.iterdir()) == []


@pytest.mark.parametrize("make", [
    lambda c, i: c.get(f"/history/{i}/timings"),
    lambda c, i: c.post(f"/history/{i}/full"),
    lambda c, i: c.post("/prepare", json={"history_id": i, "parts": [{"kind": "section_summary", "n": 1}]}),
    lambda c, i: c.post("/speak", json={"history_id": i, "parts": [{"kind": "section", "n": 1}]}),
])
async def test_a_clip_being_made_when_its_line_is_cleared_is_not_kept(tmp_path, monkeypatch, make):
    app = kokoro_app(tmp_path, FakeTTS())
    daemon = app.state.daemon
    async with client(app) as c:
        a = await play_one(c, "a", "First line. More of it.", status="say")
        speak, started, go = daemon.tts.speak, asyncio.Event(), asyncio.Event()

        async def slow(*args, **kw):
            started.set()
            await go.wait()
            return await speak(*args, **kw)

        monkeypatch.setattr(daemon.tts, "speak", slow)
        making = asyncio.create_task(make(c, a["id"]))
        await asyncio.wait_for(started.wait(), 5)
        assert (await c.post("/history/clear", json={"ids": [a["id"]]})).json() == {"cleared": 1}
        go.set()
        assert (await making).status_code in (404, 503)
        assert list(daemon.audio_dir.iterdir()) == [] and daemon.section_said == {}


async def test_a_clear_that_fails_half_way_can_be_run_again(tmp_path, monkeypatch):
    app = kokoro_app(tmp_path, FakeTTS())
    history = app.state.daemon.history
    async with client(app) as c:
        a = await play_one(c, "a", "First line.")
        unlink = history.unlink_lines

        def fail(lines):
            raise PermissionError("no")

        monkeypatch.setattr(history, "unlink_lines", fail)
        with pytest.raises(PermissionError):
            await c.post("/history/clear", json={"ids": [a["id"]]})
        assert (await c.get(f"/history/{a['id']}/audio")).status_code == 200  # still there, and whole
        monkeypatch.setattr(history, "unlink_lines", unlink)
        assert (await c.post("/history/clear", json={"ids": [a["id"]]})).json() == {"cleared": 1}
        assert list(app.state.daemon.audio_dir.iterdir()) == []


async def test_history_clear_leaves_the_line_being_spoken(tmp_path):
    app = kokoro_app(tmp_path, FakeTTS())
    async with client(app) as c:
        await c.post("/enqueue", json=body("a", text="First line."))
        item = (await c.get("/next?wait=1")).json()
        assert (await c.post("/history/clear", json={"ids": [item["id"]]})).json() == {"cleared": 0}
        assert (await c.get(item["audio_url"])).status_code == 200
        await c.post(f"/played/{item['id']}", json={"status": "ok"})
        assert (await c.post("/history/clear", json={"ids": [item["id"]]})).json() == {"cleared": 1}
        assert (await c.get("/history")).json() == []


# --- lead-in silence -----------------------------------------------------------------


async def test_kokoro_gets_a_lead_in_pause_and_text_tags_are_removed():
    import base64

    from parley.tts import Kokoro

    sent = {}

    def handler(request):
        sent.update(json.loads(request.read()))
        return httpx.Response(200, json={"audio": base64.b64encode(b"mp3").decode(),
                                         "timestamps": [{"word": "api", "start_time": 0.35, "end_time": 0.6}]})

    k = Kokoro("http://kokoro", lead_in=0.35)
    k._client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    speech = await k.speak("api: [pause:9s]Done.")
    assert sent["input"] == "[pause:0.35s]api: Done."
    assert speech.timings[0]["start"] == 0.35  # Kokoro's timings already include the pause
    k.lead_in = 0
    await k.speak("api: Done.")
    assert sent["input"] == "api: Done."
    await k.close()


async def test_concurrent_full_requests_synthesize_once(tmp_path):
    tts = FakeTTS(delay=0.1)
    app = kokoro_app(tmp_path, tts)
    async with client(app) as c:
        a = await play_one(c, "a", "One. Two.")
        n = len(tts.calls)
        r1, r2 = await asyncio.gather(c.post(f"/history/{a['id']}/full"), c.post(f"/replay/{a['id']}?full=true"))
        assert r1.status_code == 200 and r2.status_code == 200
        assert len(tts.calls) == n + 1


def test_synth_timeout_grows_with_text():
    from parley.tts import TIMEOUT_S, synth_timeout

    assert synth_timeout("short line") == TIMEOUT_S
    assert synth_timeout("x" * 4000) == 200


def test_parleyd_refuses_to_start_with_a_bad_granted_folder(tmp_path, monkeypatch):
    from parley import daemon
    from parley.config import Settings

    home = tmp_path / "hosthome"
    (home / ".ssh").mkdir(parents=True)
    (home / "src").mkdir()
    monkeypatch.setenv("PARLEY_HOST_HOME", str(home))
    s = Settings(home=tmp_path / "parley", port=7777, ttl=90, notify_ttl=600)
    s.home.mkdir()
    (s.home / "roots").write_text(f"{home / 'src'}\n")
    assert daemon.check_roots(s) == [(home / "src").resolve()]
    (s.home / "roots").write_text(f"{home / 'src'}\n{home / '.ssh'}\n")
    with pytest.raises(SystemExit, match="refusing to start"):
        daemon.check_roots(s)


def test_trim_logs_keeps_the_tail_at_a_line_start(tmp_path):
    from parley.daemon import trim_logs

    big = tmp_path / "kokoro.log"
    big.write_bytes(b"".join(b"line %04d\n" % i for i in range(1000)))  # 10 bytes a line
    small = tmp_path / "player.log"
    small.write_bytes(b"ok\n")
    assert trim_logs(tmp_path, max_bytes=95) == ["kokoro.log"]
    assert big.read_bytes() == b"".join(b"line %04d\n" % i for i in range(991, 1000))
    assert small.read_bytes() == b"ok\n"
    assert trim_logs(tmp_path / "missing") == []


def test_trim_logs_keeps_a_line_that_starts_exactly_at_the_cut(tmp_path):
    from parley.daemon import trim_logs

    big = tmp_path / "kokoro.log"
    big.write_bytes(b"".join(b"line %04d\n" % i for i in range(1000)))
    assert trim_logs(tmp_path, max_bytes=90) == ["kokoro.log"]
    assert big.read_bytes() == b"".join(b"line %04d\n" % i for i in range(991, 1000))


def test_log_to_file_stamps_each_line(tmp_path, monkeypatch):
    import io
    import sys

    from parley.daemon import log_to_file

    out, err = io.StringIO(), io.StringIO()
    monkeypatch.setattr(sys, "stdout", out)
    monkeypatch.setattr(sys, "stderr", err)
    path = log_to_file(Settings(home=tmp_path, port=0, ttl=90, notify_ttl=600))
    print("parleyd: api stop dropped stale", flush=True)
    sys.stdout.write("two ")
    sys.stdout.write("parts\n")
    print("oops", file=sys.stderr, flush=True)
    sys.stdout.file.fh.close()
    assert out.getvalue() == "parleyd: api stop dropped stale\ntwo parts\n" and err.getvalue() == "oops\n"
    lines = path.read_text().splitlines()
    assert [ln.split(" ", 1)[1] for ln in lines] == ["parleyd: api stop dropped stale", "two parts", "oops"]
    assert all(ln[:4].isdigit() and "T" in ln.split(" ", 1)[0] for ln in lines)
