"""The Qwen voice server without MLX: a scripted model behind the real HTTP API and parley's client."""

from __future__ import annotations

import base64
import json
import shutil
import threading
import time
import urllib.error
import urllib.request

import pytest

from parley import qwen_server as q


class FakeModel:
    """Half a second of sound per chunk, one span per word. `hold` keeps a chunk from finishing."""

    voices = ["aiden", "ryan"]

    def __init__(self):
        self.said: list[tuple[str, str]] = []
        self.hold = threading.Event()
        self.hold.set()
        self.timings = True

    def say(self, text, voice):
        self.said.append((text, voice))
        assert self.hold.wait(10)
        if "boom" in text:
            raise RuntimeError("boom")
        words = text.split()
        step = 0.5 / len(words)
        return b"\1\0" * (q.RATE // 2), [(w, i * step, (i + 1) * step) for i, w in enumerate(words)] if self.timings else []


@pytest.fixture
def served(monkeypatch):
    clips = []
    monkeypatch.setattr(q, "encode", lambda pcm, speed: clips.append((pcm, speed)) or b"mp3")
    model = FakeModel()
    worker = q.Worker(lambda: model)
    server = q.Server(0, "qwen-0.6b", worker)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield server, worker, model, clips, f"http://127.0.0.1:{server.server_address[1]}"
    model.hold.set()
    server.shutdown()
    server.server_close()


def call(url, body=None):
    req = urllib.request.Request(url, data=None if body is None else json.dumps(body).encode())
    try:
        with urllib.request.urlopen(req, timeout=10) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as exc:
        return exc.code, json.loads(exc.read())


def until(cond):
    end = time.monotonic() + 5
    while not cond():
        assert time.monotonic() < end, "timed out"
        time.sleep(0.01)


def test_health_waits_for_the_model(served):
    _, worker, _, _, url = served
    assert call(f"{url}/health") == (503, {"status": "loading", "voice_model": "qwen-0.6b"})
    assert call(f"{url}/dev/captioned_speech", {"input": "Hi."})[0] == 503
    worker.start()
    assert worker.ready.wait(5)
    assert call(f"{url}/health") == (200, {"status": "healthy", "voice_model": "qwen-0.6b"})
    assert call(f"{url}/v1/audio/voices")[1]["voices"][0] == {"id": "aiden", "language": "English"}


def test_lead_in_speed_and_word_times(served):
    _, worker, model, clips, url = served
    worker.start()
    worker.ready.wait(5)
    status, out = call(f"{url}/dev/captioned_speech",
                       {"input": "[pause:0.35s]api: done.", "voice": "ryan", "speed": 1.25, "model": "kokoro"})
    assert status == 200 and base64.b64decode(out["audio"]) == b"mp3"
    assert model.said == [("api: done.", "ryan")]  # the pause tag is never read out
    pcm, speed = clips[0]
    assert speed == 1.25 and len(pcm) / 2 / q.RATE == pytest.approx(0.35 * 1.25 + 0.5)
    assert [t["word"] for t in out["timestamps"]] == ["api:", "done."]
    assert out["timestamps"][0]["start_time"] == pytest.approx(0.35)  # as asked, at any speed
    assert out["timestamps"][1]["end_time"] == pytest.approx(0.35 + 0.5 / 1.25)


def test_another_models_voice_is_spoken_in_the_default_one(served):
    _, worker, model, _, url = served
    worker.start()
    worker.ready.wait(5)
    assert call(f"{url}/dev/captioned_speech", {"input": "Hi.", "voice": "af_heart"})[0] == 200
    assert model.said[-1][1] == "aiden"


def test_a_live_line_gets_in_between_the_chunks_of_a_long_reading(served):
    _, worker, model, _, url = served
    worker.start()
    worker.ready.wait(5)
    model.hold.clear()
    long = " ".join(f"Sentence number {i} goes on for a little while longer." for i in range(20))
    got = {}
    a = threading.Thread(target=lambda: got.update(long=call(f"{url}/dev/captioned_speech", {"input": long})))
    a.start()
    until(lambda: len(model.said) == 1)
    b = threading.Thread(target=lambda: got.update(line=call(f"{url}/dev/captioned_speech", {"input": "api: done."})))
    b.start()
    until(lambda: worker.jobs.qsize() == 1)
    model.hold.set()
    a.join(10)
    b.join(10)
    assert got["long"][0] == got["line"][0] == 200
    assert [t for t, _ in model.said].index("api: done.") == 1 and len(model.said) > 3
    words = got["long"][1]["timestamps"]
    assert len(words) == len(long.split()) and [w["start_time"] for w in words] == sorted(w["start_time"] for w in words)


def test_a_reading_nobody_waits_for_stops_at_the_next_chunk(served):
    import socket
    server, worker, model, _, url = served
    worker.start()
    worker.ready.wait(5)
    model.hold.clear()
    body = json.dumps({"input": " ".join(["This is one sentence of many."] * 60)}).encode()
    c = socket.create_connection(server.server_address)
    c.sendall(b"POST /dev/captioned_speech HTTP/1.0\r\nContent-Length: %d\r\n\r\n" % len(body) + body)
    until(lambda: len(model.said) == 1)
    c.close()
    time.sleep(0.05)
    model.hold.set()
    assert call(f"{url}/dev/captioned_speech", {"input": "api: done."})[0] == 200
    assert len(model.said) <= 3  # the chunk under way, at most one more, and the line


@pytest.mark.parametrize("body", [{}, {"input": "  "}, {"input": "[pause:0.35s]"}, {"input": "x", "speed": 9},
                                  {"input": "x", "speed": float("nan")}, [1]])
def test_bad_requests_are_refused(served, body):
    _, worker, model, _, url = served
    worker.start()
    worker.ready.wait(5)
    assert call(f"{url}/dev/captioned_speech", body)[0] == 422 and model.said == []


def test_a_failed_clip_is_an_error_and_the_next_one_works(served):
    _, worker, model, _, url = served
    worker.start()
    worker.ready.wait(5)
    assert call(f"{url}/dev/captioned_speech", {"input": "boom"})[0] == 500
    model.timings = False
    assert call(f"{url}/dev/captioned_speech", {"input": "Fine."}) == (
        200, {"audio": base64.b64encode(b"mp3").decode(), "audio_format": "audio/mpeg", "timestamps": []})


async def test_parleys_client_speaks_to_it(served):
    from parley.tts import Kokoro
    _, worker, model, _, url = served
    worker.start()
    worker.ready.wait(5)
    k = Kokoro(url, lead_in=0.35)
    try:
        assert await k.ping() and await k.voices() == ["aiden", "ryan"]
        speech = await k.speak("api: tests pass.", voice="aiden")
        assert speech.audio == b"mp3" and [t["word"] for t in speech.timings] == ["api:", "tests", "pass."]
    finally:
        await k.close()


def test_chunks_keep_every_word_in_sentences():
    text = "One two. Three four five! " * 30 + "x" * 700 + " tail"
    parts = q.chunks(text, 120)
    assert " ".join(parts).split() == text.split()
    assert all(len(p) <= 120 for p in parts if "xxx" not in p)
    assert q.chunks("api: done.") == ["api: done."] and q.chunks("  ") == []


def test_aligned_words_get_their_punctuation_back():
    spans = [("its", 0.0, 0.1), ("done", 0.1, 0.2)]
    assert q.with_punctuation('"its" — done.', spans) == [('"its"', 0.0, 0.1), ("done.", 0.1, 0.2)]
    assert q.with_punctuation("its done now", spans) == spans  # not one to one: keep what was aligned
    assert q.spans_ok(spans, 0.2)
    assert not q.spans_ok([], 1) and not q.spans_ok([("a", 0.5, 0.6), ("b", 0.1, 0.2)], 1) and not q.spans_ok([("a", 0, 9)], 1)


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="needs ffmpeg")
def test_encode_makes_mp3_at_kokoros_bitrate():
    from parley.tts import estimate_timings
    for speed, seconds in ((1.0, 2.0), (2.0, 1.0), (4.0, 0.5), (0.25, 8.0)):
        mp3 = q.encode(q.silence(2.0), speed)
        assert mp3[:3] == b"ID3" or mp3[0] == 0xFF
        assert estimate_timings("word", len(mp3))[-1]["end"] == pytest.approx(seconds, abs=0.15)
