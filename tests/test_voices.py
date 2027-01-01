"""Voice picker: grouping, the quotes, and parleyd's /voice."""

import httpx

from conftest import FakeLLM, FakeTTS
from parley import voice_models, voices
from parley.config import Settings
from parley.daemon import create_app


def test_groups_follow_kokoro_naming_and_keep_american_first():
    g = voices.groups(["bf_emma", "am_adam", "af_heart", "af_bella", "zf_xiaobei", "weird"])
    assert [k for k, _ in g] == ["af", "am", "bf", "zf", "other"]
    assert dict(g)["af"] == ["af_bella", "af_heart"]
    assert voices.group_label("bf") == "British English, female"
    assert voices.group_label("other") == "Other voices"
    assert voices.voice_label("af_heart") == "heart" and voices.voice_label("weird") == "weird"


def test_quotes_include_gollums_pockets_and_the_litany_against_fear_and_attribute_every_line():
    assert any("pocketses" in text for text, _ in voices.QUOTES)
    assert any(text.startswith("I must not fear") for text, _ in voices.QUOTES)
    assert not any("precious" in text.lower() for text, _ in voices.QUOTES)
    assert len(voices.QUOTES) >= 5 and all(text and who for text, who in voices.QUOTES)


def make(tmp_path, tts=None):
    s = Settings(home=tmp_path / "parley", port=0, ttl=90, notify_ttl=600)
    app = create_app(s, tts or FakeTTS(), FakeLLM())
    return app, httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://t")


async def test_pick_a_voice_lists_sets_and_survives_a_restart(tmp_path):
    app, c = make(tmp_path)
    r = (await c.get("/voice")).json()
    assert r["voice"] == "af_heart" and "bm_george" in r["voices"]
    r = await c.put("/voice", json={"voice": "bm_george"})
    assert r.status_code == 200 and app.state.daemon.tts.voice == "bm_george"
    assert (tmp_path / "parley" / "data" / "voice").read_text().strip() == "bm_george"
    app2, _ = make(tmp_path)  # restart
    assert app2.state.daemon.tts.voice == "bm_george" and app2.state.daemon.default_voice == "af_heart"


async def test_unknown_voice_and_a_stopped_kokoro_are_refused(tmp_path):
    app, c = make(tmp_path)
    assert (await c.put("/voice", json={"voice": "nope"})).status_code == 409
    assert app.state.daemon.tts.voice == "af_heart" and not (tmp_path / "parley" / "data" / "voice").exists()
    _, down = make(tmp_path / "x", FakeTTS(up=False))
    assert (await down.get("/voice")).json()["voices"] == []
    assert (await down.put("/voice", json={"voice": "af_bella"})).status_code == 409


def test_kokoro_voice_list_may_be_objects_or_names():
    from parley.tts import parse_voices
    got = parse_voices([{"id": "af_heart", "name": "af_heart", "overall_grade": "A", "target_quality": "A", "junk": 1},
                        {"id": "am_adam"}, "bf_emma", {"name": "x"}, 3])
    assert got == {"af_heart": {"overall_grade": "A", "target_quality": "A"}, "am_adam": {}, "bf_emma": {}}


async def test_voice_list_carries_ratings_and_a_sample_speaks_in_the_asked_voice_without_picking_it(tmp_path):
    tts = FakeTTS()
    app, c = make(tmp_path, tts)
    d = app.state.daemon
    got = (await c.get("/voice")).json()
    assert got["info"]["af_heart"]["overall_grade"] == "A" and got["info"]["bf_emma"] == {}
    r = await c.post("/sample", json={"voice": "bm_george", "text": "My   precious."})
    assert r.status_code == 200 and r.json()["text"] == "My precious."
    assert tts.voices_used == ["bm_george"] and d.tts.voice == "af_heart"  # spoken in it, not picked
    assert d.replays and d.replays[-1]["history_id"] == "announce" and d.held_until > 0
    assert (await c.get(r.json()["audio_url"])).status_code == 200
    assert (await c.post("/sample", json={"voice": "nope", "text": "x"})).status_code == 409
    assert (await c.post("/sample", json={"voice": "af_heart", "text": "  "})).status_code == 422


def test_rating_markup_shows_grade_quality_and_hours_or_says_unrated():
    assert "A-" in voices.rating({"overall_grade": "A-", "target_quality": "A", "training_duration": "H hours"})
    assert "target A" in voices.rating({"overall_grade": "A-", "target_quality": "A", "training_duration": "H hours"})
    assert "trained H hours" in voices.rating({"overall_grade": "C", "training_duration": "H hours"})
    assert "unrated" in voices.rating({})


QWEN = ["aiden", "ryan", "uncle_fu"]


async def test_each_voice_model_keeps_its_own_voice(tmp_path):
    tts = FakeTTS()
    app, c = make(tmp_path, tts)
    d = app.state.daemon
    await c.put("/voice", json={"voice": "bm_george"})
    voice_models.pick(d.settings.data, "qwen-0.6b")  # `parley voice`, on the host: no restart of parleyd
    tts.voice_names = QWEN
    r = (await c.get("/voice")).json()
    assert (r["model"], r["voice"], r["default"]) == ("qwen-0.6b", "aiden", "aiden")
    await d._synthesize("x", "Hello.")
    assert tts.voices_used[-1] == "aiden"  # never a Kokoro voice
    assert (await c.put("/voice", json={"voice": "bm_george"})).status_code == 409
    assert (await c.put("/voice", json={"voice": "ryan"})).json()["voice"] == "ryan"
    assert (await c.get("/health")).json()["voice_model"] == "qwen-0.6b"
    voice_models.pick(d.settings.data, "kokoro")
    await d._synthesize("x", "Hello.")
    assert d.voice == "bm_george" and tts.voices_used[-1] == "bm_george"
    app2, _ = make(tmp_path)  # restart
    assert app2.state.daemon.voice == "bm_george"
    voice_models.pick(d.settings.data, "qwen-1.7b")
    assert app2.state.daemon.voice == "ryan"


async def test_a_switch_never_replays_the_other_models_clips(tmp_path):
    app, c = make(tmp_path)
    d = app.state.daemon
    d.history.record(id="h1", repo="api", session="s", kind="stop", via="model", voice="kokoro", text="api: Done.",
                     original="# One\n\nFirst part.\n\n# Two\n\nSecond part.", audio=None)
    body = {"history_id": "h1", "parts": [{"kind": "section", "n": 1}]}
    keys = []
    for model in voice_models.MODELS:
        voice_models.pick(d.settings.data, model)
        keys.append((await c.post("/speak", json=body)).json()["clips"][0]["key"])
    assert len(set(keys)) == 3 and not keys[0].endswith("af_heart")
    assert keys[1].endswith("-qwen-0.6b-aiden")
    assert (await c.post("/history/clear", json={"ids": ["h1"]})).json() == {"cleared": 1}
    assert not list(d.audio_dir.glob("h-*"))  # all three models' clips go with the line


async def test_history_names_the_model_that_spoke(tmp_path):
    app, c = make(tmp_path)
    voice_models.pick(app.state.daemon.settings.data, "qwen-0.6b")
    await c.post("/enqueue", json={"session": "s", "repo": "api", "kind": "stop", "text": "Done."})
    item = (await c.get("/next", params={"wait": 1})).json()
    await c.post(f"/played/{item['id']}", json={"status": "ok"})
    line = (await c.get("/history")).json()[0]
    assert line["voice"] == "qwen-0.6b" and line["has_audio"]


def test_rating_shows_a_qwen_voices_language():
    assert "English" in voices.rating({"language": "English"}) and "unrated" not in voices.rating({"language": "English"})


async def test_a_line_made_before_a_switch_is_credited_to_the_model_that_made_it(tmp_path):
    app, c = make(tmp_path)
    d = app.state.daemon
    for s in ("a", "b"):
        await c.post("/enqueue", json={"session": s, "repo": "api", "kind": "stop", "text": f"Done {s}."})
    first = (await c.get("/next", params={"wait": 1})).json()
    await next(iter(t for k, (_, t) in d.synth.items() if k != first["id"]))  # the second is ready, by Kokoro
    voice_models.pick(d.settings.data, "qwen-0.6b")
    await c.post(f"/played/{first['id']}", json={"status": "ok"})
    second = (await c.get("/next", params={"wait": 1})).json()
    await c.post(f"/played/{second['id']}", json={"status": "ok"})
    assert {h["voice"] for h in (await c.get("/history")).json()} == {"kokoro"}


async def test_a_clip_made_after_a_switch_is_not_kept_for_the_old_voice(tmp_path):
    tts = FakeTTS()
    app, c = make(tmp_path, tts)
    d = app.state.daemon
    d.history.record(id="h1", repo="api", session="s", kind="stop", via="model", voice="kokoro", text="api: Done.",
                     original="## One\n\n" + "First part is here. " * 12 + "\n\n## Two\n\n" + "Second part is here. " * 12, audio=None)
    real, switched = tts.speak, []

    async def speak(text, **kw):  # the switch lands after the first clip of the reading
        out = await real(text, **kw)
        if not switched:
            switched.append(voice_models.pick(d.settings.data, "qwen-0.6b"))
        return out

    tts.speak = speak
    body = {"history_id": "h1", "parts": [{"kind": "section", "n": 1}, {"kind": "section", "n": 2}]}
    await c.post("/speak", json=body)
    for t in list(d.background):
        await t
    assert tts.voices_used == ["af_heart", "aiden"]
    voice_models.pick(d.settings.data, "kokoro")
    for _ in range(2):  # Kokoro again: the second section is remade once, the first was Kokoro's all along
        await c.post("/speak", json=body)
        for t in list(d.background):
            await t
    assert tts.voices_used == ["af_heart", "aiden", "af_heart"]


async def test_a_full_message_is_read_in_the_voice_in_use(tmp_path):
    tts = FakeTTS()
    app, c = make(tmp_path, tts)
    d = app.state.daemon
    d.history.record(id="h1", repo="api", session="s", kind="stop", via="model", voice="kokoro", text="api: Done.",
                     original="The whole message.", audio=None)
    await c.post("/history/h1/full")
    voice_models.pick(d.settings.data, "qwen-0.6b")
    await c.post("/history/h1/full")
    await c.post("/history/h1/full")
    assert tts.voices_used == ["af_heart", "aiden"]
    voice_models.pick(d.settings.data, "kokoro")
    tts.up = False
    assert (await c.post("/history/h1/full")).status_code == 200  # no server: the clip there is still plays
