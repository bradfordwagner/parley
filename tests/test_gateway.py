"""Threads on an AI gateway (LiteLLM-style): auth, model names, no MLX-only fields, switching
backends mid-thread, and summaries from the model the thread runs on.

One fake stands in for both servers, told apart by host: `mlx` behaves like mlx_lm.server
(one model, "default_model", Qwen's chat_template_kwargs), `gw` like a LiteLLM proxy (bearer
key, named models, /model/info, and a 400 for parameters it doesn't know)."""

from __future__ import annotations

import asyncio
import json

import httpx
import pytest

from parley import threads
from parley.config import Settings
from test_threads import world  # noqa: F401  the same host home, granted repo and transcript

KEY = "sk-test"
GW_MODELS = {"big-model": 200_000, "mid-model": 64_000}
GW_PRICES = {"big-model": (3e-6, 15e-6)}  # mid-model has no price: "not listed"


class FakeServers:
    def __init__(self):
        self.requests: list[tuple[str, str, dict, dict]] = []  # (host, path, headers, body)
        self.replies: dict[str, list[str]] = {"mlx": [], "gw": []}

    def _sse(self, text: str) -> httpx.Response:
        chunks = [{"choices": [{"delta": {"content": text}}]},
                  {"choices": [{"delta": {}, "finish_reason": "stop"}]},
                  {"choices": [], "usage": {"prompt_tokens": 42}}]
        return httpx.Response(200, text="".join(f"data: {json.dumps(c)}\n\n" for c in chunks) + "data: [DONE]\n\n")

    def __call__(self, r: httpx.Request) -> httpx.Response:
        host, path = r.url.host, r.url.path
        body = json.loads(r.content) if r.content else {}
        self.requests.append((host, path, dict(r.headers), body))
        if host == "gw":
            if r.headers.get("authorization") != f"Bearer {KEY}":
                return httpx.Response(401, json={"error": "no key"})
            if path == "/v1/models":
                return httpx.Response(200, json={"data": [{"id": m} for m in GW_MODELS]})
            if path == "/model/info":
                return httpx.Response(200, json={"data": [
                    {"model_name": m, "model_info": {"max_input_tokens": w, **(
                        {"input_cost_per_token": GW_PRICES[m][0], "output_cost_per_token": GW_PRICES[m][1]}
                        if m in GW_PRICES else {})}} for m, w in GW_MODELS.items()]})
            if path == "/v1/chat/completions":
                if "chat_template_kwargs" in body or body.get("model") not in GW_MODELS:
                    return httpx.Response(400, json={"error": "UnsupportedParamsError"})
        elif host == "mlx":
            if path == "/v1/models":
                return httpx.Response(200, json={"data": [{"id": "mlx-community/Qwen3.5-9B-MLX-8bit"}]})
            if path == "/v1/chat/completions" and (body.get("model") != "default_model" or "chat_template_kwargs" not in body):
                return httpx.Response(400)
        if path != "/v1/chat/completions":
            return httpx.Response(404)
        text = self.replies[host].pop(0)
        if body.get("stream"):
            return self._sse(text)
        return httpx.Response(200, json={"choices": [{"message": {"content": text}}]})

    def gateway_chats(self) -> list[dict]:
        return [b for h, p, _, b in self.requests if h == "gw" and p == "/v1/chat/completions"]


def settings(tmp_path, **kw) -> Settings:
    base = dict(home=tmp_path / "parley", port=0, ttl=90, notify_ttl=600,
                thread_url="http://mlx:8892", thread_model="mlx-community/Qwen3.5-9B-MLX-8bit",
                gateway_url="http://gw:4000", gateway_api_key=KEY)
    return Settings(**{**base, **kw})


def make_app(tmp_path, world, **kw):
    from conftest import FakeLLM, FakeTTS
    from parley.daemon import create_app

    app = create_app(settings(tmp_path, **kw), FakeTTS(), FakeLLM())
    d = app.state.daemon
    fake = FakeServers()
    d.backends.transport = httpx.MockTransport(fake)
    d.engine.granted_fn = d.granted = lambda: world["granted"]
    d.history.record(id="h1", repo="api", session="s", kind="stop", via="model", voice="kokoro", text="api: Added a retry.",
                     original="Added a retry wrapper.", audio=None, cwd=str(world["repo"]), transcript_path=world["transcript"])
    return app, fake


def http(app):
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://t")


async def ask(c, tid, text):
    r = await c.post(f"/threads/{tid}/messages", json={"text": text})
    return [json.loads(x) for x in r.text.splitlines()]


def test_picker_lists_local_then_gateway_models(tmp_path, world):
    app, _ = make_app(tmp_path, world)

    async def go():
        async with http(app) as c:
            got = (await c.get("/thread-models")).json()
            assert [m["spec"] for m in got["models"]] == ["local", "gateway:big-model", "gateway:mid-model"]
            assert got["models"][0] == {"spec": "local", "label": "Qwen3.5-9B-MLX-8bit", "remote": False, "host": "",
                                        "cost": "free · stays on this Mac"}
            assert got["models"][1]["remote"] and got["models"][1]["host"] == "gw"
            # The price the gateway reports, so escalating is a choice made knowing the cost.
            assert got["models"][1]["cost"] == "$3.00 in / $15.00 out per 1M tokens"
            assert got["models"][2]["cost"] == "price not listed by the gateway"
            assert got["default"] == "local"

    asyncio.run(go())


def test_escalating_a_thread_to_the_gateway_and_back(tmp_path, world):
    app, fake = make_app(tmp_path, world)
    fake.replies["mlx"] += ["Local answer. It reads retry.py.", "Local summary."]
    fake.replies["gw"] += ["Gateway answer. The cap is five seconds.", "Gateway summary.",
                           "Decided: cap retries at 5 s (pkg/retry.py:52). Open: none."]

    async def go():
        async with http(app) as c:
            t = (await c.post("/threads", json={"history_id": "h1", "window_hint": 24_000})).json()
            assert t["model"] == "local" and t["label"] == "Qwen3.5-9B-MLX-8bit" and not t["remote"]
            ev = await ask(c, t["id"], "what is the backoff?")
            assert ev[-1]["model"] == "Qwen3.5-9B-MLX-8bit"
            assert [e["text"] for e in ev if e["type"] == "summary"] == ["Local summary."]

            sw = (await c.put(f"/threads/{t['id']}/model", json={"model": "gateway:big-model"})).json()
            assert sw["model"] == "gateway:big-model" and sw["remote"] and sw["host"] == "gw"
            assert sw["window"] == 131_072  # 200k reported, capped by PARLEY_GATEWAY_MAX_WINDOW
            ev = await ask(c, t["id"], "and the cap?")
            assert ev[-1]["model"] == "big-model"
            # The reply is summarized by the model that wrote it, not the local summary model.
            assert [e["text"] for e in ev if e["type"] == "summary"] == ["Gateway summary."]
            note = (await c.post(f"/threads/{t['id']}/conclusion")).json()["text"]
            assert note.startswith("Decided:")

            got = (await c.get(f"/threads/{t['id']}")).json()
            assert got["model"] == "gateway:big-model" and got["label"] == "big-model"
            assert [x["meta"].get("model") for x in got["turns"] if x["role"] == "assistant"] == ["Qwen3.5-9B-MLX-8bit", "big-model"]

            back = (await c.put(f"/threads/{t['id']}/model", json={"model": "local", "window_hint": 24_000})).json()
            assert back["model"] == "local" and back["window"] == 24_000

    asyncio.run(go())
    chats = fake.gateway_chats()
    assert len(chats) == 4 and all(b["model"] == "big-model" for b in chats)
    # The first request tried Qwen's thinking switch; this gateway refused it, so it was resent
    # without, and never sent again to this model.
    assert "chat_template_kwargs" in chats[0] and not any("chat_template_kwargs" in b for b in chats[1:])
    chats = chats[1:]
    # Every gateway request carried the key, and none went to the gateway before the switch.
    assert all(h["authorization"] == f"Bearer {KEY}" for host, _, h, _ in fake.requests if host == "gw")
    # The whole conversation so far went with the first gateway turn: that's what escalating means.
    assert any("Local answer" in json.dumps(m) for m in chats[0]["messages"])


def test_unknown_or_unconfigured_models_are_refused(tmp_path, world):
    app, _ = make_app(tmp_path, world)

    async def go():
        async with http(app) as c:
            t = (await c.post("/threads", json={"history_id": "h1"})).json()
            assert (await c.put(f"/threads/{t['id']}/model", json={"model": "gateway:nope"})).status_code == 409
            assert (await c.put(f"/threads/{t['id']}/model", json={"model": "https://elsewhere"})).status_code == 409
            assert (await c.post("/threads", json={"history_id": "h1", "model": "gateway:nope"})).status_code == 409

    asyncio.run(go())


def test_gateway_only_mac_defaults_to_the_gateway(tmp_path, world):
    app, fake = make_app(tmp_path, world, thread_model="off", gateway_model="mid-model")
    fake.replies["gw"] += ["Answer.", "Summary."]

    async def go():
        async with http(app) as c:
            got = (await c.get("/thread-models")).json()
            assert [m["spec"] for m in got["models"]] == ["gateway:big-model", "gateway:mid-model"]
            assert got["default"] == "gateway:mid-model"
            t = (await c.post("/threads", json={"history_id": "h1", "window_hint": 24_000})).json()
            assert t["model"] == "gateway:mid-model" and t["window"] == 64_000  # the gateway's number, not the hint
            ev = await ask(c, t["id"], "q")
            assert ev[-1]["type"] == "done"

    asyncio.run(go())


def test_no_gateway_means_no_remote_choices(tmp_path, world):
    app, fake = make_app(tmp_path, world, gateway_url="", gateway_api_key="")

    async def go():
        async with http(app) as c:
            assert [m["spec"] for m in (await c.get("/thread-models")).json()["models"]] == ["local"]

    asyncio.run(go())
    assert not [r for r in fake.requests if r[0] == "gw"]


def test_threads_off_without_gateway_is_409(tmp_path, world):
    app, _ = make_app(tmp_path, world, thread_model="off", gateway_url="")

    async def go():
        async with http(app) as c:
            assert (await c.get("/thread-models")).status_code == 409
            assert (await c.post("/threads", json={"history_id": "h1"})).status_code == 409

    asyncio.run(go())


def test_gateway_models_allowlist_and_unreachable_gateway(tmp_path):
    b = threads.Backends(settings(tmp_path, gateway_models=("mid-model",)), "http://mlx:8892")
    assert asyncio.run(b.gateway_models()) == ["mid-model"]
    down = threads.Backends(settings(tmp_path, gateway_model="big-model"), "http://mlx:8892")
    down.transport = httpx.MockTransport(lambda r: httpx.Response(503))
    assert asyncio.run(down.gateway_models()) == ["big-model"]  # still offered; turns report the error


def test_gateway_names_the_model_and_keeps_the_thinking_switch_while_accepted():
    """LiteLLM passes chat_template_kwargs to an OpenAI-compatible backend (a Qwen behind it then
    answers without thinking); it is dropped only when a gateway refuses it."""
    seen = {}

    def handler(r):
        seen.clear()
        seen.update(json.loads(r.content))
        return httpx.Response(200, json={"choices": [{"message": {"content": "<think>x</think>Short."}}]})

    m = threads.ThreadModel("http://gw:4000", model="big-model", api_key=KEY, remote=True,
                            transport=httpx.MockTransport(handler))
    assert asyncio.run(m.chat("sys", "user")) == "Short."
    assert seen["model"] == "big-model" and seen["chat_template_kwargs"] == {"enable_thinking": False}
    assert seen["max_tokens"] == 60 + threads.REMOTE_REASONING_ROOM
    local = threads.ThreadModel("http://mlx:8892", transport=httpx.MockTransport(handler))
    asyncio.run(local.chat("sys", "user"))
    assert seen["model"] == "default_model" and seen["max_tokens"] == 60 and "authorization" not in seen


def test_empty_reply_from_a_reasoning_model_is_an_error_not_a_blank_line():
    from parley.llm import LLMError
    m = threads.ThreadModel("http://gw:4000", model="big-model", remote=True, transport=httpx.MockTransport(
        lambda r: httpx.Response(200, json={"choices": [{"message": {"content": None, "reasoning_content": "hmm"}}]})))
    with pytest.raises(LLMError):
        asyncio.run(m.chat("sys", "user"))


def test_parley_model_moves_live_lines_summaries_and_new_threads_to_the_gateway(tmp_path, world):
    """Picking a gateway model as parley's model (ctrl+g on the history screen) sends every
    session's text there: the live line, history section summaries, and new threads start on it."""
    from parley.daemon import EnqueueBody
    from parley.queue import Pick

    app, fake = make_app(tmp_path, world)
    d = app.state.daemon
    fake.replies["gw"] += ["api: Added a retry wrapper with backoff.", "Section in one line."]

    async def go():
        async with http(app) as c:
            got = (await c.get("/model")).json()
            assert got["model"] == "local" and not got["remote"]
            assert [m["spec"] for m in got["models"]] == ["local", "gateway:big-model", "gateway:mid-model"]
            assert (await c.put("/model", json={"model": "gateway:nope"})).status_code == 409
            got = (await c.put("/model", json={"model": "gateway:big-model"})).json()
            assert got["model"] == "gateway:big-model" and got["remote"] and got["host"] == "gw"
            assert (await c.get("/health")).json()["parley_model"] == "gateway:big-model"

            job = d.enqueue(EnqueueBody(repo="api", session="s", kind="stop",
                                        text="I added a retry wrapper with exponential backoff."))
            prepared = await d._prepare(job.id, Pick([job], False), "api: fallback")
            assert prepared.text == "api: Added a retry wrapper with backoff." and prepared.via == "model"
            assert d.llm.calls == []  # the local summary model was never asked
            assert await d.spoken_summary("A long section about retries. It has detail.") == "Section in one line."

            t = (await c.post("/threads", json={"history_id": "h1"})).json()
            assert t["model"] == "gateway:big-model"
            assert (await c.get("/thread-models")).json()["default"] == "gateway:big-model"

            back = (await c.put("/model", json={"model": "local"})).json()
            assert back["model"] == "local" and not back["remote"]
            assert (await c.post("/threads", json={"history_id": "h1"})).json()["model"] == "local"

    asyncio.run(go())
    assert all(b["model"] == "big-model" for b in fake.gateway_chats())


def test_gateway_summary_failure_falls_back_to_the_local_model(tmp_path, world):
    from parley.queue import Pick
    from parley.daemon import EnqueueBody

    app, fake = make_app(tmp_path, world)
    d = app.state.daemon
    d.model_file.write_text("gateway:big-model\n")
    def broken(r):
        if r.url.host == "gw":
            return httpx.Response(500)
        return fake(r)

    d.backends.transport = httpx.MockTransport(broken)
    d.backends._models.clear()
    d.llm.up, d.llm.reply = True, "api: Added a retry wrapper."

    async def go():
        job = d.enqueue(EnqueueBody(repo="api", session="s", kind="stop", text="I added a retry wrapper."))
        p = await d._prepare(job.id, Pick([job], False), "api: fallback")
        assert p.text == "api: Added a retry wrapper." and p.via == "model"

    asyncio.run(go())
    assert d.llm.calls  # the local 4B answered instead


def test_parley_model_needs_a_gateway(tmp_path, world):
    app, _ = make_app(tmp_path, world, gateway_url="", gateway_api_key="")

    async def go():
        async with http(app) as c:
            got = (await c.get("/model")).json()
            assert [m["spec"] for m in got["models"]] == ["local"]
            assert (await c.put("/model", json={"model": "gateway:big-model"})).status_code == 409

    asyncio.run(go())


def test_a_removed_gateway_puts_parley_back_on_local(tmp_path, world):
    app, _ = make_app(tmp_path, world, gateway_url="", gateway_api_key="")
    d = app.state.daemon
    d.model_file.write_text("gateway:big-model\n")
    assert d.summarizer() is d.llm
    assert asyncio.run(d.thread_default()) == "local"


def test_no_thread_starts_on_a_gateway_model_nobody_picked(tmp_path, world):
    app, _ = make_app(tmp_path, world, thread_model="off", gateway_model="")

    async def go():
        async with http(app) as c:
            r = await c.post("/threads", json={"history_id": "h1"})
            assert r.status_code == 503 and "PARLEY_GATEWAY_MODEL" in r.json()["detail"]
            await c.put("/model", json={"model": "gateway:mid-model"})
            assert (await c.post("/threads", json={"history_id": "h1"})).json()["model"] == "gateway:mid-model"

    asyncio.run(go())


def test_gateway_check_is_made_by_parleyd_not_the_host(monkeypatch):
    """`parley status` reads the gateway row from parleyd's GET /gateway (the relay route)."""
    from parley import control
    seen = []

    def fake_get(url, timeout=1.0):
        seen.append(url)
        return httpx.Response(200, json={"configured": True, "ok": False, "detail": "gw: key refused (PARLEY_GATEWAY_API_KEY)"})

    monkeypatch.setattr(control, "_get", fake_get)
    s = type("S", (), {"port": 7777})()
    row = control.gateway_row(s)
    assert seen == ["http://127.0.0.1:7777/gateway"] and not row.healthy and "key refused" in row.detail
    monkeypatch.setattr(control, "_get", lambda url, timeout=1.0: None)
    assert "parleyd isn't answering" in control.gateway_row(s).detail


def test_parleyd_reports_the_gateway_it_reaches(tmp_path, world):
    app, _ = make_app(tmp_path, world)
    bad, _ = make_app(tmp_path / "bad", world, gateway_api_key="wrong")
    off, _ = make_app(tmp_path / "off", world, gateway_url="")

    async def go():
        async with http(app) as c:
            assert (await c.get("/gateway")).json() == {"configured": True, "ok": True, "detail": "gw: 2 models"}
        async with http(bad) as c:
            got = (await c.get("/gateway")).json()
            assert not got["ok"] and "key refused" in got["detail"]
        async with http(off) as c:
            assert (await c.get("/gateway")).json()["configured"] is False

    asyncio.run(go())
