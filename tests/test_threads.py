"""Deep-dive threads: context layers, read-only tools, the store, the tool loop and the endpoints."""

from __future__ import annotations

import asyncio
import json
import shutil
import subprocess
from pathlib import Path

import httpx
import pytest

from parley import threads
from parley.threads import Engine, PermissionNeeded, Store, Tools, Turn, TurnSettings


# --- fixtures -------------------------------------------------------------------------------


def git(root: Path, *args: str) -> None:
    subprocess.run(["git", "-c", "user.email=t@example.com", "-c", "user.name=t", *args], cwd=root,
                   check=True, capture_output=True)


@pytest.fixture
def world(tmp_path, monkeypatch):
    """A host home with one granted git repo, nested CLAUDE.md files and a transcript."""
    home = tmp_path / "home"
    repo = home / "src" / "api"
    (repo / "pkg" / "deep").mkdir(parents=True)
    (home / ".ssh").mkdir()
    (home / "src" / "other").mkdir()
    (home / "src" / "other" / "notes.txt").write_text("other repo\n")
    (repo / "CLAUDE.md").write_text("Use tabs.\n@docs/style.md\n@../other/notes.txt\n")
    (repo / "docs").mkdir()
    (repo / "docs" / "style.md").write_text("House style: short names.\n")
    (repo / "pkg" / "CLAUDE.md").write_text("pkg rules\n")
    (repo / "pkg" / "deep" / "CLAUDE.md").write_text("deep rules\n")
    (repo / ".parley").mkdir()
    (repo / ".parley" / "thread.md").write_text("Answer briefly.\n")
    (repo / "pkg" / "retry.py").write_text("".join(f"line {i}\n" for i in range(1, 51)) + "BACKOFF = 0.2\n")
    git(repo, "init", "-q")
    git(repo, "add", ".")
    git(repo, "commit", "-q", "-m", "payments: retry wrapper")
    (repo / "pkg" / "retry.py").write_text((repo / "pkg" / "retry.py").read_text() + "CAP = 5\n")
    transcript = tmp_path / "t.jsonl"
    lines = [
        {"type": "user", "message": {"role": "user", "content": "add a retry with jitter"}},
        {"type": "assistant", "message": {"content": [{"type": "text", "text": "Added jitter after the flaky test."}]}},
        {"type": "system", "message": "ignored"},
    ]
    transcript.write_text("\n".join(json.dumps(x) for x in lines) + "\nnot json\n")
    monkeypatch.setenv("PARLEY_HOST_HOME", str(home))
    return {"home": home, "repo": repo.resolve(), "granted": [repo.resolve()], "transcript": str(transcript)}


# --- context ----------------------------------------------------------------------------------


def test_context_layers_in_order_with_memory_from_root_to_cwd(world):
    layers = threads.build_context(
        granted=world["granted"], window=32_768, heard="api: Added a retry.", original="Added a retry wrapper.",
        repo="api", cwd=str(world["repo"] / "pkg"), transcript_path=world["transcript"], user_rules="Be terse.")
    names = [x.name for x in layers]
    assert names == ["parley thread prompt", "your thread rules", "project CLAUDE.md", "folder CLAUDE.md",
                     "repo thread rules", "heard + full message", "transcript", "git"]
    project = layers[2].text
    assert "House style" in project                 # @import inside the granted repo is inlined
    assert "@../other/notes.txt" in project         # outside it, left as written
    assert "deep rules" not in json.dumps([x.text for x in layers])  # below cwd: added later by tools
    assert "[turn 2, assistant]" in layers[6].text and "ignored" not in layers[6].text
    assert "payments: retry wrapper" in layers[7].text and "+CAP = 5" in layers[7].text


def test_context_without_a_granted_repo_has_no_repo_layers(world):
    layers = threads.build_context(granted=[], window=32_768, heard="h", original="o", cwd=str(world["repo"]),
                                   transcript_path=world["transcript"])
    assert [x.name for x in layers] == ["parley thread prompt", "heard + full message", "transcript"]


def test_seed_is_capped_cutting_the_biggest_layer(world):
    big = "x" * 200_000
    layers = threads.build_context(granted=world["granted"], window=8_000, heard="h", original=big,
                                   cwd=str(world["repo"]), transcript_path=world["transcript"])
    seed = [x for x in layers if x.name in ("heard + full message", "transcript", "git")]
    assert sum(x.tokens for x in seed) <= 8_000 * threads.SEED_SHARE + 50
    assert "to fit the seed" in seed[0].text


# --- tools ------------------------------------------------------------------------------------


def tools(world, window=32_768):
    return Tools(world["granted"], world["repo"], world["transcript"], window)


def test_read_file_with_lines_and_nested_rules_once(world):
    t = tools(world)
    out = t.run("read_file", {"path": "pkg/deep/../retry.py", "start": 50, "end": 51})
    assert "50\tline 50" in out and "51\tBACKOFF = 0.2" in out and "lines 50-51 of 52" in out
    assert "pkg rules" in out
    again = t.run("read_file", {"path": "pkg/retry.py"})
    assert "pkg rules" not in again  # each nested CLAUDE.md is added once


def test_paths_outside_granted_folders_ask_or_refuse(world, tmp_path):
    t = tools(world)
    with pytest.raises(PermissionNeeded) as e:
        t.run("read_file", {"path": str(world["home"] / "src" / "other" / "notes.txt")})
    assert e.value.folder == (world["home"] / "src" / "other").resolve()
    assert t.run("read_file", {"path": str(world["home"] / ".ssh")}).startswith("refused")
    (tmp_path / "secret").write_text("s")
    (world["repo"] / "leak").symlink_to(tmp_path / "secret")
    assert t.run("read_file", {"path": "leak"}).startswith("refused")  # outside home: never grantable


def test_git_allowlist_and_blocked_options(world):
    t = tools(world)
    assert "retry wrapper" in t.run("git", {"cmd": "log", "args": ["-1"]})
    assert "+CAP = 5" in t.run("git", {"cmd": "diff"})
    assert t.run("git", {"cmd": "push"}).startswith("refused: only")
    (world["repo"] / "new_module.py").write_text("x = 1\n")
    status = t.run("git", {"cmd": "status"})
    assert "## " in status and " M pkg/retry.py" in status and "?? new_module.py" in status
    for args in (["-v"], ["-sbv"], ["--verbose"], ["--verb"], ["--ve"], ["--long", "--v"]):
        assert t.run("git", {"cmd": "status", "args": args}).startswith("refused: option"), args
    assert t.run("git", {"cmd": "diff", "args": ["--output=/tmp/x"]}).startswith("refused: option")
    assert t.run("git", {"cmd": "log", "args": ["-c", "x"]}).startswith("refused: option")


@pytest.mark.skipif(shutil.which("rg") is None, reason="needs ripgrep")
def test_grep(world):
    t = tools(world)
    assert "pkg/retry.py:51:BACKOFF" in t.run("grep", {"pattern": "BACKOFF"})
    assert t.run("grep", {"pattern": "nothing-here-xyz"}) == "no matches"


def test_search_transcript_and_unknown_tool(world):
    t = tools(world)
    assert "turn 2, assistant" in t.run("search_transcript", {"query": "JITTER"})
    assert t.run("search_transcript", {"query": "zzz"}) == "no matching turns"
    assert t.run("rm", {}).startswith("refused")


def test_tool_results_are_cut_to_a_share_of_the_window(world):
    (world["repo"] / "big.txt").write_text("y" * 100_000)
    out = tools(world, window=4_000).run("read_file", {"path": "big.txt"})
    assert "cut at 500 tokens" in out and len(out) < 2_500


def test_read_file_line_range_reaches_past_the_first_screenful(world):
    (world["repo"] / "long.txt").write_text("".join(f"{'x' * 90} row {i}\n" for i in range(1, 5001)))
    out = tools(world).run("read_file", {"path": "long.txt", "start": 4990, "end": 4991})
    assert "4990\t" in out and "row 4991" in out and "of 5000" in out


def test_git_options_that_read_outside_the_repo_are_refused(world):
    t = tools(world)
    for args in (["--no-index", "/etc/hosts", "/dev/null"], ["--outp=/tmp/x"], ["--no-inde"]):
        assert t.run("git", {"cmd": "diff", "args": args}).startswith("refused: option"), args
    assert t.run("git", {"cmd": "blame", "args": ["--contents=/etc/hosts", "pkg/retry.py"]}).startswith("refused: option")
    assert "retry wrapper" in t.run("git", {"cmd": "log", "args": ["--oneline", "-1"]})


def test_unseen_folder_asks_instead_of_refusing(world):
    # In Compose an ungranted folder isn't mounted, so parleyd can't see it; it must still ask.
    missing = world["home"] / "src" / "unmounted" / "app.py"
    with pytest.raises(PermissionNeeded) as e:
        tools(world).run("read_file", {"path": str(missing)})
    assert e.value.folder == missing.parent


# --- rendering and the store --------------------------------------------------------------------


def make_thread(store: Store, world, window=32_768):
    ctx = threads.build_context(granted=world["granted"], window=window, heard="api: x", original="x",
                                cwd=str(world["repo"]), transcript_path=world["transcript"])
    return store.create(repo="api", history_id="h1", heard="api: x", cwd=str(world["repo"]),
                        transcript_path=world["transcript"], window=window, context=ctx)


def test_messages_drop_old_tool_results_then_old_exchanges(tmp_path, world):
    store = Store(tmp_path)
    t = make_thread(store, world)
    store.add(t.id, Turn(0, "user", "first question"))
    store.add(t.id, Turn(0, "assistant", "", tool_calls=[{"id": "c1", "type": "function", "function": {"name": "grep", "arguments": "{}"}}]))
    store.add(t.id, Turn(0, "tool", "z" * 8000, tool_call_id="c1", name="grep"))
    store.add(t.id, Turn(0, "assistant", "first answer"))
    store.add(t.id, Turn(0, "user", "second question"))
    turns = store.turns(t.id)
    full = threads.messages_for(t, turns, 100_000)
    assert full[3]["content"].startswith("zzz")
    small = threads.messages_for(t, turns, threads.tokens(json.dumps(full)) - 1000)
    assert threads.DROPPED in [m.get("content") for m in small] and small[-1]["content"] == "second question"
    tiny = threads.messages_for(t, turns, 10)
    assert [m["role"] for m in tiny] == ["system", "user"] and tiny[-1]["content"] == "second question"


def test_store_titles_lists_counts_and_prunes(tmp_path, world):
    store = Store(tmp_path)
    t = make_thread(store, world)
    store.add(t.id, Turn(0, "user", "what backoff does it use?\nmore"))
    assert store.get(t.id).title == "what backoff does it use?"
    assert store.list(history_id="h1")[0]["turns"] == 1 and store.counts(["h1", "h2"]) == {"h1": 1}
    assert store.list(query="backoff")[0]["id"] == t.id and store.list(query="nope") == []
    assert store.prune(30, now=t.updated_at + 31 * 86400) == 1 and store.get(t.id) is None


# --- the tool loop --------------------------------------------------------------------------------


class FakeModel:
    """Scripted thread model: each call pops the next script, a list of stream deltas."""

    def __init__(self, *scripts):
        self.scripts = list(scripts)
        self.calls = []
        self.chats = []  # replies for chat(): the conclusion; empty means no summaries
        self.chat_calls = []

    async def stream(self, messages, *, tools, thinking, max_tokens):
        self.calls.append({"messages": messages, "tools": tools, "thinking": thinking, "max_tokens": max_tokens})
        script = self.scripts.pop(0)
        calls = []
        for d in script:
            if "call" in d:
                name, args = d["call"]
                calls.append({"id": f"id{len(calls)}", "type": "function", "function": {"name": name, "arguments": json.dumps(args)}})
            else:
                yield d
        yield {"tool_calls": calls, "finish": "tool_calls" if calls else "stop", "usage": {"prompt_tokens": 1234}}

    label = "fake-9b"
    remote = False

    async def chat(self, system, user, **kw):
        from parley.llm import LLMError
        self.chat_calls.append({"system": system, "user": user, **kw})
        if self.chats:
            return self.chats.pop(0)
        raise LLMError("fake model: no summaries")  # the spoken line falls back to the first sentence

    async def window(self, hint=None):
        return hint or 32_768

    async def close(self):
        pass


async def run(engine, tid, text, settings=None, **kw):
    return [e async for e in engine.turn(tid, text, settings or TurnSettings(), **kw)]


async def said(text, model=None):
    return "Spoken: " + text[:20]


def test_turn_runs_tools_then_answers_and_saves_everything(tmp_path, world):
    store = Store(tmp_path)
    t = make_thread(store, world)
    model = FakeModel(
        [{"reasoning": "look at retry.py"}, {"call": ("read_file", {"path": "pkg/retry.py", "start": 51, "end": 51})}],
        [{"content": "## Backoff\n\nIt starts at 0.2 s (pkg/retry.py:51)."}],
    )
    engine = Engine(store, model, lambda: world["granted"], said)
    events = asyncio.run(run(engine, t.id, "what is the backoff?"))
    kinds = [e.type for e in events]
    assert kinds == ["thinking", "tool_call", "tool_result", "text", "summary", "done"]
    assert events[1].data["step"] == 1 and events[1].data["max"] == 8
    tool_msg = model.calls[1]["messages"][-1]
    assert tool_msg["role"] == "tool" and "BACKOFF = 0.2" in tool_msg["content"]
    assert model.calls[0]["thinking"] and model.calls[0]["max_tokens"] == 4096 + 1536
    turns = store.turns(t.id)
    assert [x.role for x in turns] == ["user", "assistant", "tool", "assistant"]
    assert turns[1].reasoning == "look at retry.py" and turns[-1].meta["said"].startswith("Spoken: ## Backoff")
    # The thinking time is kept, so a reopened thread shows it ("thought for 0.0 s" before).
    assert turns[1].meta["thinking_s"] == [e for e in events if e.type == "thinking"][-1].data["elapsed"] and "thinking_s" not in turns[-1].meta
    assert events[-1].data["context_tokens"] == 1234


def test_step_cap_forces_an_answer_without_tools(tmp_path, world):
    store = Store(tmp_path)
    t = make_thread(store, world)
    loop = [{"call": ("git", {"cmd": "log"})}]
    model = FakeModel(loop, loop, [{"content": "Capped answer."}])
    engine = Engine(store, model, lambda: world["granted"])
    events = asyncio.run(run(engine, t.id, "dig", TurnSettings(tool_steps=2)))
    assert [e.type for e in events].count("tool_call") == 2
    assert model.calls[2]["tools"] is None and model.calls[2]["messages"][-1]["content"] == threads.CAPPED_NOTE
    assert events[-1].data["capped"] and store.turns(t.id)[-1].meta["capped"]


def test_thinking_budget_reasks_without_thinking(tmp_path, world):
    store = Store(tmp_path)
    t = make_thread(store, world)
    model = FakeModel([{"reasoning": "r" * 2000}, {"content": "never seen"}], [{"content": "Direct answer."}])
    engine = Engine(store, model, lambda: world["granted"])
    events = asyncio.run(run(engine, t.id, "q", TurnSettings(thinking_budget=256)))
    assert "status" in [e.type for e in events] and model.calls[1]["thinking"] is False
    assert store.turns(t.id)[-1].content == "Direct answer."


def test_permission_request_pauses_the_turn_until_answered(tmp_path, world):
    store = Store(tmp_path)
    t = make_thread(store, world)
    other = str(world["home"] / "src" / "other" / "notes.txt")
    model = FakeModel([{"call": ("read_file", {"path": other})}], [{"content": "Couldn't read it."}])
    engine = Engine(store, model, lambda: world["granted"])

    async def go():
        events = []
        async for ev in engine.turn(t.id, "read the other repo", TurnSettings()):
            events.append(ev)
            if ev.type == "permission":
                assert ev.data["name"] == "other" and ev.data["path"] == other
                assert not engine.answer(t.id, "wrong-id", "once")
                assert engine.answer(t.id, ev.data["request_id"], "once")
        return events

    events = asyncio.run(go())
    result = next(e for e in events if e.type == "tool_result")
    assert result.data["refused"] and store.turns(t.id)[2].content == "refused: folder not granted"


def test_regenerate_drops_the_last_answer_and_busy_thread_refuses(tmp_path, world):
    store = Store(tmp_path)
    t = make_thread(store, world)
    model = FakeModel([{"content": "First."}], [{"content": "Second."}])
    engine = Engine(store, model, lambda: world["granted"])
    asyncio.run(run(engine, t.id, "q"))
    asyncio.run(run(engine, t.id, None, regenerate=True))
    assert [(x.role, x.content) for x in store.turns(t.id)] == [("user", "q"), ("assistant", "Second.")]

    async def both():
        a = engine.turn(t.id, "x", TurnSettings())
        model.scripts.append([{"content": "slow"}])
        first = await a.__anext__()  # holds the lock
        busy = [e async for e in engine.turn(t.id, "y", TurnSettings())]
        rest = [e async for e in a]
        return first, busy, rest

    first, busy, _ = asyncio.run(both())
    assert busy[0].type == "error" and "already answering" in busy[0].data["message"]


def test_model_down_is_an_error_event(tmp_path, world):
    store = Store(tmp_path)
    t = make_thread(store, world)

    class Down(FakeModel):
        async def stream(self, *a, **k):
            raise httpx.ConnectError("refused")
            yield  # pragma: no cover

    events = asyncio.run(run(Engine(store, Down(), lambda: []), t.id, "q"))
    assert events[-1].type == "error" and "isn't answering" in events[-1].data["message"]


def test_settings_are_clamped():
    s = TurnSettings.from_dict({"tool_steps": 99, "thinking_budget": "x", "reply_tokens": 1})
    assert (s.tool_steps, s.thinking_budget, s.reply_tokens) == (32, 4096, 128)


# --- window detection -----------------------------------------------------------------------------


def model_with(handler) -> threads.ThreadModel:
    m = threads.ThreadModel("http://model")
    m._client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    return m


def test_window_from_gateway_info_then_models_then_hint():
    gw = model_with(lambda r: httpx.Response(200, json={"data": [{"model_info": {"max_input_tokens": 1_000_000}}]})
                    if r.url.path == "/model/info" else httpx.Response(404))
    assert asyncio.run(gw.window(32_768)) == 1_000_000
    vllm = model_with(lambda r: httpx.Response(200, json={"data": [{"id": "m", "max_model_len": 131_072}]})
                      if r.url.path == "/v1/models" else httpx.Response(404))
    assert asyncio.run(vllm.window()) == 131_072
    mlx = model_with(lambda r: httpx.Response(200, json={"data": [{"id": "m"}]}) if r.url.path == "/v1/models" else httpx.Response(404))
    assert asyncio.run(mlx.window(24_000)) == 24_000 and asyncio.run(mlx.window()) == threads.DEFAULT_WINDOW


def test_stream_assembles_tool_call_fragments():
    chunks = [
        {"choices": [{"delta": {"reasoning": "hm"}}]},
        {"choices": [{"delta": {"tool_calls": [{"index": 0, "id": "a", "function": {"name": "grep", "arguments": '{"pat'}}]}}]},
        {"choices": [{"delta": {"tool_calls": [{"index": 0, "function": {"arguments": 'tern": "x"}'}}]}, "finish_reason": "tool_calls"}]},
        {"choices": [], "usage": {"prompt_tokens": 7}},
    ]
    body = "".join(f"data: {json.dumps(c)}\n\n" for c in chunks) + "data: [DONE]\n\n"
    m = model_with(lambda r: httpx.Response(200, text=body))

    async def collect():
        return [d async for d in m.stream([], tools=threads.TOOLS, thinking=True, max_tokens=10)]

    out = asyncio.run(collect())
    assert out[0] == {"reasoning": "hm"}
    last = out[-1]
    assert last["tool_calls"][0]["function"] == {"name": "grep", "arguments": '{"pattern": "x"}'}
    assert last["finish"] == "tool_calls" and last["usage"] == {"prompt_tokens": 7}


# --- the endpoints ------------------------------------------------------------------------------


def thread_app(tmp_path, world, model, thread_model="mlx-community/Qwen3.5-9B-MLX-8bit"):
    from conftest import FakeLLM, FakeTTS
    from parley.config import Settings
    from parley.daemon import create_app

    app = create_app(Settings(home=tmp_path / "parley", port=0, ttl=90, notify_ttl=600, thread_model=thread_model),
                     FakeTTS(), FakeLLM())
    d = app.state.daemon
    d.engine.model = model  # one model for every thread, whatever its backend
    d.engine.granted_fn = d.granted = lambda: world["granted"]
    d.history.record(id="h1", repo="api", session="s", kind="stop", via="model", voice="kokoro", text="api: Added a retry.",
                     original="Added a retry wrapper.", audio=None, cwd=str(world["repo"]), transcript_path=world["transcript"])
    d.history.record(id="h2", repo="other", session="s2", kind="stop", via="model", voice="kokoro", text="other: x.",
                     original="x", audio=None, cwd=str(world["home"] / "src" / "other"), transcript_path="")
    return app


def http(app):
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://t")


def test_thread_endpoints_end_to_end(tmp_path, world):
    model = FakeModel([{"call": ("git", {"cmd": "log", "args": ["-1"]})}], [{"content": "It was added in one commit."}])
    app = thread_app(tmp_path, world, model)

    async def go():
        async with http(app) as c:
            t = (await c.post("/threads", json={"history_id": "h1", "user_rules": "Be terse.", "window_hint": 24_000})).json()
            assert t["window"] == 24_000 and t["permission"] is None
            assert [x["name"] for x in t["context"]][:2] == ["parley thread prompt", "your thread rules"]
            r = await c.post(f"/threads/{t['id']}/messages", json={"text": "which commit?", "settings": {"tool_steps": 3}})
            events = [json.loads(line) for line in r.text.splitlines()]
            assert [e["type"] for e in events] == ["tool_call", "tool_result", "text", "summary", "done"]
            got = (await c.get(f"/threads/{t['id']}")).json()
            assert [x["role"] for x in got["turns"]] == ["user", "assistant", "tool", "assistant"]
            assert got["turns"][-1]["meta"]["said"]
            hist = {h["id"]: h["threads"] for h in (await c.get("/history")).json()}
            assert hist == {"h1": 1, "h2": 0}
            assert (await c.get("/threads?history_id=h1")).json()[0]["title"] == "which commit?"
            ctx = (await c.get(f"/threads/{t['id']}/context")).json()
            assert ctx["layers"][1]["text"] == "Be terse."
            reseed = (await c.post(f"/threads/{t['id']}/reseed", json={})).json()
            assert reseed["tokens"] > 0
            model.chats.append("Retry added in one commit; nothing open.")
            assert "nothing open" in (await c.post(f"/threads/{t['id']}/conclusion")).json()["text"]
            sent = model.chat_calls[-1]["user"]
            assert "Developer: which commit?" in sent and "Be terse." not in sent  # dialogue only
            assert (await c.delete(f"/threads/{t['id']}")).json() == {"deleted": True}
            assert (await c.get(f"/threads/{t['id']}")).status_code == 404

    asyncio.run(go())


def test_new_thread_on_an_ungranted_session_folder_asks(tmp_path, world):
    app = thread_app(tmp_path, world, FakeModel())

    async def go():
        async with http(app) as c:
            t = (await c.post("/threads", json={"history_id": "h2"})).json()
            other = (world["home"] / "src" / "other").resolve()
            assert t["permission"]["folder"] == str(other) and t["permission"]["name"] == "other"
            assert [x["name"] for x in t["context"]] == ["parley thread prompt", "heard + full message"]
            assert (await c.post(f"/threads/{t['id']}/permission", json={"request_id": "x", "answer": "once"})).status_code == 404

    asyncio.run(go())


def test_new_thread_asks_for_a_session_folder_parleyd_cannot_see(tmp_path, world):
    app = thread_app(tmp_path, world, FakeModel())
    unseen = world["home"] / "src" / "unmounted"
    app.state.daemon.history.record(id="h3", repo="unmounted", session="s3", kind="stop", via="model", voice="kokoro",
                                    text="x.", original="x", audio=None, cwd=str(unseen), transcript_path="")

    async def go():
        async with http(app) as c:
            t = (await c.post("/threads", json={"history_id": "h3"})).json()
            assert t["permission"]["folder"] == str(unseen)

    asyncio.run(go())


def test_regenerated_reply_gets_new_clips(tmp_path, world):
    app = thread_app(tmp_path, world, FakeModel([{"content": "First answer."}], [{"content": "Second answer."}]))

    async def go():
        async with http(app) as c:
            t = (await c.post("/threads", json={"history_id": "h1"})).json()
            ev = [json.loads(x) for x in (await c.post(f"/threads/{t['id']}/messages", json={"text": "q"})).text.splitlines()]
            one = (await c.post("/speak", json={"thread_id": t["id"], "turn": ev[-1]["turn"], "parts": [{"kind": "said"}]})).json()
            ev2 = [json.loads(x) for x in (await c.post(f"/threads/{t['id']}/messages", json={"regenerate": True})).text.splitlines()]
            assert ev2[-1]["turn"] == ev[-1]["turn"]  # the same turn number
            two = (await c.post("/speak", json={"thread_id": t["id"], "turn": ev2[-1]["turn"], "parts": [{"kind": "said"}]})).json()
            assert one["clips"][0]["key"] != two["clips"][0]["key"]

    asyncio.run(go())

def test_threads_off_is_409(tmp_path, world):
    app = thread_app(tmp_path, world, FakeModel(), thread_model="off")

    async def go():
        async with http(app) as c:
            assert (await c.post("/threads", json={"history_id": "h1"})).status_code == 409

    asyncio.run(go())


def test_shared_tier_talks_to_the_summary_server_and_reads_first_sentence(tmp_path):
    from conftest import FakeLLM, FakeTTS
    from parley.config import Settings
    from parley.daemon import create_app

    s = Settings(home=tmp_path, port=0, ttl=90, notify_ttl=600, summary_url="http://127.0.0.1:8891",
                 thread_url="http://127.0.0.1:8892", thread_model="mlx-community/Qwen3.5-4B-MLX-4bit")
    d = create_app(s, FakeTTS(), FakeLLM()).state.daemon
    assert d.threads_shared and d.backends.get("local").url == "http://127.0.0.1:8891"
    assert asyncio.run(d.spoken_summary("## Result\n\nIt caps at five seconds. More detail.")) == "It caps at five seconds."


def test_thread_reply_sections_summaries_and_speak(tmp_path, world):
    reply = "## Backoff\n\n" + "It starts at 0.2 s and doubles each attempt. " * 8 + "\n\n## Risk\n\nThe client timeout can cut the last retry."
    app = thread_app(tmp_path, world, FakeModel([{"content": reply}]))

    async def go():
        async with http(app) as c:
            t = (await c.post("/threads", json={"history_id": "h1"})).json()
            events = [json.loads(x) for x in (await c.post(f"/threads/{t['id']}/messages", json={"text": "q"})).text.splitlines()]
            turn = events[-1]["turn"]
            secs = (await c.get(f"/threads/{t['id']}/turns/{turn}/sections")).json()
            assert secs["said"] and [x["title"] for x in secs["sections"]] == ["Backoff", "Risk"]
            said2 = (await c.post(f"/threads/{t['id']}/turns/{turn}/sections/2/summary")).json()["text"]
            assert (await c.get(f"/threads/{t['id']}/turns/{turn}/sections")).json()["sections"][1]["said"] == said2
            r = (await c.post("/speak", json={"thread_id": t["id"], "turn": turn, "parts": [{"kind": "said"}, {"kind": "section_summary", "n": 2}]})).json()
            assert r["clips"][0]["key"].startswith(f"t-{t['id']}-{turn}-") and r["clips"][0]["key"].endswith("-said")
            assert r["clips"][1]["key"].endswith("-ss2")
            assert (await c.get(f"/threads/{t['id']}/turns/1/sections")).status_code == 404  # a user turn

    asyncio.run(go())


def test_section_summaries_made_together_are_all_kept(tmp_path, world):
    """The background summaries and an `s` press can summarize two sections of one reply at once:
    neither may overwrite the other's stored summary."""
    reply = "## One\n\nFirst part. " + "Detail. " * 30 + "\n\n## Two\n\nSecond part. " + "More. " * 30

    class Slow(FakeModel):
        async def chat(self, system, user, **kw):
            await asyncio.sleep(0.05 if "First part" in user else 0.01)
            return "One." if "First part" in user else "Two."

    app = thread_app(tmp_path, world, Slow([{"content": reply}]))

    async def go():
        async with http(app) as c:
            t = (await c.post("/threads", json={"history_id": "h1"})).json()
            events = [json.loads(x) for x in (await c.post(f"/threads/{t['id']}/messages", json={"text": "q"})).text.splitlines()]
            turn = events[-1]["turn"]
            base = f"/threads/{t['id']}/turns/{turn}/sections"
            await asyncio.gather(c.post(f"{base}/1/summary"),
                                 c.post("/prepare", json={"thread_id": t["id"], "turn": turn, "parts": [{"kind": "section_summary", "n": 2}]}))
            assert [x["said"] for x in (await c.get(base)).json()["sections"]] == ["One.", "Two."]

    asyncio.run(go())


def test_thread_bench_runs_its_questions_through_the_tool_loop(tmp_path, monkeypatch):
    from parley import bench_thread

    repo = bench_thread.fixture_repo(tmp_path)
    answers = iter(["0.2 s", "4 attempts", "5 s", "added full jitter", "retry.py: CAP = 5.0"])

    class Scripted(FakeModel):
        def __init__(self, url):
            super().__init__()

        async def stream(self, messages, *, tools, thinking, max_tokens):
            if messages[-1]["role"] == "user":
                self.scripts = [[{"call": ("read_file", {"path": "retry.py"})}]]
            else:
                self.scripts = [[{"content": next(answers)}]]
            async for d in super().stream(messages, tools=tools, thinking=thinking, max_tokens=max_tokens):
                yield d

    monkeypatch.setattr(bench_thread, "ThreadModel", Scripted)
    data = tmp_path / "data"
    data.mkdir()
    rows = asyncio.run(bench_thread.run_questions("http://x", data, repo))
    assert len(rows) == len(bench_thread.QUESTIONS)
    assert all(r["answered"] and r["calls"] == 1 and r["parsed"] == 1 for r in rows)


def test_conclusion_dialogue_keeps_what_was_said_newest_first_within_budget():
    T = threads.Turn
    turns = [T(0, "context", "repo snapshot " * 500), T(1, "user", "old question " * 400),
             T(2, "assistant", "", tool_calls=[{"id": "a"}]), T(3, "tool", "file dump " * 4000, tool_call_id="a"),
             T(4, "assistant", "Found it at retry.py:52."), T(5, "user", "keep the 5 s cap"), T(6, "assistant", "Agreed.")]
    text = threads.conclusion_dialogue(turns, budget_tokens=200)
    assert text.endswith("Developer: keep the 5 s cap\n\nAssistant: Agreed.")
    assert "retry.py:52" in text and "file dump" not in text and "repo snapshot" not in text and "old question" not in text
    assert threads.conclusion_dialogue([T(0, "user", "x " * 5000)], budget_tokens=50).startswith("…")


def test_conclusion_one_at_a_time_and_says_why_it_failed(tmp_path, world):
    from parley.llm import LLMError

    class Slow(FakeModel):
        gate: asyncio.Event

        async def chat(self, system, user, **kw):
            if system != threads.CONCLUSION_PROMPT:
                return await super().chat(system, user, **kw)
            await self.gate.wait()
            raise LLMError("HTTPStatusError: model server returned 404: {\"error\": \"generation thread died\"}")

    async def go():
        model = Slow([{"content": "Answer."}])
        model.gate = asyncio.Event()
        app = thread_app(tmp_path, world, model)
        async with http(app) as c:
            t = (await c.post("/threads", json={"history_id": "h1"})).json()
            await c.post(f"/threads/{t['id']}/messages", json={"text": "hi"})
            first = asyncio.create_task(c.post(f"/threads/{t['id']}/conclusion"))
            await asyncio.sleep(0.05)
            again = await c.post(f"/threads/{t['id']}/conclusion")
            assert again.status_code == 409
            model.gate.set()
            r = await first
            assert r.status_code == 503 and "parley restart mlx-thread" in r.json()["detail"]

    asyncio.run(go())
