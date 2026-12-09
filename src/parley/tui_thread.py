"""The thread screen (full width) and the TUI's modal panels.

    ThreadScreen     one thread: header, context line, turns, input box
    ThreadsScreen    every thread (`T`): resume, start a blank one for a repo, delete
    PickerModal      `t` on a line that already has threads: new, or one of them
    PermissionModal  "parley is requesting permission to read …": y / p / o / n
    ConclusionModal  `y`: the hand-off note, editable, ctrl+s copies it
    ContextModal     `c`: every context layer, its source and size, and its text
    SettingsModal    `,`: ~/.parley/settings.json
"""

from __future__ import annotations

import asyncio
import json
import os
import shutil
import subprocess
import time
from datetime import datetime
from pathlib import Path

import httpx
from textual import on, work
from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Vertical, VerticalScroll
from textual.markup import escape
from textual.screen import ModalScreen, Screen
from textual.widgets import Footer, Input, Label, ListItem, ListView, Static, TextArea

from . import control, models, roots
from . import tui_settings as ts
from .tui_doc import Block, Doc

STREAM_TIMEOUT = httpx.Timeout(None, connect=3.0)
HEALTH_WAIT_S = 90


def when(ts_: float) -> str:
    t = datetime.fromtimestamp(ts_)
    return t.strftime("%H:%M") if t.date() == datetime.now().date() else t.strftime("%a %H:%M")


def short(text: str, n: int = 60) -> str:
    text = " ".join(text.split())
    return text if len(text) <= n else text[: n - 1] + "…"


# --- modals -----------------------------------------------------------------------------------


def grant_folder(ask: dict, answer: str) -> str:
    """The folder a permission answer grants: the git repo around the asked folder ("repo"),
    or that repo's parent ("parent"). Worked out here, on the host: parleyd in Compose can't
    see an ungranted folder, so it can't find its .git."""
    base = Path(ask["folder"])
    top = roots.repo_root(base)
    if top is not None and top != base:
        try:
            roots.validate(top)
            base = top
        except roots.RootError:
            pass  # e.g. a dotfiles repo at $HOME: keep the folder that was asked for
    return str(base if answer == "repo" else base.parent)


class SettingsModal(ModalScreen[dict | None]):
    BINDINGS = [
        Binding("j,down", "move(1)", show=False), Binding("k,up", "move(-1)", show=False),
        Binding("h,left", "change(-1)", show=False), Binding("l,right", "change(1)", show=False),
        Binding("0", "reset", show=False), Binding("escape", "close", "save and close"),
    ]
    DEFAULT_CSS = """
    SettingsModal { align: center middle; }
    SettingsModal > Vertical { width: 90; height: auto; border: round $accent; padding: 0 1; background: $surface; }
    """

    def __init__(self, values: dict):
        super().__init__()
        self.values = dict(values)
        self.i = 0

    def compose(self) -> ComposeResult:
        with Vertical():
            yield Static("[b]settings[/b] [dim]· ~/.parley/settings.json[/dim]")
            yield Static("", id="rows")
            yield Static("[b]j/k ↓↑[/b] move   [b]h/l ←→[/b] change   [b]0[/b] default   [b]esc[/b] save and close")

    def on_mount(self) -> None:
        self.draw()

    def draw(self) -> None:
        out, group = [], None
        for i, r in enumerate(ts.ROWS):
            if r.group != group:
                group = r.group
                out.append(f"\n[b #ff8a4c]{group}[/]")
            mark = "[#ff8a4c]▌[/]" if i == self.i else " "
            line = f"{mark}{r.label:<28}[b]{escape(ts.show(r.key, self.values[r.key])):<16}[/b][dim]{escape(r.help)}[/dim]"
            out.append(f"[reverse]{line}[/reverse]" if i == self.i else line)
        self.query_one("#rows", Static).update("\n".join(out))

    def action_move(self, d: int) -> None:
        self.i = max(0, min(len(ts.ROWS) - 1, self.i + d))
        self.draw()

    def action_change(self, d: int) -> None:
        k = ts.ROWS[self.i].key
        self.values[k] = ts.step(k, self.values[k], d)
        self.draw()

    def action_reset(self) -> None:
        r = ts.ROWS[self.i]
        self.values[r.key] = r.default
        self.draw()

    def action_close(self) -> None:
        self.dismiss(self.values)


class PermissionModal(ModalScreen[str]):
    """Loud on purpose: a red box, and the same spoken opening every time."""

    BINDINGS = [
        Binding("y", "answer('repo')", "allow repo"), Binding("p", "answer('parent')", "allow parent"),
        Binding("o", "answer('once')", "once"), Binding("n", "answer('never')", "deny, never ask"),
    ]
    DEFAULT_CSS = """
    PermissionModal { align: center middle; }
    PermissionModal > Vertical { width: 92; height: auto; border: heavy $error; padding: 0 1; background: $surface; }
    """

    def __init__(self, ask: dict, mid_turn: bool):
        super().__init__()
        self.ask = ask
        self.mid_turn = mid_turn

    def compose(self) -> ComposeResult:
        a = self.ask
        once = "deny this call only; the model is told and carries on" if self.mid_turn else "this thread only, without repo tools"
        with Vertical():
            yield Static("[b $error]PERMISSION REQUEST[/]")
            yield Static(
                f"[b]parley is requesting permission to read the {escape(a['name'])} folder[/b]\n"
                f"[dim]folder[/dim]  {escape(a['folder'])}\n[dim]why[/dim]     {escape(a.get('why', ''))}\n\n"
                "[dim]read files, grep, git log/diff/show/blame only · no write, shell or network[/dim]\n\n"
                f"[b]y[/b]  allow {escape(a['folder'])}   [dim]this repo (recommended)[/dim]\n"
                f"[b]p[/b]  allow {escape(a.get('parent') or str(Path(a['folder']).parent))}   [dim]its parent: every repo in it[/dim]\n"
                f"[b]o[/b]  {once}\n"
                f"[b]n[/b]  deny, and never ask for {escape(a['folder'])}\n\n"
                "[dim]saved in ~/.parley/roots · a grant restarts parleyd to mount it read-only (~5 s)[/dim]")

    def action_answer(self, answer: str) -> None:
        self.dismiss(answer)


class ConclusionModal(ModalScreen[None]):
    BINDINGS = [Binding("ctrl+s", "copy", "copy and close"), Binding("escape", "discard", "discard")]
    DEFAULT_CSS = """
    ConclusionModal { align: center middle; }
    ConclusionModal > Vertical { width: 90; height: 20; border: round $accent; background: $surface; }
    ConclusionModal TextArea { height: 1fr; }
    """

    def __init__(self, text: str):
        super().__init__()
        self.text = text

    def compose(self) -> ComposeResult:
        with Vertical():
            yield Static("[b]conclusion[/b] [dim]· edit, then copy · nothing is sent anywhere[/dim]")
            yield TextArea(self.text, id="note")
            yield Static("[b]ctrl+s[/b] copy to clipboard and close   [b]esc[/b] discard")

    def action_copy(self) -> None:
        text = self.query_one("#note", TextArea).text
        if shutil.which("pbcopy"):
            subprocess.run(["pbcopy"], input=text, text=True, check=False)
        else:
            self.app.copy_to_clipboard(text)
        self.app.notify("copied to clipboard")
        self.dismiss(None)

    def action_discard(self) -> None:
        self.dismiss(None)


class ContextModal(ModalScreen[str | None]):
    BINDINGS = [
        Binding("j,down", "move(1)", show=False), Binding("k,up", "move(-1)", show=False),
        Binding("enter", "view", "view text"), Binding("R", "reseed", "re-seed from now"),
        Binding("e", "edit", "edit thread.md"), Binding("escape", "close", "close"),
    ]
    DEFAULT_CSS = """
    ContextModal { align: center middle; }
    ContextModal > Vertical { width: 100; height: 85%; border: round $accent; background: $surface; padding: 0 1; }
    ContextModal VerticalScroll { height: 1fr; }
    """

    def __init__(self, data: dict):
        super().__init__()
        self.data = data
        self.i = 0
        self.viewing = False

    def compose(self) -> ComposeResult:
        with Vertical():
            yield Static("[b]context[/b] [dim]· what the model sees · stored with the thread[/dim]")
            with VerticalScroll():
                yield Static("", id="body")
            yield Static("[b]enter[/b] view text   [b]R[/b] re-seed from now   [b]e[/b] edit thread.md in $EDITOR   [b]esc[/b] close")

    def on_mount(self) -> None:
        self.draw()

    def rows(self) -> list[dict]:
        out = list(self.data.get("layers", []))
        if not any(x["name"] == "your thread rules" for x in out):
            out.insert(1, {"name": "your thread rules", "source": "~/.parley/thread.md · none", "tokens": 0, "text": ""})
        out.insert(2, {"name": "global CLAUDE.md", "source": "~/.claude/CLAUDE.md · not loaded", "tokens": 0, "text": "", "off": True})
        for r in self.data.get("reseeds", []):
            out.append({"name": "re-seed", "source": f"turn {r['n']}", "tokens": len(r["content"]) // 4, "text": r["content"]})
        return out

    def draw(self) -> None:
        rows = self.rows()
        if self.viewing:
            r = rows[self.i]
            self.query_one("#body", Static).update(f"[b]{escape(r['name'])}[/b] [dim]{escape(r['source'])}[/dim]\n\n{escape(r.get('text', ''))}")
            return
        total = sum(r.get("tokens", 0) for r in rows)
        out = [f"   [b]{'layer':<24}{'source':<58}size[/b]"]
        for i, r in enumerate(rows):
            mark = "[dim]○[/dim]" if r.get("off") or not r.get("tokens") else "[#8fce8f]✓[/]"
            size = f"{r.get('tokens', 0) / 1000:.1f}k" if r.get("tokens") else "—"
            line = f"{mark}  {r['name']:<24}{short(r['source'], 56):<58}{size}"
            out.append(f"[reverse]{escape(line)}[/reverse]" if i == self.i else line)
        out.append(f"\n[dim]{total / 1000:.1f}k tokens of a {self.data.get('window', 0) // 1000}k window[/dim]")
        self.query_one("#body", Static).update("\n".join(out))

    def action_move(self, d: int) -> None:
        self.viewing = False
        self.i = max(0, min(len(self.rows()) - 1, self.i + d))
        self.draw()

    def action_view(self) -> None:
        self.viewing = not self.viewing
        self.draw()

    def action_reseed(self) -> None:
        self.dismiss("reseed")

    def action_edit(self) -> None:
        path = self.app.s.home / "thread.md"
        editor = os.environ.get("EDITOR") or "vi"
        with self.app.suspend():
            subprocess.call([*editor.split(), str(path)])
        self.app.notify("thread.md saved: it applies to new threads, or to this one after R")

    def action_close(self) -> None:
        self.dismiss(None)


class PickerModal(ModalScreen[str | None]):
    """`t` on a line that already has threads: start a new one, or resume one."""

    BINDINGS = [Binding("escape", "close", "back")]
    DEFAULT_CSS = """
    PickerModal { align: center middle; }
    PickerModal > Vertical { width: 90; height: auto; max-height: 80%; border: round $accent; background: $surface; }
    PickerModal ListView { height: auto; max-height: 20; }
    """

    def __init__(self, title: str, options: list[tuple[str, str]]):
        super().__init__()
        self.title_text = title
        self.options = options

    def compose(self) -> ComposeResult:
        with Vertical():
            yield Static(f"[b]{escape(self.title_text)}[/b]")
            yield ListView(*[ListItem(Label(label), name=value) for value, label in self.options])
            yield Static("[b]enter[/b] open   [b]esc[/b] back")

    @on(ListView.Selected)
    def _pick(self, event: ListView.Selected) -> None:
        self.dismiss(event.item.name)

    def action_close(self) -> None:
        self.dismiss(None)


# --- every thread (T) ---------------------------------------------------------------------------


class ThreadsScreen(Screen):
    BINDINGS = [
        Binding("enter", "open", "resume"), Binding("n", "new", "new blank thread"),
        Binding("x", "delete", "delete"), Binding("escape", "back", "back"),
        Binding("j", "cursor(1)", show=False), Binding("k", "cursor(-1)", show=False),
    ]

    def compose(self) -> ComposeResult:
        yield Static("[b]threads[/b] [dim]· all repos · kept 30 days[/dim]", id="head")
        yield ListView(id="threads")
        yield Footer()

    async def on_mount(self) -> None:
        await self.reload()

    async def reload(self) -> None:
        try:
            r = await self.app.http.get("/threads", params={"limit": 300})
            r.raise_for_status()
            items = r.json()
        except (httpx.HTTPError, ValueError):
            self.app.notify("parleyd isn't answering", severity="warning")
            return
        lv = self.query_one("#threads", ListView)
        await lv.clear()
        for t in items:
            title = t.get("title") or ("blank thread" if not t.get("history_id") else "(no question yet)")
            label = f"{when(t['updated_at']):<10} [b]{escape(t['repo']):<12}[/b] {escape(short(title, 60))}  [dim]{t.get('turns', 0)} turns[/dim]"
            await lv.append(ListItem(Label(label), name=t["id"]))
        lv.focus()

    def _selected(self) -> str | None:
        lv = self.query_one("#threads", ListView)
        return lv.highlighted_child.name if lv.highlighted_child else None

    @on(ListView.Selected, "#threads")
    def _enter(self, _event) -> None:
        self.action_open()

    def action_open(self) -> None:
        tid = self._selected()
        if tid:
            self.app.push_screen(ThreadScreen(thread_id=tid))

    def action_cursor(self, d: int) -> None:
        lv = self.query_one("#threads", ListView)
        lv.action_cursor_down() if d > 0 else lv.action_cursor_up()

    @work(group="threads")
    async def action_new(self) -> None:
        try:
            granted = roots.load(self.app.s.home)
        except roots.RootError as exc:
            self.app.notify(str(exc), severity="error")
            return
        if not granted:
            self.app.notify("No folders granted yet: parley roots add FOLDER, or open a thread from a played line.")
            return
        folder = await self.app.push_screen_wait(PickerModal("new blank thread · pick a repo", [(str(g), str(g)) for g in granted]))
        if folder:
            self.app.push_screen(ThreadScreen(repo_folder=folder))

    @work(group="threads")
    async def action_delete(self) -> None:
        tid = self._selected()
        if tid:
            await self.app.http.delete(f"/threads/{tid}")
            await self.reload()

    def action_back(self) -> None:
        self.app.pop_screen()


# --- one thread -------------------------------------------------------------------------------


class ThreadScreen(Screen):
    BINDINGS = [
        Binding("tab", "toggle_focus", "input / parley", priority=True),
        Binding("escape", "close", "close"),
        Binding("ctrl+r", "regenerate", "regenerate"),
        Binding("enter", "read", "read", show=False),
        Binding("s", "summary", "summary", show=False),
        Binding("a", "read_all", "read all", show=False),
        Binding("d", "dive", "dive in", show=False),
        Binding("o", "open_step", show=False),
        Binding("y", "conclusion", "conclusion", show=False),
        Binding("m", "mute", "mute voice", show=False),
        Binding("c", "context", "context", show=False),
        Binding("R", "reseed", "re-seed", show=False),
        Binding("comma", "settings", "settings", show=False),
        Binding("f", "follow", "follow", show=False),
        Binding("i", "focus_input", show=False),
        Binding("space", "pause", show=False),
        Binding("left_square_bracket", "speed(-1)", show=False),
        Binding("right_square_bracket", "speed(1)", show=False),
        Binding("less_than_sign", "seek(-5)", show=False),
        Binding("greater_than_sign", "seek(5)", show=False),
    ]
    DEFAULT_CSS = """
    ThreadScreen #thead { height: 1; background: $panel; padding: 0 1; }
    ThreadScreen #ttop { height: auto; padding: 0 1; color: $text-muted; }
    ThreadScreen #tdoc { height: 1fr; padding: 0 1; }
    ThreadScreen #ask { margin: 0 1; }
    ThreadScreen #tbar { height: 1; background: $panel; padding: 0 1; }
    """

    def __init__(self, *, history: dict | None = None, thread_id: str | None = None, repo_folder: str | None = None):
        super().__init__()
        self.history = history
        self.thread_id = thread_id
        self.repo_folder = repo_folder
        self.thread: dict = {}
        self.busy = False
        self.turn_started = 0.0
        self.step_info = ""
        self.context_tokens = 0
        self.voice_off = False
        self.held = False
        self._hold_at = 0.0
        self.permission_badge = False
        self.restarting = False

    # --- layout ----------------------------------------------------------------------------

    def compose(self) -> ComposeResult:
        yield Static("", id="thead")
        yield Static("", id="ttop")
        yield Doc(id="tdoc", show_thinking=self.app.settings["show_thinking"])
        yield Input(placeholder="ask a follow-up, Enter to send", id="ask")
        yield Static("", id="tbar")
        yield Footer()

    @property
    def doc(self) -> Doc:
        return self.query_one("#tdoc", Doc)

    def on_mount(self) -> None:
        self.query_one("#ask", Input).focus()
        self.set_interval(0.25, self.tick)
        self.open_thread()

    # --- opening ---------------------------------------------------------------------------

    def _user_rules(self) -> str:
        try:
            return (self.app.s.home / "thread.md").read_text()[:20_000]
        except OSError:
            return ""

    def _window_hint(self) -> int:
        model = os.environ.get("PARLEY_THREAD_MODEL") or models.read_env(self.app.s.home).get("PARLEY_THREAD_MODEL", "")
        return models.thread_window(self.app.s.home, model)

    async def _create(self) -> dict | None:
        body = {"user_rules": self._user_rules(), "window_hint": self._window_hint()}
        if self.history:
            body["history_id"] = self.history["id"]
        else:
            body["cwd"] = self.repo_folder
        try:
            r = await self.app.http.post("/threads", json=body, timeout=60)
            if r.status_code == 409:
                self.app.notify("Threads are off on this Mac (PARLEY_THREAD_MODEL=off).", severity="warning")
                return None
            r.raise_for_status()
            return r.json()
        except (httpx.HTTPError, ValueError):
            self.app.notify("parleyd isn't answering (parley start)", severity="error")
            return None

    @work(exclusive=True, group="open")
    async def open_thread(self) -> None:
        if self.thread_id is None:
            t = await self._create()
            if t is None:
                self.app.pop_screen()
                return
            self.thread_id = t["id"]
            ask = t.get("permission")
            if ask and ask["folder"] not in self.app.settings["never_ask"]:
                answer = await self.ask_permission(ask, mid_turn=False)
                if answer in ("repo", "parent") and await self.grant(ask, answer) is not None:
                    # The new folder is readable now (remounted, or read directly by a development
                    # parleyd): start the thread again so its context has the repo.
                    await self.app.http.delete(f"/threads/{t['id']}")
                    self.thread_id = None
                    t = await self._create()
                    if t is None:
                        self.app.pop_screen()
                        return
                    self.thread_id = t["id"]
        await self.reload()
        if self.app.settings["hold_live"]:
            await self._hold()

    async def reload(self) -> None:
        try:
            r = await self.app.http.get(f"/threads/{self.thread_id}")
            r.raise_for_status()
            self.thread = r.json()
        except (httpx.HTTPError, ValueError):
            self.app.notify("Couldn't load the thread", severity="error")
            return
        blocks = await self.blocks_for(self.thread["turns"])
        await self.doc.set_blocks(blocks)
        self.doc.scroll_end(animate=False)
        self.draw_top()

    async def blocks_for(self, turns: list[dict]) -> list[Block]:
        blocks: list[Block] = []
        tools: dict[str, Block] = {}
        for t in turns:
            n = t["n"]
            if t["role"] == "user":
                blocks.append(Block(f"u{n}", "user", self._show_user(t["content"]), turn=n))
            elif t["role"] == "context":
                blocks.append(Block(f"c{n}", "note", "re-seeded: a fresh snapshot of git and the transcript was added", turn=n))
            elif t["role"] == "tool":
                b = tools.get(t["tool_call_id"])
                if b is not None:
                    b.data.update(result=t["content"], tokens=len(t["content"]) // 4, refused=t["content"].startswith("refused"))
            elif t["role"] == "assistant":
                if t.get("reasoning"):
                    blocks.append(Block(f"k{n}", "thinking", t["reasoning"], turn=n,
                                        data={"tokens": len(t["reasoning"]) // 4, "seconds": t.get("meta", {}).get("thinking_s", 0.0)}))
                for i, call in enumerate(t.get("tool_calls") or []):
                    fn = call.get("function") or {}
                    try:
                        args = json.loads(fn.get("arguments") or "{}")
                    except ValueError:
                        args = {}
                    b = Block(f"t{n}-{i}", "tool", turn=n, data={"name": fn.get("name", ""), "args": args if isinstance(args, dict) else {}})
                    tools[call.get("id", "")] = b
                    blocks.append(b)
                if not t.get("tool_calls") and t["content"]:
                    blocks += await self.reply_blocks(t)
        return blocks

    def _show_user(self, content: str) -> str:
        if content.startswith("Go deeper on §"):
            head, _, quote = content.partition("\n")
            return f"dive into {head.removeprefix('Go deeper on ').split(' of')[0]}: \"{short(quote.lstrip('> '), 50)}\""
        return content

    async def reply_blocks(self, t: dict) -> list[Block]:
        n = t["n"]
        out = [Block(f"said{n}", "said", t.get("meta", {}).get("said", ""), turn=n)]
        try:
            r = await self.app.http.get(f"/threads/{self.thread_id}/turns/{n}/sections")
            r.raise_for_status()
            secs = r.json()["sections"]
        except (httpx.HTTPError, ValueError, KeyError):
            secs = [{"n": 1, "title": "", "text": t["content"], "said": ""}]
        for s in secs:
            out.append(Block(f"s{n}-{s['n']}", "section", s["text"], s.get("title", ""), s["n"], n, said=s.get("said", "")))
        if t.get("meta", {}).get("capped"):
            out.append(Block(f"cap{n}", "note", "the tool-step limit was reached; this answer may be incomplete", turn=n))
        return out

    def draw_top(self) -> None:
        t = self.thread
        if not t:
            return
        window = t.get("window", 0)
        layers = t.get("context", [])
        used = self.context_tokens or sum(x.get("tokens", 0) for x in layers)
        badges = []
        if self.permission_badge:
            badges.append("[b $error]● permission needed[/]")
        if self.held:
            badges.append("[#e6c86e]● live held[/]")
        if self.restarting:
            badges.append("[#e6c86e]● parleyd restarting[/]")
        self.query_one("#thead", Static).update(
            f"[b]parley[/b] [dim]— thread · {escape(t.get('repo', ''))} · {when(t.get('created_at', time.time()))}[/dim]"
            f"   [dim]context {used / 1000:.1f}k/{window // 1000}k[/dim]   " + "  ".join(badges))
        seed = [x for x in layers if x["name"] in ("heard + full message", "transcript", "git")]
        rules = [x for x in layers if x["name"] not in ("parley thread prompt", "heard + full message", "transcript", "git")]
        lines = []
        if t.get("heard"):
            lines.append(f"[dim]heard[/dim]  \"{escape(t['heard'])}\"")
        lines.append("[dim]seed   " + (" · ".join(f"{x['name']} {x['tokens'] / 1000:.1f}k" for x in seed) or "none") + "[/dim]"
                     "     [b]c[/b] [dim]context[/dim]  [b]esc[/b] [dim]history[/dim]")
        if rules:
            lines.append("[dim]rules  " + " · ".join(escape(x["name"]) for x in rules) + "[/dim]")
        if t.get("permission") and not self.history:
            lines.append(f"[#e6c86e]! {escape(t['permission']['folder'])} isn't granted, so repo tools are off[/]")
        self.query_one("#ttop", Static).update("\n".join(lines))

    # --- live hold -------------------------------------------------------------------------------

    async def _hold(self) -> None:
        try:
            await self.app.http.post("/hold")
            self.held, self._hold_at = True, time.monotonic()
        except httpx.HTTPError:
            pass
        self.draw_top()

    async def _unhold(self) -> None:
        self.held = False
        try:
            await self.app.http.post("/release")
        except httpx.HTTPError:
            pass
        self.draw_top()

    def tick(self) -> None:
        if self.held and time.monotonic() - self._hold_at > 10 and not self.app.reader.active:
            self._hold_at = time.monotonic()
            self.run_worker(self.app.http.post("/hold"), group="hold", exit_on_error=False)
        bar = self.query_one("#tbar", Static)
        if self.busy:
            el = time.monotonic() - self.turn_started
            bar.update(f"[#ff8a4c]◐[/] working {int(el) // 60}:{int(el) % 60:02d} · {self.step_info or 'thinking'}")
            return
        p = self.app.mpv.properties
        b = self.app.reader.playing_block()
        if b is not None:
            what = "summary" if b.kind == "said" else f"§{b.n}"
            bar.update(f"{'⏸' if p.get('pause') else '▶'} reading {what}  {p.get('time-pos') or 0:4.1f}s / {p.get('duration') or 0:4.1f}s"
                       f"  {float(self.app.settings['playback_speed']):g}×" + ("" if self.doc.following else "   [dim]following paused · f to follow[/dim]"))
        elif self.voice_off:
            bar.update("[dim]thread voice muted · live lines playing · m to unmute[/dim]")
        else:
            bar.update("[dim]tab: input / parley section · a reads the whole reply · , settings[/dim]")

    # --- asking -------------------------------------------------------------------------------

    @on(Input.Submitted, "#ask")
    def _submit(self, event: Input.Submitted) -> None:
        text = event.value.strip()
        if not text or self.busy:
            return
        event.input.value = ""
        self.send(text)

    def action_regenerate(self) -> None:
        if not self.busy:
            self.send(None, regenerate=True)

    @work(exclusive=True, group="turn")
    async def send(self, text: str | None, regenerate: bool = False) -> None:
        await self.app.reader.stop()
        self.busy, self.turn_started, self.step_info = True, time.monotonic(), ""
        doc = self.doc
        if regenerate:
            turns = self.thread.get("turns", [])
            users = [t for t in turns if t["role"] == "user"]
            if users:
                await doc.set_blocks(await self.blocks_for([t for t in turns if t["n"] <= users[-1]["n"]]))
        else:
            await doc.add_block(Block(f"u-new{time.monotonic()}", "user", self._show_user(text or "")))
        thinking: Block | None = None
        stream: Block | None = None
        tools: dict[str, Block] = {}
        body = {"text": text or "", "regenerate": regenerate, "settings": ts.turn_settings(self.app.settings)}
        broken = False
        try:
            async with self.app.http.stream("POST", f"/threads/{self.thread_id}/messages", json=body, timeout=STREAM_TIMEOUT) as r:
                async for line in r.aiter_lines():
                    if not line.strip():
                        continue
                    try:
                        ev = json.loads(line)
                    except ValueError:
                        continue
                    kind = ev.get("type")
                    if kind == "thinking":
                        if thinking is None:
                            thinking = Block(f"k-live{time.monotonic()}", "thinking", data={"live": True})
                            await doc.add_block(thinking)
                        thinking.text += ev.get("delta", "")
                        thinking.data.update(seconds=ev.get("elapsed", 0.0), tokens=ev.get("tokens", 0))
                        doc.redraw(thinking.key)
                    elif kind == "tool_call":
                        if thinking is not None:
                            thinking.data["live"] = False
                            doc.redraw(thinking.key)
                            thinking = None
                        b = Block(f"t-live-{ev['id']}", "tool", data={"name": ev["name"], "args": ev.get("args", {})})
                        tools[ev["id"]] = b
                        self.step_info = f"step {ev.get('step')} of {ev.get('max')}"
                        await doc.add_block(b)
                    elif kind == "permission":
                        await self.on_permission(ev, tools)
                    elif kind == "tool_result":
                        b = tools.get(ev["id"])
                        if b is not None:
                            b.data.update(result=ev.get("result", ""), tokens=ev.get("tokens", 0),
                                          seconds=ev.get("seconds", 0.0), refused=ev.get("refused", False), waiting=False)
                            doc.redraw(b.key)
                    elif kind == "text":
                        if thinking is not None:
                            thinking.data["live"] = False
                            doc.redraw(thinking.key)
                            thinking = None
                        if stream is None:
                            stream = Block(f"stream{time.monotonic()}", "stream")
                            await doc.add_block(stream)
                        stream.text += ev.get("delta", "")
                        doc.redraw(stream.key)
                        if doc.following:
                            doc.scroll_end(animate=False)
                    elif kind == "status":
                        await doc.add_block(Block(f"n{time.monotonic()}", "note", ev.get("message", "")))
                    elif kind == "error":
                        await doc.add_block(Block(f"e{time.monotonic()}", "note", "✗ " + ev.get("message", "")))
                    elif kind == "done":
                        self.context_tokens = ev.get("context_tokens", 0)
        except httpx.HTTPError:
            broken = True
        self.busy = False
        if broken and not self.restarting:
            await doc.add_block(Block(f"e{time.monotonic()}", "note", "✗ lost the connection to parleyd; ctrl+r to try again"))
            return
        if self.restarting:
            return  # a grant restarted parleyd; the turn is asked again once it is back
        await self.reload()
        last = next((t for t in reversed(self.thread.get("turns", [])) if t["role"] == "assistant" and t["content"] and not t.get("tool_calls")), None)
        if last and self.app.settings["read_aloud"] != "off" and not self.voice_off:
            await self.read([f"said{last['n']}"], last["n"], [{"kind": "said"}])

    async def on_permission(self, ev: dict, tools: dict[str, Block]) -> None:
        for b in tools.values():
            if "result" not in b.data:
                b.data["waiting"] = True
                self.doc.redraw(b.key)
        ask = {"folder": ev["folder"], "name": ev["name"], "parent": str(Path(ev["folder"]).parent), "why": ev.get("why", "")}
        if ev["folder"] in self.app.settings["never_ask"]:
            answer = "never"
        else:
            answer = await self.ask_permission(ask, mid_turn=True)
        if answer in ("repo", "parent"):
            restarted = await self.grant(ask, answer)
            if restarted:
                # parleyd came back with the folder mounted; the old stream is gone. Ask again.
                self.restarting = False
                self.draw_top()
                self.send(None, regenerate=True)
                return
            reply = "once" if restarted is None else "granted"  # None: the grant failed
        else:
            reply = "never" if answer == "never" else "once"
        try:
            await self.app.http.post(f"/threads/{self.thread_id}/permission", json={"request_id": ev["request_id"], "answer": reply})
        except httpx.HTTPError:
            pass

    async def ask_permission(self, ask: dict, mid_turn: bool) -> str:
        self.permission_badge = True
        self.draw_top()
        try:
            await self.app.http.post("/announce", json={"text": f"parley is requesting permission to read the {ask['name']} folder."})
        except httpx.HTTPError:
            pass
        answer = await self.app.push_screen_wait(PermissionModal(ask, mid_turn))
        self.permission_badge = False
        self.draw_top()
        if answer == "never":
            self.app.settings["never_ask"] = sorted(set(self.app.settings["never_ask"]) | {ask["folder"]})
            ts.save(self.app.s.home, self.app.settings)
        return answer or "once"

    async def grant(self, ask: dict, answer: str) -> bool | None:
        """Add the folder to ~/.parley/roots and remount. True if parleyd was restarted, False if
        granted without a restart (a development parleyd), None if nothing was granted."""
        folder = grant_folder(ask, answer)
        try:
            roots.add(self.app.s.home, folder)
        except roots.RootError as exc:
            self.app.notify(str(exc), severity="error")
            return None
        self.restarting = True
        self.draw_top()
        try:
            restarted = await asyncio.to_thread(control.apply_roots, self.app.s, True)
        except Exception as exc:  # noqa: BLE001
            self.app.notify(f"Couldn't remount: {exc}", severity="error")
            restarted = False
        if restarted:
            deadline = time.monotonic() + HEALTH_WAIT_S
            await asyncio.sleep(1.0)
            while time.monotonic() < deadline:
                try:
                    if (await self.app.http.get("/health", timeout=2)).status_code == 200:
                        break
                except httpx.HTTPError:
                    pass
                await asyncio.sleep(0.5)
            if self.held:
                await self._hold()
        self.restarting = False
        self.app.notify(f"granted (read-only): {folder}")
        self.draw_top()
        return restarted

    # --- reading and diving ---------------------------------------------------------------------

    async def read(self, targets: list[str], turn: int, parts: list[dict]) -> None:
        if self.voice_off:
            return
        await self.app.reader.start(self.doc, {"thread_id": self.thread_id, "turn": turn, "parts": parts}, targets,
                                    voice_speed=float(self.app.settings["voice_speed"]))
        self.doc.following = True

    def _reply_turn(self) -> int | None:
        b = self.doc.current()
        if b is not None and b.kind in ("said", "section"):
            return b.turn
        replies = [x.turn for x in self.doc.blocks if x.kind == "said"]
        return replies[-1] if replies else None

    @work(group="read")
    async def action_read(self) -> None:
        b = self.doc.current()
        if b is None or isinstance(self.app.focused, Input):
            return
        if b.kind in ("tool", "thinking"):
            self.doc.action_fold(b.open)
        elif b.kind == "said":
            await self.read([b.key], b.turn, [{"kind": "said"}])
        elif b.kind == "section":
            await self.read([b.key], b.turn, [{"kind": "section", "n": b.n}])

    @work(group="read")
    async def action_read_all(self) -> None:
        turn = self._reply_turn()
        if turn is None:
            return
        secs = [x for x in self.doc.blocks if x.kind == "section" and x.turn == turn]
        await self.read([x.key for x in secs], turn, [{"kind": "section", "n": x.n} for x in secs])

    @work(group="read")
    async def action_summary(self) -> None:
        b = self.doc.current()
        if b is None or b.kind != "section":
            return
        try:
            r = await self.app.http.post(f"/threads/{self.thread_id}/turns/{b.turn}/sections/{b.n}/summary", timeout=30)
            r.raise_for_status()
            b.said, b.show_said = r.json()["text"], True
        except (httpx.HTTPError, ValueError, KeyError):
            self.app.notify("Couldn't summarize that section", severity="warning")
            return
        self.doc.redraw(b.key)
        await self.read([b.key], b.turn, [{"kind": "section_summary", "n": b.n}])

    def action_dive(self) -> None:
        b = self.doc.current()
        if b is None or b.kind != "section" or self.busy:
            return
        quote = "\n".join("> " + x for x in b.text.splitlines())
        self.send(f"Go deeper on §{b.n} of your last answer:\n{quote}")

    def action_open_step(self) -> None:
        b = self.doc.current()
        if b is not None and b.kind in ("tool", "thinking"):
            self.doc.action_fold(b.open)

    # --- panels ---------------------------------------------------------------------------------

    @work(group="panel")
    async def action_conclusion(self) -> None:
        self.app.notify("drafting a conclusion…")
        try:
            r = await self.app.http.post(f"/threads/{self.thread_id}/conclusion", timeout=180)
            r.raise_for_status()
            text = r.json()["text"]
        except (httpx.HTTPError, ValueError, KeyError):
            self.app.notify("The thread model isn't answering", severity="warning")
            return
        await self.app.push_screen_wait(ConclusionModal(text))

    @work(group="panel")
    async def action_context(self) -> None:
        try:
            r = await self.app.http.get(f"/threads/{self.thread_id}/context")
            r.raise_for_status()
            data = r.json()
        except (httpx.HTTPError, ValueError):
            return
        if await self.app.push_screen_wait(ContextModal(data)) == "reseed":
            await self._reseed()

    @work(group="panel")
    async def action_reseed(self) -> None:
        await self._reseed()

    async def _reseed(self) -> None:
        try:
            r = await self.app.http.post(f"/threads/{self.thread_id}/reseed", json={"user_rules": self._user_rules()})
            r.raise_for_status()
        except httpx.HTTPError:
            self.app.notify("Couldn't re-seed", severity="warning")
            return
        self.app.notify(f"re-seeded: {r.json()['tokens'] / 1000:.1f}k tokens of fresh git and transcript")
        await self.reload()

    @work(group="panel")
    async def action_settings(self) -> None:
        await self.app.open_settings()
        self.doc.show_thinking = self.app.settings["show_thinking"]
        self.doc.refresh_all()

    # --- voice and focus ------------------------------------------------------------------------

    async def action_mute(self) -> None:
        self.voice_off = not self.voice_off
        if self.voice_off:
            await self.app.reader.stop()
            await self._unhold()
        elif self.app.settings["hold_live"]:
            await self._hold()

    def action_follow(self) -> None:
        self.doc.following = True
        b = self.app.reader.playing_block()
        if b is not None:
            self.doc.scroll_to_block(b.key)

    def action_toggle_focus(self) -> None:
        if isinstance(self.app.focused, Input):
            self.doc.focus()
        else:
            self.query_one("#ask", Input).focus()

    def action_focus_input(self) -> None:
        self.query_one("#ask", Input).focus()

    async def action_pause(self) -> None:
        await self.app.action_pause()

    async def action_speed(self, step: int) -> None:
        await self.app.action_speed(step)

    async def action_seek(self, seconds: float) -> None:
        await self.app.action_seek(seconds)

    async def action_close(self) -> None:
        if self.busy:
            self.workers.cancel_group(self, "turn")
        await self.app.reader.stop()
        await self._unhold()
        self.app.pop_screen()
