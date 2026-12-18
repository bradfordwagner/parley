"""`parley tui`: replay what was said, read the full message by section, open deep-dive threads.

Left: played lines, newest first (◆n marks lines with threads). Right: the parley
pane: the spoken line above the full message, split into sections, with the same
gutter, word highlight and keys as a thread. `Tab` moves between the two.

Playback goes through the player's single mpv: the TUI asks parleyd to hold live
lines and queue clips (POST /speak); the player loads them, and the TUI controls
them over the same mpv IPC socket (pause, seek, speed) and follows their position.
Esc (or the end of the reading) releases the hold, and live lines resume.
"""

from __future__ import annotations

import asyncio
from datetime import datetime

import httpx
from textual import on, work
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical
from textual.widget import Widget
from textual.widgets import Footer, Header, Input, Label, ListItem, ListView, Static

from . import tui_settings as ts
from .config import Settings
from . import voices as voices_mod
from .mpv import MPV, MPVError, socket_path
from .tui_doc import Block, escape, Doc, Reader, SummaryBar, current_word, pending_sections, prepare_sections, transcript_markup  # noqa: F401  (re-exported for tests)
from .tui_thread import PickerModal, SettingsModal, WordInput, error_detail, model_options, ThreadScreen, ThreadsScreen, when

REFRESH_S = 3.0
PREPARE_DELAY_S = 0.8  # a line must stay selected this long before its sections are summarized ahead
SPEEDS = ts.SPEEDS


class EntryItem(ListItem):
    def __init__(self, entry: dict):
        self.entry = entry
        repo = entry.get("repo") or "parley"
        mark = f"[#ff8a4c]◆{entry['threads']}[/] " if entry.get("threads") else ""
        super().__init__(Label(f"[dim]{when(entry['played_at'])}[/dim] [b]{escape(repo)}[/b] {mark} {escape(entry['text'])}"))


class ParleyTUI(App):
    TITLE = "parley"
    CSS = """
    #body { height: 1fr; }
    #list { width: 45%; border-right: solid $panel; }
    #right { width: 1fr; padding: 0 1; }
    #meta { height: 1; color: $text-muted; }
    #bar { height: 1; background: $panel; padding: 0 1; }
    #search { display: none; }
    #search.open { display: block; }
    #body > .-maximized { width: 100%; border-right: none; }
    """
    # The status bar stays when a pane is maximized.
    ALLOW_IN_MAXIMIZED_VIEW = "Header, Footer, #bar"
    BINDINGS = [
        Binding("tab", "toggle_focus", "list / parley", priority=True),
        Binding("j", "cursor(1)", "down", show=False),
        Binding("k", "cursor(-1)", "up", show=False),
        Binding("enter", "read", "play"),
        Binding("a", "read_all", "read full"),
        Binding("s", "summary", "summary", show=False),
        Binding("S", "prepare_all", "summarize all", show=False),
        Binding("space", "pause", "pause"),
        Binding("less_than_sign", "seek(-5)", "-5s", show=False),
        Binding("greater_than_sign", "seek(5)", "+5s", show=False),
        Binding("left_square_bracket", "speed(-1)", "slower", show=False),
        Binding("right_square_bracket", "speed(1)", "faster", show=False),
        Binding("f", "follow", "follow", show=False),
        Binding("Z", "maximize", "maximize"),
        Binding("r", "repo", "repo filter"),
        Binding("slash", "search", "search"),
        Binding("t", "thread", "thread"),
        Binding("T", "threads", "all threads"),
        Binding("comma", "settings", "settings"),
        Binding("ctrl+g", "pick_model", "model", priority=True),
        Binding("v", "pick_voice", "voice"),
        Binding("escape", "stop", "stop"),
        Binding("q", "quit_tui", "quit"),
    ]

    def __init__(self, s: Settings, http: httpx.AsyncClient | None = None, mpv: MPV | None = None):
        super().__init__()
        self.s = s
        self.http = http or httpx.AsyncClient(base_url=f"http://127.0.0.1:{s.port}", timeout=10)
        self.mpv = mpv or MPV(socket_path(s.home))
        self.settings = ts.load(s.home)
        self.reader = Reader(self)
        self.entries: list[dict] = []
        self.repo_filter: str | None = None
        self.query: str | None = None
        self.selected: dict | None = None
        self.parley_model: dict = {}  # GET /model: what makes live lines and summaries
        self.billed_hint = False  # told once that S summarizes history on a gateway

    # --- layout ----------------------------------------------------------------------

    def compose(self) -> ComposeResult:
        yield Header()
        with Horizontal(id="body"):
            yield ListView(id="list")
            with Vertical(id="right"):
                yield WordInput(placeholder="search spoken lines and messages, Enter to apply", id="search")
                yield Static("", id="meta")
                yield Doc(id="doc")
                yield SummaryBar(id="hprep")
        yield Static("", id="bar")
        yield Footer()

    @property
    def doc(self) -> Doc:
        return self.query_one("#doc", Doc)

    def model_note(self) -> str:
        m = self.parley_model
        if not m:
            return ""
        if m.get("missing"):
            return f" · model {m.get('label')} not configured (ctrl+g)"
        return f" · GATEWAY {m.get('label')} via {m.get('host')}" if m.get("remote") else " · local models"

    @work(exclusive=True, group="model")
    async def load_model(self) -> None:
        try:
            r = await self.http.get("/model", timeout=30)
            r.raise_for_status()
            self.parley_model = r.json()
        except (httpx.HTTPError, ValueError):
            return
        self.refresh_history()

    @work(exclusive=True, group="model")
    async def action_pick_model(self) -> None:
        """parley's model: local, or a gateway model for live lines, summaries and new threads."""
        try:
            r = await self.http.get("/model", timeout=30)
            r.raise_for_status()
            m = r.json()
        except (httpx.HTTPError, ValueError):
            self.notify("parleyd couldn't list its models", severity="warning")
            return
        options = model_options(m["models"], m["model"], "every session's text")
        if len(options) < 2:
            self.notify("No AI gateway is configured (PARLEY_GATEWAY_URL in ~/.parley/env)")
            return
        spec = await self.push_screen_wait(PickerModal("parley's model: live lines, summaries, new threads", options, search=True))
        if spec is None or spec == m["model"]:
            return
        try:
            r = await self.http.put("/model", json={"model": spec}, timeout=30)
            r.raise_for_status()
            self.parley_model = r.json()
        except (httpx.HTTPError, ValueError) as exc:
            self.notify(f"Couldn't switch models {error_detail(exc)}".strip(), severity="warning")
            return
        m = self.parley_model
        self.notify(f"live lines and new threads now use {m['label']}" + (f" via {m['host']}" if m["remote"] else ""))
        self.refresh_history()

    @work(exclusive=True, group="voice")
    async def action_pick_voice(self) -> None:
        """Pick the Kokoro voice: a group (language and gender) first, then a voice in it."""
        try:
            r = await self.http.get("/voice", timeout=10)
            r.raise_for_status()
            v = r.json()
        except (httpx.HTTPError, ValueError):
            self.notify("parleyd couldn't list its voices", severity="warning")
            return
        if not v["voices"]:
            self.notify("Kokoro isn't answering, so there are no voices to list (parley status)", severity="warning")
            return
        text, who = voices_mod.quote()
        note = f"[i]“{escape(text)}”[/i]  [dim]{escape(who)}[/dim]"
        groups = voices_mod.groups(v["voices"])
        mine = voices_mod.group_of(v["voice"])
        while True:
            options = [(g, f"{'✓ ' if g == mine else '  '}{voices_mod.group_label(g)}  [dim]{len(vs)}[/dim]") for g, vs in groups]
            group = await self.push_screen_wait(PickerModal("voice: pick a language", options, note=note))
            if group is None:
                return
            members = dict(groups)[group]
            options = [(name, f"{'✓ ' if name == v['voice'] else '  '}{escape(voices_mod.voice_label(name))}"
                              f"{'  [dim]default[/dim]' if name == v['default'] else ''}") for name in members]
            name = await self.push_screen_wait(PickerModal(f"voice: {voices_mod.group_label(group)}", options, note=note))
            if name is not None:  # esc goes back to the groups
                break
        if name == v["voice"]:
            return
        try:
            r = await self.http.put("/voice", json={"voice": name}, timeout=10)
            r.raise_for_status()
        except (httpx.HTTPError, ValueError) as exc:
            self.notify(f"Couldn't switch voices {error_detail(exc)}".strip(), severity="warning")
            return
        self.notify(f"voice is now {voices_mod.voice_label(name)}: new clips use it, played ones keep theirs")

    async def on_mount(self) -> None:
        self.load_model()
        self.refresh_history()
        self.set_interval(REFRESH_S, self.refresh_history)
        self.set_interval(0.1, self.tick)
        self.connect_mpv()

    @work(exclusive=True, group="mpv")
    async def connect_mpv(self) -> None:
        try:
            if not self.mpv.connected:
                await self.mpv.connect(timeout=3)
                await self.mpv.observe("time-pos", "pause", "speed", "duration")
            self.watch_mpv()
        except MPVError:
            self.notify("The player isn't running (parley start), so replay is unavailable.", severity="warning")

    @work(exclusive=True, group="events")  # one listener: a reconnect replaces the old one
    async def watch_mpv(self) -> None:
        """Follow mpv for the reader: which of its clips started, and when it ended. A live line
        that was already playing when a reading was asked for finishes first; its end must not
        count as the reading's."""
        while self.mpv.connected:
            ev = await self.mpv.wait_event("start-file", "end-file")
            if ev.get("event") == "start-file":
                try:
                    path = str(await self.mpv.get("path") or "")
                except MPVError:
                    path = ""
                await self.reader.on_start_file(path)
            else:
                await self.reader.on_end_file(ev.get("reason", ""))

    # --- data ----------------------------------------------------------------------

    @work(exclusive=True, group="history")
    async def refresh_history(self) -> None:
        params = {"limit": 200}
        if self.repo_filter:
            params["repo"] = self.repo_filter
        if self.query:
            params["q"] = self.query
        try:
            r = await self.http.get("/history", params=params)
            r.raise_for_status()
            entries = r.json()
        except (httpx.HTTPError, ValueError):
            self.sub_title = "parleyd isn't answering (parley start)"
            return
        self.sub_title = f"{len(entries)} lines" + (f" in {self.repo_filter}" if self.repo_filter else "") + (
            f" matching '{self.query}'" if self.query else "") + self.model_note()
        if [(e["id"], e.get("threads")) for e in entries] == [(e["id"], e.get("threads")) for e in self.entries]:
            return
        self.entries = entries
        lv = self.query_one("#list", ListView)
        keep = self.selected["id"] if self.selected else None
        await lv.clear()
        await lv.extend([EntryItem(e) for e in entries])
        index = next((i for i, e in enumerate(entries) if e["id"] == keep), 0 if entries else None)
        if index is not None:
            lv.index = index

    @on(ListView.Highlighted, "#list")
    def _picked(self, event: ListView.Highlighted) -> None:
        if event.item is None or not isinstance(event.item, EntryItem):
            return
        if self.selected and self.selected["id"] == event.item.entry["id"]:
            return
        self.selected = event.item.entry
        self.load_entry()

    @on(ListView.Selected, "#list")
    def _enter(self, event: ListView.Selected) -> None:
        # The focused list takes Enter as its own "select", so play from here.
        self.play_said()

    @work(exclusive=True, group="entry")
    async def load_entry(self) -> None:
        entry = self.selected
        if not entry:
            return
        doc = self.doc
        # The pane's section keys (s1, s2…) repeat across lines: stop the last line's summaries
        # before they land on this one's blocks.
        self.workers.cancel_group(self, "hprepare")
        said = Block("said", "said", entry["text"])
        if self.reader.doc is doc and self.reader.active:
            await self.reader.stop()
        await doc.set_blocks([said])
        self.query_one("#meta", Static).update(
            f"[dim]{escape(entry.get('repo') or 'parley')} · {when(entry['played_at'])} · {entry.get('kind', '')}"
            f" · {entry.get('voice', '')}[/dim]")
        try:
            secs, tim = await self._fetch(entry["id"])
        except (httpx.HTTPError, ValueError, KeyError):
            return
        if not self.selected or self.selected["id"] != entry["id"]:
            return
        said.timings, said.text = tim.get("timings") or [], tim.get("text", said.text)
        blocks = [said] + [Block(f"s{s['n']}", "section", s["text"], s.get("title", ""), s["n"], said=s.get("said", ""))
                           for s in secs]
        await doc.set_blocks(blocks)
        self.auto_prepare(entry["id"])

    # --- background summaries -----------------------------------------------------------

    def auto_prepare(self, entry_id: str) -> None:
        """Summarize the shown line's sections ahead (summary and MP3 each), as threads do.
        History summaries come from parley's model: `local only` (the default) skips them while
        that is a gateway model, and S runs them on request."""
        mode = self.settings.get("background_summaries", "local only")
        if mode != "off" and pending_sections(self.doc):
            self.run_worker(self._auto_prepare(entry_id, mode), group="hprepare", exclusive=True, exit_on_error=False)

    async def _auto_prepare(self, entry_id: str, mode: str) -> None:
        await asyncio.sleep(PREPARE_DELAY_S)  # j/k through the list: only the line you stop on
        if not self.selected or self.selected["id"] != entry_id:
            return
        if mode == "local only":
            if not self.parley_model:
                try:
                    r = await self.http.get("/model", timeout=30)
                    r.raise_for_status()
                    self.parley_model = r.json()
                except (httpx.HTTPError, ValueError):
                    return  # unknown: never risk a billed call unasked
            if self.parley_model.get("remote"):
                if not self.billed_hint:
                    self.billed_hint = True
                    self.notify("Section summaries would run on the gateway (billed): press S in the parley pane to make them",
                                timeout=8)
                return
        await self._prepare(entry_id)

    def action_prepare_all(self) -> None:
        if isinstance(self.focused, Input) or not self.selected:
            return
        if not pending_sections(self.doc):
            self.notify("Every section is summarized")
            return
        self.run_worker(self._prepare(self.selected["id"]), group="hprepare", exclusive=True, exit_on_error=False)

    async def _prepare(self, entry_id: str) -> None:
        keys = [b.key for b in pending_sections(self.doc)]
        if keys:
            await prepare_sections(self, self.doc, self.query_one("#hprep", SummaryBar), keys,
                                   lambda b: {"history_id": entry_id})

    async def _fetch(self, entry_id: str) -> tuple[list[dict], dict]:
        r = await self.http.get(f"/history/{entry_id}/sections")
        r.raise_for_status()
        secs = r.json()["sections"]
        try:
            t = await self.http.get(f"/history/{entry_id}/timings", timeout=60)
            tim = t.json() if t.status_code == 200 else {}
        except httpx.HTTPError:
            tim = {}
        return secs, tim

    # --- reading -------------------------------------------------------------------

    def _voice_speed(self) -> float:
        return float(self.settings["voice_speed"])

    @work(exclusive=True, group="play")
    async def play_said(self) -> None:
        if self.selected:
            await self.reader.start(self.doc, {"history_id": self.selected["id"], "parts": [{"kind": "said"}]}, ["said"])
            self.doc.following = True

    def action_read(self) -> None:
        b = self.doc.current() if self.focused is self.doc else None
        if b is None or b.kind == "said":
            self.play_said()
        elif b.kind == "section":
            self.read_parts([b.key], [{"kind": "section", "n": b.n}])

    @work(exclusive=True, group="play")
    async def read_parts(self, targets: list[str], parts: list[dict]) -> None:
        if self.selected:
            await self.reader.start(self.doc, {"history_id": self.selected["id"], "parts": parts}, targets,
                                    voice_speed=self._voice_speed())
            self.doc.following = True

    def action_read_all(self) -> None:
        secs = [b for b in self.doc.blocks if b.kind == "section"]
        if secs:
            self.read_parts([b.key for b in secs], [{"kind": "section", "n": b.n} for b in secs])

    @work(group="summary")
    async def action_summary(self) -> None:
        b = self.doc.current()
        if b is None or b.kind != "section" or not self.selected:
            return
        try:
            r = await self.http.post(f"/history/{self.selected['id']}/sections/{b.n}/summary", timeout=90)
            r.raise_for_status()
            b.said, b.show_said = r.json()["text"], True
        except (httpx.HTTPError, ValueError, KeyError):
            self.notify("Couldn't summarize that section", severity="warning")
            return
        self.doc.redraw(b.key)
        self.read_parts([b.key], [{"kind": "section_summary", "n": b.n}])

    def tick(self) -> None:
        p = self.mpv.properties
        pos = p.get("time-pos")
        self.reader.tick(pos)
        if not self.on_history():
            return  # a thread screen draws its own bar
        b = self.reader.playing_block()
        icon = "⏸" if p.get("pause") else "▶"
        if b is not None:
            what = "spoken line" if b.kind == "said" else f"§{b.n}"
            state = f"{icon} {what} {pos or 0:5.1f}s / {p.get('duration') or 0:4.1f}s"
        elif self.reader.active:
            state = "waiting for the current line to finish…"
        else:
            state = "live (Enter replays the selected line, a reads the full message)"
        follow = "" if self.doc.following else "   following paused · f to follow"
        self.query_one("#bar", Static).update(f"{state}    speed {float(self.settings['playback_speed']):.2f}x{follow}")

    # --- playback control ------------------------------------------------------------

    async def _mpv(self, *cmd) -> None:
        # Only the reading's own clip is ours to control, never a live line still finishing.
        if not self.reader.started or not self.mpv.connected:
            return
        try:
            await self.mpv.command(*cmd)
        except MPVError:
            pass

    async def action_pause(self) -> None:
        if self.reader.active:
            await self._mpv("cycle", "pause")

    async def action_seek(self, seconds: float) -> None:
        await self._mpv("seek", seconds, "relative")

    async def action_seek_to(self, seconds: float, key: str = "said") -> None:
        playing = self.reader.playing_block()
        if playing is not None and playing.key == key:
            await self._mpv("seek", seconds, "absolute")
        elif key == "said" and self.on_history():
            self.play_said()  # a worker: starts the line on screen; not awaitable

    async def action_speed(self, step: int) -> None:
        cur = float(self.settings["playback_speed"])
        i = min(range(len(SPEEDS)), key=lambda k: abs(SPEEDS[k] - cur))
        new = SPEEDS[max(0, min(len(SPEEDS) - 1, i + step))]
        self.settings["playback_speed"] = new
        ts.save(self.s.home, self.settings)  # remembered
        await self._mpv("set_property", "speed", new)  # never a live line's speed

    def action_follow(self) -> None:
        self.doc.following = True
        b = self.reader.playing_block()
        if b is not None:
            self.doc.scroll_to_block(b.key)

    async def open_settings(self) -> None:
        values = await self.push_screen_wait(SettingsModal(self.settings))
        if values is not None:
            self.settings = {**self.settings, **values}
            ts.save(self.s.home, self.settings)
            if self.reader.started:
                await self._mpv("set_property", "speed", float(self.settings["playback_speed"]))

    @work(group="settings")
    async def action_settings(self) -> None:
        await self.open_settings()

    # --- list, search, threads -------------------------------------------------------

    def on_history(self) -> bool:
        """The history screen is showing (not a thread or a panel on top of it)."""
        return len(self.screen_stack) == 1

    def check_action(self, action: str, parameters: tuple) -> bool | None:
        # History-only keys do nothing on a thread screen (which has its own for the rest).
        if action in ("thread", "threads", "repo", "search", "read", "read_all", "summary", "cursor", "toggle_focus", "quit_tui", "pick_model", "maximize"):
            return self.on_history()
        return True

    def action_toggle_focus(self) -> None:
        to_list = self.focused is self.doc
        if to_list:
            self.query_one("#list", ListView).focus()
        else:
            self.doc.focus()
        self.show_pane("#list" if to_list else "#right")

    def active_pane(self) -> Widget:
        """The pane holding focus: the parley pane (search, meta, doc, bar) or the list."""
        right = self.query_one("#right", Vertical)
        return right if self.focused is not None and right in self.focused.ancestors_with_self else self.query_one("#list", ListView)

    def action_maximize(self) -> None:
        """Z: the active pane fills the history screen; again to restore. Tab swaps panes."""
        if self.screen.maximized is not None:
            self.screen.minimize()
        else:
            self.screen.maximized = self.active_pane()

    @property
    def escape_to_minimize(self) -> bool:
        # On history, Esc stops playback and Z restores a maximized pane; elsewhere Textual's default.
        return False if self.on_history() else super().escape_to_minimize

    def show_pane(self, pane: str) -> None:
        """Keep a maximized history screen on the pane that is about to take focus."""
        if self.screen.maximized is not None:
            self.screen.maximized = self.query_one(pane)

    def action_repo(self) -> None:
        repos = sorted({e.get("repo") or "parley" for e in self.entries} | ({self.repo_filter} if self.repo_filter else set()))
        cycle = [None, *repos]
        self.repo_filter = cycle[(cycle.index(self.repo_filter) + 1) % len(cycle)]
        self.entries = []
        self.refresh_history()

    def action_search(self) -> None:
        box = self.query_one("#search", Input)
        box.add_class("open")
        self.show_pane("#right")
        box.focus()
        box.select_all()  # a new search replaces the last one; WordInput keeps its place on focus

    @on(Input.Submitted, "#search")
    def _search(self, event: Input.Submitted) -> None:
        self.query = event.value.strip() or None
        event.input.remove_class("open")
        self.show_pane("#list")
        self.query_one("#list", ListView).focus()
        self.entries = []
        self.refresh_history()

    @work(group="thread")
    async def action_thread(self) -> None:
        entry = self.selected
        if not entry:
            return
        await self.reader.stop()
        try:  # asked fresh: the selected entry may predate a thread opened since
            existing = (await self.http.get("/threads", params={"history_id": entry["id"]})).json()
        except (httpx.HTTPError, ValueError):
            existing = []
        if existing:
            options = [("new", "+ new thread")] + [
                (t["id"], f"{when(t['created_at'])}  {escape((t.get('title') or '(no question yet)')[:60])}  [dim]{t.get('turns', 0)} turns[/dim]")
                for t in existing]
            pick = await self.push_screen_wait(PickerModal("threads on this line", options))
            if pick is None:
                return
            if pick != "new":
                await self.push_screen(ThreadScreen(thread_id=pick))
                return
        await self.push_screen(ThreadScreen(history=entry))

    async def action_threads(self) -> None:
        await self.reader.stop()
        await self.push_screen(ThreadsScreen())

    async def action_stop(self) -> None:
        box = self.query_one("#search", Input)
        if box.has_class("open"):
            box.remove_class("open")
            self.show_pane("#list")
            self.query_one("#list", ListView).focus()
            return
        await self.reader.stop()

    async def action_quit_tui(self) -> None:
        await self.reader.stop()
        await self.mpv.close()
        await self.http.aclose()
        self.exit()

    def action_cursor(self, step: int) -> None:
        lv = self.query_one("#list", ListView)
        if step > 0:
            lv.action_cursor_down()
        else:
            lv.action_cursor_up()


def main(s: Settings) -> None:
    ParleyTUI(s).run()
