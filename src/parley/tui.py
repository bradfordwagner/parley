"""`parley tui`: replay what was said, with a click-to-seek transcript.

Left: played lines, newest first. Right: the transcript of the selected line; the
current word is highlighted as it plays, and clicking a word seeks there. Bottom:
play/pause, position, speed.

Playback goes through the player's single mpv: the TUI asks parleyd to hold live
lines and queue a replay (POST /hold, /replay/{id}); the player loads the clip, and
the TUI controls it over the same mpv IPC socket (pause, seek, speed) and follows its
position. Esc (or the end of the clip) releases the hold, and live lines resume.
"""

from __future__ import annotations

import time
from datetime import datetime

import httpx
from textual import on, work
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.markup import escape
from textual.widgets import Footer, Header, Input, Label, ListItem, ListView, Static

from .config import Settings
from .mpv import MPV, MPVError, socket_path

REFRESH_S = 3.0
SYNTH_TIMEOUT_S = 120.0  # longer than Kokoro's own limit for a 4,000-character message (80 s); /replay and /full may synthesize a clip first (a full message takes a while)
HOLD_RENEW_S = 10.0
SPEEDS = [0.75, 1.0, 1.25, 1.5, 1.75, 2.0]


def when(ts: float) -> str:
    t = datetime.fromtimestamp(ts)
    return t.strftime("%H:%M") if t.date() == datetime.now().date() else t.strftime("%a %H:%M")


def transcript_markup(timings: list[dict], text: str, current: int | None) -> str:
    """Words as clickable links (seek to their start); the current one highlighted."""
    if not timings:
        return escape(text)
    out = []
    for i, w in enumerate(timings):
        word = str(w.get("word", ""))
        piece = f"[@click=app.seek_to({float(w.get('start', 0)):.3f})]{escape(word)}[/]"
        if i == current:
            piece = f"[reverse]{piece}[/reverse]"
        glue = "" if (not out or not any(ch.isalnum() for ch in word)) else " "
        out.append(glue + piece)
    return "".join(out)


def current_word(timings: list[dict], pos: float | None) -> int | None:
    if pos is None:
        return None
    for i, w in enumerate(timings):
        if float(w.get("start", 0)) <= pos < float(w.get("end", 0)):
            return i
    return None


class EntryItem(ListItem):
    def __init__(self, entry: dict):
        self.entry = entry
        repo = entry.get("repo") or "parley"
        super().__init__(Label(f"[dim]{when(entry['played_at'])}[/dim] [b]{escape(repo)}[/b]  {escape(entry['text'])}"))


class ParleyTUI(App):
    TITLE = "parley"
    CSS = """
    #body { height: 1fr; }
    #list { width: 45%; border-right: solid $panel; }
    #right { width: 1fr; padding: 0 1; }
    #transcript { height: 1fr; }
    #transcript Static { width: 100%; }
    #bar { height: 1; background: $panel; padding: 0 1; }
    #search { display: none; }
    #search.open { display: block; }
    """
    BINDINGS = [
        Binding("j", "cursor(1)", "down", show=False),
        Binding("k", "cursor(-1)", "up", show=False),
        Binding("enter", "play", "play"),
        Binding("space", "pause", "pause"),
        Binding("left", "seek(-5)", "-5s", show=False),
        Binding("right", "seek(5)", "+5s", show=False),
        Binding("left_square_bracket", "speed(-1)", "slower", show=False),
        Binding("right_square_bracket", "speed(1)", "faster", show=False),
        Binding("f", "full", "full message"),
        Binding("r", "repo", "repo filter"),
        Binding("slash", "search", "search"),
        Binding("t", "thread", "thread"),
        Binding("escape", "stop", "stop"),
        Binding("q", "quit_tui", "quit"),
    ]

    def __init__(self, s: Settings, http: httpx.AsyncClient | None = None, mpv: MPV | None = None):
        super().__init__()
        self.s = s
        self.http = http or httpx.AsyncClient(base_url=f"http://127.0.0.1:{s.port}", timeout=10)
        self.mpv = mpv or MPV(socket_path(s.home))
        self.entries: list[dict] = []
        self.repo_filter: str | None = None
        self.query: str | None = None
        self.selected: dict | None = None
        self.full = False
        self.text = ""
        self.timings: list[dict] = []
        self.replaying = False       # a replay was asked for (the hold is ours)
        self.replay_url = ""         # what the player will load for it
        self.replay_started = False  # mpv is actually playing it (not a live line finishing first)
        self.replay_key: tuple[str, bool] | None = None  # (entry id, full) of the replay
        self.highlight: int | None = None
        self._last_markup = ""
        self._hold_at = 0.0

    # --- layout --------------------------------------------------------------------

    def compose(self) -> ComposeResult:
        yield Header()
        with Horizontal(id="body"):
            yield ListView(id="list")
            with Vertical(id="right"):
                yield Input(placeholder="search spoken lines and messages, Enter to apply", id="search")
                with VerticalScroll(id="transcript"):
                    yield Static("Pick a line and press Enter.", id="words")
        yield Static("", id="bar")
        yield Footer()

    async def on_mount(self) -> None:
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
            self.watch_end()
        except MPVError:
            self.notify("The player isn't running (parley start), so replay is unavailable.", severity="warning")

    @work(exclusive=True, group="events")  # one listener: a reconnect replaces the old one
    async def watch_end(self) -> None:
        """Follow mpv: mark the replay started when mpv loads *its* clip, and release the
        hold when that clip ends. A live line that was already playing when Enter was
        pressed finishes first; its end must not count as the replay's end."""
        while self.mpv.connected:
            ev = await self.mpv.wait_event("start-file", "end-file")
            if ev.get("event") == "start-file":
                try:
                    path = str(await self.mpv.get("path") or "")
                except MPVError:
                    path = ""
                self.replay_started = bool(self.replaying and self.replay_url and path.endswith(self.replay_url))
            elif self.replay_started and ev.get("reason") in ("eof", "stop", "error"):
                self.replaying = self.replay_started = False
                self.highlight = None
                self.render_words()
                await self._release()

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
        title = f"{len(entries)} lines" + (f" in {self.repo_filter}" if self.repo_filter else "") + (
            f" matching '{self.query}'" if self.query else "")
        self.sub_title = title
        if [e["id"] for e in entries] == [e["id"] for e in self.entries]:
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
        self.full = False
        self.text, self.timings = self.selected["text"], []
        self.highlight = None
        self.render_words()
        self.load_timings()

    @on(ListView.Selected, "#list")
    def _enter(self, event: ListView.Selected) -> None:
        # The focused list takes Enter as its own "select", so replay from here.
        self.action_play()

    @work(exclusive=True, group="timings")
    async def load_timings(self) -> None:
        if not self.selected:
            return
        entry_id = self.selected["id"]
        try:
            if self.full:
                r = await self.http.post(f"/history/{entry_id}/full", timeout=SYNTH_TIMEOUT_S)
            else:
                r = await self.http.get(f"/history/{entry_id}/timings")
            r.raise_for_status()
            data = r.json()
        except (httpx.HTTPError, ValueError):
            if self.full:
                self.notify("Couldn't make the full message (is Kokoro running?)", severity="warning")
            return
        if self.selected and self.selected["id"] == entry_id:
            self.text, self.timings = data.get("text", self.text), data.get("timings") or []
            self.render_words()

    # --- rendering -----------------------------------------------------------------

    def render_words(self) -> None:
        label = "full message" if self.full else "spoken line"
        markup = f"[dim]{label}[/dim]\n\n" + transcript_markup(self.timings, self.text, self.highlight)
        if markup != self._last_markup:
            self._last_markup = markup
            self.query_one("#words", Static).update(markup)

    def tick(self) -> None:
        p = self.mpv.properties
        pos, dur = p.get("time-pos"), p.get("duration")
        if self.replaying and time.monotonic() - self._hold_at > HOLD_RENEW_S:
            self.renew_hold()
        if self.replay_started:
            # Only the replay's own words follow it; another line may be shown meanwhile.
            self.highlight = current_word(self.timings, pos) if self._showing_replay() else None
            self.render_words()
        icon = "⏸" if p.get("pause") else "▶"
        if self.replay_started:
            state = f"{icon} {pos or 0:5.1f}s / {dur or 0:4.1f}s"
        elif self.replaying:
            state = "waiting for the current line to finish…"
        else:
            state = "live (Enter replays the selected line)"
        self.query_one("#bar", Static).update(f"{state}    speed {float(p.get('speed') or 1):.2f}x    "
                                              f"{'full message' if self.full else 'spoken line'}")

    # --- playback ------------------------------------------------------------------

    @work(group="hold")
    async def renew_hold(self) -> None:
        self._hold_at = time.monotonic()
        try:
            await self.http.post("/hold")
        except httpx.HTTPError:
            pass

    async def _release(self) -> None:
        try:
            await self.http.post("/release")
        except httpx.HTTPError:
            pass

    @work(exclusive=True, group="play")
    async def action_play(self) -> None:
        if not self.selected:
            return
        if not self.mpv.connected:
            self.connect_mpv()
            self.notify("Connecting to the player…")
            return
        # Fixed now: the selection may move while the requests below are in flight.
        entry_id, full = self.selected["id"], self.full
        if self.replay_started:
            # Another replay is playing: end it now. Its end must not release the hold.
            self.replay_started = False
            try:
                await self.mpv.command("stop")
            except MPVError:
                pass
        # Set before asking: the player may load the clip before the reply arrives.
        self.replaying, self.replay_started = True, False
        self.replay_key = (entry_id, full)
        self.replay_url = f"/history/{entry_id}/full/audio" if full else f"/history/{entry_id}/audio"
        try:
            await self.http.post("/hold")
            self._hold_at = time.monotonic()
            r = await self.http.post(f"/replay/{entry_id}", params={"full": str(full).lower()},
                                     timeout=SYNTH_TIMEOUT_S)
            r.raise_for_status()
        except httpx.HTTPError:
            self.replaying = self.replay_started = False
            self.notify("Couldn't replay that line (is Kokoro running?)", severity="warning")
            await self._release()
            return
        if not self.timings:
            self.load_timings()

    async def _mpv(self, *cmd) -> None:
        # Only the replay's own clip is ours to control, never a live line still finishing.
        if not self.replay_started or not self.mpv.connected:
            return
        try:
            await self.mpv.command(*cmd)
        except MPVError:
            pass

    async def action_pause(self) -> None:
        if self.replaying:
            await self._mpv("cycle", "pause")

    async def action_seek(self, seconds: float) -> None:
        await self._mpv("seek", seconds, "relative")

    def _showing_replay(self) -> bool:
        """The transcript on screen is the clip being replayed (not another line picked since)."""
        return bool(self.replaying and self.selected and (self.selected["id"], self.full) == self.replay_key)

    async def action_seek_to(self, seconds: float) -> None:
        if not self._showing_replay():
            self.action_play()  # a worker: starts the line on screen; not awaitable
            return
        await self._mpv("seek", seconds, "absolute")

    async def action_speed(self, step: int) -> None:
        cur = float(self.mpv.properties.get("speed") or 1.0)
        i = min(range(len(SPEEDS)), key=lambda k: abs(SPEEDS[k] - cur))
        new = SPEEDS[max(0, min(len(SPEEDS) - 1, i + step))]
        await self._mpv("set_property", "speed", new)  # never a live line's speed

    async def action_full(self) -> None:
        self.full = not self.full
        self.timings, self.highlight = [], None
        self.render_words()
        self.load_timings()
        if self.replaying:
            self.action_play()

    def action_repo(self) -> None:
        repos = sorted({e.get("repo") or "parley" for e in self.entries} | ({self.repo_filter} if self.repo_filter else set()))
        cycle = [None, *repos]
        self.repo_filter = cycle[(cycle.index(self.repo_filter) + 1) % len(cycle)]
        self.entries = []
        self.refresh_history()

    def action_search(self) -> None:
        box = self.query_one("#search", Input)
        box.add_class("open")
        box.focus()

    @on(Input.Submitted, "#search")
    def _search(self, event: Input.Submitted) -> None:
        self.query = event.value.strip() or None
        event.input.remove_class("open")
        self.query_one("#list", ListView).focus()
        self.entries = []
        self.refresh_history()

    def action_thread(self) -> None:
        self.notify("Deep-dive threads arrive in M8.")

    async def action_stop(self) -> None:
        box = self.query_one("#search", Input)
        if box.has_class("open"):
            box.remove_class("open")
            self.query_one("#list", ListView).focus()
            return
        if self.replaying:
            await self._mpv("stop")
            self.replaying = self.replay_started = False
            self.highlight = None
            self.render_words()
            await self._release()

    async def action_quit_tui(self) -> None:
        if self.replaying:
            await self._mpv("stop")
            await self._release()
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
