"""The parley pane: a spoken line above sections, with a gutter, word highlight and vim keys.

History (one message) and threads (turns of questions, thinking, tool steps and
replies) both render as a `Doc`: a scrolling column of blocks. Some blocks can be
moved to (sections, tool steps, thinking); the cursor sits on one of them.

The `Reader` reads blocks aloud through parleyd's /speak and the player's mpv,
and follows along: the gutter shows what the next key reads (orange ▌), what is
being spoken (green ┃) and what was spoken (dim │); the spoken word is highlighted
and the view scrolls with it unless you move away (`f` follows again).
"""

from __future__ import annotations

import asyncio
import re
import time
from dataclasses import dataclass, field
from functools import lru_cache

import httpx
from textual.binding import Binding
from textual.containers import Horizontal, VerticalScroll
from textual.widgets import Label, ProgressBar, Static

from .mpv import MPVError


def escape(text: str) -> str:
    """Escape text for Textual markup, safe to put next to any tag.

    Textual's own `escape` only escapes whole tag-like runs, so a lone ``[``
    (one token of highlighted code) still pairs with the tag after it. Escape
    every ``[`` instead. Textual also reads any backslash before ``[`` as an
    escape and cannot escape the backslash itself, so text ending in ``\\``
    would swallow the next tag (``[/]`` then has nothing to close): a
    zero-width space breaks that pair.
    """
    out = text.replace("[", "\\[")
    return out + "\u200b" if out.endswith("\\") else out


HOLD_RENEW_S = 10.0
SYNTH_TIMEOUT_S = 210.0  # longer than parleyd gives a 4,000-character clip (tts.synth_timeout)
GAP_GIVE_UP_S = 210.0
ZZ_SECONDS = 1.0  # the second z of `zz` within this long

GUTTER = {"": " ", "t": "[#ff8a4c]▌[/]", "p": "[#8fce8f]┃[/]", "d": "[dim]│[/dim]"}


# --- markdown: model answers rendered as Textual markup -----------------------------------------
# Line-based on purpose: a streaming answer is half-written markdown, and an unclosed fence just
# means "the rest is code". Each piece of text goes through `escape`, so nothing a model writes
# can open or close a tag.

CODE_STYLE = "github-dark"
_INLINE = re.compile(
    r"(?P<code>(?P<ticks>`+)[^`\n]+(?P=ticks))"
    r"|(?P<bold>\*\*[^*\n]+\*\*|(?<!\w)__[^_\n]+__(?!\w))"
    r"|(?P<ital>(?<![\w*])\*[^*\s][^*\n]*\*(?![\w*])|(?<![\w_])_[^_\s][^_\n]*_(?![\w_]))"
    r"|(?P<link>\[[^\]\n]+\]\((?:[^()\s]|\([^()\s]*\))+\))"
)
_HEADING_CLOSE = re.compile(r"(^|\s+)#+\s*$")
_FENCE = re.compile(r"^\s*(```|~~~)\s*([\w+#.-]*)")
_HEADING = re.compile(r"^(#{1,6})\s+(.*)$")
_BULLET = re.compile(r"^(\s*)[-*+]\s+(.*)$")
_NUMBERED = re.compile(r"^(\s*)(\d+[.)])\s+(.*)$")
_RULE = re.compile(r"^\s*([-*_])(\s*\1){2,}\s*$")


def inline_markup(text: str) -> str:
    """`code`, **bold**, *italic* and [links](url) in one line of markdown, the rest escaped."""
    out, pos = [], 0
    for m in _INLINE.finditer(text):
        out.append(escape(text[pos:m.start()]))
        tok = m.group(0)
        if m.lastgroup == "code":
            n = len(m.group("ticks"))
            out.append(f"[#e6c86e on #2b2b2b]{escape(tok[n:-n])}[/]")
        elif m.lastgroup == "bold":
            out.append(f"[b]{inline_markup(tok[2:-2])}[/b]")
        elif m.lastgroup == "ital":
            out.append(f"[i]{inline_markup(tok[1:-1])}[/i]")
        else:
            label, _, url = tok[1:-1].partition("](")
            out.append(f"[u #79b8ff]{escape(label)}[/] [dim]{escape(url)}[/dim]")
        pos = m.end()
    out.append(escape(text[pos:]))
    return "".join(out)


@lru_cache(maxsize=64)
def _lexer(lang: str):
    from pygments.lexers import TextLexer, get_lexer_by_name
    from pygments.util import ClassNotFound
    try:
        return get_lexer_by_name(lang or "text", stripnl=False, ensurenl=False)
    except ClassNotFound:
        return TextLexer(stripnl=False, ensurenl=False)


@lru_cache(maxsize=1)
def _style() -> dict:
    from pygments.styles import get_style_by_name
    return dict(get_style_by_name(CODE_STYLE))


@lru_cache(maxsize=128)
def code_markup(code: str, lang: str) -> tuple[str, ...]:
    """Lines of syntax-coloured code, one markup string per line. Cached: a streaming answer is
    re-rendered on every delta, and its closed fences don't change."""
    style = _style()
    lines, cur = [], []
    for tok, value in _lexer(lang).get_tokens(code):
        while tok not in style and tok.parent:
            tok = tok.parent
        st = style.get(tok, {})
        attrs = " ".join(a for a in (("b" if st.get("bold") else ""), ("i" if st.get("italic") else ""),
                                     (f"#{st['color']}" if st.get("color") else "")) if a)
        for i, part in enumerate(value.split("\n")):
            if i:
                lines.append("".join(cur))
                cur = []
            if part:
                cur.append(f"[{attrs}]{escape(part)}[/]" if attrs else escape(part))
    lines.append("".join(cur))
    return tuple(lines)


def md_markup(text: str) -> str:
    """Markdown as Textual markup: headings, lists, quotes, rules, inline styles and coloured code."""
    out: list[str] = []
    lines = text.split("\n")
    i = 0
    while i < len(lines):
        line = lines[i]
        fence = _FENCE.match(line)
        if fence and fence.group(1) == "```" and "`" in line[fence.end(1):]:
            fence = None  # ```inline code``` on one line, not a fence (an info string has no backticks)
        if fence:
            mark, lang = fence.groups()
            j = i + 1
            while j < len(lines) and not lines[j].lstrip().startswith(mark):
                j += 1
            label = f" [dim]{escape(lang)}[/dim]" if lang else ""
            out.append(f"[#555555]╭─[/]{label}")
            out += [f"[#555555]│[/] {c}" for c in code_markup("\n".join(lines[i + 1:j]), lang)]
            if j < len(lines):
                out.append("[#555555]╰─[/]")
            i = j + 1
            continue
        if h := _HEADING.match(line):
            level, title = len(h.group(1)), _HEADING_CLOSE.sub("", h.group(2).rstrip())
            color = "#ff8a4c" if level == 1 else "#79b8ff" if level == 2 else "#8fce8f"
            out.append(f"[b {color}]{inline_markup(title)}[/]")
        elif _RULE.match(line):
            out.append("[dim]" + "─" * 40 + "[/dim]")
        elif b := _BULLET.match(line):
            depth = len(b.group(1).expandtabs(4)) // 2
            dot = "•◦▪"[depth % 3]
            out.append(f"{'  ' * depth}[#ff8a4c]{dot}[/] {inline_markup(b.group(2))}")
        elif n := _NUMBERED.match(line):
            depth = len(n.group(1).expandtabs(4)) // 2
            out.append(f"{'  ' * depth}[#ff8a4c]{escape(n.group(2))}[/] {inline_markup(n.group(3))}")
        elif line.lstrip().startswith(">"):
            out.append(f"[#555555]┃[/] [i]{inline_markup(line.lstrip()[1:].lstrip())}[/i]")
        else:
            out.append(inline_markup(line))
        i += 1
    return "\n".join(out)


def transcript_markup(timings: list[dict], text: str, current: int | None, key: str = "") -> str:
    """Words as clickable links (seek to their start in block `key`'s clip); the current one highlighted."""
    if not timings:
        return escape(text)
    out = []
    for i, w in enumerate(timings):
        word = str(w.get("word", ""))
        piece = f"[@click=app.seek_to({float(w.get('start', 0)):.3f},{key!r})]{escape(word)}[/]"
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


@dataclass
class Block:
    key: str
    kind: str                 # said | section | thinking | tool | user | note | stream
    text: str = ""            # markdown (section, stream), plain (said, user, note), reasoning (thinking)
    title: str = ""
    n: int = 0                # section number
    turn: int = 0             # thread turn the block belongs to (0 for history)
    said: str = ""            # a section's spoken summary, once asked for
    show_said: bool = False
    folded: bool = False
    open: bool = False        # tool step or thinking expanded
    gutter: str = ""          # "" | t | p | d
    timings: list = field(default_factory=list)
    spoken: str = ""          # the text the timings belong to (shown while it is spoken)
    speaking: bool = False
    highlight: int | None = None
    data: dict = field(default_factory=dict)  # tool: name, args, result, refused, seconds; thinking: seconds, tokens, live

    @property
    def navigable(self) -> bool:
        return self.kind in ("section", "tool", "thinking", "said")


def _lines(gutter: str, body: str, indent: str = "") -> str:
    g = GUTTER.get(gutter, " ")
    return "\n".join(f"{g}{indent}{line}" for line in body.split("\n"))


def render(b: Block, show_thinking: str = "live") -> str:
    if b.kind == "said":
        words = transcript_markup(b.timings, b.text, b.highlight, b.key) if b.timings else escape(b.text)
        return f"{GUTTER.get(b.gutter, ' ')}[dim]said[/dim]  {words}"
    if b.kind == "user":
        return f" [b #79b8ff]you[/]  {escape(b.text)}"
    if b.kind == "note":
        return f" [#e6c86e]{escape(b.text)}[/]"
    if b.kind == "stream":
        return " [b #8fce8f]parley[/]\n" + _lines("", md_markup(b.text) + "[reverse] [/reverse]", "  ")
    if b.kind == "thinking":
        secs, toks = b.data.get("seconds", 0.0), b.data.get("tokens", 0)
        if show_thinking == "hidden" and not b.open:
            return ""
        if b.data.get("live"):
            if show_thinking == "collapsed" and not b.open:
                return f" [#ff8a4c]◐[/] [b]thinking[/b] [dim]· {secs:.1f} s · {toks} tok[/dim]"
            tail = "\n".join(b.text.splitlines()[-4:]) or "…"
            return f" [#ff8a4c]◐[/] [b]thinking[/b] [dim]· {secs:.1f} s · {toks} tok[/dim]\n" + \
                "\n".join(f" [dim]┆ {escape(x)}[/dim]" for x in tail.split("\n"))
        took = "" if secs is None else f" for {secs:.1f} s"  # no time saved: older threads
        head = f" [dim]{'▾' if b.open else '▸'} thought{took}[/dim]"
        return head + ("\n" + "\n".join(f" [dim]┆ {escape(x)}[/dim]" for x in b.text.splitlines()) if b.open else "")
    if b.kind == "tool":
        d = b.data
        args = " ".join(str(v) for v in (d.get("args") or {}).values())[:60]
        if d.get("waiting"):
            state = "[#ff7b72]waiting for your permission[/]"
            mark = "[#ff8a4c]◐[/]"
        elif "result" not in d:
            state, mark = "[#e6c86e]running[/]", "[#ff8a4c]◐[/]"
        elif d.get("refused"):
            state, mark = f"[#ff7b72]{escape(d['result'].splitlines()[0][:60])}[/]", "[#ff7b72]✗[/]"
        else:
            state, mark = f"[#8fce8f]{d.get('tokens', 0)} tok[/]  [dim]{d.get('seconds', 0):.1f} s[/dim]", "[#8fce8f]✓[/]"
        line = f" {mark} [#ff8a4c]{escape(d.get('name', ''))}[/] [dim]{escape(args)}[/dim]  {state}"
        if b.open and d.get("result"):
            body = "\n".join(f"   [dim]┆ {escape(x)}[/dim]" for x in d["result"].splitlines()[:40])
            line += "\n" + body
        return line
    # section
    head = f"[dim]§{b.n}[/dim] "
    if b.folded:
        summary = b.said or (b.title or b.text.strip().splitlines()[0] if b.text.strip() else "")
        return _lines(b.gutter, f"{head}[dim]▸[/dim] {escape(summary)}")
    if b.speaking and b.timings:
        body = head + transcript_markup(b.timings, b.spoken, b.highlight, b.key)
    else:
        body = head + md_markup(b.text)
    out = _lines(b.gutter, body)
    if b.show_said and b.said:
        out += "\n" + _lines(b.gutter, f"   [dim]said §{b.n}[/dim]  {escape(b.said)}")
    return out


class BlockView(Static):
    def __init__(self, block: Block):
        super().__init__("", classes=f"block {block.kind}")
        self.block = block


class Doc(VerticalScroll, can_focus=True):
    """A column of blocks with a cursor. Keys act on the block under the cursor (see the screens)."""

    BINDINGS = [
        Binding("j,down", "move(1)", "move", show=False),
        Binding("k,up", "move(-1)", "move", show=False),
        Binding("h,left", "fold(True)", "fold", show=False),
        Binding("l,right", "fold(False)", "unfold", show=False),
        Binding("g", "jump(0)", "first", show=False),
        Binding("G", "jump(-1)", "last", show=False),
        Binding("z", "z", "zz centre", show=False),
    ]
    DEFAULT_CSS = """
    Doc { height: 1fr; }
    Doc .block { width: 100%; }
    Doc .block.user { border-top: heavy $primary; margin-top: 1; }
    Doc .block.user:first-child { border-top: none; margin-top: 0; }
    Doc .cursor { background: $boost; }
    Doc:focus .cursor { background: $panel-lighten-1; }
    """

    def __init__(self, *, id: str | None = None, show_thinking: str = "live"):
        super().__init__(id=id)
        self.blocks: list[Block] = []
        self.views: dict[str, BlockView] = {}
        self.cursor: str | None = None
        self.show_thinking = show_thinking
        self.following = True
        self._follow_queued = False  # a follow_end scroll is waiting for the next refresh
        self._z_at = 0.0  # when the first z of a `zz` was pressed

    # --- content ----------------------------------------------------------------------

    async def set_blocks(self, blocks: list[Block]) -> None:
        self.blocks = list(blocks)
        await self.remove_children()
        self.views = {b.key: BlockView(b) for b in self.blocks}
        if self.views:
            await self.mount_all(self.views.values())
        keys = [b.key for b in self.nav()]
        if self.cursor not in keys:
            self.cursor = keys[0] if keys else None
        self.refresh_all()

    async def add_block(self, block: Block) -> None:
        self.blocks.append(block)
        view = BlockView(block)
        self.views[block.key] = view
        await self.mount(view)
        if self.cursor is None and block.navigable:
            self.cursor = block.key
        self.redraw(block.key)

    def get(self, key: str) -> Block | None:
        return next((b for b in self.blocks if b.key == key), None)

    def nav(self) -> list[Block]:
        return [b for b in self.blocks if b.navigable and not (b.kind == "thinking" and self.show_thinking == "hidden")]

    def redraw(self, key: str) -> None:
        b, v = self.get(key), self.views.get(key)
        if b is None or v is None:
            return
        v.update(render(b, self.show_thinking))
        v.set_class(key == self.cursor, "cursor")

    def refresh_all(self) -> None:
        for b in self.blocks:
            self.redraw(b.key)

    def current(self) -> Block | None:
        return self.get(self.cursor) if self.cursor else None

    def place_cursor(self, key: str) -> None:
        """Put the cursor on `key` without scrolling or pausing following (a new reply landed)."""
        if key not in {b.key for b in self.nav()} or key == self.cursor:
            return
        old, self.cursor = self.cursor, key
        for k in (old, key):
            if k:
                self.redraw(k)

    def follow_end(self) -> None:
        """Keep the newest text in view while following. After the next refresh, so the block that
        just grew is laid out and the end really is the end. One pending scroll at a time, and
        `following` is checked again when it runs, so scrolling up in between is not undone."""
        if self.following and not self._follow_queued:
            self._follow_queued = True
            self.call_after_refresh(self._follow)

    def _follow(self) -> None:
        self._follow_queued = False
        if self.following:
            self.scroll_end(animate=False, immediate=True)

    # Scrolling back to read pauses following, as moving the cursor does; f resumes. Textual runs the
    # base class's handler for these messages too, so they must not call super (that scrolls twice).
    def _on_mouse_scroll_up(self, event) -> None:
        if not (event.ctrl or event.shift) and self.scroll_y > 0:
            self.following = False

    def _on_scroll_up(self, event) -> None:  # click on the scrollbar above the thumb
        self.following = False

    def _on_scroll_to(self, message) -> None:  # scrollbar drag
        if message.y is not None and message.y < self.scroll_y:
            self.following = False

    def action_page_up(self) -> None:
        self.following = False
        super().action_page_up()

    def action_scroll_home(self) -> None:
        self.following = False
        super().action_scroll_home()

    def scroll_to_block(self, key: str) -> None:
        v = self.views.get(key)
        if v is not None:
            self.scroll_to_widget(v, animate=False)

    # --- keys ---------------------------------------------------------------------------

    def action_move(self, step: int) -> None:
        nav = self.nav()
        if not nav:
            return
        keys = [b.key for b in nav]
        i = keys.index(self.cursor) if self.cursor in keys else 0
        old, self.cursor = self.cursor, keys[max(0, min(len(keys) - 1, i + step))]
        self.following = False  # moving away pauses following; f resumes
        for k in (old, self.cursor):
            if k:
                self.redraw(k)
        self.scroll_to_block(self.cursor)

    def action_jump(self, where: int) -> None:
        nav = self.nav()
        if nav:
            self.action_move((len(nav) if where < 0 else -len(nav)))

    def action_z(self) -> None:
        """`zz`, as in vim: centre the block under the cursor in the view."""
        now = time.monotonic()
        if now - self._z_at > ZZ_SECONDS:
            self._z_at = now
            return
        self._z_at = 0.0
        self.centre()

    def centre(self) -> None:
        v = self.views.get(self.cursor) if self.cursor else None
        if v is None:
            return
        self.following = False  # like moving: the spoken word no longer pulls the view
        self.scroll_to_widget(v, animate=False, center=True)

    def action_fold(self, fold: bool) -> None:
        b = self.current()
        if b is None:
            return
        if b.kind == "section":
            b.folded = fold
        elif b.kind in ("tool", "thinking"):
            b.open = not fold
        self.redraw(b.key)


class Reader:
    """Reads blocks aloud (POST /speak), follows mpv, and keeps the hold renewed while it reads."""

    def __init__(self, app):
        self.app = app
        self.doc: Doc | None = None
        self.clips: list[dict] = []   # {audio_url, timings_url, target}
        self.current: int | None = None
        self.active = False           # a reading was asked for (the hold is ours)
        self.started = False          # mpv is playing one of our clips (not a live line finishing)
        self._hold_at = 0.0
        self._gap_since: float | None = None  # between clips: the next one may still be being made

    @property
    def http(self) -> httpx.AsyncClient:
        return self.app.http

    async def _release(self) -> None:
        try:
            await self.http.post("/release")
        except httpx.HTTPError:
            pass

    async def start(self, doc: Doc, body: dict, targets: list[str], voice_speed: float | None = None) -> bool:
        """Read `targets` (block keys), one clip each, in order. False if nothing could be made."""
        mpv = self.app.mpv
        if not mpv.connected:
            self.app.connect_mpv()
            self.app.notify("Connecting to the player…")
            return False
        if self.started:  # another reading is playing: end it now; its end must not release the hold
            self.started = False
            try:
                await mpv.command("stop")
            except MPVError:
                pass
        self._clear(keep_done=False)
        self.doc = doc
        self.active, self.started, self.current = True, False, None
        self.clips = []
        if voice_speed is not None and abs(voice_speed - 1.0) > 1e-6:
            body = {**body, "voice_speed": voice_speed}
        for k in targets:
            b = doc.get(k)
            if b is not None:
                b.gutter = "t"
                doc.redraw(k)
        try:
            await self.http.post("/hold")
            self._hold_at = time.monotonic()
            r = await self.http.post("/speak", json=body, timeout=SYNTH_TIMEOUT_S)
            r.raise_for_status()
            clips = r.json()["clips"]
        except (httpx.HTTPError, ValueError, KeyError):
            self.active = False
            self._clear(keep_done=False)
            self.app.notify("Couldn't read that aloud (is the voice server running?)", severity="warning")
            await self._release()
            return False
        self.clips = [{**c, "target": t} for c, t in zip(clips, targets)]
        return True

    def _clear(self, keep_done: bool = True) -> None:
        """Drop the reading's marks: what was being spoken becomes spoken (dim), what was next is unmarked."""
        if self.doc is None:
            return
        for b in self.doc.blocks:
            new = b.gutter
            if b.gutter == "p":
                new = "d" if keep_done else ""
            elif b.gutter == "t" or (b.gutter == "d" and not keep_done):
                new = ""
            if new != b.gutter or b.speaking:
                b.gutter, b.speaking, b.highlight = new, False, None
                self.doc.redraw(b.key)

    async def on_start_file(self, path: str) -> None:
        if not self.active:
            return
        idx = next((i for i, c in enumerate(self.clips) if path.endswith(c["audio_url"])), None)
        self.started = idx is not None
        if idx is None:
            return
        self.current = idx
        self._gap_since = None
        doc = self.doc
        for i, c in enumerate(self.clips):
            b = doc.get(c["target"]) if doc else None
            if b is None:
                continue
            b.gutter = "d" if i < idx else ("p" if i == idx else "t")
            b.speaking = i == idx
            doc.redraw(b.key)
        await self._load_timings(idx)
        speed = float(self.app.settings.get("playback_speed", 1.0))
        try:
            await self.app.mpv.command("set_property", "speed", speed)
        except MPVError:
            pass

    async def _load_timings(self, idx: int) -> None:
        clip = self.clips[idx]
        try:
            r = await self.http.get(clip["timings_url"])
            r.raise_for_status()
            data = r.json()
        except (httpx.HTTPError, ValueError):
            return
        b = self.doc.get(clip["target"]) if self.doc else None
        if b is not None and self.current == idx:
            b.timings, b.spoken = data.get("timings") or [], data.get("text", "")
            if b.kind == "said":
                b.text = b.spoken or b.text
            self.doc.redraw(b.key)

    async def on_end_file(self, reason: str) -> None:
        if not (self.started and reason in ("eof", "stop", "error")):
            return
        self.started = False
        last = self.current is not None and self.current >= len(self.clips) - 1
        if self.doc is not None and self.current is not None:
            b = self.doc.get(self.clips[self.current]["target"])
            if b is not None:
                b.gutter, b.speaking, b.highlight = "d", False, None
                self.doc.redraw(b.key)
        if last or reason != "eof":
            await self.finish()
        else:
            self._gap_since = time.monotonic()

    async def finish(self) -> None:
        self.active = self.started = False
        self.current = None
        self._clear()
        await self._release()

    async def stop(self) -> None:
        if self.started:
            try:
                await self.app.mpv.command("stop")
            except MPVError:
                pass
        if self.active:
            await self.finish()

    def tick(self, pos: float | None) -> None:
        if self.active and self._gap_since is not None and time.monotonic() - self._gap_since > GAP_GIVE_UP_S:
            self._gap_since = None  # the next clip never came (the voice server failed on it): stop reading
            self.app.run_worker(self.finish(), group="reader", exit_on_error=False)
            return
        if self.active and time.monotonic() - self._hold_at > HOLD_RENEW_S:
            self._hold_at = time.monotonic()
            self.app.run_worker(self.http.post("/hold"), group="hold", exit_on_error=False)
        if not self.started or self.current is None or self.doc is None:
            return
        b = self.doc.get(self.clips[self.current]["target"])
        if b is None:
            return
        hl = current_word(b.timings, pos)
        if hl != b.highlight:
            b.highlight = hl
            self.doc.redraw(b.key)
            if self.doc.following:
                self.doc.scroll_to_block(b.key)

    def playing_block(self) -> Block | None:
        if not self.started or self.current is None or self.doc is None:
            return None
        return self.doc.get(self.clips[self.current]["target"])


# --- background summaries (history pane and threads) ------------------------------------------


class SummaryBar(Horizontal):
    """One line, shown only while sections are being summarized ahead: "summarizing sections 2/5 ▰▰▱"."""

    DEFAULT_CSS = """
    SummaryBar { height: 1; display: none; }
    SummaryBar.on { display: block; }
    SummaryBar .what { width: auto; color: $text-muted; }  /* not the bar's own PercentageStatus, also a Label */
    """

    def compose(self):
        yield Label("", classes="what")
        yield ProgressBar(show_eta=False)

    def start(self, total: int) -> None:
        self.query_one(ProgressBar).update(total=total, progress=0)
        self.add_class("on")

    def note(self, text: str) -> None:
        self.query_one(".what", Label).update(text)

    def advance(self) -> None:
        self.query_one(ProgressBar).advance(1)

    def done(self) -> None:
        self.remove_class("on")


async def prepare_sections(app, doc: "Doc", bar: SummaryBar, keys: list[str], source, wait=lambda: False) -> int:
    """Summarize each section and make its clip ahead of time (POST /prepare), one at a time, with
    the bar. `source(block)` gives the reading's source (history_id, or thread_id and turn); `wait()`
    pauses between sections (a thread turn using the GPU). Returns how many failed; `s` retries one."""
    bar.start(len(keys))
    failed = 0
    try:
        for i, key in enumerate(keys):
            bar.note(f"summarizing sections {i}/{len(keys)} ")
            while wait():
                await asyncio.sleep(0.5)
            b = doc.get(key)
            if b is None or b.said:
                bar.advance()
                continue
            try:
                r = await app.http.post("/prepare", json={**source(b), "parts": [{"kind": "section_summary", "n": b.n}],
                                                          "voice_speed": float(app.settings["voice_speed"])}, timeout=120)
                r.raise_for_status()
                b.said = r.json()["sections"][0]["text"]
            except (httpx.HTTPError, ValueError, KeyError, IndexError):
                failed += 1
            else:
                doc.redraw(key)
            bar.advance()
        bar.note(f"summarized {len(keys) - failed}/{len(keys)} sections ")
        if failed:
            app.notify(f"{failed} section summaries failed; s retries one", severity="warning")
        await asyncio.sleep(2)
    finally:
        bar.done()
    return failed


def pending_sections(doc: "Doc") -> list[Block]:
    return [b for b in doc.blocks if b.kind == "section" and not b.said]
