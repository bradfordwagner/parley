"""The thread screen (full width) and the TUI's modal panels.

    ThreadScreen     one thread: header, context line, turns, input box
    ThreadsScreen    every thread (`T`): resume, start a blank one for a repo, delete
    PickerModal      `t` on a line that already has threads: new, or one of them;
                     `ctrl+g` in a thread: the model it runs on (local, or the AI gateway's),
                     with an fzf-style filter box
    PermissionModal  "parley is requesting permission to read …": y / p / o / n
    ConclusionModal  `ctrl+y` (or `y`): the hand-off note, editable, ctrl+s copies it
    ContextModal     `c`: every context layer, its source and size, and its text
    SettingsModal    `,`: ~/.parley/settings.json
"""

from __future__ import annotations

import asyncio
import json
import os
import random
import re
import shutil
import subprocess
import time
from datetime import datetime
from pathlib import Path

import httpx
from rich.text import Text
from textual import on, work
from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Vertical, VerticalScroll
from textual.screen import ModalScreen, Screen
from textual.widgets import Footer, Input, Label, ListItem, ListView, Static, TextArea
from textual.widgets.input import Selection

from . import control, models, roots, voice_models, voices
from . import tui_settings as ts
from .mpv import MPVError
from .tui_doc import Block, escape, Doc, SummaryBar, pending_sections, prepare_sections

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
        Binding("0", "reset", show=False), Binding("enter", "open", show=False),
        Binding("escape", "close", "save and close"),
    ]
    DEFAULT_CSS = """
    SettingsModal { align: center middle; }
    SettingsModal > Vertical { width: 90; height: auto; border: round $accent; padding: 0 1; background: $surface; }
    """

    def __init__(self, values: dict):
        super().__init__()
        self.values = dict(values)
        self.voice_key = ts.voice_key(values.get("voice_model") or voice_models.KOKORO)  # the running model's
        self.i = 0

    def key(self, r: ts.Row) -> str:
        return self.voice_key if r.key == "voice" else r.key

    def compose(self) -> ComposeResult:
        with Vertical():
            yield Static("[b]settings[/b] [dim]· ~/.parley/settings.json[/dim]")
            yield Static("", id="rows")
            yield Static("[b]j/k ↓↑[/b] move   [b]h/l ←→[/b] change   [b]enter[/b] pick   [b]0[/b] default   [b]esc[/b] save and close")

    def on_mount(self) -> None:
        self.draw()

    def draw(self) -> None:
        out, group = [], None
        gap = "\n" if self.app.size.height >= 26 else ""  # a short terminal drops the blank lines
        for i, r in enumerate(ts.ROWS):
            if r.group != group:
                group = r.group
                out.append(f"{gap}[b #ff8a4c]{group}[/]")
            mark = "[#ff8a4c]▌[/]" if i == self.i else " "
            line = f"{mark}{r.label:<28}[b]{escape(ts.show(r.key, self.values.get(self.key(r), r.default))):<16}[/b][dim]{escape(r.help)}[/dim]"
            out.append(f"[reverse]{line}[/reverse]" if i == self.i else line)
        self.query_one("#rows", Static).update("\n".join(out))

    def action_move(self, d: int) -> None:
        self.i = max(0, min(len(ts.ROWS) - 1, self.i + d))
        self.draw()

    def action_change(self, d: int) -> None:
        k = ts.ROWS[self.i].key
        self.values[k] = ts.step(k, self.values[k], d)
        self.draw()

    @work(exclusive=True, group="pick")
    async def action_open(self) -> None:
        """Enter on a row that opens a popup: the voice tree, or the list of quotes."""
        key = ts.ROWS[self.i].key
        if key == "callback":
            got = await self.app.push_screen_wait(TextModal("callback: a shell function of yours", self.values[key]))
            if got is not None:
                self.values[key] = got.strip()
                self.draw()
        elif key == "voice_model":
            now = self.values[key] or voice_models.KOKORO
            home = self.app.s.home
            options = [(m.name, f"{'✓ ' if m.name == now else '  '}{m.label}  [dim]"
                                + ("installed" if voice_models.installed(home, m.name) else f"{m.gb:g} GB to download") + "[/dim]")
                       for m in voice_models.MODELS.values()]
            got = await self.app.push_screen_wait(PickerModal("voice model: switches when you close the settings", options))
            if got is not None:
                self.values[key] = got
                self.draw()
        elif key == "voice_quote":
            options = [("", "  random")] + [(t, f"{'✓ ' if t == self.values['voice_quote'] else '  '}{escape(t)}  [dim]{escape(w)}[/dim]")
                                            for t, w in voices.QUOTES]
            got = await self.app.push_screen_wait(PickerModal("voice quote", options))
            if got is not None:
                self.values["voice_quote"] = got
                self.draw()
        elif key == "voice":
            try:
                r = await self.app.http.get("/voice", timeout=10)
                r.raise_for_status()
                v = r.json()
            except (httpx.HTTPError, ValueError):
                self.app.notify("parleyd couldn't list its voices", severity="warning")
                return
            if not v["voices"]:
                self.app.notify("The voice server isn't answering, so there are no voices to list (parley status)", severity="warning")
                return
            got = await self.app.push_screen_wait(VoiceModal(v["voices"], v["voice"], v["default"], self.values["voice_quote"], v.get("info", {})))
            self.values["voice_quote"] = got["quote"]
            if got["voice"] is not None:
                self.values[self.voice_key] = "" if got["voice"] == v["default"] else got["voice"]
                await self.app.apply_voice(got["voice"])  # now: no restart, new clips use it
            self.draw()

    def action_reset(self) -> None:
        r = ts.ROWS[self.i]
        self.values[self.key(r)] = r.default
        self.draw()

    def action_close(self) -> None:
        self.dismiss(self.values)


class TextModal(ModalScreen[str | None]):
    """One line of text: Enter keeps it, Esc leaves the setting as it was."""

    BINDINGS = [Binding("escape", "close", "back")]
    DEFAULT_CSS = """
    TextModal { align: center middle; }
    TextModal > Vertical { width: 70; height: auto; border: round $accent; padding: 0 1; background: $surface; }
    """

    def __init__(self, title: str, value: str):
        super().__init__()
        self.title_, self.value = title, value

    def compose(self) -> ComposeResult:
        with Vertical():
            yield Static(f"[b]{escape(self.title_)}[/b]")
            yield WordInput(value=self.value, placeholder="empty: PARLEY_CALLBACK")
            yield Static("[b]enter[/b] keep   [b]esc[/b] back")

    def on_mount(self) -> None:
        self.query_one(WordInput).focus()

    def on_input_submitted(self, event: Input.Submitted) -> None:
        event.stop()
        self.dismiss(event.value)

    def action_close(self) -> None:
        self.dismiss(None)


class ConfirmModal(ModalScreen[bool]):
    """A yes/no question."""

    BINDINGS = [Binding("y", "answer(True)", "yes"), Binding("n,escape", "answer(False)", "no")]
    DEFAULT_CSS = """
    ConfirmModal { align: center middle; }
    ConfirmModal > Vertical { width: 70; height: auto; border: round $warning; padding: 0 1; background: $surface; }
    """

    def __init__(self, question: str):
        super().__init__()
        self.question = question

    def compose(self) -> ComposeResult:
        with Vertical():
            yield Static(escape(self.question))
            yield Static("[b]y[/b] yes   [b]n[/b] not now")

    def action_answer(self, yes: bool) -> None:
        self.dismiss(yes)


class VoiceModal(ModalScreen[dict]):
    """One popup, a tree: languages are folders, voices are the leaves. A quote on top, `<` `>` to
    step through them, `p` to pin the one showing. Dismisses with {"voice": name or None, "quote": pinned or ""}."""

    BINDINGS = [
        Binding("j,down", "move(1)", show=False), Binding("k,up", "move(-1)", show=False),
        Binding("l,right", "expand", show=False), Binding("h,left", "collapse", show=False),
        Binding("enter", "pick", show=False),
        Binding("less_than_sign", "quote(-1)", show=False), Binding("greater_than_sign", "quote(1)", show=False),
        Binding("p", "pin", show=False), Binding("space", "sample", show=False), Binding("escape", "close", show=False),
    ]
    DEFAULT_CSS = """
    VoiceModal { align: center middle; }
    VoiceModal > Vertical { width: 70; height: auto; max-height: 90%; border: round $accent; padding: 0 1; background: $surface; }
    """

    def __init__(self, names: list[str], current: str, default: str, pinned: str, info: dict | None = None):
        super().__init__()
        self.groups = voices.groups(names)
        self.current, self.default, self.pinned = current, default, pinned
        self.info = info or {}
        self.sampling: str | None = None  # the voice whose sample was started and may still be playing
        self.open = {voices.group_of(current)}
        i = voices.quote_index(pinned)
        self.q = i if i is not None else random.randrange(len(voices.QUOTES))
        self.i = 0
        self.rows = self.visible()
        self.i = next((n for n, (_, v) in enumerate(self.rows) if v == current), 0)

    def visible(self) -> list[tuple[str, str | None]]:
        """(group, None) for a folder, (group, voice) for a voice in an open folder."""
        out: list[tuple[str, str | None]] = []
        for g, vs in self.groups:
            out.append((g, None))
            if g in self.open:
                out += [(g, v) for v in vs]
        return out

    def compose(self) -> ComposeResult:
        with Vertical():
            yield Static("[b]voice[/b]")
            yield Static("", id="quote")
            yield Static("", id="tree")
            yield Static("[b]j/k[/b] move  [b]l[/b] expand  [b]h[/b] collapse  [b]enter[/b] pick  "
                         "[b]< >[/b] quote  [b]p[/b] pin  [b]space[/b] sample  [b]esc[/b] back")

    def on_mount(self) -> None:
        self.draw()

    def draw(self) -> None:
        text, who = voices.QUOTES[self.q]
        pin = "  [b #ff8a4c]pinned[/]" if self.pinned == text else ""
        self.query_one("#quote", Static).update(
            f"◂ [i]“{escape(text)}”[/i]  [dim]{escape(who)} · {self.q + 1}/{len(voices.QUOTES)}[/dim]{pin} ▸\n")
        lines = []
        for n, (g, v) in enumerate(self.rows):
            if v is None:
                line = f"{'▾' if g in self.open else '▸'} {voices.group_label(g)}  [dim]{len(dict(self.groups)[g])}[/dim]"
            else:
                tail = "  [dim]✓ current[/dim]" if v == self.current else ("  [dim]default[/dim]" if v == self.default else "")
                playing = "[b #ff8a4c]♪[/] " if v == self.sampling else "  "
                line = f"    {playing}{escape(voices.voice_label(v)):<22}{voices.rating(self.info.get(v, {}))}{tail}"
            mark = "[#ff8a4c]▌[/]" if n == self.i else " "
            lines.append(f"{mark}[reverse]{line}[/reverse]" if n == self.i else f"{mark}{line}")
        self.query_one("#tree", Static).update("\n".join(lines))

    def action_move(self, d: int) -> None:
        self.i = max(0, min(len(self.rows) - 1, self.i + d))
        self.draw()

    def _reshape(self, keep: tuple[str, str | None]) -> None:
        self.rows = self.visible()
        self.i = self.rows.index(keep) if keep in self.rows else 0
        self.draw()

    def action_expand(self) -> None:
        g, v = self.rows[self.i]
        if v is None and g not in self.open:
            self.open.add(g)
            self._reshape((g, None))

    def action_collapse(self) -> None:
        g, _ = self.rows[self.i]  # on a voice, fold its folder and land on it
        if g in self.open:
            self.open.discard(g)
            self._reshape((g, None))

    @work(exclusive=True, group="sample")
    async def action_sample(self) -> None:
        """Space: speak the quote in the highlighted voice; space again pauses and resumes it.
        On another voice it starts that voice's sample. Nothing is picked."""
        g, v = self.rows[self.i]
        if v is None:
            return
        mpv = self.app.mpv
        try:
            if self.sampling == v and mpv.connected and not await mpv.get("idle-active"):
                await mpv.command("cycle", "pause")
                return
            if mpv.connected:
                await mpv.set("pause", False)  # a paused sample must not mute the next one
            self.sampling = v  # before the request: closing the popup meanwhile must still stop and release
            self.draw()
            r = await self.app.http.post("/sample", json={"voice": v, "text": voices.QUOTES[self.q][0]}, timeout=30)
            r.raise_for_status()
        except (httpx.HTTPError, ValueError, MPVError):
            self.app.notify("Couldn't play a sample (is the voice server up?)", severity="warning")
            return

    async def _stop_sample(self) -> None:
        if self.sampling is None:
            return
        try:
            if self.app.mpv.connected and not await self.app.mpv.get("idle-active"):
                await self.app.mpv.command("stop")  # only while something plays: a live line must not be cut
            await self.app.http.post("/release")
        except (httpx.HTTPError, MPVError):
            pass
        self.sampling = None

    def action_pick(self) -> None:
        g, v = self.rows[self.i]
        if v is None:  # a folder opens and closes
            self.action_collapse() if g in self.open else self.action_expand()
        else:
            self.run_worker(self._finish(v), exit_on_error=False)

    async def _finish(self, voice: str | None) -> None:
        pending = [w for w in self.workers if w.group == "sample"]
        if pending:
            await self.workers.wait_for_complete(pending)  # a sample still being made would queue after the popup closed
        await self._stop_sample()
        self.dismiss({"voice": voice, "quote": self.pinned})

    def action_quote(self, d: int) -> None:
        self.q = (self.q + d) % len(voices.QUOTES)
        self.draw()

    def action_pin(self) -> None:
        text = voices.QUOTES[self.q][0]
        self.pinned = "" if self.pinned == text else text
        self.draw()

    def action_close(self) -> None:
        self.run_worker(self._finish(None), exit_on_error=False)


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
                "[dim]read files, grep, git status/log/diff/show/blame only · no write, shell or network[/dim]\n\n"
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

    def __init__(self, text: str, drafted_by: str = "the thread model"):
        super().__init__()
        self.text = text
        self.drafted_by = drafted_by

    def compose(self) -> ComposeResult:
        with Vertical():
            yield Static("[b]conclusion[/b] [dim]· what was decided · edit, then copy[/dim]")
            yield TextArea(self.text, id="note")
            yield Static("", id="nfoot")
            yield Static("[b]ctrl+s[/b] copy to clipboard and close   [b]esc[/b] discard")

    def on_mount(self) -> None:
        self._foot()

    @on(TextArea.Changed, "#note")
    def _foot(self, event=None) -> None:
        n = len(self.query_one("#note", TextArea).text)
        self.query_one("#nfoot", Static).update(
            f"[dim]{n} chars · drafted by {escape(self.drafted_by)} · copying sends it nowhere[/dim]")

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


class WordInput(Input):
    """Input that behaves like a macOS text field.

    - Option+Backspace deletes the word to the left. Textual binds alt+backspace (the ESC DEL a Mac
      terminal sends) to delete the word on the right.
    - Focus keeps the cursor and selection where they were. Textual selects everything on focus, so
      tabbing back in and typing one key would replace the whole draft.
    - Ctrl+Z undoes an edit and Ctrl+Shift+Z redoes it. Terminals without the kitty keyboard
      protocol send Ctrl+Shift+Z as Ctrl+Z, so Option+Z redoes too (with Option set as Meta, as
      Option+Backspace needs). Typing or deleting a word is one step, and so is the clear after
      Enter sends, so a sent question can be brought back.
    """

    UNDO_DEPTH = 100
    BINDINGS = [
        Binding("alt+backspace,ctrl+backspace", "delete_left_word", "Delete word left", show=False),
        Binding("ctrl+z", "undo", "Undo", show=False),
        Binding("ctrl+shift+z,alt+z", "redo", "Redo", show=False),
    ]

    def __init__(self, *args, **kwargs) -> None:
        kwargs.setdefault("select_on_focus", False)
        self._restoring = True  # Input.__init__ sets the value; that is not an edit to undo
        super().__init__(*args, **kwargs)
        self._undo: list[tuple[str, Selection]] = []
        self._redo: list[tuple[str, Selection]] = []
        self._shown = (self.value, self.selection)  # what is on screen now, kept by the watchers
        self._run: str | None = None  # "type" or "delete" while the last undo step is a word still open
        self._run_end = 0  # where the cursor lands after the last letter typed or deleted
        self._restoring = False

    def watch_value(self, old: str, new: str) -> None:
        if old == new or self._restoring:
            return
        # Where a letter went in. Input moves the cursor after the value, so the cursor still shows
        # the spot, except on the very first edit; there, use the first place the texts differ.
        # The cursor wins when it fits: "b" typed at 1 in "ab" first differs at 2.
        c = next((i for i, (a, b) in enumerate(zip(old, new)) if a != b), len(old))
        p = self.selection.end
        if len(new) == len(old) + 1 and p < c and new[:p] + new[p + 1:] == old:
            c = p
        run, end = None, c + 1
        if len(new) == len(old) + 1 and new[:c] + new[c + 1:] == old and not new[c].isspace():
            run = "type"
        elif len(new) == len(old) - 1:
            # Backspace removes left of the cursor, Delete right of it. At the end of the text the
            # cursor is already clamped back one, so Backspace there reads as Delete; same result.
            if p >= 1 and old[:p - 1] + old[p:] == new and not old[p - 1].isspace():
                run, end = "delete", p - 1
            elif p < len(old) and old[:p] + old[p + 1:] == new and not old[p].isspace():
                run, end = "delete", p
        if not (run and run == self._run):
            self._undo.append(self._shown)
            del self._undo[:-self.UNDO_DEPTH]
        self._run, self._run_end = run, end
        self._redo.clear()
        self._shown = (new, self.selection)

    def watch_selection(self, selection: Selection) -> None:
        # Input re-clamps the selection to a new value before watch_value runs; that is part of
        # the edit, not a cursor move.
        if self._restoring or self.value != self._shown[0]:
            return
        self._shown = (self.value, selection)
        if selection != Selection.cursor(self._run_end):
            self._run = None  # moving the cursor ends the word being typed or deleted

    def _restore(self, take: list, keep: list) -> None:
        if not take:
            return
        keep.append((self.value, self.selection))
        value, selection = take.pop()
        self._restoring = True
        try:
            self.value = value
            self.selection = selection
        finally:
            self._restoring = False
        self._shown, self._run = (value, selection), None

    def action_undo(self) -> None:
        self._restore(self._undo, self._redo)

    def action_redo(self) -> None:
        self._restore(self._redo, self._undo)


def error_detail(exc: Exception) -> str:
    """parleyd's `detail` for a refused request; '' when there is none (or the body isn't JSON)."""
    if not isinstance(exc, httpx.HTTPStatusError):
        return ""
    try:
        detail = exc.response.json().get("detail", "")
    except (ValueError, AttributeError):
        return ""
    return detail if isinstance(detail, str) else ""


def model_options(choices: list[dict], current: str, what: str) -> list[tuple[str, str]]:
    """Picker rows for models: LOCAL (free, stays on this Mac) apart from GATEWAY (billed, and sends
    `what` to the gateway's host), each with the price the gateway reports."""
    out = []
    for c in choices:
        mark = "✓ " if c["spec"] == current else "  "
        if c["remote"]:
            row = (f"[b $error]GATEWAY[/] {escape(c['label'])}  [dim]{escape(c.get('cost', ''))}"
                   f" · sends {what} to {escape(c['host'] or 'the gateway')}[/dim]")
        else:
            row = f"[b $success]LOCAL  [/] {escape(c['label'])}  [dim]{escape(c.get('cost') or 'free · stays on this Mac')}[/dim]"
        out.append((c["spec"], mark + row))
    return out


def _fuzzy_term(term: str, text: str) -> int | None:
    """fzf-style score of one search term against `text`: its letters in order, not necessarily
    together. None when they aren't all there. Runs of adjacent letters and letters at the start of
    a word score higher. Smart case: an all-lowercase term ignores case."""
    hay = text if term != term.lower() else text.lower()
    best = None
    for start in (i for i, ch in enumerate(hay) if ch == term[0]):
        score, pos, prev = 0, start, -2
        for ch in term:
            pos = hay.find(ch, pos)
            if pos < 0:
                break
            score += 1 + (3 if pos == prev + 1 else 0) + (2 if pos == 0 or not hay[pos - 1].isalnum() else 0)
            prev, pos = pos, pos + 1
        else:
            best = score if best is None else max(best, score)
            continue
        break  # a later start can't find what an earlier one missed
    return best


def fuzzy_score(query: str, text: str) -> int | None:
    """Score `text` against a space-separated query (every term must match, as in fzf);
    None when one doesn't. An empty query matches everything with score 0."""
    total = 0
    for term in query.split():
        s = _fuzzy_term(term, text)
        if s is None:
            return None
        total += s
    return total


class PickerModal(ModalScreen[str | None]):
    """`t` on a line that already has threads: start a new one, or resume one.
    With `search`, a filter box on top narrows the rows fzf-style as you type."""

    BINDINGS = [
        Binding("escape", "close", "back"),
        Binding("down,ctrl+n", "move(1)", show=False),
        Binding("up,ctrl+p", "move(-1)", show=False),
        # Vim keys only without the filter box, where j and k are letters to type.
        Binding("j", "vim_move(1)", show=False), Binding("k", "vim_move(-1)", show=False),
    ]
    DEFAULT_CSS = """
    PickerModal { align: center middle; }
    PickerModal > Vertical { width: 90; height: auto; max-height: 80%; border: round $accent; background: $surface; }
    PickerModal ListView { height: auto; max-height: 20; }
    PickerModal #filter { border: none; height: 1; padding: 0 1; margin-bottom: 1; }
    """

    def __init__(self, title: str, options: list[tuple[str, str]], search: bool = False):
        super().__init__()
        self.title_text = title
        self.options = options
        self.search = search
        # What the filter matches: the row's text without markup or its [dim] notes (price, host,
        # "free · stays on this Mac", which would match almost any query), plus its value (a model's spec).
        self.haystacks = [
            f"{Text.from_markup(re.sub(r'\[dim\].*?\[/dim\]', '', label)).plain.lstrip('✓ ')} {value}"
            for value, label in options] if search else []

    def compose(self) -> ComposeResult:
        with Vertical():
            yield Static(f"[b]{escape(self.title_text)}[/b]")
            if self.search:
                yield WordInput(placeholder="type to filter", id="filter")
            yield ListView(*self._items(self.options))
            keys = "[b]↑↓[/b] move   [b]enter[/b] pick" if self.search else "[b]j/k[/b] move   [b]enter[/b] open"
            yield Static(f"{keys}   [b]esc[/b] back")

    def on_mount(self) -> None:
        if self.search:
            self.query_one("#filter", Input).focus()

    @staticmethod
    def _items(options: list[tuple[str, str]]) -> list[ListItem]:
        return [ListItem(Label(label), name=value) for value, label in options]

    def matches(self, query: str) -> list[tuple[str, str]]:
        """Options matching `query`, best first; ties keep the given order."""
        scored = [(s, i) for i, h in enumerate(self.haystacks) if (s := fuzzy_score(query, h)) is not None]
        scored.sort(key=lambda si: -si[0])
        return [self.options[i] for _, i in scored]

    @on(Input.Changed, "#filter")
    async def _filter(self, event: Input.Changed) -> None:
        lv = self.query_one(ListView)
        await lv.clear()
        await lv.extend(self._items(self.matches(event.value)))
        lv.index = 0 if len(lv) else None

    @on(Input.Submitted, "#filter")
    def _submit(self, _event: Input.Submitted) -> None:
        lv = self.query_one(ListView)
        if lv.highlighted_child is not None:
            self.dismiss(lv.highlighted_child.name)

    def action_move(self, delta: int) -> None:
        lv = self.query_one(ListView)
        if len(lv):
            lv.index = max(0, min(len(lv) - 1, (lv.index or 0) + delta)) if lv.index is not None else 0

    def check_action(self, action: str, parameters: tuple[object, ...]) -> bool | None:
        return not (action == "vim_move" and self.search)

    def action_vim_move(self, delta: int) -> None:
        self.action_move(delta)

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
        keep = lv.index or 0  # after a delete, stay put rather than jump to the newest thread
        await lv.clear()
        for t in items:
            title = t.get("title") or ("blank thread" if not t.get("history_id") else "(no question yet)")
            label = f"{when(t['updated_at']):<10} [b]{escape(t['repo']):<12}[/b] {escape(short(title, 60))}  [dim]{t.get('turns', 0)} turns[/dim]"
            await lv.append(ListItem(Label(label), name=t["id"]))
        lv.index = min(keep, len(lv) - 1) if len(lv) else None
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
        folder = await self.app.push_screen_wait(PickerModal("new blank thread · pick a repo", [(str(g), escape(str(g))) for g in granted]))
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
        Binding("S", "prepare_all", "summarize all", show=False),
        Binding("a", "read_all", "read all", show=False),
        Binding("d", "dive", "dive in", show=False),
        Binding("o", "open_step", show=False),
        Binding("y", "conclusion", "conclusion", show=False),
        # Letters type in the input box, so these two work from anywhere on the screen.
        Binding("ctrl+y", "conclusion", "conclusion", priority=True),
        Binding("ctrl+g", "pick_model", "model", priority=True),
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
    ThreadScreen #prep { padding: 0 1; }
    """

    def __init__(self, *, history: dict | None = None, thread_id: str | None = None, repo_folder: str | None = None):
        super().__init__()
        self.history = history
        self.thread_id = thread_id
        self.repo_folder = repo_folder
        self.thread: dict = {}
        self.busy = False
        self.drafting = 0.0  # monotonic start of the conclusion being drafted, 0 when none
        self.billed_hint = False  # told once that S summarizes on a gateway
        self._prep_worker = None  # the running background-summaries worker, if any
        self._prep_manual = False  # it was started by S, not by a reload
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
        yield SummaryBar(id="prep")
        yield WordInput(placeholder="ask a follow-up, Enter to send", id="ask")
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
        blocks = await self.start_blocks() + await self.blocks_for(self.thread["turns"])
        if not self.query("#tdoc"):  # closed meanwhile, as in draw_top
            return
        await self.doc.set_blocks(blocks)
        if self.thread["turns"]:
            self.doc.follow_end()  # not while following is paused: the reader scrolled up to read
        else:
            self.doc.scroll_home(animate=False)
        self.draw_top()
        self.auto_prepare()

    async def start_blocks(self) -> list[Block]:
        """The message the thread was opened from, as its first block: the line parley said, then the
        full message in sections, read and summarized like a reply (turn 0, from history)."""
        hid = self.thread.get("history_id")
        if not hid:
            return []
        try:
            r = await self.app.http.get(f"/history/{hid}/sections")
            if r.status_code == 404 and self.thread.get("heard"):  # cleared or pruned: the thread kept what was heard
                return [Block("h-gone", "note", f"heard: {self.thread['heard']} (this line is no longer in history)")]
            r.raise_for_status()
            secs = r.json()["sections"]
            e = await self.app.http.get(f"/history/{hid}")
            e.raise_for_status()
            said = e.json().get("text", "")
        except (httpx.HTTPError, ValueError, KeyError):
            return []
        out = [Block("h-said", "said", said, turn=0, data={"history": hid})]
        out += [Block(f"h-s{x['n']}", "section", x["text"], x.get("title", ""), x["n"], 0, said=x.get("said", ""),
                      data={"history": hid}) for x in secs]
        return out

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
                                        data={"tokens": len(t["reasoning"]) // 4, "seconds": t.get("meta", {}).get("thinking_s")}))  # None: saved before times were kept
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

    # --- background summaries ---------------------------------------------------------------

    def _pending(self) -> list[Block]:
        return pending_sections(self.doc)

    async def _remote_sources(self) -> tuple[bool, bool]:
        """(the thread's replies, the starting block) are summarized on a gateway model."""
        thread = bool(self.thread.get("remote"))
        if not getattr(self.app, "parley_model", None):
            try:
                r = await self.app.http.get("/model", timeout=30)
                r.raise_for_status()
                self.app.parley_model = r.json()
            except (httpx.HTTPError, ValueError):
                return thread, True  # unknown: never risk a billed call unasked
        return thread, bool(self.app.parley_model.get("remote"))

    def auto_prepare(self) -> None:
        """Start background summaries when the thread opens or a reply lands, if the setting allows.
        `local only` (the default) never spends gateway tokens unasked: S does that."""
        mode = self.app.settings.get("background_summaries", "local only")
        if mode == "off" or not self._pending():
            return
        self.run_worker(self._auto(mode), group="prepare-auto", exclusive=True, exit_on_error=False)

    async def _auto(self, mode: str) -> None:
        thread_remote, start_remote = await self._remote_sources()
        allow = (lambda b: True) if mode == "always" else \
            (lambda b: not (start_remote if b.turn == 0 else thread_remote))
        if any(not allow(b) for b in self._pending()) and not self.billed_hint:
            self.billed_hint = True
            self.app.notify("Some sections would be summarized on the gateway (billed): press S in the parley section to do them",
                            timeout=8)
        w = self._prep_worker
        if self._prep_manual and w is not None and w.is_running:
            return  # an S run the developer asked for (maybe billed) isn't cut short by a reload
        self.prepare([b.key for b in self._pending() if allow(b)])

    def action_prepare_all(self) -> None:
        if isinstance(self.app.focused, Input):
            return
        pending = self._pending()
        if not pending:
            self.app.notify("Every section is summarized")
            return
        self.prepare([b.key for b in pending], manual=True)

    def prepare(self, keys: list[str], manual: bool = False) -> None:
        if keys:
            self._prep_manual = manual
            self._prep_worker = self.run_worker(self._prepare(keys), group="prepare", exclusive=True, exit_on_error=False)

    async def _prepare(self, keys: list[str]) -> None:
        """Summarize the sections ahead, waiting while the thread model answers (same GPU)."""
        hid = lambda b: b.data.get("history")  # noqa: E731
        await prepare_sections(self.app, self.doc, self.query_one(SummaryBar), keys,
                               lambda b: {"history_id": hid(b)} if hid(b) else {"thread_id": self.thread_id, "turn": b.turn},
                               wait=lambda: self.busy)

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
        if len(self.query("#thead, #ttop")) < 2:  # the app closed while a request was under way
            return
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
        if t.get("missing"):
            badges.append("[#e6c86e]● model not configured · ctrl+g[/]")
        elif t.get("remote"):
            badges.append(f"[b $error]● remote · {escape(t.get('host') or 'gateway')}[/]")
        self.query_one("#thead", Static).update(
            f"[b]parley[/b] [dim]— thread · {escape(t.get('repo', ''))} · {when(t.get('created_at', time.time()))}[/dim]"
            f"   [b]{escape(t.get('label') or t.get('model') or '')}[/b]"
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
        if self.drafting:
            el = time.monotonic() - self.drafting
            spin = "◐◓◑◒"[int(el * 2) % 4]
            bar.update(f"[#ff8a4c]{spin}[/] drafting the conclusion {int(el) // 60}:{int(el) % 60:02d}")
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
            bar.update("[dim]tab: input / parley section · a reads the whole reply · ctrl+g model · ctrl+y conclusion · , settings[/dim]")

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
        doc.following = True  # a new question follows its answer as it streams
        if regenerate:
            turns = self.thread.get("turns", [])
            users = [t for t in turns if t["role"] == "user"]
            if users:
                await doc.set_blocks(await self.blocks_for([t for t in turns if t["n"] <= users[-1]["n"]]))
        else:
            await doc.add_block(Block(f"u-new{time.monotonic()}", "user", self._show_user(text or "")))
        doc.follow_end()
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
                        doc.follow_end()
                    elif kind == "tool_call":
                        if thinking is not None:
                            thinking.data["live"] = False
                            doc.redraw(thinking.key)
                            thinking = None
                        b = Block(f"t-live-{ev['id']}", "tool", data={"name": ev["name"], "args": ev.get("args", {})})
                        tools[ev["id"]] = b
                        self.step_info = f"step {ev.get('step')} of {ev.get('max')}"
                        await doc.add_block(b)
                        doc.follow_end()
                    elif kind == "permission":
                        await self.on_permission(ev, tools)
                    elif kind == "tool_result":
                        b = tools.get(ev["id"])
                        if b is not None:
                            b.data.update(result=ev.get("result", ""), tokens=ev.get("tokens", 0),
                                          seconds=ev.get("seconds", 0.0), refused=ev.get("refused", False), waiting=False)
                            doc.redraw(b.key)
                            doc.follow_end()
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
                        doc.follow_end()
                    elif kind == "status":
                        await doc.add_block(Block(f"n{time.monotonic()}", "note", ev.get("message", "")))
                        doc.follow_end()
                    elif kind == "error":
                        await doc.add_block(Block(f"e{time.monotonic()}", "note", "✗ " + ev.get("message", "")))
                        doc.follow_end()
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
        before = self.thread
        await self.reload()
        turns = self.thread.get("turns", [])
        last = next((t for t in reversed(turns) if t["role"] == "assistant" and t["content"] and not t.get("tool_calls")), None)
        asked = max((t["n"] for t in turns if t["role"] == "user"), default=-1)
        fresh = last is not None and self.thread is not before and last["n"] > asked  # this turn's reply, not an older one
        if fresh and doc.following:  # unless the reader moved away: the cursor waits on the new reply
            doc.place_cursor(f"said{last['n']}")
        if fresh and self.app.settings["read_aloud"] != "off" and not self.voice_off:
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
        hid = self.thread.get("history_id")
        source = {"history_id": hid} if turn == 0 and hid else {"thread_id": self.thread_id, "turn": turn}
        await self.app.reader.start(self.doc, {**source, "parts": parts}, targets,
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
            url = (f"/history/{b.data['history']}/sections/{b.n}/summary" if b.data.get("history")
                   else f"/threads/{self.thread_id}/turns/{b.turn}/sections/{b.n}/summary")
            r = await self.app.http.post(url, timeout=90)  # a gateway gets 30 s, then the local fallback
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
        what = "the message I heard" if b.data.get("history") else "your last answer"
        self.send(f"Go deeper on §{b.n} of {what}:\n{quote}")

    def action_open_step(self) -> None:
        b = self.doc.current()
        if b is not None and b.kind in ("tool", "thinking"):
            self.doc.action_fold(b.open)

    # --- panels ---------------------------------------------------------------------------------

    @work(group="panel")
    async def action_conclusion(self) -> None:
        if self.drafting:
            self.app.notify("A conclusion is already being drafted", severity="warning")
            return
        self.drafting = time.monotonic()
        try:
            r = await self.app.http.post(f"/threads/{self.thread_id}/conclusion", timeout=240)
            r.raise_for_status()
            text = r.json()["text"]
        except (httpx.HTTPError, ValueError, KeyError) as exc:
            why = error_detail(exc) or ("parleyd didn't answer in time" if isinstance(exc, httpx.TimeoutException)
                                        else "the thread model isn't answering")
            self.app.notify(f"No conclusion: {why}", severity="warning", timeout=12)
            return
        finally:
            self.drafting = 0.0
        t = self.thread
        by = (t.get("label") or "the thread model") + (f" on {t['host']}" if t.get("remote") and t.get("host") else "")
        await self.app.push_screen_wait(ConclusionModal(text, by))

    @work(group="panel")
    async def action_pick_model(self) -> None:
        """Switch the model the next turn runs on: escalate to the AI gateway, or come back."""
        if self.busy:
            self.app.notify("Switch models when this answer is done", severity="warning")
            return
        try:
            r = await self.app.http.get("/thread-models", timeout=10)
            r.raise_for_status()
            choices = r.json()["models"]
        except (httpx.HTTPError, ValueError, KeyError):
            self.app.notify("parleyd couldn't list the thread models", severity="warning")
            return
        current = self.thread.get("model", "")
        options = model_options(choices, current, "this thread")
        if len(options) < 2:
            self.app.notify("Only one thread model is configured (set PARLEY_GATEWAY_URL to add a gateway)")
            return
        spec = await self.app.push_screen_wait(PickerModal("model for this thread", options, search=True))
        if spec is None or spec == current:
            return
        try:
            r = await self.app.http.put(f"/threads/{self.thread_id}/model",
                                        json={"model": spec, "window_hint": self._window_hint()}, timeout=30)
            r.raise_for_status()
            self.thread.update(r.json())
        except (httpx.HTTPError, ValueError) as exc:
            self.app.notify(f"Couldn't switch models {error_detail(exc)}".strip(), severity="warning")
            return
        self.draw_top()
        t = self.thread
        self.app.notify(f"next turn runs on {t.get('label')}" + (f" via {t.get('host')}" if t.get("remote") else " (local)"))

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
        elif self.busy:
            self.doc.follow_end()  # back to the answer as it streams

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
