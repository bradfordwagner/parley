"""Keep parley's Claude Code hooks in ~/.claude/settings.json.

Other tools rewrite that file and can drop the hooks, and then parley goes quiet. The
player (long-running, on the host) puts back whichever is missing. parleyd can't: it
runs in Docker and doesn't mount the file.
"""

from __future__ import annotations

import json
import os
import shlex
import shutil
import sys
import tempfile
from pathlib import Path

SETTINGS = Path.home() / ".claude" / "settings.json"
# event: (matcher, parley-hook argument); the same entries `scripts/dev.sh hooks` writes.
EVENTS = {"Stop": ("", "stop"), "Notification": ("permission_prompt|elicitation_dialog", "notify")}


def _dead(command: str) -> bool:
    """True for a parley-hook command whose script is gone (a deleted checkout or worktree).

    Only an absolute path can be judged; anything else is taken to work.
    """
    try:
        words = shlex.split(command)
    except ValueError:
        return False
    paths = [Path(os.path.expandvars(os.path.expanduser(w))) for w in words if w.endswith("parley-hook")]
    return bool(paths) and all(p.is_absolute() and not p.is_file() for p in paths)


def _without_dead(groups: list) -> list:
    """The matcher groups without dead parley-hook commands; a group left empty goes too."""
    out = []
    for g in groups:
        entries = g.get("hooks") or []
        live = [h for h in entries if not _dead(h.get("command") or "")]
        if len(live) == len(entries):
            out.append(g)
        elif live:
            out.append({**g, "hooks": live})
    return out


def _present(groups: list) -> bool:
    return any("parley-hook" in (h.get("command") or "") for g in groups for h in g.get("hooks") or [])


def ensure(home: Path, settings: Path = SETTINGS) -> list[str]:
    """Add the missing or dead hooks and return their event names.

    Any parley-hook command whose script exists counts as present, so hooks pointing
    at a checkout (`scripts/dev.sh hooks`) stay as they are. Does nothing when parley-hook isn't
    installed, PARLEY_ENSURE_HOOKS is off, or the file can't be understood.
    """
    hook = home / "bin" / "parley-hook"
    if os.environ.get("PARLEY_ENSURE_HOOKS", "").strip().lower() in ("off", "0") or not hook.is_file():
        return []
    try:
        data = json.loads(settings.read_text()) if settings.exists() else {}
        hooks = data.get("hooks")
        if hooks is None:  # missing, or "hooks": null
            hooks = data["hooks"] = {}
        kept = {event: _without_dead(hooks.get(event) or []) for event in EVENTS}
        added = [event for event in EVENTS if not _present(kept[event])]
        # A dead command beside a live one is dropped on the next restore, not on its own.
        if not added:
            return []
        for event in added:
            matcher, arg = EVENTS[event]
            entry = {"type": "command", "command": f"{shlex.quote(str(hook))} {arg}"}
            hooks[event] = [*kept[event], {"matcher": matcher, "hooks": [entry]}]
        target = settings.resolve()  # a symlinked settings.json (dotfiles) stays a symlink
        target.parent.mkdir(parents=True, exist_ok=True)
        # mkstemp: owner-only from the start (the file can hold API keys), and a name of its own.
        fd, name = tempfile.mkstemp(dir=target.parent, prefix=target.name + ".", suffix=".parley-tmp")
        tmp = Path(name)
        try:
            with os.fdopen(fd, "w") as f:
                f.write(json.dumps(data, indent=2, ensure_ascii=False) + "\n")
            if target.exists():
                shutil.copy2(target, target.with_name(target.name + ".bak-parley"))
                shutil.copymode(target, tmp)
            os.replace(tmp, target)
        finally:
            tmp.unlink(missing_ok=True)
    except (OSError, ValueError, AttributeError, TypeError, RuntimeError) as exc:  # RuntimeError: symlink loop
        print(f"parley: could not check the Claude Code hooks ({type(exc).__name__}: {exc})", file=sys.stderr, flush=True)
        return []
    print(f"parley: restored the Claude Code hooks: {', '.join(added)}", file=sys.stderr, flush=True)
    return added
