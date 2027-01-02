"""`parley start|stop|restart|status|mute|unmute|say|flush`: control the installed pieces.

Pieces and how each runs (see docs/design.md, "parley CLI"):
    voice         launchd agent com.parley.kokoro       (native, GPU): the voice slot, one server at a
                  time, Kokoro or Qwen (`parley voice`)
    mlx-summary   launchd agent com.parley.mlx-summary  (native, GPU)
    mlx-thread    launchd agent com.parley.mlx-thread   (native, GPU; absent when threads are off
                  or share the summary server)
    daemon        parleyd + forwarder in Docker Compose
    player        launchd agent com.parley.player       (host audio)

Launchd agents run with KeepAlive, so a plain kill respawns them: stop uses
`launchctl bootout` (unloaded for this login only; the plist stays in
~/Library/LaunchAgents and loads again at the next login), start uses
`launchctl bootstrap` then `kickstart`.
"""

from __future__ import annotations

import json
import os
import plistlib
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from xml.parsers.expat import ExpatError

import httpx

from . import models, roots, voice_models
from .config import Settings

LAUNCH_AGENTS = Path.home() / "Library" / "LaunchAgents"
START_ORDER = ["voice", "mlx-summary", "mlx-thread", "daemon", "player"]
NATIVE_MODELS = ("voice", "mlx-summary", "mlx-thread")
COMPONENTS = START_ORDER
ALIASES = {"kokoro": "voice"}  # its name before Qwen could take the slot
# The voice agent keeps the label it had as Kokoro's: an update (or going back to an older parley)
# then replaces that agent, and can never leave two voice servers starting at login.
AGENTS = {"voice": "kokoro"}


def load_env(s: Settings) -> None:
    """Bring ~/.parley/env into this process (for compose and launchctl); exported values win."""
    for k, v in models.read_env(s.home).items():
        os.environ.setdefault(k, v)


def thread_server() -> str:
    """Why the thread server runs or not: "own", "off" or "shared" (16 GB tier: one server)."""
    model = (os.environ.get("PARLEY_THREAD_MODEL") or "").strip()
    if model in ("", "off"):
        return "off"
    if model == (os.environ.get("PARLEY_MODEL") or models.DEFAULT_SUMMARY):
        return "shared"
    return "own"


def repo_dir() -> Path:
    env = os.environ.get("PARLEY_REPO")
    if env:
        return Path(env).expanduser()
    here = Path(__file__).resolve().parents[2]  # editable install / dev checkout
    if (here / "compose.yaml").exists():
        return here
    sys.exit("parley: can't find the parley checkout; set PARLEY_REPO in ~/.parley/env (scripts/install-host.sh does)")


# --- launchd ---------------------------------------------------------------------------


def _label(name: str) -> str:
    return f"com.parley.{AGENTS.get(name, name)}"


def _domain() -> str:
    return f"gui/{os.getuid()}"


def _launchctl(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run(["launchctl", *args], capture_output=True, text=True)


def agent_installed(name: str) -> bool:
    return (LAUNCH_AGENTS / f"{_label(name)}.plist").exists()


def _agent_plist(name: str) -> dict:
    try:
        plist = plistlib.loads((LAUNCH_AGENTS / f"{_label(name)}.plist").read_bytes())
    except (OSError, ValueError, plistlib.InvalidFileException, ExpatError):
        return {}
    return plist if isinstance(plist, dict) else {}


def _agent_home(name: str) -> Path | None:
    """The PARLEY_HOME the installed agent runs from; None if there is no agent, or it doesn't say."""
    try:
        return Path(_agent_plist(name)["EnvironmentVariables"]["PARLEY_HOME"]).resolve()
    except (KeyError, TypeError):
        return None


def other_home(name: str, s: Settings) -> Path | None:
    """The other PARLEY_HOME this agent belongs to, if it isn't ours. launchd knows an agent by its
    label alone, so without this a second copy of parley stops and starts the installed one's."""
    home = _agent_home(name)
    if home is None or home == s.home.resolve():
        return None
    try:
        return None if home.samefile(s.home) else home  # one folder in two spellings: macOS ignores case
    except OSError:  # one of them doesn't exist (yet)
        return home


def agent_pid(name: str) -> int | None:
    """PID if the agent is loaded and running, else None."""
    r = _launchctl("print", f"{_domain()}/{_label(name)}")
    if r.returncode != 0:
        return None
    for line in r.stdout.splitlines():
        line = line.strip()
        if line.startswith("pid = "):
            return int(line.split("=", 1)[1])
    return None


def agent_loaded(name: str) -> bool:
    return _launchctl("print", f"{_domain()}/{_label(name)}").returncode == 0


def agent_start(name: str) -> None:
    if not agent_loaded(name):
        _launchctl("bootstrap", _domain(), str(LAUNCH_AGENTS / f"{_label(name)}.plist"))
    _launchctl("kickstart", f"{_domain()}/{_label(name)}")


def agent_stop(name: str, timeout: float = 20) -> None:
    """Unload the agent and wait until its process is gone (Kokoro takes a few seconds to exit)."""
    if not agent_loaded(name):
        return
    _launchctl("bootout", f"{_domain()}/{_label(name)}")
    deadline = time.time() + timeout
    while agent_loaded(name) and time.time() < deadline:
        time.sleep(0.25)


# --- docker compose -------------------------------------------------------------------


def compose(*args: str, check: bool = True, quiet: bool = False) -> subprocess.CompletedProcess:
    repo = repo_dir()
    files = ["-f", str(repo / "compose.yaml")]
    home = Settings.from_env().home
    override = roots.override_path(home)
    if override.exists():
        files += ["-f", str(override)]  # read-only mounts for folders granted to threads
    cmd = ["docker", "compose", *files, "--project-directory", str(repo), *args]
    # The image build downloads too: it gets the proxy's CA as a build arg (compose.yaml).
    env = {**os.environ, **models.ca_env(home)}
    return subprocess.run(cmd, check=check, text=True, capture_output=quiet, env=env)


def docker_up() -> bool:
    return subprocess.run(["docker", "info"], capture_output=True).returncode == 0


def containers() -> dict[str, str]:
    """{service: state} for parley's containers, or {} if Docker isn't answering."""
    if not docker_up():
        return {}
    r = compose("ps", "--all", "--format", "json", check=False, quiet=True)
    out = {}
    for line in (r.stdout or "").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            rows = json.loads(line)
        except ValueError:
            continue
        for row in rows if isinstance(rows, list) else [rows]:
            out[row.get("Service", "?")] = row.get("State", "?")
    return out


# --- health -----------------------------------------------------------------------------


def _get(url: str, timeout: float = 1.0) -> httpx.Response | None:
    try:
        return httpx.get(url, timeout=timeout)
    except httpx.HTTPError:
        return None


def _ports(s: Settings) -> dict[str, int]:
    return {
        "voice": int(os.environ.get("PARLEY_KOKORO_PORT") or 8890),
        "mlx-summary": int(os.environ.get("PARLEY_SUMMARY_PORT") or 8891),
        "mlx-thread": int(os.environ.get("PARLEY_THREAD_PORT") or 8892),
        "daemon": s.port,
    }


def voice_running(s: Settings) -> str:
    """The voice model answering on the port; "" when none is (or it is still loading)."""
    r = _get(f"http://127.0.0.1:{_ports(s)['voice']}/health")
    if r is None or r.status_code != 200:
        return ""
    try:
        body = r.json()
    except ValueError:
        body = None
    name = body.get("voice_model") if isinstance(body, dict) else None  # Kokoro-FastAPI doesn't say
    return name if isinstance(name, str) and name else voice_models.KOKORO


def healthy(name: str, s: Settings) -> bool:
    p = _ports(s)
    if name == "voice":  # the picked model, not just any: an old parley-service only knows Kokoro
        return voice_running(s) == voice_models.picked(s.data)
    elif name in ("mlx-summary", "mlx-thread"):
        r = _get(f"http://127.0.0.1:{p[name]}/v1/models")
    elif name == "daemon":
        r = _get(f"http://127.0.0.1:{p['daemon']}/health")
    else:  # player: running is healthy
        return agent_pid("player") is not None
    return r is not None and r.status_code == 200


@dataclass
class Row:
    name: str
    runs_as: str
    running: bool
    healthy: bool
    detail: str = ""


def _agent_state(name: str, s: Settings) -> tuple[str, int | None]:
    """(how it runs, pid) for this parley's agent; another copy's counts as not installed."""
    if other_home(name, s):
        return "not installed", None
    return "launchd" if agent_installed(name) else "not installed", agent_pid(name)


def rows(s: Settings) -> list[Row]:
    p = _ports(s)
    c = containers()
    out = []
    for name in NATIVE_MODELS:
        if name == "mlx-thread" and thread_server() != "own":
            why = "threads off" if thread_server() == "off" else "threads use the summary server"
            out.append(Row(name, "not used", False, True, why))
            continue
        how, pid = _agent_state(name, s)
        other_copy = other_home(name, s)
        ok = healthy(name, s)
        detail = f"127.0.0.1:{p[name]}" + (f", pid {pid}" if pid else "")
        if name == "voice":
            chosen, other = voice_models.picked(s.data), "" if ok else voice_running(s)
            hint = ": parley restart voice" if how == "launchd" else ""  # it skips any but our own agent
            detail = f"{chosen}, {detail}" + (f" (but {other} is running{hint})" if other else "")
        if ok and not pid:
            detail += f" (a dev run, or the parley in {other_copy})" if other_copy else " (not parley's agent: dev run?)"
        out.append(Row(name, how, bool(pid) or ok, ok, detail))
    for svc in ("parleyd", "forwarder"):
        state = c.get(svc, "absent")
        ok = state == "running" and (svc != "parleyd" or healthy("daemon", s))
        out.append(Row(svc, "docker", state == "running", ok, state if svc != "parleyd" else f"127.0.0.1:{p['daemon']}, {state}"))
    gw = (os.environ.get("PARLEY_GATEWAY_URL") or "").strip().rstrip("/")
    if gw:
        state = c.get("gateway-relay", "absent")
        out.append(Row("gateway-relay", "docker", state == "running", state == "running", f"{state}, route to the gateway"))
        out.append(gateway_row(s))
    how, pid = _agent_state("player", s)
    out.append(Row("player", how, bool(pid), bool(pid), f"pid {pid}" if pid else ""))
    return out


def gateway_row(s: Settings) -> Row:
    """The opt-in AI gateway as parleyd reaches it, through gateway-relay. The host never calls the
    gateway itself: that route is the only one out (CLAUDE.md, "Nothing leaves the machine")."""
    r = _get(f"http://127.0.0.1:{s.port}/gateway", timeout=10.0)
    try:
        g = r.json() if r is not None and r.status_code == 200 else None
    except ValueError:
        g = None
    if not isinstance(g, dict):
        return Row("gateway", "remote", False, False, "unknown: parleyd isn't answering")
    ok = bool(g.get("ok"))
    return Row("gateway", "remote", ok, ok, f"{g.get('detail', '')} (via gateway-relay)")


def health_json(s: Settings) -> dict:
    r = _get(f"http://127.0.0.1:{s.port}/health")
    return r.json() if r is not None and r.status_code == 200 else {}


# --- storage -----------------------------------------------------------------------------
#
# `parley status` lists what parley writes as it runs and could delete without losing a
# working install: spoken clips, history and logs. Models and runtimes are needed to run,
# so they get one summary line.

REQUIRED = ("models", "kokoro", "qwen", "mlx")  # under ~/.parley


def du(path: Path) -> int:
    """Bytes under `path`. Symlinks are not followed, so a Hugging Face snapshot (symlinks
    into the blob store) is counted once. A top-level link to a folder (models moved to
    another disk) is followed."""
    if path.is_symlink() and path.is_dir():
        path = path.resolve()
    if path.is_symlink() or path.is_file():
        try:
            return path.lstat().st_size
        except OSError:
            return 0
    total = 0
    for root, _dirs, files in os.walk(path):
        for f in files:
            try:
                total += os.lstat(os.path.join(root, f)).st_size
            except OSError:
                pass
    return total


def human(n: float) -> str:
    for unit in ("B", "KB", "MB"):
        if round(n, 1) < 1024:
            return f"{n:.0f} {unit}" if unit == "B" else f"{n:.1f} {unit}"
        n /= 1024
    return f"{n:.1f} GB"


def _mtime(p: Path) -> float | None:
    try:
        return p.stat().st_mtime
    except OSError:  # pruned or failed clip, removed since the glob
        return None


def _plural(n: int, word: str) -> str:
    return f"{n} {word}{'' if n == 1 else 's'}"


def storage(s: Settings) -> list[tuple[str, int, str]]:
    """(name, bytes, detail): what could be deleted, then one row for what is required."""
    mp3s = list(s.audio.glob("*.mp3")) if s.audio.is_dir() else []
    oldest = min((m for m in map(_mtime, mp3s) if m is not None), default=None)
    since = f", oldest {time.strftime('%Y-%m-%d', time.localtime(oldest))}" if oldest else ""
    db = sum(du(s.data / f"history.db{x}") for x in ("", "-wal", "-shm", "-journal"))
    logs = s.home / "logs"
    biggest = max(((du(p), p.name) for p in logs.glob("*.log")), default=(0, ""))
    out = [
        ("audio", du(s.audio), f"{_plural(len(mp3s), 'MP3')} with timings{since}; "
                               f"kept {s.history_days:g} days (threads {s.thread_days:g})"),
        ("history db", db, "spoken lines and threads"),
        ("logs", du(logs), f"largest {biggest[1]} {human(biggest[0])}; trimmed to 1 MB each, hourly" if biggest[1] else ""),
    ]
    out.append(("required", sum(du(s.home / d) for d in REQUIRED), "models, voices, MLX runtime"))
    return out


def print_storage(s: Settings) -> None:
    print(f"\n{'storage':12s} {'size':>9s}  detail")
    for name, n, note in storage(s):
        print(f"{name:12s} {human(n):>9s}  {note}".rstrip())


# --- commands ----------------------------------------------------------------------------


def print_status(s: Settings) -> bool:
    all_ok = True
    print(f"{'piece':12s} {'runs as':14s} {'state':9s} detail")
    for row in rows(s):
        state = "ok" if row.healthy else ("starting" if row.running else "down")
        all_ok &= row.healthy
        print(f"{row.name:12s} {row.runs_as:14s} {state:9s} {row.detail}")
    h = health_json(s)
    if h:
        thread = os.environ.get("PARLEY_THREAD_MODEL") or "off"
        print(f"\nsummary model: {models.in_use(s.home)}   thread model: {thread}   "
              f"muted: {'yes' if h.get('muted') else 'no'}   queued: {h.get('queued', 0)}")
    print_storage(s)
    return all_ok


def cmd_status(args, s: Settings) -> None:
    load_env(s)
    sys.exit(0 if print_status(s) else 1)


def _wait_healthy(names: list[str], s: Settings, timeout: float = 90) -> list[str]:
    deadline = time.time() + timeout
    pending = list(names)
    while pending and time.time() < deadline:
        pending = [n for n in pending if not healthy(n, s)]
        if pending:
            time.sleep(0.5)
    return pending


def _dev_run_active(s: Settings) -> bool:
    """parleyd answers but isn't the container: scripts/dev.sh run owns the port."""
    return healthy("daemon", s) and containers().get("parleyd") != "running"


def start(names: list[str], s: Settings) -> None:
    load_env(s)
    if "daemon" in names:
        if not docker_up():
            sys.exit("parley: Docker isn't running (start Colima or Docker Desktop), then run parley start again")
        if _dev_run_active(s):
            sys.exit(f"parley: a development parleyd (scripts/dev.sh run) is using port {s.port}; stop it first")
    for name in START_ORDER:
        if name not in names:
            continue
        if name == "daemon":
            print("starting parleyd and the forwarder ...")
            try:
                # Picks up a changed PARLEY_GATEWAY_URL (the relay and parleyd's route to it).
                roots.write_override(s.home)
            except (ValueError, roots.RootError) as exc:
                sys.exit(f"parley: {exc}")
            try:
                compose("up", "-d", "--build", "--quiet-pull", "--remove-orphans", quiet=True)
            except subprocess.CalledProcessError as exc:
                sys.exit(f"parley: docker compose up failed:\n{(exc.stderr or exc.stdout or '').strip()}")
        elif name == "mlx-thread" and thread_server() != "own":
            print(f"skip {name}: " + ("threads are off" if thread_server() == "off" else "threads use the summary server"))
        elif not agent_installed(name):
            print(f"skip {name}: not installed (scripts/install-host.sh)")
        elif other := other_home(name, s):
            print(f"skip {name}: it belongs to the parley in {other}")
        elif healthy(name, s) and agent_pid(name) is None:
            print(f"skip {name}: already running outside launchd (dev run?)")
        else:
            print(f"starting {name} ...")
            agent_start(name)
    waiting = [n for n in names if n != "player" and (n == "daemon" or agent_installed(n) and not other_home(n, s))
               and not (n == "mlx-thread" and thread_server() != "own")]
    late = _wait_healthy(waiting, s)
    print()
    print_status(s)
    # Only the pieces asked for decide the exit code: `parley start voice` succeeds
    # when the voice server is healthy, whatever else is down.
    if late:
        sys.exit(f"\nparley: not healthy after 90 s: {', '.join(late)} (logs in {s.home / 'logs'}, or docker compose logs)")


def stop(names: list[str], s: Settings) -> None:
    load_env(s)
    for name in reversed(START_ORDER):
        if name not in names:
            continue
        if name == "daemon":
            if docker_up():
                print("stopping parleyd and the forwarder ...")
                compose("stop", quiet=True, check=False)
        elif other := other_home(name, s):
            print(f"skip {name}: it belongs to the parley in {other}")
        elif agent_loaded(name):
            print(f"stopping {name} ...")
            agent_stop(name)
    print()
    print_status(s)


def _pieces(arg: str | None) -> list[str]:
    if not arg:
        return list(COMPONENTS)
    arg = ALIASES.get(arg, arg)
    if arg not in COMPONENTS:
        sys.exit(f"parley: unknown piece {arg!r}; one of: {', '.join(COMPONENTS)}")
    return [arg]


def cmd_start(args, s): start(_pieces(getattr(args, "piece", None)), s)


def cmd_stop(args, s):
    stop(_pieces(getattr(args, "piece", None)), s)


def cmd_restart(args, s):
    names = _pieces(args.piece)
    stop(names, s)
    print()
    start(names, s)


# --- the voice slot ------------------------------------------------------------------------


def _voice_agent_current() -> bool:
    """The installed voice agent runs whatever is picked, not only Kokoro."""
    args = _agent_plist("voice").get("ProgramArguments")
    return isinstance(args, list) and args[-1:] == ["voice"]


def switch_voice(name: str, s: Settings) -> None:
    """Put `name` in the voice slot: stop the running server, then start the other on the same port.
    If it doesn't come up, the one before is put back. parleyd speaks with `say` in between."""
    old = voice_models.picked(s.data)
    label = voice_models.MODELS[name].label
    if other := other_home("voice", s):  # a trial copy: that agent isn't ours to restart
        voice_models.pick(s.data, name)
        # dev.sh uses a voice server already on the port, so the other copy's would keep speaking.
        print(f"voice model: {label}, for this copy only (the voice agent belongs to the parley in {other}). "
              + ("In use" if voice_running(s) == name else
                 "Start or restart scripts/dev.sh run to use it, with a PARLEY_KOKORO_PORT the other doesn't use"))
        return
    current = _voice_agent_current()
    # Installed before Qwen could take the slot: that service only knows Kokoro.
    outdated = "parley: the installed voice service is from an older parley. Run scripts/install-host.sh, then try again"
    if not agent_loaded("voice"):  # a stopped parley, or a development run: nothing of ours to restart
        dev = voice_running(s)
        if not dev and agent_installed("voice") and not current:  # the next `parley start` would never come up
            sys.exit(outdated)
        voice_models.pick(s.data, name)
        print(f"voice model: {label}. " + ("Restart scripts/dev.sh run to use it" if dev and dev != name
                                          else "In use" if dev else "It starts with: parley start"))
        return
    if name == old and healthy("voice", s):
        print(f"voice model: {label}, already running")
        return
    if not current:
        sys.exit(outdated)
    print(f"stopping {voice_models.MODELS[old].label} ...")
    agent_stop("voice")
    if agent_loaded("voice"):  # never start a second one beside it
        sys.exit("parley: the voice server didn't stop; nothing was switched. Try again, or: parley start voice")
    voice_models.pick(s.data, name)
    print(f"starting {label} ...")
    agent_start("voice")
    if _wait_healthy(["voice"], s):
        log = s.home / "logs" / "voice.log"
        if name == old:
            sys.exit(f"parley: {label} isn't answering after 90 s (see {log})")
        agent_stop("voice")
        voice_models.pick(s.data, old)
        agent_start("voice")
        back = " (which isn't answering yet either)" if _wait_healthy(["voice"], s) else ""
        sys.exit(f"parley: {label} didn't start (see {log}); back on {voice_models.MODELS[old].label}{back}")
    health_json(s)  # parleyd asks the new server, and stops skipping it after the lines it missed
    print(f"voice model: {label}")


def _post(s: Settings, path: str, payload: dict | None = None) -> dict:
    try:
        r = httpx.post(f"http://127.0.0.1:{s.port}{path}", json=payload, timeout=3)
        r.raise_for_status()
        return r.json()
    except httpx.HTTPError:
        sys.exit("parley: parleyd isn't answering (parley start)")


def cmd_mute(args, s):
    _post(s, "/mute")
    print("muted: lines are dropped until parley unmute (everything keeps running)")


def cmd_unmute(args, s):
    _post(s, "/unmute")
    print("unmuted")


def cmd_flush(args, s):
    n = _post(s, "/flush")["flushed"]
    print(f"flushed {n} waiting line{'s' if n != 1 else ''}")


def cmd_say(args, s):
    text = " ".join(args.text).strip()
    if not text:
        sys.exit("parley say: give some text")
    _post(s, "/enqueue", {"session": "parley-say", "repo": "parley", "kind": "stop", "text": text})
    print("queued")


# --- folders granted to threads --------------------------------------------------------------


def apply_roots(s: Settings, quiet: bool = False) -> bool:
    """Regenerate the mount override; recreate parleyd if it runs in Compose, so its mounts match.

    True if parleyd was recreated (a development parleyd reads ~/.parley/roots itself)."""
    roots.write_override(s.home)
    if docker_up() and containers().get("parleyd") == "running":
        if not quiet:
            print("recreating parleyd so its read-only mounts match ...")
        # Every service, not just parleyd: a changed PARLEY_GATEWAY_URL adds, changes or removes gateway-relay.
        r = compose("up", "-d", "--remove-orphans", quiet=True, check=False)
        if r.returncode != 0:
            # The old container (and its old mounts) is still running: say so, don't report a remount.
            raise RuntimeError(f"docker compose up failed: {(r.stderr or r.stdout or '').strip()[:300]}")
        return True
    return False


def cmd_roots(args, s: Settings) -> None:
    action = getattr(args, "action", None) or "list"
    if action == "list":
        try:
            granted = roots.load(s.home)
        except roots.RootError as exc:
            sys.exit(f"parley: {exc}")
        if not granted:
            print("no folders granted; threads have no repo tools until you grant one")
        for f in granted:
            print(f)
        return
    folder = Path(args.folder).expanduser().absolute()
    if action == "add":
        try:
            real, changed = roots.add(s.home, folder)
        except roots.RootError as exc:
            sys.exit(f"parley roots add: {exc}")
        if not changed:
            print(f"already granted: {real}")
            return
        print(f"granted (read-only): {real}")
    else:
        if not roots.remove(s.home, folder):
            sys.exit(f"parley roots rm: {folder} is not in {roots.path(s.home)}")
        print(f"revoked: {folder}")
    try:
        apply_roots(s)
    except (RuntimeError, ValueError, roots.RootError) as exc:  # ValueError: a malformed PARLEY_GATEWAY_URL
        sys.exit(f"parley roots: {exc}")
