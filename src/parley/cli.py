"""The `parley` command.

    parley start|stop [PIECE]                      everything, or one of: voice, mlx-summary, mlx-thread, daemon, player
    parley restart [PIECE]
    parley status                                  one row per piece; exits non-zero if anything is down
    parley mute | unmute | flush | say TEXT
    parley goto [--pane ID] [--dir FOLDER] [--group]   move an open TUI to that session's line

    parley voice                                   the voice models: in use, installed, download size
    parley voice kokoro|qwen-0.6b|qwen-1.7b        switch; installs it first if needed (one server at a time)

    parley models                                  this Mac, the recommended tier, models in use and on disk
    parley models use --summary REPO [--thread REPO|off]   download if needed, save to ~/.parley/env
    parley bench [REPO ...]                        time summary models on the sample messages, recommend one
    parley bench --thread [REPO ...]               time thread models on tool-using questions about a fixture repo

    parley roots [list] | add FOLDER | rm FOLDER    folders threads may read (read-only)
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import fcntl
import os
import re
import shutil
import socket
import statistics
import subprocess
import sys
import time
from pathlib import Path

import httpx

from . import bastion, control, goto, models, voice_models
from .config import Settings
from .llm import MLXChat
from .summarize import summarize

SAMPLES = Path(__file__).resolve().parents[2] / "tests" / "samples"  # synthetic messages (dev checkout)
_REPO_ID = re.compile(r"^[\w.-]+/[\w.-]+$")
START_TIMEOUT_S = 600.0  # loading a large model from a slow disk can take minutes


def _gb(n: int) -> str:
    return f"{n / 2**30:.1f} GB"


def _mlx(home: Path) -> Path:
    return home / "mlx"


def _check_model_name(name: str) -> None:
    """Hugging Face repo ids and local paths only: parley never talks to a hosted model API."""
    if name == "off" or _REPO_ID.match(name) or Path(name).expanduser().is_dir():
        return
    sys.exit(f"parley: {name!r} is not a Hugging Face repo id (org/name) or a local model folder")


def _download(home: Path, repo: str) -> None:
    py = _mlx(home) / "bin" / "python"
    if not py.exists():
        sys.exit("parley: MLX is not installed (scripts/dev.sh mlx-install)")
    if Path(repo).expanduser().is_dir() or repo in models.downloaded(home):
        return
    print(f"downloading {repo} into {models.models_dir(home)} ...")
    env = {**os.environ, **models.ca_env(home), **bastion.proxy_env(home, py), "HF_HOME": str(models.models_dir(home))}
    code = "import sys; from huggingface_hub import snapshot_download; snapshot_download(sys.argv[1])"
    subprocess.run([str(py), "-c", code, repo], env=env, check=True)


# --- parley voice ----------------------------------------------------------------------


def _install_voice(name: str, s: Settings) -> None:
    """What a voice model needs, into ~/.parley. Its server never downloads anything itself."""
    dev = control.repo_dir() / "scripts" / "dev.sh"
    m = voice_models.MODELS[name]
    try:
        if name == voice_models.KOKORO:
            subprocess.run([str(dev), "kokoro-install"], check=True)
            return
        if not shutil.which("ffmpeg"):
            sys.exit("parley voice: ffmpeg is missing (brew install ffmpeg)")
        print(f"installing {m.label} into {s.home} (about {m.gb:g} GB) ...", flush=True)
        py = voice_models.python(s.home, name)
        # Always, not only without a Python: an install that failed half way left one, with no packages.
        subprocess.run([str(dev), "qwen-install"], check=True)
        env = {**os.environ, **models.ca_env(s.home), **bastion.proxy_env(s.home, py),
               "HF_HOME": str(models.models_dir(s.home)), "HF_HUB_DISABLE_TELEMETRY": "1"}
        code = ("import sys; from huggingface_hub import snapshot_download; "
                "snapshot_download(sys.argv[1], revision=sys.argv[2], "
                "allow_patterns=['*.json', '*.safetensors', '*.txt', '*.model', '*.jinja'])")  # never code
        for need in (m, voice_models.ALIGNER):
            subprocess.run([str(py), "-c", code, need.repo, need.revision], env=env, check=True)
    except subprocess.CalledProcessError as exc:
        sys.exit(f"parley voice: installing {m.label} failed (exit {exc.returncode}); the voice is unchanged")
    voice_models.mark_installed(s.home, name)


@contextlib.contextmanager
def _one_switch(s: Settings):
    """One `parley voice MODEL` at a time: two would stop and start each other's server."""
    s.data.mkdir(parents=True, exist_ok=True)
    with open(s.data / "voice-model.lock", "w") as fh:
        try:
            fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            sys.exit("parley voice: another switch or install is still running; try again when it is done")
        yield


def cmd_voice(args: argparse.Namespace, s: Settings) -> None:
    if args.model:
        with _one_switch(s):
            if not voice_models.installed(s.home, args.model):
                _install_voice(args.model, s)
            control.switch_voice(args.model, s)
        return
    chosen = voice_models.picked(s.data)
    for m in voice_models.MODELS.values():
        have = "installed" if voice_models.installed(s.home, m.name) else f"not installed ({m.gb:g} GB)"
        print(f"{'*' if m.name == chosen else ' '} {m.name:10s} {m.label:16s} {have}")
    print("\nSwitch with: parley voice MODEL   (only the chosen one runs)")


# --- parley models -------------------------------------------------------------------


def cmd_models(args: argparse.Namespace, s: Settings) -> None:
    m = models.detect()
    tier = models.recommend(m.memory_gb)
    on_disk = models.downloaded(s.home)
    print(f"This Mac:    {m.chip}, {m.memory_gb} GB unified memory")
    print(f"Recommended: summary {tier.summary}")
    print(f"             thread  {tier.thread}" + (f"  ({tier.note})" if tier.note else ""))
    print(f"In use:      summary {models.in_use(s.home)}")
    print(f"Downloaded ({models.models_dir(s.home)}):")
    for repo, size in on_disk.items() or [("(none)", 0)]:
        print(f"  {repo:45s} {_gb(size) if size else ''}")
    print("\nCompare candidates on this Mac with: parley bench")


def cmd_models_use(args: argparse.Namespace, s: Settings) -> None:
    updates = {}
    for flag, key in (("summary", "PARLEY_MODEL"), ("thread", "PARLEY_THREAD_MODEL")):
        name = getattr(args, flag)
        if name:
            _check_model_name(name)
            if Path(name).expanduser().is_dir():
                # Saved absolute: the env file is sourced from other directories, and a
                # quoted "~" is never expanded by the shell.
                name = str(Path(name).expanduser().resolve())
            if name != "off":
                _download(s.home, name)
            updates[key] = name
    if not updates:
        sys.exit("parley models use: give --summary and/or --thread")
    path = models.write_env(s.home, updates)
    print(f"saved to {path}. Apply it with: parley restart mlx-summary  (or restart scripts/dev.sh run)")


# --- parley bench --------------------------------------------------------------------


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def _samples() -> list[tuple[str, str]]:
    out = []
    for p in sorted(SAMPLES.glob("*.md")):
        body = p.read_text().split("-->", 1)[-1]
        out.append((p.stem, body))
    return out


async def _run_samples(url: str, samples: list[tuple[str, str]], timeout: float) -> tuple[float, list[dict]]:
    """(perf_counter when the warm-up line finished, one row per sample)."""
    llm = MLXChat(url, "default_model")
    rows = []
    try:
        await summarize(llm, "api", "Warm up the model with one short message.", timeout=60)
        warm = time.perf_counter()
        for name, text in samples:
            t0 = time.perf_counter()
            line, via, err = await summarize(llm, "api", text, timeout=timeout)
            rows.append({"name": name, "s": time.perf_counter() - t0, "line": line, "via": via, "err": err})
    finally:
        await llm.close()
    return warm, rows


@contextlib.contextmanager
def _mlx_server(home: Path, repo: str):
    """A temporary mlx_lm.server for `repo` on a spare port: yields (url, start time), or (None, t0)."""
    server = _mlx(home) / "bin" / "mlx_lm.server"
    port = _free_port()
    env = {**os.environ, "HF_HOME": str(models.models_dir(home)), "HF_HUB_OFFLINE": "1"}
    t0 = time.perf_counter()
    proc = subprocess.Popen(
        [str(server), "--model", repo, "--host", "127.0.0.1", "--port", str(port)],
        env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    try:
        url = f"http://127.0.0.1:{port}"
        deadline = t0 + START_TIMEOUT_S
        while True:
            if proc.poll() is not None:
                print(f"{repo:45s} did not start (is it an MLX model, downloaded?)")
                url = None
                break
            if time.perf_counter() > deadline:
                print(f"{repo:45s} did not answer within {START_TIMEOUT_S:.0f} s")
                url = None
                break
            try:
                if httpx.get(f"{url}/v1/models", timeout=0.5).status_code == 200:
                    break
            except httpx.HTTPError:
                pass
            time.sleep(0.2)
        yield url, t0
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()


THREAD_CANDIDATES = ["mlx-community/Qwen3.5-9B-MLX-4bit", "mlx-community/Qwen3.5-9B-MLX-8bit"]


def cmd_bench_thread(args: argparse.Namespace, s: Settings) -> None:
    from . import bench_thread

    on_disk = models.downloaded(s.home)
    in_use = os.environ.get("PARLEY_THREAD_MODEL") or models.read_env(s.home).get("PARLEY_THREAD_MODEL", "")
    candidates = args.models or [m for m in THREAD_CANDIDATES if m in on_disk] or ([in_use] if in_use not in ("", "off") else [])
    candidates = [r for r in candidates if r in on_disk or Path(r).expanduser().is_dir()]
    if not candidates:
        sys.exit("parley bench --thread: no downloaded thread models (parley models use --thread REPO)")
    n = len(bench_thread.QUESTIONS)
    print(f"Asking {n} questions about a small fixture repo per model, through the real tool loop.")
    print("start = server up (the model itself loads during the first question); first = time to the first")
    print("thinking or answer token; tools = tool calls that parsed / made.\n")
    print(f"{'model':45s} {'start':>6s} {'first':>6s} {'median':>7s} {'tok/s':>6s} {'tools':>7s} {'answered':>8s}")
    results = []
    for repo in candidates:
        _check_model_name(repo)
        with _mlx_server(s.home, repo) as (url, t0):
            if url is None:
                continue
            load = time.perf_counter() - t0
            rows = bench_thread.bench(url, args.verbose)
        made = sum(r["calls"] for r in rows)
        ok = sum(r["parsed"] for r in rows)
        answered = sum(r["answered"] for r in rows)
        r = {"repo": repo, "answered": answered, "median": statistics.median(x["s"] for x in rows)}
        results.append(r)
        print(f"{repo:45s} {load:5.1f}s {statistics.median(x['first'] for x in rows):5.1f}s {r['median']:6.1f}s "
              f"{statistics.median(x['tok_s'] for x in rows):6.1f} {ok:>3d}/{made:<3d} {answered:>4d}/{n:<3d}")
    if results:
        best = max(results, key=lambda r: (r["answered"], -r["median"]))
        print(f"\nMost questions answered, then fastest: {best['repo']}")
        print(f"Use it with: parley models use --thread {best['repo']}")


def _bench_one(home: Path, repo: str, budget: float, verbose: bool) -> dict | None:
    server = _mlx(home) / "bin" / "mlx_lm.server"
    port = _free_port()
    env = {**os.environ, "HF_HOME": str(models.models_dir(home)), "HF_HUB_OFFLINE": "1"}
    t0 = time.perf_counter()
    proc = subprocess.Popen(
        [str(server), "--model", repo, "--host", "127.0.0.1", "--port", str(port)],
        env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    try:
        url = f"http://127.0.0.1:{port}"
        deadline = t0 + START_TIMEOUT_S
        while True:
            if proc.poll() is not None:
                print(f"{repo:45s} did not start (is it an MLX model, downloaded?)")
                return None
            if time.perf_counter() > deadline:
                print(f"{repo:45s} did not answer within {START_TIMEOUT_S:.0f} s")
                return None
            try:
                if httpx.get(f"{url}/v1/models", timeout=0.5).status_code == 200:
                    break
            except httpx.HTTPError:
                pass
            time.sleep(0.2)
        # Generous per-line limit while measuring, so slow models show their real time.
        warm, rows = asyncio.run(_run_samples(url, _samples(), timeout=max(budget * 3, 10)))
        load = warm - t0
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
    times = [r["s"] for r in rows]
    ok = [r for r in rows if r["via"] == "model"]
    words = max((len(r["line"].split()) - 1 for r in ok), default=0)
    if verbose:
        for r in rows:
            print(f"    {r['s']:5.2f}s {r['via']:5s} {r['line']}")
    return {
        "repo": repo, "load": load, "median": statistics.median(times), "worst": max(times),
        "ok": len(ok), "n": len(rows), "words": words,
        "fits": statistics.median(times) <= budget and max(times) <= budget * 1.5 and len(ok) == len(rows),
    }


def cmd_bench(args: argparse.Namespace, s: Settings) -> None:
    if not (_mlx(s.home) / "bin" / "mlx_lm.server").exists():
        sys.exit("parley: MLX is not installed (scripts/dev.sh mlx-install)")
    if getattr(args, "thread", False):
        cmd_bench_thread(args, s)
        return
    on_disk = models.downloaded(s.home)
    candidates = args.models or [m for m in models.SUMMARY_CANDIDATES if m in on_disk] or [models.in_use(s.home)]
    for repo in candidates:
        _check_model_name(repo)
        if args.download:
            _download(s.home, repo)
        elif repo not in on_disk and not Path(repo).expanduser().is_dir():
            print(f"skip {repo}: not downloaded (add --download, or: parley models use --summary {repo})")
    candidates = [r for r in candidates if r in models.downloaded(s.home) or Path(r).expanduser().is_dir()]
    if not candidates:
        sys.exit("parley bench: no downloaded models to compare")
    budget = s.summary_timeout
    n = len(_samples())
    if not n:
        sys.exit(f"parley bench: no sample messages in {SAMPLES} (run it from a parley checkout)")
    print(f"Summarizing {n} sample messages per model; budget {budget:.0f} s per line (PARLEY_SUMMARY_TIMEOUT).")
    print("Load includes reading the model from disk and one warm-up line.\n")
    print(f"{'model':45s} {'load':>6s} {'median':>7s} {'worst':>6s} {'model lines':>11s} {'max words':>9s}")
    results = []
    for repo in candidates:
        r = _bench_one(s.home, repo, budget, args.verbose)
        if r:
            results.append(r)
            print(f"{r['repo']:45s} {r['load']:5.1f}s {r['median']:6.2f}s {r['worst']:5.2f}s "
                  f"{r['ok']:>5d}/{r['n']:<5d} {r['words']:>9d}")
    fits = [r for r in results if r["fits"]]
    print()
    if fits:
        # Candidates are listed small to large, so the first that fits is the smallest.
        best = fits[0]
        print(f"Smallest model that fits the budget with every line usable: {best['repo']}")
        print(f"Use it with: parley models use --summary {best['repo']}")
    else:
        print("No model met the budget with every line usable. Try a smaller model, or raise PARLEY_SUMMARY_TIMEOUT.")
    print("'model lines' counts lines the model wrote that passed the guardrails; the rest fell back to plain trim.")


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="parley", description="Spoken summaries for Claude Code sessions.")
    sub = p.add_subparsers(dest="cmd", required=True)

    pm = sub.add_parser("models", help="show this Mac, the recommended models, and what's in use")
    msub = pm.add_subparsers(dest="action")
    pu = msub.add_parser("use", help="pick models; downloads if needed and saves to ~/.parley/env")
    pu.add_argument("--summary", help="summary model: Hugging Face repo id or local folder")
    pu.add_argument("--thread", help="thread model, or 'off'")

    pb = sub.add_parser("bench", help="time summary models on sample messages and recommend one")
    pb.add_argument("models", nargs="*", help="repo ids to compare (default: downloaded candidates)")
    pb.add_argument("--download", action="store_true", help="download candidates that aren't on disk")
    pb.add_argument("-v", "--verbose", action="store_true", help="print every line each model wrote")
    pb.add_argument("--thread", action="store_true", help="time thread models on tool-using questions instead")

    for name, fn, help_ in (
        ("start", control.cmd_start, "start everything (or one piece) and wait until healthy"),
        ("stop", control.cmd_stop, "stop everything (or one piece) until the next login or start"),
        ("restart", control.cmd_restart, "stop then start everything (or one piece)"),
    ):
        sp = sub.add_parser(name, help=help_)
        sp.add_argument("piece", nargs="?", choices=[*control.COMPONENTS, *control.ALIASES], metavar="PIECE",
                        help=", ".join(control.COMPONENTS))
        sp.set_defaults(fn=fn)
    for name, fn, help_ in (
        ("status", control.cmd_status, "one row per piece; exit 1 if anything is down"),
        ("mute", control.cmd_mute, "drop lines until unmuted; everything keeps running"),
        ("unmute", control.cmd_unmute, "speak again"),
        ("flush", control.cmd_flush, "delete every waiting line"),
    ):
        sub.add_parser(name, help=help_).set_defaults(fn=fn)
    pv = sub.add_parser("voice", help="show the voice models, or switch to one")
    pv.add_argument("model", nargs="?", choices=list(voice_models.MODELS))
    pv.set_defaults(fn=cmd_voice)
    pt = sub.add_parser("tui", help="replay played lines with a click-to-seek transcript")
    pt.set_defaults(fn=lambda args, s: __import__("parley.tui", fromlist=["main"]).main(s))
    pg = sub.add_parser("goto", help="move an open TUI to a session's line (by tmux pane, folder or both)")
    pg.add_argument("--pane", metavar="ID", default="", help="tmux pane id, such as %%7")
    pg.add_argument("--dir", metavar="FOLDER", default="", help="the session's folder, or one above it")
    pg.add_argument("--group", action="store_true", help="also show only that folder's lines (with --dir, its subfolders too)")
    pg.set_defaults(fn=lambda args, s: goto.write(s.home, args.pane, args.dir, args.group))
    pp = sub.add_parser("player", help="run the player loop (the launchd agent runs this)")
    pp.set_defaults(fn=lambda args, s: __import__("parley.player", fromlist=["main"]).main(s))
    pr = sub.add_parser("roots", help="folders deep-dive threads may read (read-only)")
    rsub = pr.add_subparsers(dest="action")
    rsub.add_parser("list", help="show the granted folders")
    for name, help_ in (("add", "grant a folder (validated; recreates parleyd)"), ("rm", "revoke a folder")):
        rsub.add_parser(name, help=help_).add_argument("folder")
    pr.set_defaults(fn=control.cmd_roots)
    ps = sub.add_parser("say", help="queue a line through the normal path (for testing)")
    ps.add_argument("text", nargs="+")
    ps.set_defaults(fn=control.cmd_say)

    args = p.parse_args(argv)
    if args.cmd == "goto" and not (args.pane or args.dir):
        pg.error("give --pane, --dir or both")
    s = Settings.from_env()
    if args.cmd not in ("models", "bench"):
        # ~/.parley/env settings (PARLEY_PORT, ports, voice) apply to the control commands,
        # as they do to Compose and the launchd agents; exported values still win.
        control.load_env(s)
        s = Settings.from_env()
    if args.cmd == "models":
        (cmd_models_use if args.action == "use" else cmd_models)(args, s)
    elif args.cmd == "bench":
        cmd_bench(args, s)
    else:
        args.fn(args, s)


if __name__ == "__main__":
    main()
