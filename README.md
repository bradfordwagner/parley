# parley

Spoken summaries for Claude Code sessions, fully local.

When a Claude Code session finishes a turn or needs you, parley speaks one short sentence about it ("api: tests pass, ready for review"). Many sessions share one voice and queue instead of talking over each other. A terminal UI replays past lines with a click-to-seek transcript and opens local side threads to dig deeper without touching the main session.

- Summaries: MLX + Qwen 3.5, native on the GPU
- Voice: Kokoro, native on the GPU
- Daemon: `parleyd` in Docker
- No data leaves the machine; no tokens added to Claude Code

## Requirements

macOS on Apple Silicon (32 GB recommended), with [Homebrew](https://brew.sh), Docker Desktop and Claude Code.

```sh
brew install mpv jq uv espeak-ng
```

- `mpv`: plays every clip through one instance.
- `jq`: parses hook JSON in `parley-hook`.
- `uv`: Python 3.12+ toolchain for the CLI, TUI and the MLX model servers.
- `espeak-ng`: phonemizer that Kokoro needs.

parley runs its own Kokoro-FastAPI instance, separate from any other local Kokoro (for example VoiceMode's on port 8880). `scripts/install-host.sh` sets it up, installs MLX in its own environment, recommends Qwen models for your Mac's memory and downloads them from Hugging Face into `~/.parley/models`. Run `parley bench` to measure them on your machine.

## Install

```sh
git clone https://github.com/bradfordwagner/parley.git
cd parley
scripts/install-host.sh
```

The installer checks the requirements above and that Docker is running (Colima or Docker Desktop), installs parley's own Kokoro voice (about 1.3 GB), the MLX summary model (about 3 GB) and, with 24 GB or more, the thread model for deep-dive threads (about 6 to 10 GB; each sized for your Mac's memory and asked once), adds the Claude Code hooks (your other hooks are kept), installs the `parley` command, and sets everything to start at login. Then it starts parley. Re-run it any time to update; `scripts/install-host.sh --uninstall` removes it (keeping `~/.parley`).

With Colima, run `brew services start colima` once so Docker is up at login.

Then finish a turn in any new Claude Code session: you hear one line, in a local voice, written by a local model.

| Command | What it does |
| --- | --- |
| `parley status` | One row per piece: Kokoro, the summary and thread models, parleyd, the forwarder, the player |
| `parley mute` / `parley unmute` | Quiet; everything stays running and warm |
| `parley stop` / `parley start` | Stop everything to free memory (until the next login), and back |
| `parley restart [piece]` | One of `kokoro`, `mlx-summary`, `mlx-thread`, `daemon`, `player`, or everything |
| `parley tui` | Replay what was said: the spoken line above the full message in sections, click a word to jump there; `t` opens a deep-dive thread with a local model |
| `parley say` | Speak a test line |
| `parley flush` | Drop every waiting line |
| `parley models` / `parley bench` | See and time the models this Mac can run |
| `parley roots` / `parley roots add FOLDER` / `parley roots rm FOLDER` | The folders deep-dive threads may read, read-only (kept in `~/.parley/roots`) |

Logs are in `~/.parley/logs` (Kokoro, the summary and thread models, the player) and `docker compose logs` (parleyd).

## Development

Run everything from the checkout in one terminal instead of the installed agents. Stop the installed parley first (`parley stop`), since both use the same ports.

1. Add parley's Claude Code hooks, pointing at this checkout (your other hooks are kept; the previous file is saved as `settings.json.bak-parley`):

   ```sh
   scripts/dev.sh hooks
   ```

2. Install Kokoro and the summary model, if the installer hasn't:

   ```sh
   scripts/dev.sh kokoro-install
   scripts/dev.sh mlx-install
   ```

3. Run the summary model, Kokoro, parleyd and the player in this terminal (Ctrl-C stops everything):

   ```sh
   scripts/dev.sh run
   ```

4. From a second terminal:

   ```sh
   scripts/dev.sh say "parley is working"
   scripts/dev.sh burst
   scripts/dev.sh burst 6
   ```

   `burst` makes three sessions finish at once; you hear them one after another. `burst 6` goes over the backlog cap (4): usually the first line plays while the rest arrive, then one roll-up line covers them, "5 sessions finished: …".

Each line is written by the summary model (one sentence, under 20 words, starting with the repo name); if the model is down or slow, it's the reply's first sentence, trimmed. Kokoro speaks it; when Kokoro is down, the macOS system voice does. Logs: `~/.parley/logs/`.

`scripts/install-host.sh` re-points the hooks at the installed copy; `scripts/dev.sh unhooks` removes them.

### Deep-dive threads

In `parley tui`, press `t` on a played line to ask a local model about it. The model reads the repo (read-only) and the session transcript; nothing goes back into Claude Code or off the Mac. The first time a thread needs a folder, parley asks out loud ("parley is requesting permission to read the api folder") and the grant is saved in `~/.parley/roots`. Put your own standing instructions for threads in `~/.parley/thread.md`, or `.parley/thread.md` in a repo.

```sh
parley roots add ~/src/api
parley bench --thread
scripts/dev.sh egress-check
```

`parley bench --thread` times thread models on tool-using questions; `egress-check` shows that parleyd and the model servers have no route off the Mac, and prints a packet-capture command to watch while you use a thread.

### Where Kokoro runs

Kokoro runs on the Apple Silicon GPU by default. `PARLEY_KOKORO_DEVICE` picks another device; the names are PyTorch's:

| Value | Hardware | Use it when |
| --- | --- | --- |
| `mps` (default) | Apple Silicon GPU (Metal Performance Shaders) | Normal use on a Mac: fastest when the GPU isn't busy (about 0.35 s per sentence on an M1 Max) |
| `cpu` | The processor | You often run GPU-heavy apps: steady about 0.6 s per sentence, unaffected by GPU load |
| `cuda` | NVIDIA GPU | Linux with an NVIDIA card |
| `rocm` | AMD GPU | Linux with an AMD card (parley passes it to PyTorch as `cuda`, which is how PyTorch names ROCm GPUs) |

**Not sure which to pick?** Measure it on your machine. With no arguments it compares `mps` and `cpu`; name any devices you installed PyTorch for to compare those instead. This starts a temporary Kokoro on each device (never the one parley is using), times the same sentences on each, and recommends the fastest. It takes about 30 seconds per device:

```sh
scripts/dev.sh kokoro-bench
scripts/dev.sh kokoro-bench cuda cpu
```

```
device    start   median     best    worst
mps        6.8s    0.36s    0.25s    0.75s
cpu        6.2s    0.62s    0.43s    0.74s

Fastest typical time (median): mps. To use it:  export PARLEY_KOKORO_DEVICE=mps
```

Read it like this: **median** is the typical time to synthesize one sentence, the number to compare. **worst** shows how steady the device is; a worst time far above the median means something else is using it. Run it the way you normally work: with GPU-heavy apps open, `mps` can slow down several times over while `cpu` doesn't, so a benchmark on an idle GPU flatters it. Set `PARLEY_BENCH_ROUNDS` (default 3) for a longer run.

On a Mac, `mps` and `cpu` use the same install, so switching is just:

```sh
PARLEY_KOKORO_DEVICE=cpu scripts/dev.sh run
```

`cuda` and `rocm` need a different PyTorch build, so set the variable (`cuda` or `rocm`) for the install as well, then for every run:

```sh
export PARLEY_KOKORO_DEVICE=cuda
scripts/dev.sh kokoro-install
scripts/dev.sh run
```

With the installed parley, add the line to `~/.parley/env` instead (for example `export PARLEY_KOKORO_DEVICE=cpu`) and run `parley restart kokoro`; the launchd agent reads that file. `scripts/dev.sh run` prints the device it started Kokoro on.

## Status

Building: M0–M7 done (installer, login agents, `parley` command, queue, summary model, Kokoro voice, history and replay TUI). Next: deep-dive threads (M8). See [docs/design.md](docs/design.md) for the architecture and build plan.
