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

## Install (development)

Until M6 ships the real installer, parley runs from this checkout in a terminal. Nothing starts at login yet; when parleyd isn't running, the hooks stay silent.

1. Install the requirements above, then:

   ```sh
   git clone https://github.com/bradfordwagner/parley.git
   cd parley
   ```

2. Add parley's Claude Code hooks to `~/.claude/settings.json` (a `Stop` hook and a `Notification` hook for permission prompts). Your other hooks are kept, running it twice is safe, and the previous file is saved as `settings.json.bak-parley`:

   ```sh
   scripts/dev.sh hooks
   ```

   New Claude Code sessions pick the hooks up; restart any that are already open.

3. Install parley's own Kokoro voice into `~/.parley/kokoro` (once; downloads PyTorch and the model, about 1.3 GB, a couple of minutes). Skip it and lines use the macOS voice:

   ```sh
   scripts/dev.sh kokoro-install
   ```

4. Install MLX and the summary model into `~/.parley` (once; about 3 GB, a few minutes; needs Apple Silicon). Skip it and lines are the reply's first sentence, trimmed:

   ```sh
   scripts/dev.sh mlx-install
   ```

   To see what your Mac can run, and to time the models you have:

   ```sh
   uv run parley models
   uv run parley bench
   ```

5. Start the summary model, Kokoro, parleyd and the player, and leave this terminal open (Ctrl-C stops everything):

   ```sh
   scripts/dev.sh run
   ```

6. Check it from a second terminal, then finish a turn in any Claude Code session:

   ```sh
   scripts/dev.sh say "parley is working"
   scripts/dev.sh burst
   scripts/dev.sh burst 6
   ```

   `burst` makes three sessions finish at once; you hear them one after another. `burst 6` goes over the backlog cap (4), so the waiting sessions are spoken as one roll-up line instead: "6 sessions finished: …" (or, if the player picked up the first session before the rest arrived, that one on its own and then "5 sessions finished: …").

Lines are spoken by Kokoro (`af_heart`). Kokoro takes 10–30 s to load; until then, or whenever it is down, lines use the macOS system voice (System Settings → Accessibility → Spoken Content; the Premium voices are free downloads). Each line is written by the summary model (one sentence, under 20 words, starting with the repo name); if the model is down or slow, it's the reply's first sentence, trimmed. Logs: `~/.parley/logs/mlx-summary.log` and `~/.parley/logs/kokoro.log`. To hear the fallback, run Kokoro on its own with `scripts/dev.sh kokoro` before `run`, then Ctrl-C it.

To remove the hooks: `scripts/dev.sh unhooks`.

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

Put the `export` in your shell profile to make the choice stick. `scripts/dev.sh run` prints the device it started Kokoro on.

## Status

Building: M0–M5 done (hook, stripper, queue, daemon, player, summary model, Kokoro voice). See [docs/design.md](docs/design.md) for the architecture and build plan.
