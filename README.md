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

4. Start Kokoro, parleyd and the player, and leave this terminal open (Ctrl-C stops all three):

   ```sh
   scripts/dev.sh run
   ```

5. Check it from a second terminal, then finish a turn in any Claude Code session:

   ```sh
   scripts/dev.sh say "parley is working"
   ```

Lines are spoken by Kokoro (`af_heart`). Kokoro takes 10–30 s to load; until then, or whenever it is down, lines use the macOS system voice (System Settings → Accessibility → Spoken Content; the Premium voices are free downloads). Kokoro's log is in `~/.parley/logs/kokoro.log`. To hear the fallback, run Kokoro on its own with `scripts/dev.sh kokoro` before `run`, then Ctrl-C it.

To remove the hooks: `scripts/dev.sh unhooks`.

## Status

Building: M0–M2 and M5 done (hook, stripper, queue, daemon, player, Kokoro voice). See [docs/design.md](docs/design.md) for the architecture and build plan.
