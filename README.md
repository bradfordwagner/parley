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

## Status

Design stage. See [docs/design.md](docs/design.md) for the architecture and build plan.
