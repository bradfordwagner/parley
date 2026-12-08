# parley

Spoken summaries for Claude Code sessions, fully local.

When a Claude Code session finishes a turn or needs you, parley speaks one short sentence about it ("api: tests pass, ready for review"). Many sessions share one voice and queue instead of talking over each other. A terminal UI replays past lines with a click-to-seek transcript and opens local side threads to dig deeper without touching the main session.

- Summaries: Ollama + Qwen 3.5, native on the GPU
- Voice: Kokoro, native on the GPU
- Daemon: `parleyd` in Docker
- No data leaves the machine; no tokens added to Claude Code

Status: design stage. See [docs/design.md](docs/design.md) for the architecture and build plan.
