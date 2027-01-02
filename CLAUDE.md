# CLAUDE.md

parley: spoken summaries for Claude Code sessions, fully local. `docs/design.md` is the source of truth for architecture, components, config names and the build plan.

## How to work here

- Read `docs/design.md` before writing code. Build milestones in order (M0 → M9, "Build plan" section). Each milestone has a *Done when* check; don't start the next until it passes.
- One milestone per branch and PR. Tick the milestone's checkbox in `docs/design.md` in the same PR.
- If the code needs to differ from the design (a name, an endpoint, a default), update `docs/design.md` in the same PR so the doc stays true.
- Open questions live at the end of the design doc. Resolve one by answering it there, not by guessing in code.

## Hard constraints

- **Nothing leaves the machine.** No cloud APIs, no telemetry, no remote model endpoints. Refuse cloud-hosted model tags. One deliberate, opt-in exception: a user-configured AI gateway (`PARLEY_GATEWAY_URL`, M9), reached only through the `gateway-relay`, and only for what the user switched to a gateway model with `Ctrl+G`: one thread, or parley's model (then live lines, history summaries and new threads go there too). Everything else stays local, and a failed gateway call falls back to something local (the local model, or the first sentence or plain trim), never the other way.
- **Docker for everything except GPU work.** `parleyd` and the forwarder run in Compose. The MLX model servers and the voice server (Kokoro or Qwen) run natively on the Mac (Docker on macOS has no GPU). Host-side pieces are limited to `parley-hook`, `parley-player`, `parley-service` (starts the native GPU services, the player, and Compose at login; sources `parley-ca`, which trusts a TLS-inspecting proxy's CA), the launchd agents that run them, the `parley` CLI/TUI, and `mpv`. For development, `scripts/dev.sh run` still runs `parleyd` natively from the checkout.
- **Never block Claude Code.** The hook POSTs and exits in milliseconds; it never calls a model or plays audio.
- **Read-only threads.** Thread tools may read repo files, run allowlisted git subcommands and search transcripts. No write, shell or network tools.
- **Keep the repo personal.** No employer names, work machines or work tooling in code, docs, examples or commit messages.

## Stack

- Python 3.12+, managed with `uv`; Textual for the TUI; SQLite for history and threads.
- Models: Qwen3.5 via native `mlx_lm.server` (one server per model). Default 4B for summaries (thinking off), 9B for threads (thinking on); chosen per Mac, see "Choosing models" in the design doc.
- Voice: one slot, one server at a time: native Kokoro-FastAPI or Qwen3-TTS (`parley voice`); macOS `say` as fallback. Playback through one `mpv` instance.
- Config is env vars prefixed `PARLEY_`; the full table is in the design doc.

## Layout

The planned tree is in `docs/design.md` under "Config and repo layout". Create files where it says; if a new file is needed, add it to that tree.
