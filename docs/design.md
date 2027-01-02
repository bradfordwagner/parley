# parley — Design

Every Claude Code session speaks one short sentence when it finishes a turn or needs you. A local voice reads it, sessions queue instead of talking over each other, and a replay TUI lets you scrub back through what was said or open a fully local side thread to dig deeper. Nothing leaves the machine and no tokens are added to the Claude Code conversation.

## Goal and constraints

- **Short and listenable.** One sentence, starting with the repo name, e.g. "api: tests pass, ready for review." No code, diffs, file paths or long lists read aloud.
- **No per-turn token cost.** Nothing is added to the Claude Code conversation. Summaries run on a local model (MLX + a small Qwen) outside the session.
- **Many sessions, one voice.** Several terminals can finish at once; speech is serialized, in arrival order, with stale items dropped.
- **Never block Claude Code.** The hook POSTs a job and exits immediately; all slow work (summarizing, speech) happens in the daemon.
- **Fully local.** The MLX model servers and the voice server (Kokoro or Qwen) run natively on the Mac so both use the GPU; only `parleyd` runs as a Docker container. No audio, transcript or thread content leaves the machine. The one exception is opt-in: with `PARLEY_GATEWAY_URL` set, what you switch to a gateway model with `Ctrl+G` goes to the gateway: one thread, or parley's model as a whole (live lines, history summaries, new threads). See "AI gateway".
- **Degrades quietly.** If the summarizer is down, speak a trimmed first sentence; if TTS is down, fall back to macOS `say`; if everything is down, stay silent.
- **Shippable.** One `docker compose up -d` plus one install script.

## How you use it

There is nothing to launch day to day. After install, launchd starts the player, the MLX servers and the voice server at login, and Compose keeps `parleyd` running.

- **Claude Code is the trigger.** Its `Stop` and `Notification` hooks fire on their own in every session and hand a job to `parleyd`. You just hear the line.
- **`parley tui` is optional**, opened when you want to replay a line, scrub its transcript or start a thread. It reads history from `parleyd` and shows new lines live while open; closing it changes nothing.
- **`parley` CLI** for control: `start`, `stop`, `restart`, `status`, `mute`, `unmute`, `say`, `flush`, `voice`, `models`, `bench`. Day to day you never need `start`; it is there after a `stop`, or when something failed to come up at login.

## Architecture

```mermaid
flowchart TD
    S["Claude Code sessions (one or many)<br/>Stop and Notification hooks, JSON on stdin"]
    H["parley-hook (host shell script)<br/>skips subagents and stop_hook_active,<br/>POSTs the job, exits in milliseconds"]
    Q["Spool in ~/.parley/data/spool<br/>one JSON file per job, named by timestamp"]
    D["parleyd (Docker) — the only speaker<br/>takes the oldest job, applies queue rules"]
    R["Queue rules<br/>TTL, newest per session, notify first"]
    O["Summarizer: native MLX, Qwen3.5-4B<br/>strip code and paths, one sentence<br/>starting with the repo name"]
    F["Fallback: plain trim<br/>first sentence of the stripped text"]
    K["Voice slot: Kokoro or Qwen (native)<br/>sentence to audio + word timings"]
    P["parley-player (host, launchd)<br/>single mpv instance plays clips in turn"]
    V["Voice in: Handy (Parakeet)<br/>dictation typed into Claude Code"]

    V --> S
    S --> H --> Q --> D
    D -.- R
    D --> O
    O -- timeout --> F
    O --> K
    F --> K
    K --> P
```

The hook only hands off a job; `parleyd` is the single consumer, so sessions queue instead of overlapping, and every failure falls back to a plainer line rather than blocking a session.

## Packaging: Docker plus native GPU workloads

Everything except the GPU workloads ships as one Docker Compose project. On the host: two tiny shell scripts and `mpv`, plus native MLX model servers and Kokoro so they run on the Mac's GPU.

| Service | Runs as | Notes |
| --- | --- | --- |
| `parleyd` | Docker image built from this repo | HTTP API (`/enqueue`, `/next`, `/played`, `/health`, control, history and thread endpoints below). Spool, SQLite and audio in `~/.parley/data`, bind-mounted read-write. |
| MLX summary server | `mlx_lm.server` on the host, launchd | Serves the summary model on port 8891 (`PARLEY_SUMMARY_PORT`). Installed in a uv venv at `~/.parley/mlx` with a pinned `mlx-lm` version. Every venv parley builds uses a uv-managed Python (`UV_MANAGED_PYTHON=1` in `scripts/dev.sh` and the installer), so `brew upgrade` removing a Homebrew Python cannot break it. |
| MLX thread server | `mlx_lm.server` on the host, launchd | Serves the thread model on port 8892 (`PARLEY_THREAD_PORT`). A separate process because one `mlx_lm.server` keeps only one model loaded; asking it for another model unloads the first. It runs one prompt at a time with a 4 GB prompt cache (`--prompt-concurrency 1 --decode-concurrency 2 --prompt-cache-bytes 4G`): batched 32k-token prefills and ten cached windows ran Metal out of memory, after which the server still answers `/v1/models` but every completion fails with "generation thread died". |
| Kokoro | parley's own native Kokoro-FastAPI on the host | Checked out at a pinned release tag in `~/.parley/kokoro`, run by its own launchd agent on port 8890 (`PARLEY_KOKORO_PORT`) on the Apple Silicon GPU by default (`PARLEY_KOKORO_DEVICE=mps`). Measured on an M1 Max with Kokoro-FastAPI v0.10.0, 12 sentences per run: with the GPU otherwise idle, `mps` took 0.35 s per sentence (median) against 0.61 s on `cpu`, but varied more (up to 1.4 s); with other GPU-heavy apps open, `mps` slowed to 1.6–2.6 s while `cpu` stayed near 0.6 s. Both start in about 7 s. `cpu` is the steady choice on a busy GPU; `cuda` and `rocm` are for Linux machines with NVIDIA or AMD GPUs. `scripts/dev.sh kokoro-bench` times the devices on the user's own machine and recommends one. Separate from any other local Kokoro (VoiceMode uses 8880). parleyd uses `/dev/captioned_speech`, which returns the mp3 and word timings together. Installed by `scripts/dev.sh kokoro-install` until M6. |
| Qwen3-TTS | `parley.qwen_server` on the host, in Kokoro's place | The other model the voice slot can hold (`parley voice`, see "The voice slot"). It runs from its own uv venv at `~/.parley/qwen` (pinned `mlx-audio` and `mlx`) and answers the part of Kokoro-FastAPI's API that parleyd uses, on the same port and under the same launchd agent. |
| forwarder | `socat` sidecar in Compose, one process per port | The only bridge between parleyd's internal network and the host, in both directions: inbound, it publishes `127.0.0.1:${PARLEY_PORT}` to parleyd (an internal network can't publish ports itself); outbound, it passes only the two MLX ports and the voice port (`PARLEY_KOKORO_PORT`) to `host.docker.internal`. parleyd sits on the internal network only. |

**Why two host scripts remain**

- **Hook (`parley-hook`)**: Claude Code runs hooks on the host, so the hook is a few lines of shell that `curl -m 0.5` POSTs the hook JSON to `localhost:<port>/enqueue` and exits. If the stack is down, the POST fails silently.
- **Player (`parley-player`)**: containers on macOS (Docker Desktop or Colima) can't reach the Mac's speakers, so a small launchd-run loop (`parley player`, `src/parley/player.py`; `host/parley-player` starts it) long-polls `GET /next`, plays the clip through one long-lived `mpv` (`--idle`, IPC socket at `~/.parley/mpv.sock`, `PARLEY_MPV_SOCKET` overrides) by loading parleyd's audio URL, waits for mpv's `end-file` event, and reports back with `POST /played/{id}`. With no clip, or if `mpv` fails, it speaks the sentence with `say`; if mpv dies, the player starts a new one. It is Python rather than shell because the replay TUI needs mpv's JSON IPC (pause, seek, speed, position), which is fragile from bash. One player loop means one voice. See "Player protocol" below.

**Why MLX and Kokoro sit outside Docker:** Docker on macOS has no GPU access, so both would fall back to the CPU in a container. Running them natively keeps the gap between a session finishing and hearing it short. The boundary stays clean: `parleyd` only knows `PARLEY_SUMMARY_URL`, `PARLEY_THREAD_URL` and `PARLEY_TTS_URL`, and talks to the model servers through the OpenAI-style `/v1/chat/completions` API, so another runtime can be added later without touching the rest of parleyd (see Roadmap).

**Why MLX:** it is Apple's own open-source library, installed from PyPI, usually the fastest runtime on Apple Silicon, and it has no separate vendor app, auto-updater or model registry. Models come from Hugging Face (`mlx-community` builds of Qwen3.5) and live under `~/.parley/models`. Known limits, from the `mlx-lm` source and docs: one model per server process; thinking is switched per request with `chat_template_kwargs: {"enable_thinking": ...}` (in the source, not the docs, so `mlx-lm` is pinned); `mlx_lm.server` is "not recommended for production" because its security checks are basic, so it listens only on `127.0.0.1`. Voice input stays out of this project: Handy with Parakeet already handles dictation into Claude Code.

**Shipping it:** one command, `scripts/install-host.sh` (safe to re-run; `--uninstall` reverses it). In order, it:
1. checks the Homebrew requirements and that Docker answers (Docker Desktop or Colima; with Colima it reminds you to `brew services start colima` so Docker is up at login), and refuses to run while a development parley (`scripts/dev.sh run`) holds the port;
2. with `PARLEY_CA_CERT` set (a TLS-inspecting proxy), writes `~/.parley/certs/` and makes every later download trust that CA (see "Behind a TLS-inspecting proxy" below); with `PARLEY_BASTION` set, model downloads go through an SSH tunnel instead (see "Through an SSH bastion");
3. installs parley's own Kokoro (`~/.parley/kokoro`) and the MLX runtime (`~/.parley/mlx`), if missing;
4. proposes the summary and thread models for this Mac's memory (asks to confirm; `--yes` accepts), keeps a choice you already made, and downloads them with `parley models use`;
5. installs the `parley` command with `uv tool install --editable` (`~/.local/bin/parley`);
6. copies `parley-hook`, `parley-player`, `parley-service` and `parley-ca` to `~/.parley/bin` and records `PARLEY_REPO` (the checkout, for Compose) in `~/.parley/env`;
7. points the Claude Code hooks at `~/.parley/bin/parley-hook` (other hooks kept, backup made);
8. renders the launchd agents into `~/.parley/launchd/` (including `com.parley.mlx-thread` unless the thread model is `off`) and symlinks them into `~/Library/LaunchAgents/`, and writes `~/.parley/compose.override.yaml` from `~/.parley/roots` (empty until you grant a folder);
9. pulls and builds the container images, so an untrusted-certificate error is reported with its fix;
10. runs `parley start`.

**Behind a TLS-inspecting proxy:** a proxy that re-signs HTTPS with its own CA breaks every download unless each tool trusts that CA. `PARLEY_CA_CERT` names a PEM file holding it, or `keychain` for the certificates in the macOS System and login keychains (where device management usually installs them); the installer keeps it in `~/.parley/env`. `host/parley-ca` (sourced by the installer, `scripts/dev.sh` and `parley-service`) writes `~/.parley/certs/parley-ca.crt` (the CA) and `~/.parley/certs/ca-bundle.pem` (the system roots from `/etc/ssl/cert.pem` plus the CA), then exports `SSL_CERT_FILE` (uv, Python's `ssl`, httpx, `huggingface_hub`), `REQUESTS_CA_BUNDLE`, `CURL_CA_BUNDLE`, `GIT_SSL_CAINFO` and `PIP_CERT` pointing at the bundle, and `HF_HUB_DISABLE_XET=1` because Hugging Face's Xet transfer (`hf_xet`) trusts only the keychain. parley's Python reads the same files (`models.ca_env`) for `parley models use` downloads and for Compose, which passes the CA to the image build as the `PARLEY_CA_PEM` build arg: the `Dockerfile` adds it to Debian's store before `pip`, `apt` and `uv` run, and sets `SSL_CERT_FILE` so parleyd's gateway calls trust it too. A build arg, not a named build context, because Colima ships without the buildx plugin and the classic builder has no named contexts. The Docker engine pulls base images itself, so it needs the CA as well; the installer prints how for Colima and Docker Desktop when a pull fails on a certificate. Nothing else changes: with `PARLEY_CA_CERT` unset the folder is emptied and no variable is set.

**Through an SSH bastion:** some networks block Hugging Face outright, or their proxy drops Python's TLS handshake, so no CA helps. `PARLEY_BASTION` names an ssh destination (`user@host` or a `~/.ssh/config` alias); model downloads (`parley models use`, which the installer runs, and `parley bench --download`) then go through `ssh -D` to it (`src/parley/bastion.py`). The tunnel is a SOCKS proxy on `127.0.0.1`, opened once per command (ssh may ask to sign in) and closed at exit through its control socket; the Hugging Face client gets `socks5h://` in `HTTPS_PROXY` (names resolve on the bastion), `HF_HUB_DISABLE_XET=1` because `hf_xet` would bypass the proxy, and `socksio` is added to the MLX environment when missing. The bastion needs only SSH with TCP forwarding; TLS still runs end to end from the Mac. While it is open, the SOCKS port is open to any process on this Mac (ssh offers no authentication on it), and a parley killed by a signal leaves `ssh` running until the bastion drops it; both last only as long as a download. It is install-time only: the model servers run with `HF_HUB_OFFLINE=1` and nothing at runtime uses it. `scripts/dev.sh mlx-install` without `--runtime-only` downloads directly; use `parley models use` instead behind a bastion. The bastion covers model downloads only. The other install-time downloads need direct access to GitHub (or access through the CA above): uv fetches its managed Python from GitHub (python-build-standalone), and `kokoro-install` clones Kokoro-FastAPI from GitHub.

**Login:** up to five agents, all `RunAtLoad`. `com.parley.kokoro`, `com.parley.mlx-summary`, `com.parley.mlx-thread` (only when the thread model has its own server) and `com.parley.player` are `KeepAlive` services started through `parley-service` (the same script `scripts/dev.sh run` uses). `com.parley.daemon` runs once: it waits up to 5 minutes for Docker, then `docker compose up -d`. It exists because Compose's `restart: unless-stopped` does not restart containers that `parley stop` stopped, even after a reboot. The agents get `PATH` with Homebrew (`/opt/homebrew/bin`) so the player finds `mpv`, `jq` and `curl`.

**Inside Compose:** parleyd is on an `internal: true` network. The forwarder (`alpine/socat`) sits on that network and a normal one: it publishes `127.0.0.1:${PARLEY_PORT}` to parleyd, and listens on the Kokoro, summary and thread ports to pass them to `host.docker.internal`. parleyd's `PARLEY_TTS_URL`, `PARLEY_SUMMARY_URL` and `PARLEY_THREAD_URL` point at `http://forwarder:<port>`. Verified with Colima: from parleyd, the internet and `host.docker.internal` are unreachable; only the forwarder's ports answer. With `PARLEY_GATEWAY_URL` set, the override also adds `gateway-relay` (see "AI gateway for threads"), parleyd's only route to the gateway. `~/.parley/data` (read-write), `~/.claude/projects` (read-only) and each folder granted in `~/.parley/roots` (read-only, through the generated `~/.parley/compose.override.yaml`, which `parley start` passes to Compose with a second `-f`) are mounted at the same absolute paths. The image is `python:3.12.13-slim` with dependencies from `uv.lock`; the forwarder is pinned to `alpine/socat:1.8.1.1`.

**Where parley writes on the host:** everything parley creates lives under `PARLEY_HOME` (default `~/.parley`):

```
~/.parley/
  data/        spool (tmp/ queue/ bad/), history.db, audio/   bind-mounted into parleyd read-write
  bin/         parley-hook, parley-player
  env          chosen models, ports and other PARLEY_* settings; read by launchd wrappers and compose
  roots        folders threads may read, one per line; grows only by permission requests or `parley roots`
  compose.override.yaml  read-only mounts for the granted folders; generated, never edited
  settings.json  TUI settings: speeds, voices, thinking display, tool-step cap
  thread.md    your own rules for every thread (optional)
  models/      Hugging Face model downloads (HF_HOME)
  mlx/         uv venv with pinned mlx-lm
  kokoro/      parley's own Kokoro-FastAPI checkout and venv
  qwen/        uv venv with pinned mlx-audio, once a Qwen voice was picked
  logs/        parleyd.log, player, voice, the MLX servers; parleyd trims each to its last ~1 MB, hourly
  launchd/     the real plist files
```

Only two writes fall outside it, because other tools fix the location: the hook entries in `~/.claude/settings.json` (nothing else in that file is touched), and symlinks in `~/Library/LaunchAgents/` pointing at `~/.parley/launchd/`.

## Components

| Component | Runs as | Reads | Produces |
| --- | --- | --- | --- |
| `parley-hook` | Short-lived host process per hook event | Hook JSON on stdin | One POST to `/enqueue` |
| Spool | `~/.parley/data/spool` | — | Ordered job queue |
| `parleyd` | Docker container (always on) | Oldest job file | Summary, audio, history record |
| Summarizer | MLX summary server | Stripped text + repo name | One spoken sentence |
| Voice slot | Native Kokoro-FastAPI or `parley.qwen_server`, one at a time | Sentence | Audio + word timings |
| `parley-player` | launchd agent on the host | `GET /next` | Plays audio via `mpv` |
| `parley` CLI / TUI | Run on demand on the host | parleyd API, `launchctl`, `docker compose` | Start/stop, status, mute, replay, threads |

**parley-hook** (Bash + `jq` + `curl`)

- Registered for `Stop` (turn finished) and `Notification` (needs approval or input). Not for `SubagentStop`, so subagents stay silent.
- `Notification` is registered only for permission and input prompts, not the idle "waiting for your input" reminder (the Stop line already covered that turn). This uses a hook matcher on the notification type; the values (`permission_prompt|elicitation_dialog`) are still unconfirmed (see Open questions).
- Inside tmux (`$TMUX_PANE` set), adds `tmux` to the job: session, window name and index, pane, socket (see "Callback on select and on new lines"). If tmux doesn't answer, the job goes without it.
- Reads `session_id`, `cwd`, `transcript_path`, `stop_hook_active`, `last_assistant_message` (Stop) or `message` (Notification).
- Computes `repo` itself, since parleyd can't run git on host paths it hasn't mounted. It names the folder the session started in, `$CLAUDE_PROJECT_DIR` (set by Claude Code for hooks), falling back to the payload's `cwd`; the payload's `cwd` follows every `cd` Claude runs, so it would name whichever sub-repo the last command was in. The name is that of the `origin` remote with `.git` dropped (`git@github.com:me/api.git` and `https://github.com/me/api` both give `api`). With no `origin`, the basename of the git root (`git -C "$dir" rev-parse --show-toplevel`); outside git, the basename of the folder. Folder names often carry local prefixes, so the remote name wins. A session started in a folder that holds several repos (but is not one itself) is named after that folder; parley does not guess which sub-repo a turn touched. The job still carries the real `cwd`, which threads use to find the repo and its `CLAUDE.md` files.
- Uses `last_assistant_message` from the Stop JSON (confirmed present at M0, Claude Code 2.1.332). If it is ever missing, sends an empty `text` and parleyd reads the last assistant turn from `transcript_path`.
- Exits 0 immediately if `stop_hook_active` is true. Mute is handled by parleyd, not the hook.
- Never calls a model or Kokoro itself.
- The player keeps the hooks installed. Other tools rewrite `~/.claude/settings.json` and can drop them, so `parley player` checks at startup and every 60 s (between lines) and adds back a missing `Stop` or `Notification` hook, pointing at `~/.parley/bin/parley-hook`, with a backup in `settings.json.bak-parley` and a line in `player.log`. A `parley-hook` command counts as present while its script exists, so checkout hooks stay; one whose absolute path is gone (a deleted checkout or worktree) is replaced. It does nothing when parley-hook isn't installed or the file doesn't parse; `PARLEY_ENSURE_HOOKS=off` turns it off. parleyd can't do this: its container doesn't mount the file.

**Job file** (written by parleyd on `/enqueue`, atomically: `tmp/` then `mv` into `queue/`)

```json
{"ts": 1764287000123, "session": "abc123", "repo": "api", "kind": "stop", "cwd": "/path/to/api", "transcript_path": "/path/to/transcript.jsonl", "text": "<raw last message>", "tmux": {"session": "work", "window": "api", "window_index": "2", "pane": "%7", "socket": "/path/to/socket"}}
```

`repo` comes from the hook (above). `kind` = `stop` or `notify`. File name = `<epoch_ms>-<session_id>.json`, with `session_id` cut to 64 characters and anything outside `[A-Za-z0-9_-]` replaced by `_`. A second job from the same session in the same millisecond gets a `~0001` suffix (then `~0002`, …), which sorts after the first.

**parleyd** (Python, single process)

- Watches `queue/` and always takes the lexically oldest file.
- Applies the queue rules, then: strip → summarize → synthesize → hand to the player → record history → delete the job.

**Stripper** (pure function, no model)

- Remove fenced code blocks, inline code, diff hunks, URLs and anything path-shaped (`/`, `~/`, `.py`, `.yaml`…).
- Collapse markdown: drop heading markers, bullets, tables; keep the first ~600 characters of what remains.
- This alone is the fallback voice line, and it also keeps the model prompt tiny.

**Summarizer** (MLX, via `llm.py`)

- `POST /v1/chat/completions` to the summary server with `model: "default_model"` (whatever the server loaded, so the client never makes it load another), `stream: false`, `max_tokens: 60`, `temperature: 0`, and `chat_template_kwargs: {"enable_thinking": false}` so it answers straight away. The server keeps its model loaded for its whole life, so it stays warm between turns.
- The model sees only the stripped message (no code, paths or URLs, at most ~600 characters). The system prompt (`summarize.SYSTEM`) asks for one sentence under 20 words starting with `<repo>:`; past tense with no subject for finished work ("Renamed the billing page…"); "Asks whether…" or "Needs approval to…" for questions; never "I" or "you"; only what the message says; no code, file names, paths, URLs, markdown or quotes.
- Guardrails (`summarize.clean`): the repo prefix is normalized; an answer with a path, backtick or URL, a newline, or more than 25 words is stripped again; if it still fails, the plain-trim line is used. Thinking tags, if any, are removed by the client.
- `notify` jobs and roll-ups skip the model: speak `<repo> needs you: <first clause of message>` and the roll-up line.
- Hard timeout (default 4 s, `PARLEY_SUMMARY_TIMEOUT`); on timeout use the stripper output. A server that refuses or errors is skipped for 15 s (one log line), a slow one is tried again on the next line.
- The summary runs in the same prepared step as synthesis (summary, then clip), so the line after the one playing is summarized and voiced before it is needed. If the model or Kokoro was unavailable when a line was prepared and is reachable when the line is taken, only the failed step is redone. The log shows how each line was made: `model+kokoro`, `model+qwen-0.6b`, `trim+say`, and so on.
- Measured on an M1 Max with `Qwen3.5-4B-MLX-4bit` and mlx-lm 0.32.2: 0.32 s median, 0.57 s worst per line over the 14 sample messages, every line usable, at most 14 words.

**Kokoro TTS**

- `POST /dev/captioned_speech` with the sentence, `PARLEY_VOICE`, `PARLEY_VOICE_SPEED` and `response_format: mp3`; the reply carries the base64 mp3 and word timestamps (used by the replay TUI). If timestamps are missing, they are estimated from each word's share of the characters.
- parleyd synthesizes a line when it reaches the front of the queue, and starts the line after it while the current one plays, so lines follow each other without a gap.
- Clips live in `~/.parley/data/audio/<id>.mp3` with `<id>.json` (sentence and timings). A clip is kept only when it played (`ok`); clips for lines that expire, fail or fall back to `say` are deleted at once. Played clips are pruned with history (`PARLEY_HISTORY_DAYS`).
- Fallback: when the voice server is unreachable, slow (15 s for a line, longer for long text) or returns junk, the item goes out with no `audio_url` and the player uses macOS `say` (the system voice). parleyd then skips it for 15 s before trying again, so a stopped server costs one failed call, not one per line. `GET /health` reports `"tts": "up" | "down"` by asking the server's own `/health` at that moment (0.5 s timeout), plus the picked `voice_model`; an answer ends the 15 s early.

**The voice slot.** One voice model speaks at a time: `kokoro` (the default), `qwen-0.6b` or `qwen-1.7b` (Qwen3-TTS CustomVoice, 8-bit, `mlx-community` builds at pinned revisions). Two TTS servers never run side by side.

- **The pick** is one file, `~/.parley/data/voice-model`, because every side can read it there: `parley-service` and the CLI and TUI on the host, parleyd in its container. Missing or unknown means Kokoro. It survives restarts and logins.
- **Switching** is `parley voice qwen-0.6b`, or the settings panel's `voice model` row, which runs the same command when the panel closes. It installs the model first if needed (the old voice keeps speaking meanwhile), stops the running server, waits until it is gone, writes the pick and starts the new server on the same port. If that doesn't answer within 90 s, the old one is put back. In between, lines are spoken with `say`, as when Kokoro is down; there is no second server waiting. parleyd, the forwarder and the player keep running. A second `parley voice MODEL` is refused while one runs, and quitting the TUI doesn't stop a switch it started. From a second `PARLEY_HOME` (a trial copy), `parley voice` only keeps the pick: it never restarts the installed parley's agent.
- **One agent.** `com.parley.kokoro` runs `parley-service voice`, which starts whatever is picked. It keeps the label it had when it only ran Kokoro, so updating parley, or going back to an older one, replaces that agent and can't leave two. The piece is called `voice` in `parley start|stop|restart|status`; `kokoro` still works as its old name.
- **The Qwen server** (`qwen_server.py`) uses only the standard library around `mlx-audio`. The model lives on one thread and takes one chunk at a time. Text is split into chunks of up to 300 characters at sentence ends, and a reading asks for its next chunk only when it has the last, so a live line waits for at most one chunk of a long reading; a reading whose caller left stops at the next chunk. It understands parley's `[pause:…s]` lead-in. `ffmpeg` makes the mp3 (128 kbps, as Kokoro-FastAPI's) and applies the voice speed, since Qwen has none. It speaks English.
- **Word timings** come from a second small model, `Qwen3-ForcedAligner-0.6B`, loaded with Qwen. If it fails on a clip, parleyd estimates the timings as it does for Kokoro.
- **Voices.** Each model keeps its own picked voice, since their names differ: Kokoro's as below, Qwen's in `data/voice-qwen` and the settings' `voice_qwen`, `aiden` by default. Cached section, reply and announcement clips carry the model and voice in their key, so a switch never replays the other model's clip. History records which model spoke each line.
- **Speed**, measured outside parley with the same models on an M1 Max: a line with its word timings took 2.4 to 2.7 s (median) with `qwen-0.6b` and 2.6 to 3.0 s with `qwen-1.7b`, against about 0.5 s with Kokoro; a 440-character message took about 11 s against 1.5 s. Long readings therefore get more time (one second per 20 characters, at least 15 s).
- **Not streamed.** parleyd waits for the whole clip, because clips are files with word timings. Qwen can start speaking in under 0.2 s when streamed; that would need the player to take audio before its timings exist.
- **Testing it:** `scripts/voice-switch-test.sh` switches both ways on the real Mac and checks one server is left, each model speaks, and `say` takes over when the server is stopped.

**Picking a voice.** The settings panel (`,`) has a `voice` row; `Enter` on it opens one popup, a tree: languages and genders as Kokoro names them (`af_heart` is American English, female, "heart") are folders, voices are the leaves (`j`/`k` move, `l` expands, `h` collapses, `Enter` picks, `Esc` closes; the current voice's folder starts open). Each voice shows Kokoro's own rating (its `overall_grade`, target quality and training time; "unrated" for a voice it doesn't rate). `Space` samples the voice under the cursor: it speaks the quote on screen in that voice and picks nothing; `Space` again pauses and resumes it, and moving to another voice and pressing `Space` starts that voice's sample. Closing the popup stops the sample. A quote from *The Hobbit*, *The Lord of the Rings* or *Dune* (`voices.QUOTES`, including Gollum's riddle-game lines and the litany against fear) sits on top: `<` and `>` step through them, `p` pins the one showing so the popup always opens on it, and the `voice quote` row lists them all. The popup opens on a random quote unless one is pinned. parleyd lists what Kokoro has (`GET /voice`, from Kokoro's `/v1/audio/voices`, so there is no list to maintain) and `PUT /voice` sets it for every clip made from then on: live lines, full-message reads, threads. It refuses a voice the running model doesn't list (409). With a Qwen model the same popup lists its speakers with the language each was recorded in. `GET /voice` also returns each voice's ratings (`info`); `POST /sample` speaks a line in a named voice ahead of live lines, holds the queue and changes nothing else. A pick applies at once, with no restart of parleyd, the player or the TUI. It is kept in `~/.parley/settings.json` (`voice`, empty for the default; `voice_quote`) and in `~/.parley/data/voice` (removed when the default is picked), and beats `PARLEY_VOICE`; the TUI re-applies the saved voice to parleyd when it starts. Clips already played keep their voice; a section, reply or announcement clip made with a non-default voice carries the voice in its cache key, so a new voice never replays an old clip.

**Player protocol**

| Endpoint | Caller | Behaviour |
| --- | --- | --- |
| `GET /next?wait=25` | player | Long-polls up to `wait` seconds (max 60); `204` when idle. Returns `{"id", "repo", "kind", "text", "audio_url"}`; `audio_url` is empty when TTS is down, and the player speaks `text` with `say`. Returns nothing while held or muted. |
| `GET /audio/{id}` | player | The clip for a pending item. |
| `POST /played/{id}` | player | Reports `{"status": "ok" \| "say" \| "failed"}`. parleyd writes history only for `ok` or `say`. Every status deletes the job; `failed` drops it without history, so a line that can't be played is never retried. |
| `POST /mute`, `POST /unmute` | CLI | While muted, the hook still enqueues and parleyd drops jobs as they reach the front. State survives restarts (`~/.parley/data/muted`). |
| `POST /flush` | CLI | Deletes every waiting job and its prepared clip; returns `{"flushed": n}`. |
| `POST /hold`, `POST /release` | TUI | Pause and resume the live queue during replays and threads. A hold lapses after 30 s unless renewed. |
| `POST /replay/{id}?full=` | TUI | Queues a history clip (or its full-message clip) for the player to load next, ahead of live lines; also holds. |

**`parley` CLI**

| Command | What it does |
| --- | --- |
| `parley start` | Starts every piece in order: the voice server, the MLX servers, `docker compose up -d` (parleyd and the forwarder), then the player. Waits for each health check (the voice server's `/health`, which must be the picked model's, MLX `/v1/models`, parleyd `/health`) up to a timeout, then prints the same table as `status`. Already-running pieces are left alone, so it is safe to run twice. Exits non-zero if any piece fails to come up, naming it. If Docker Desktop is not running, says so and stops there. |
| `parley stop` | Stops everything in reverse order: player, `docker compose stop`, MLX servers, the voice server. Frees the model memory (several GB). Jobs already in the spool stay there and are handled after the next start, subject to their TTL. Login autostart is unchanged, so everything comes back at the next login unless you stop it again. |
| `parley start [piece]`, `parley stop [piece]`, `parley restart [piece]` | Everything, or one piece: `voice` (Kokoro or Qwen; `kokoro` is its old name), `mlx-summary`, `mlx-thread`, `daemon` (parleyd and the forwarder), `player`. `mlx-thread` is skipped when threads are off or share the summary server. With one piece, only that piece decides the exit code. `start` skips a service already answering outside launchd (a development run) and refuses to start the daemon while `scripts/dev.sh run` holds the port. From a second `PARLEY_HOME` (a trial copy) the launchd pieces are skipped when the installed agent belongs to another parley, and `status` shows them as not installed. The `daemon` piece has no such guard: every copy shares one Compose project. |
| `parley status` | One row per piece (player, parleyd, forwarder, MLX summary, MLX thread, voice with the model in it): running or not, port, health, plus models in use, mute state and queue length. Then disk use, read straight from `~/.parley` on the host (works with parleyd down): what parley writes as it runs and could delete without breaking the install (`audio`: clips and their timings, with the oldest date and the retention; `history db`; `logs`), then one `required` line for models, the voices' and the MLX runtime. Exits non-zero if anything that should be running is not. |
| `parley mute` / `unmute` | Silences speech but keeps everything running and warm: jobs still arrive and are dropped as they reach the front (logged `dropped … muted`). The state is a file, `~/.parley/data/muted`, so it survives restarts. Use `mute` for a quiet hour, `stop` to free memory. |
| `parley say <text>` | Speaks a line through the normal queue; useful for testing. |
| `parley flush` | Deletes every waiting job and its prepared clip; the line playing finishes. |
| `parley voice [MODEL]` | Lists the voice models (picked, installed, download size), or switches to `kokoro`, `qwen-0.6b` or `qwen-1.7b`, installing it first if needed. See "The voice slot". |
| `parley models`, `parley bench` | See "Choosing models". |
| `parley roots add <folder>`, `rm <folder>`, `list` | Manages the folders threads may read (`~/.parley/roots`), with the same validation as the TUI's permission request. `add` and `rm` recreate parleyd so the read-only mounts match. |
| `parley tui` | The replay and thread UI. |

Launchd pieces (`com.parley.*`) run with `KeepAlive`, so a plain kill would just respawn them. `stop` uses `launchctl bootout gui/$UID/<label>`, which stops and unloads the agent for this login session only; the plist stays in `~/Library/LaunchAgents`, so it loads again at the next login. `start` uses `launchctl bootstrap` (if unloaded) then `launchctl kickstart`. On a 16 GB Mac there is no thread server, so it is skipped.

## Multi-session queueing

One daemon is the only thing allowed to make sound, so sessions queue by construction; the rules below decide what gets said and in what order.

1. **Order:** oldest job first. File names start with epoch milliseconds, so a sorted directory listing *is* the queue. (Jobs from different sessions in the same millisecond sort by session name; that is the only tie-break.)
2. **Staleness:** drop any `stop` job older than `PARLEY_TTL` (default 90 s) before anything else is decided. `notify` jobs get a longer TTL (default 10 min), since "needs approval" stays true until you act. Time spent held doesn't count: while the TUI holds the queue (a replay, or a thread open), lines can't be spoken, so a job's age runs from when it arrived or when the last hold ended, whichever is later. A line that waited out a thread gets a full TTL once the thread lets go.
3. **Coalescing:** if a session has several jobs waiting, speak only its newest `stop` job and delete the older ones. A session's `stop` also deletes its own `notify` jobs that arrived before it (the question was answered); a `notify` that arrived after the `stop` stays. Of a session's remaining `notify` jobs, only the newest is kept.
4. **Priority:** `notify` jumps ahead of `stop` jobs (oldest `notify` first), because a blocked session is costing you time; a finished one isn't. This holds even when the backlog is over the cap.
5. **Backlog cap:** if more than `PARLEY_MAX_BACKLOG` (default 4) `stop` jobs are waiting after coalescing and no `notify` is, speak one roll-up line covering all of them instead: "6 sessions finished: api, web, dotfiles, infra, notes and 1 more." Repo names are de-duplicated in arrival order, at most five shown. The roll-up is one item (`kind: "rollup"`, id `rollup-<first job id>`); playing it completes every job it covers. Exactly at the cap, lines are spoken one by one.

All five rules live in one pure function, `plan()` in `queue.py`, so each is unit-tested on in-memory jobs. Every drop is logged with its reason (`stale`, `superseded`, `answered`), and a dropped job's prefetched clip is deleted.
6. **Prefix:** every line starts with the repo name so you know which terminal to look at.
7. **Single instance:** parleyd takes an exclusive lock on `~/.parley/data` at startup and exits if it can't; Compose restarts it if it dies.

The queue is a folder of files, not Redis: plenty for one machine and it survives restarts. Swap in Redis only if several machines ever feed one speaker.

## Replay TUI with synced transcript

`parley tui` lists every message that was played, and the line that is playing now: parleyd records a live line in history when it hands it to the player (so the TUI shows it within its 3 s refresh while it is spoken), settles the voice on `POST /played`, and removes the row if playback fails. Pick one to replay it, scrub back and forth while it plays, and click any word in its transcript to jump the audio there.

**What parleyd keeps**

- After the player reports a line played (`POST /played/{id}` with `ok` or `say`; `failed` lines aren't kept), parleyd saves a history record in SQLite (`~/.parley/data/history.db`, `history.py`): id, time, repo, session, kind (`stop`, `notify`, `rollup`), how it was written (`model`/`trim`), the voice (the model that spoke, or `say`), the spoken sentence, the original message text (capped at 20,000 characters; for a roll-up, its jobs' texts), the clip file, word timings, and the job's `cwd` and `transcript_path` (added in M8, so threads can find the repo and the session; older records have neither). A line spoken with `say` has no clip yet; one is made the first time it is replayed and saved with the record. Replays are never recorded again.
- Word timings come from Kokoro. If they're missing, estimate each word's start from its share of the characters.
- Retention: `PARLEY_HISTORY_DAYS` (default 7): records, clips and full-message clips are pruned together at start-up and then at most hourly.

**History endpoints**

| Endpoint | Returns |
| --- | --- |
| `GET /history?repo=&q=&cwd=&under=&limit=&through=` | Played lines, newest first (`q` searches the spoken line and the original message; `cwd` keeps one folder's lines; `under` keeps a folder's and those below it; `through` goes back past `limit` as far as that line, if it passes the filters; `limit` is at most 10,000) |
| `POST /history/clear` | Deletes the lines in `{"ids": [...]}` with all their clips; returns `{"cleared": n}`. The line being spoken is skipped, and threads are kept |
| `GET /history/{id}` | One record, with the original message and timings |
| `GET /history/{id}/audio` | The clip that was played (made on demand for a `say` line; 503 if Kokoro is down) |
| `GET /history/{id}/timings` | The spoken sentence and its word list with start and end times |
| `POST /history/{id}/full` | Synthesizes the full stripped message (up to 4,000 characters, not just the one-liner) with timings, cached as `<id>.full.mp3`; returns text, timings and `audio_url` |
| `GET /history/{id}/full/audio` | That clip |

**The TUI** (`parley tui`, `tui.py`, Textual; runs on the host because it talks to the player's mpv)

- **Left pane:** played messages, newest first: time, repo, one-line summary. The list refreshes every 3 s, so new lines appear as they play.
- **Right pane (the parley pane):** the spoken line (`said`) above the full message, split into sections by the same rule as a thread reply and marked with the same gutter (see "Deep-dive threads"). The current word is highlighted as it plays and the pane follows it; click a word to seek there. History and threads share this widget.
- **Bottom bar:** play/pause, position, speed.
- **Keys:** `Tab` moves focus between the list and the parley pane. List: `j`/`k` move, `gg`/`G` top and bottom, `Enter` replay the spoken line, `a` read the full message, `r` cycle the repo filter, `b` show only the highlighted line's folder (again for all), `/` search, `C` clear the list (asks first; deletes every line that passes the current filters, with its clips, and keeps threads), `t` thread, `T` all threads, `q` quit. Pane: `j`/`k` or `↓`/`↑` section, `g`/`G` first and last section, `h`/`←` fold to summary, `l`/`→` unfold, `s` speak a section's summary, `S` summarize every section now, `Enter` read the section, `a` read all, `f` follow, `zz` centre. Anywhere: `Space` pause, `<`/`>` seek 5 s, `[`/`]` speed (0.75× to 2×, remembered), `,` settings, `Esc` stop, `Z` maximize the focused pane (list or parley pane) within the screen and again to restore (`Tab` swaps which pane is maximized).

**Playback:** the player loop owns the single `mpv` instance and is the only thing that calls `loadfile`. To replay, the TUI calls `POST /hold` (the live queue pauses once the current line ends), then `POST /replay/{id}` (`?full=true` for the full message); `/next` hands the player a `kind: "replay"` item ahead of everything, and the player loads it. The TUI sends seek, pause and speed straight to the IPC socket and follows mpv's `time-pos` to highlight the current word. When the clip ends, or on `Esc`, the TUI calls `POST /release` and live lines resume. A hold lapses after 30 s unless the TUI renews it (every 10 s), so a crashed TUI can't silence parley. Live lines and replays never overlap.

## Callback on select and on new lines

A shell function of yours is named in the settings panel (`,`, `Callback` → `function`), or by `PARLEY_CALLBACK`; the panel's wins, and an empty one falls back to the variable. `parley tui` runs it when you select a line in the history list: `Enter` on it (which also replays it; clicking a line does the same), or `Tab` from the list into its pane. Moving with `j`/`k`, `Tab` back to the list, and the thread screens run nothing. Unset, nothing runs.

**On new lines (opt-in).** The settings panel's `run on new lines` (off by default) also runs it for every live line, with `event` `new`. The player does this, so it works with the TUI closed and runs once per line: as it takes the line, before speaking it, without delaying speech. It reads `/history/{id}` for the folder and tmux values. Replays and thread clips don't run it, and neither do muted or expired lines, which never reach the player. A name set in the panel applies to the next line; the player reads `PARLEY_CALLBACK` only when it starts, so `parley restart player` after changing that. A failure is logged to `player.log`.

**Restarts.** The player writes `~/.parley/player.json` (its pid and the `PARLEY_CALLBACK` it started with) once it is up. When you save a changed callback setting, the TUI says it applies from the next line, unless the running player can't run it: it started before callbacks existed, or before `PARLEY_CALLBACK` changed. Then the TUI says so and offers to run `parley restart player` (only when the launchd agent is installed, belongs to this `PARLEY_HOME`, and the running player is its own; with `scripts/dev.sh run`, restart that yourself). A reading in the TUI is stopped first.

- **How it runs** (`callback.py`): `$SHELL -i -c 'set +m; <function> "$1"'`, so a function from `~/.zshrc` or `~/.bashrc` is found. `PARLEY_CALLBACK_SHELL` names another shell; bash and zsh are supported. It runs in the TUI process (or, for new lines, the player) on the host, never in parleyd, and blocks neither: after 10 s, or when the TUI quits or the player stops, it is killed along with the commands it is running (`set +m` keeps them in the shell's process group). The JSON is an argument and stdin, never part of the command line. Output goes to `~/.parley/logs/callback.log`; a failure also shows a notice.
- **The JSON:**

```json
{"event": "enter", "id": "1764287000123-abc123", "repo": "api", "dir": "/path/to/api", "kind": "stop",
 "text": "api: tests pass.", "claude_session": "abc123",
 "tmux": {"session": "work", "window": "api", "window_index": "2", "pane": "%7", "socket": "/private/tmp/tmux-501/default"}}
```

- `event` is `enter`, `tab` or `new`. `dir` is the session's `cwd`, empty for a roll-up. `tmux` is `null` outside tmux, for roll-ups and for lines recorded before M10.
- **tmux values** are read by `parley-hook` when the line is made (`tmux display-message` on the session's `$TMUX_PANE`), then travel with the job into history. A window renamed or moved since keeps its old name there; `pane` still finds it.

## Steering the TUI from outside (`parley goto`)

The reverse of the callback: a script moves an open `parley tui` to a session's line.

```
parley goto [--pane ID] [--dir FOLDER] [--group]
```

At least one of `--pane` and `--dir` is required. The command writes `~/.parley/goto.json` atomically (`goto.py`) and exits; it calls nothing else:

```json
{"pane": "%7", "dir": "/path/to/api", "socket": "/private/tmp/tmux-501/default", "group": false}
```

`dir` is made absolute. `socket` is the first comma field of the caller's `$TMUX`, set only with `--pane`. A value not given is empty.

- **Watching:** the TUI checks the file's modification time every 0.25 s and ignores a request written before it started. Every open TUI follows it. If parleyd doesn't answer, the request is kept and tried again with the 3 s history refresh.
- **Matching:** all of history (up to 10,000 lines), ignoring the repo filter and search. The first of these wins, newest line first: pane and folder; folder (the line's `cwd` is it or below it); pane. The folder beats the pane because tmux reuses pane ids after a server restart. A pane never matches a line from a different tmux socket. The list shows the newest 200 lines and reaches further back when the found line is older, until the repo filter or search changes.
- **`--group`:** also narrows the list, clearing the repo filter and search so all of the group's lines show. With `--dir`, the group is that folder and everything below it, since one session moves between its root and subfolders; it is filtered by the spelling history has (the found line's `cwd`, or the parent of it that is the same folder as `--dir`). Without `--dir`, or when the line was found by its pane alone outside `--dir`, the group is the line's exact folder, as with `b`. The header names the grouped folder, and `b` clears the group. A found line with no folder is selected as without `--group`, with a notice.
- **Selecting:** without `--group`, the repo filter, search and folder group are cleared only if they hide the line. Selecting plays nothing and runs no callback (as with `j`/`k`, a replay of the previous line stops). With no match, the TUI shows a notice and stays put. On a thread screen or a panel, the request waits until the history screen is back.
- **Pane options:** when the TUI runs in tmux (`$TMUX_PANE`), each new selection sets `@parley_dir` (the line's `cwd`) and `@parley_pane` (the line's tmux pane) on the TUI's own pane with `tmux set-option -p`; an empty value is unset, and quitting unsets both.

## Deep-dive threads (fully local)

From any played message, press `t` in the TUI to open a side thread with a local model. It sees that message, the session's recent transcript and the repo (read-only); nothing in it goes back into Claude Code or off the machine. Every reply is heard the way live lines are: a one-line spoken summary first, then as much detail as you ask for.

```mermaid
flowchart TD
    subgraph MAC["Your Mac: no route to the internet"]
        T["Replay TUI: press t on a message<br/>type or dictate with Handy, replies spoken"]
        E["Thread engine (in parleyd)<br/>builds the context, runs the tool loop,<br/>saves every turn to local SQLite"]
        SD["Context layers<br/>parley prompt, thread.md rules, CLAUDE.md files,<br/>full message, transcript, git log and diff"]
        M["MLX thread server: Qwen3.5-9B, thinking on<br/>native on the GPU, bound to 127.0.0.1"]
        S["MLX summary server (4B)<br/>spoken summaries of replies and sections"]
        TL["Read-only tools<br/>read and grep repo files, git status/log/diff,<br/>search the session transcript"]
        T --> E
        SD --> E
        E <--> M
        E --> S
        M <-- tool calls --> TL
    end
```

**Starting and resuming a thread**

- `t` on a history entry opens a new thread about that message. If the line already has threads (marked `◆n` in the list), `t` offers a new one or any existing one (`j`/`k` or `↓`/`↑` to move, `Enter` to pick; the repo picker for a new blank thread works the same).
- `T` lists every thread, newest first, with a repo filter and search; `Enter` resumes one, `n` starts a blank thread for a repo (seeded with git only: no message, no transcript).
- Every turn, thinking, tool call and tool result is saved to SQLite as it happens, so a thread can be resumed with its whole scrollback. Threads are kept `PARLEY_THREAD_DAYS` (default 30), longer than history; a thread stores its own copy of the seed, so it outlives its history line.
- A resumed thread keeps the context snapshot it started with, so its answers stay consistent. The header says when git or the transcript has moved on since; `R` re-seeds, adding a fresh snapshot as a new turn.

**Context: the same layers, in the same order, every time**

The model's context is built from fixed layers and stored with the thread. `c` opens a panel that lists each layer, its source and its size, and shows the exact text sent.

1. The built-in parley thread prompt: read-only role, tool rules, cite `file:line`, write sections under headings.
2. `~/.parley/thread.md`: your own rules for every thread (optional). The TUI reads it on the host and sends it when a thread starts or is re-seeded, since parleyd only sees `~/.parley/data`.
3. Global `~/.claude/CLAUDE.md`: **not loaded**. It sits in `~/.claude`, which is never mounted, and it is written for Claude Code rather than a small local model. An opt-in that mounts just that file read-only may come later.
4. Project memory, as Claude Code loads it: `CLAUDE.md` and `CLAUDE.local.md` from the repo root down to the session's `cwd`. A nested `CLAUDE.md` below `cwd` is added the first time a tool reads in its folder. `@imports` resolve only inside granted folders.
5. `<repo>/.parley/thread.md`: rules for one repo (optional; can be checked in).
6. The seed: the spoken line, the full original message, the last turns of that session's transcript (via the history record's `transcript_path`), and `git log -5` plus `git diff` of the repo. Capped at half the context window.

Not carried over from the session: skills, hooks, MCP servers, plugins and auto-memory.

**Context window, detected not configured**

At thread start parleyd asks the backend for its window, in order: the endpoint's model info (`max_input_tokens`, as AI gateways report it), then fields in `/v1/models` such as `context_length` or `max_model_len`. `mlx_lm.server` reports neither, and parleyd can't see `~/.parley/models` or the Mac's memory from its container, so for a local model the TUI sends a hint: `max_position_embeddings` from the model's `config.json` (`models.thread_window`), capped by memory (16k below 24 GB, 32k from 24 GB). The seed cap, the per-result tool cut and the point where old turns drop all scale from that number; the thread header shows it (`context 11.2k/32k`). Over the window, old tool results are dropped first (replaced by a note that the tool can be run again), then the oldest turns.

**Read-only tools**

| Tool | What it does |
| --- | --- |
| `read_file(path, lines?)` | Reads a file inside a granted folder |
| `grep(pattern, glob?)` | Searches the repo with ripgrep |
| `git(cmd, args)` | Allowlisted `status`, `log`, `diff`, `show`, `blame` only. `status` runs `--short --branch` by default and refuses `-v`, whose staged diff could run a textconv filter |
| `search_transcript(query)` | Finds turns in this session's saved transcript |

No write, shell or network tools. Paths are resolved and rejected if they fall outside the granted folders. Each tool result is cut to a share of the context window (4k tokens at 32k). A refused call goes back to the model as its result (`refused: …`), so it can try another way. Each turn may make at most the tool-step cap of calls (default 8, set in the settings panel); then the model must answer with what it has, and the reply says it was capped.

**Granting folders: permission requests**

Thread tools may only read folders listed in `~/.parley/roots`, one per line. The list grows only when you grant a request, or with `parley roots add|rm|list`.

- **When a request is made:** opening a thread whose session ran in a folder that isn't granted, or a tool call that reaches into one mid-turn (the tool loop waits).
- **How it is made:** loudly. A spoken line, always with the same opening ("parley is requesting permission to read the notes folder"), queued ahead of live lines like a `notify`; a red PERMISSION REQUEST box in the TUI; a "permission needed" badge in the header. Other keys do nothing until you answer.
- **Choices:** `y` grant the git repo (recommended), `p` grant its parent folder, `o` this thread only without repo tools (mid-turn: deny this one call), `n` deny and never ask for that folder. parleyd in Compose can't see a folder that isn't granted (it isn't mounted), so it asks without checking the folder exists; the TUI checks it and finds the git repo around it on the host before granting.
- **Applying a grant:** each granted folder is mounted read-only into parleyd, and Docker adds mounts only when a container is recreated. A grant rewrites `~/.parley/compose.override.yaml` and recreates parleyd (about 5 s; queued jobs survive in the spool). The mount is the hard boundary; the code check below is the second one.

**Model and memory**

- Thread model chosen per Mac (see "Choosing models"), thinking on: unlike one-line summaries, deep dives benefit from reasoning. Requests pass `tools`, `chat_template_kwargs: {"enable_thinking": true}`, a thinking budget and an explicit `max_tokens` (the server default is 512). Tool calling with Qwen3.5 on `mlx-lm` is proven end to end (see Open questions).
- Spoken summaries of a thread's replies and sections come from the model the thread runs on (thinking off, one sentence), so a thread escalated to a stronger gateway model is also summarized by it. History sections use parley's model: the summary server (the 4B model), or the gateway model picked for parley. If the thread model can't summarize, the first sentence is read instead.
- Memory budget on a 32 GB Apple Silicon Mac: the 4B summarizer (about 3 GB at 4-bit) and the 9B thread model (about 6 GB at 4-bit), plus a 32k thread window and Kokoro, come to roughly 10–14 GB. Each model has its own server, so both stay resident.

**Keeping it on the machine**

- Both MLX servers listen only on `127.0.0.1`. Models are downloaded once at install time; the servers then run with `HF_HUB_OFFLINE=1`, so they never contact Hugging Face while running. A model setting must be a Hugging Face repo id already in `~/.parley/models` or a local path; parleyd refuses anything else.
- The parleyd container sits on an internal Docker network with no internet route; the forwarder sidecar publishes the API on `127.0.0.1` and passes only the two MLX ports and the voice port (`PARLEY_KOKORO_PORT`) to the host. parleyd reaches the thread server as `http://forwarder:${PARLEY_THREAD_PORT}`.
- Granted folders and `~/.claude/projects` (transcripts) are mounted read-only, **at the same absolute paths as on the host**, so `cwd` and `transcript_path` from jobs work unchanged inside the container.
- Granted folders are validated in code, not only by the mount. parleyd checks every line of `~/.parley/roots` at startup and refuses to start if any fails; `parley roots add` and the TUI run the same check before writing. A folder is rejected if, after `realpath`, it:
  - is not strictly inside `$HOME` (so `/`, `/etc`, `/Users` and `$HOME` itself are rejected),
  - is or is inside a sensitive folder: `~/.ssh`, `~/.gnupg`, `~/.aws`, `~/.config`, `~/.parley`, `~/.claude`, `~/Library`,
  - does not exist or is not a directory.
- Every thread tool path is resolved with `realpath` (following symlinks) and rejected unless it lands inside a granted folder, so a symlink in a repo can't point a tool outside it.
- Git runs with `GIT_OPTIONAL_LOCKS=0` (no writes to the read-only mount) and a `safe.directory` entry per folder (the container uid differs from the host). The image carries `git` and `ripgrep`.
- Threads live in the same local SQLite file, never synced.

**The thread screen** (full width; `Esc` returns to history)

- **Header:** repo, the line it came from, the model the thread runs on, context used against the window, a "live held" badge while live lines wait, and a red `remote · <gateway host>` badge while the thread runs on a gateway model.
- **Top:** the heard line, the seed summary and the rule files loaded.
- **Starting block:** a thread opened from a line starts with that message: its `said` line, then the full message in sections, so you read it and reply on one screen. The sections are read (`Enter`, `a`), summarized (`s`) and dived into (`d`) like a reply's; they come from the history entry (turn 0). Once that line is cleared or pruned, the thread starts with a note of what was heard instead.
- **Turns:** each question starts below a solid full-width bar, so turns are easy to tell apart; then a thinking line that streams live (a scrolling four-line window with a timer and token count, collapsing to "thought for 9.8 s" when the answer starts); one line per tool step as it starts and finishes (result size, time); then the reply.
- **Each reply:** a `said` line (the spoken summary) above the full text, split into sections `§1`, `§2`, … at markdown headings, then at paragraphs, at most about 6 per reply.
- **Rendering:** replies (and the reply while it streams) are rendered markdown: coloured headings, bullets, numbered lists, quotes, rules, bold, italic, inline code and links (label underlined, URL dim beside it). Fenced code blocks are syntax-coloured with Pygments (`github-dark` style) in a framed box labelled with the language; a fence still open mid-stream is code to the end. Everything the model writes is escaped, so stray `[`, `[/]` or a trailing `\` can't break the screen's markup.
- **Gutter:** one column left of the text. Orange `▌` marks what the next key will read or summarize, green `┃` what is being spoken, dim `│` what has been spoken.
- **Following:** the word being spoken is highlighted (Kokoro word timings against mpv's position, as in replay) and the view scrolls with it. While a turn streams, the view follows the newest text (thinking, tool steps, the reply); sending a question turns following back on. When the reply lands, the cursor moves to its spoken line (`said`), so `Tab` then `j`/`k` start from the new answer; not if following was paused during the turn (the cursor moved or the view scrolled up), nor when the turn ended without a reply. Moving the cursor or scrolling up (mouse wheel, scrollbar, `PgUp`, `Home`) pauses following; `f` resumes.
- **Bottom bar:** what is playing, position, speed; while the model works, elapsed time, step count against the cap, and tokens per second.

**Keys.** `Tab` moves focus between the text input and the parley section.

- Input: `Enter` send, `Ctrl+R` regenerate the last reply (same context snapshot), `Ctrl+Y` conclusion, `Ctrl+G` pick the thread's model, `Esc` close. `Option+Backspace` deletes the word to the left, as in any macOS text field (Textual's own binding deletes to the right). `Ctrl+Z` undoes an edit a word at a time (typed or deleted) and `Ctrl+Shift+Z` (or `Option+Z` with Option set as Meta, for terminals that send `Ctrl+Shift+Z` as `Ctrl+Z`) redoes it; the clear after `Enter` is one step, so a sent question can be brought back. `Tab` back into the input keeps the cursor where it was rather than selecting the whole draft. Every parley text box (the history search, the `Ctrl+G` filter) works the same way, except that `/` selects the last search so typing replaces it. Letters type, so the single-letter keys below work in the parley section only; the `Ctrl` keys work from both, except undo and redo, which belong to the text box.
- Parley section: `j`/`k` or `↓`/`↑` move between sections, tool steps and thinking; `h`/`←` fold a section to its one-line summary (or collapse a step), `l`/`→` unfold (or expand); `g`/`G` first or last turn; `zz` centre the block under the cursor (as in vim; it also pauses following); `s` speak a section's summary; `S` summarize every section now; `Enter` read the section (or open a step); `a` read the whole reply; `d` dive in; `y` conclusion; `m` mute thread voice (and release the hold); `c` context; `R` re-seed; `,` settings; `[`/`]` playback speed; `<`/`>` seek; `f` follow; `Space` pause; `i` back to the input.
- **Dive in** (`d`) sends a follow-up in the same thread ("go deeper on §3", with the section quoted). Its reply has its own summary and sections.

**Background summaries.** The history screen does this for the line you stop on (after 0.8 s, so moving through the list with `j`/`k` starts nothing; a new line cancels the last one's run), with the bar under the parley pane; those summaries come from parley's model. When a thread opens, and after each reply, the thread screen summarizes every section that has no summary yet (the starting block's too) and makes its MP3 with `POST /prepare`, one section at a time, with a progress bar above the input. It waits while the thread model is answering, since both share the GPU. Folded sections then show their summary, and `s` plays the clip at once. The setting `summarize sections ahead` is `local only` by default: sections whose summary would come from a gateway model (a gateway thread's replies, or the starting block while parley's model is a gateway model) are left alone, with a one-time note, because a gateway bills per token; `S` in the parley section runs them on request. `always` includes them, `off` leaves it to `s` and `S`. Thread summaries are stored with the reply; history summaries live in parleyd's memory until it restarts.

**Voice.** By default a reply's summary is spoken as soon as it is ready; `a` reads the rest. Live lines are held while a thread is open (the hold renews every 10 s and lapses 30 s after a crash). Thread clips play through the same replay path as history: the TUI asks parleyd for clips (`POST /speak`), and the player loads them in order. A permission request is spoken with `POST /announce`, which plays ahead of live lines even while they are held.

**Settings** (`,`, from history or a thread; saved in `~/.parley/settings.json` by the TUI and sent with each request, so parleyd needs no restart; `0` resets a row):

| Setting | Default | Range |
| --- | --- | --- |
| Playback speed | 1.0× | 0.75× to 2×, instant; also `[`/`]` |
| Voice | default (`PARLEY_VOICE`) | any voice Kokoro lists; `Enter` opens the tree |
| Voice quote | random | random, or any one quote; also `p` in the voice popup |
| Voice speed | 1.0× | Kokoro's own pace; new clips only |
| Read replies aloud | summary first | off, summary only, summary first |
| Follow the spoken word | on | |
| Live lines speed | normal (1.0×) | normal, same as playback (the player reads this file before each live line) |
| Summarize sections ahead | local only | local only, always, off (see Background summaries) |
| Hold live lines in threads | on | |
| Tool steps per turn | 8 | 1 to 32 |
| Show thinking | live | live, collapsed, hidden |
| Thinking budget | 4096 tokens | |
| Reply length | 1536 tokens | |
| Callback function | empty (`PARLEY_CALLBACK`) | a function or command; `Enter` to type |
| Run callback on new lines | off | |

**Bringing decisions back, when you choose:** `Ctrl+Y` (or `y` in the parley section) asks the thread's model for a short conclusion (one completion, no tools, thinking off). It reads only what was said: the developer's and the model's messages, newest first, up to 6000 tokens; tool results and repo snapshots stay out, since the replies already cite the `file:line` they found (the full 32k window ran the 9B out of GPU memory). One conclusion per thread runs at a time (a second request gets 409), and the status bar shows a spinner and the time while it drafts; a failure names its cause, for example a crashed MLX thread server and the `parley restart mlx-thread` that fixes it. It states what was decided in the thread, each decision with its `file:line` evidence, then anything still open. Decisions come only from the conversation, mostly your own messages; if nothing was decided, the note says "No decision yet." and gives the key findings instead. It opens for you to edit, with its length and the model that drafted it, and `Ctrl+S` copies it to the clipboard with `pbcopy` in the TUI process on the host. You paste it into the main session if and when you want; nothing is sent automatically.

**AI gateway (opt-in).** A thread runs on one backend at a time: `local` (the MLX thread server) or `gateway:<model>`, a model behind an OpenAI-compatible AI gateway such as LiteLLM. Set `PARLEY_GATEWAY_URL` (and usually `PARLEY_GATEWAY_API_KEY`) in `~/.parley/env` to turn it on; `parley start` applies it.

- **Picking a model.** `Ctrl+G` lists the local model and the gateway's models (what its `/v1/models` lists; `PARLEY_GATEWAY_MODELS` only narrows a long list). Typing filters the list fzf-style (letters in order, space-separated terms all must match, smart case; best match first); `↑`/`↓` or `Ctrl+N`/`Ctrl+P` move, `Enter` picks. Rows are marked LOCAL ("free · stays on this Mac") or GATEWAY, with the gateway's price per million input and output tokens (LiteLLM's `/model/info`: `input_cost_per_token`, `output_cost_per_token`; "price not listed by the gateway" otherwise), and each gateway row names what it sends and to which host; choosing it is the consent. The switch applies from the next turn, which sends the whole thread so far (seed, turns, tool results) to the gateway. Switching back to `local` keeps the thread (a seed sized for the gateway's bigger window is cut again to fit the local one); nothing more goes out. New threads start on parley's model when that is a gateway model, else on `local`, or on `PARLEY_GATEWAY_MODEL` when the Mac has no thread model (`PARLEY_THREAD_MODEL=off`). Never on a gateway model nobody picked: with neither set, starting a thread says to set one (503).
- **parley's model.** `Ctrl+G` on the history screen picks the model for everything that isn't a thread: `local` (the 4B summary server) or a gateway model. A gateway model makes the live lines (with 30 s instead of `PARLEY_SUMMARY_TIMEOUT`) and history section summaries, and new threads start on it; the history header says `GATEWAY <model> via <host>`. A failed gateway call falls back to the local summary model, then to plain trim. The choice is kept in `~/.parley/data/model`; if the gateway is later removed from the config, parley is local again.
- **Requests.** To a gateway parleyd sends the model's name and a bearer key. It keeps sending Qwen's `chat_template_kwargs` thinking switch, which LiteLLM passes on to an OpenAI-compatible backend (verified with LiteLLM 1.74 in front of `mlx_lm.server`: thinking off, answers at once); if a gateway refuses it (400, `UnsupportedParamsError`), parleyd stops sending it to that model and retries. Gateway calls without thinking (summaries, the conclusion) get 2048 extra tokens, because a reasoning model spends its budget thinking first; an empty answer falls back to the first sentence (summaries) or reports an error (conclusion). Reasoning comes back as `reasoning_content` when the model streams it. The window is read from the gateway's `/model/info` for that model (`max_input_tokens`), capped at `PARLEY_GATEWAY_MAX_WINDOW` (128k) so seed and tool-result shares stay sane. Each reply records the model that wrote it.
- **Network.** parleyd stays on the internal network. The Compose override adds `gateway-relay` (the parleyd image running `parley.gateway_relay`, on the internal and egress networks), which reaches exactly the gateway's host and port. For an `https` gateway it is a CONNECT proxy that tunnels only to that host and port, so TLS and the certificate check run end to end; parleyd keeps the real URL (one on the Mac is dialled at `host.docker.internal`, `--dial`). For an `http` gateway it is a TCP relay (`localhost` becomes `host.docker.internal`) and parleyd's URL points at `gateway-relay`; `PARLEY_GATEWAY_HOST` keeps the real host for the picker and badges, and parleyd sends it as the `Host` header so a name-based proxy in front of the gateway still routes. The key sits in `~/.parley/env` (mode 600) and reaches parleyd through `compose.yaml`'s environment, never the override file.
- **Health.** `parley status` adds `gateway-relay` and a `gateway` row. The host never calls the gateway itself: it asks parleyd (`GET /gateway`), which lists the gateway's models through `gateway-relay` with the key, so the row reports up, key refused or unreachable for the one route that is actually used. At login the daemon agent rebuilds `compose.override.yaml` from `~/.parley/env` before `compose up --remove-orphans`, so a gateway removed from the env file is gone after a reboot.
- **What stays local.** Kokoro and audio always. Live lines and history summaries while parley's model is `local`, and every thread you don't switch.
- **Testing without leaving the Mac.** `dev/litellm/compose.yaml` runs LiteLLM on an internal network with two single-target relays from parley's image: `127.0.0.1:4000` in, and out only to the MLX thread server. `scripts/litellm-local.sh check` proves from inside the container that it can't reach the internet or resolve outside names, that it needs the key, and that it answers through the relays.

**Thread endpoints**

| Endpoint | Returns |
| --- | --- |
| `POST /threads` | New thread from a `history_id`, or a `cwd` for a blank repo thread; takes `user_rules` (thread.md), `window_hint` and an optional `model`; returns the thread, its model (`model`, `label`, `remote`, `host`), its context layers, and `permission` when the session's folder isn't granted |
| `GET /gateway` | The gateway as parleyd reaches it through `gateway-relay`: configured, ok, detail (`parley status`) |
| `GET /model`, `PUT /model` | parley's model (`local` or `gateway:<model>`) for live lines, history summaries and new threads, with the choices (label, remote, host, cost) |
| `GET /thread-models` | The models a thread can run on: `local` and each `gateway:<model>`, with label, remote flag and host; and the default for new threads |
| `PUT /threads/{id}/model` | Switches the model for the next turn (`model`, `window_hint`); the window follows the new model. 409 while the thread is answering or for a model the picker doesn't offer |
| `GET /threads?repo=&history_id=&q=` | Past threads, newest first |
| `GET /threads/{id}` | One thread with every turn, for resuming |
| `POST /threads/{id}/messages` | Streams the turn as NDJSON events: `thinking`, `tool_call`, `tool_result`, `permission`, `text`, `summary`, `done`, `error`. Takes the settings (step cap, budgets) in the body |
| `POST /threads/{id}/permission` | Answers a pending mid-turn request: `granted` (the TUI granted it and no restart was needed), `once` or `never`. Granting writes `~/.parley/roots` on the host; when that recreates parleyd, the TUI asks the turn again instead |
| `GET /threads/{id}/turns/{turn}/sections`, `GET /history/{id}/sections` | A reply's or a message's sections, with any section summaries made so far |
| `POST /threads/{id}/turns/{turn}/sections/{n}/summary`, `POST /history/{id}/sections/{n}/summary` | One-line summary of a section (cached) |
| `POST /prepare` | Same body as `/speak`, `section_summary` parts only: makes each section's summary and its clip under the key `/speak` would use, without playing or holding anything. The thread screen's background summaries |
| `POST /speak` | Queues clips for a history entry or a thread reply, in order: the spoken line, whole sections or section summaries (optional `voice_speed`). Holds the live queue; the first clip is made before it returns, the rest behind it, and a release (or a new `/speak`, which replaces the reading) stops them. Clips are served from `/clips/{key}` with `/clips/{key}/timings` |
| `POST /announce` | Speaks one line ahead of live lines (permission requests) |
| `DELETE /threads/{id}` | Deletes a thread |
| `POST /threads/{id}/reseed` | Adds a fresh git and transcript snapshot as a turn |
| `GET /threads/{id}/context` | Every context layer with its source, size and text |
| `POST /threads/{id}/conclusion` | Draft hand-off note for the clipboard |

**The trade-off:** the local model only knows its context and what its tools read. It lacks the main session's full history and Claude Code's broader tools, and a 9B model reasons less well than the main model. Use threads for "what did that change do", "where is X handled", "explain this error"; take decisions back to the main session.

## Choosing models

Memory decides which models fit; memory bandwidth decides how fast they run. Token generation on Apple Silicon is bandwidth-bound, so an M1 Max (400 GB/s) or M1 Ultra (800 GB/s) can generate faster than a newer base chip with less bandwidth. A chip name alone is not enough, so parley recommends from memory and then measures.

**Tiers** (all Qwen3.5, `mlx-community` builds, 4-bit unless noted):

| Unified memory | Summary model | Thread model |
| --- | --- | --- |
| 8 GB | `Qwen3.5-2B-4bit` | `off` |
| 16 GB | `Qwen3.5-4B-MLX-4bit` | Same model, same server: only the summary server runs and threads use it. While a thread is generating, summaries fall back to the plain trim. |
| 24–48 GB | `Qwen3.5-4B-MLX-4bit` | `Qwen3.5-9B-MLX-4bit` |
| 64 GB and up | `Qwen3.5-4B-MLX-4bit` | `Qwen3.5-9B-MLX-8bit`; larger models are candidates for `parley bench` |

**Commands**

- `parley models`: shows the chip, memory, the recommended tier, the models in use and the ones downloaded.
- `parley models use --summary <repo|path> --thread <repo|path|off>`: downloads if needed and writes `~/.parley/env` (sourced by `scripts/dev.sh` now, the launchd agents from M6); restart parley to apply. Only Hugging Face repo ids and local folders are accepted.
- `parley bench [REPO ...]`: for each downloaded candidate (or the repos named; `--download` fetches missing ones), starts a temporary MLX server on a spare port, runs the sample messages through the real summarizer and reports load time, median and worst latency per line, how many lines the model wrote that passed the guardrails, and the longest line. Recommends the smallest model whose median fits `PARLEY_SUMMARY_TIMEOUT`, whose worst is within 1.5× of it, and whose every line is usable. `-v` prints each line.
- `parley bench --thread [REPO ...]`: asks five questions about a small fixture git repo through the real thread engine (context layers, read-only tools, tool loop) and reports time to the first token, median time per answer, tokens per second, tool calls that parsed, and answers that contained the expected fact. Recommends the model that answered most, then the fastest. On an M1 Max, `Qwen3.5-9B-MLX-8bit` answered 5 of 5 with 11 of 11 tool calls parsed, 11.4 s median per answer at about 22 tokens per second.

**Install flow:** `install-host.sh` reads the chip and memory (`sysctl`), proposes the tier and asks you to confirm or pick another, downloads the models, and offers to run `parley bench`. Your own choice always wins: `PARLEY_MODEL` and `PARLEY_THREAD_MODEL` take any MLX model as a Hugging Face repo id or local path.

## Roadmap

Not in the first release; each item is a separate piece of work. The remote thread backend became M9's AI gateway.

- **Ollama backend.** `PARLEY_LLM_BACKEND=mlx|ollama`. `llm.py` already uses the OpenAI-style API; the work is the thinking switch, model naming, install path, health check and a second test matrix.
- **Global CLAUDE.md in threads.** An opt-in that mounts `~/.claude/CLAUDE.md` alone, read-only, as context layer 3.

## Implementation defaults

- HTTP: FastAPI on uvicorn (async, for long-polling `/next` and streaming thread replies).
- parleyd writes the spool itself, so new jobs wake the worker through an `asyncio.Event`, not a filesystem watcher; on startup it drains whatever is already in `queue/`.
- Audio: mp3 from Kokoro, one file per history id in `~/.parley/data/audio/`.
- The TUI and CLI run from the repo with `uv run parley …`.

## Config and repo layout

Hooks live in user-level settings so every repo gets them; everything else is configured through environment variables with safe defaults. Every port parley owns can be overridden with a `PARLEY_*_PORT` variable; nothing hard-codes a port number.

**`~/.claude/settings.json`**

```json
{
  "hooks": {
    "Stop": [{ "hooks": [{ "type": "command", "command": "~/.parley/bin/parley-hook stop" }] }],
    "Notification": [{ "matcher": "permission_prompt|elicitation_dialog", "hooks": [{ "type": "command", "command": "~/.parley/bin/parley-hook notify" }] }]
  }
}
```

| Variable | Default | Purpose |
| --- | --- | --- |
| `PARLEY_HOME` | `~/.parley` | Root for everything parley writes on the host |
| `PARLEY_PORT` | `7777` | parleyd API port, bound to `127.0.0.1` |
| `PARLEY_TTL` | `90` | Seconds before a `stop` job is dropped |
| `PARLEY_NOTIFY_TTL` | `600` | Seconds before a `notify` job is dropped |
| `PARLEY_MAX_BACKLOG` | `4` | Above this, speak one roll-up line |
| `PARLEY_MODEL` | `mlx-community/Qwen3.5-4B-MLX-4bit` (or set by `parley models use`) | Summary model (Hugging Face repo id or local path) |
| `PARLEY_THREAD_MODEL` | picked by `parley models` | Thread model; `off` disables threads |
| `PARLEY_SUMMARY_PORT` | `8891` | MLX summary server port |
| `PARLEY_THREAD_PORT` | `8892` | MLX thread server port |
| `PARLEY_SUMMARY_URL` | `http://forwarder:${PARLEY_SUMMARY_PORT}` in Compose, `http://127.0.0.1:${PARLEY_SUMMARY_PORT}` natively | Summary endpoint |
| `PARLEY_THREAD_URL` | `http://forwarder:${PARLEY_THREAD_PORT}` in Compose, `http://127.0.0.1:${PARLEY_THREAD_PORT}` natively | The local thread endpoint (`local` backend); its context window is detected |
| `PARLEY_GATEWAY_URL` | empty (off) | Opt-in AI gateway, e.g. LiteLLM at `https://llm.example.com` or `http://localhost:4000`. In Compose, parleyd gets the relay's view of it from the override |
| `PARLEY_GATEWAY_API_KEY` | empty | Bearer key for the gateway; keep it in `~/.parley/env` |
| `PARLEY_GATEWAY_MODEL` | empty | Default gateway model for new threads when there is no local thread model; also offered when the gateway can't be listed |
| `PARLEY_GATEWAY_MODELS` | empty (all listed) | Optional: offer only these of the gateway's models in `Ctrl+G` |
| `PARLEY_GATEWAY_MAX_WINDOW` | `131072` | Cap on a gateway model's reported context window |
| `PARLEY_GATEWAY_PROXY` | set by the override | The relay's CONNECT proxy for an `https` gateway; not set by hand |
| `PARLEY_GATEWAY_HOST` | set by the override | The gateway's real host when parleyd's URL points at the relay (`http` gateways), shown in the TUI; not set by hand |
| `PARLEY_SUMMARY_TIMEOUT` | `4` | Seconds before falling back to plain trim |
| `PARLEY_KOKORO_PORT` | `8890` | Port the voice server listens on, Kokoro or Qwen; the launchd agent, forwarder and `PARLEY_TTS_URL` all follow it |
| `PARLEY_TTS_URL` | `http://forwarder:${PARLEY_KOKORO_PORT}` in Compose (`http://127.0.0.1:${PARLEY_KOKORO_PORT}` when parleyd runs outside a container, as with `scripts/dev.sh run`) | parley's own voice server |
| `PARLEY_VOICE` | `af_heart` | Kokoro voice until you pick another in the TUI (the settings panel's `voice` row); one voice for every session. Qwen starts with `aiden` |
| `PARLEY_VOICE_SPEED` | `1.0` | Speaking speed, either model |
| `PARLEY_LEAD_IN` | `0.35` | Seconds of silence the voice server puts before the first word (a `[pause:…s]` tag; its word timings include it). Kokoro otherwise starts at the first sample and the opening `<repo>:` comes out swallowed. Pause tags in the text itself are removed |
| `PARLEY_AUDIO_WAIT` | `0.5` | Seconds the player's mpv waits after opening the audio device (`--audio-wait-open`, with `--audio-stream-silence`), so devices that wake slowly, such as USB DACs, don't cut off the first word |
| `PARLEY_KOKORO_DEVICE` | `mps` | Where Kokoro runs: `mps` (Apple Silicon GPU), `cpu`, `cuda` (NVIDIA) or `rocm` (AMD). Set it before `kokoro-install` too, which installs the matching PyTorch build |
| `PARLEY_HISTORY_DAYS` | `7` | History retention |
| `PARLEY_THREAD_DAYS` | `30` | Thread retention |
| `PARLEY_REPO` | set by `install-host.sh` | The parley checkout; `parley start` and the login agent run Compose from it |
| `PARLEY_CA_CERT` | empty | A TLS-inspecting proxy's CA: a PEM file, or `keychain`. Downloads and the image build trust it (see "Behind a TLS-inspecting proxy"); re-run the installer after changing it |
| `PARLEY_BASTION` | empty (direct) | SSH destination that model downloads tunnel through (`ssh -D`), for networks that block Hugging Face. Install time only (see "Through an SSH bastion") |
| `PARLEY_CALLBACK` | empty (off) | Shell function run with JSON when you select a line in the TUI, and on new lines if set (see "Callback on select and on new lines") |
| `PARLEY_CALLBACK_SHELL` | `$SHELL` | The bash or zsh that defines it |
| `PARLEY_ENSURE_HOOKS` | `on` | `off` stops the player from adding back missing Claude Code hooks |
| `PARLEY_HOOK_PATH` | `host/parley-hook` in the checkout | Hook path `scripts/dev.sh hooks` writes; the installer sets it to `~/.parley/bin/parley-hook` |

**Repo layout**

```
parley/
  README.md
  .github/workflows/ci.yml   # pytest + hook shell tests on macOS and Linux, every PR
  compose.yaml               # parleyd + forwarder
  Dockerfile                 # parleyd image
  .dockerignore              # keeps tests, docs and host scripts out of the image
  pyproject.toml             # uv-managed, Python 3.12+
  src/parley/
    daemon.py                # parleyd main loop + HTTP API
    config.py                # PARLEY_* settings
    queue.py                 # spool: ordering, TTL, coalescing, roll-up
    strip.py                 # markdown/code/path stripper
    hooks.py                 # the player restores missing Claude Code hooks
    llm.py                   # OpenAI-style chat client for the MLX servers
    models.py                # hardware detection, tiers, thread window hint
    bastion.py               # PARLEY_BASTION: model downloads through an ssh -D tunnel (install time only)
    bench_thread.py          # parley bench --thread: fixture repo and questions
    summarize.py             # prompt, guardrails, fallback
    tts.py                   # voice client (Kokoro-FastAPI's API; Qwen's server answers the same)
    voice_models.py          # the voice slot: models, pinned downloads, which one is picked
    qwen_server.py           # Qwen3-TTS behind that API, run from ~/.parley/qwen in Kokoro's place
    history.py               # SQLite history + timings
    threads.py               # context layers, tool loop, thread store, permission requests
    sections.py              # split a reply or message into sections; section summaries
    tui.py                   # Textual app: history list and the parley pane
    tui_doc.py               # the parley pane (blocks, gutter, vim keys) and the reader that follows speech
    tui_thread.py            # thread screen, all-threads screen, permission/settings/context/conclusion panels
    tui_settings.py          # ~/.parley/settings.json
    voices.py                # voice names, picker groups, picker quotes
    callback.py              # PARLEY_CALLBACK: run your shell function when a line is selected
    goto.py                  # parley goto: request file, line matching, the TUI pane's tmux options
    player.py                # parley player: /next loop, one long-lived mpv, say fallback
    mpv.py                   # asyncio client for mpv's JSON IPC (player and TUI)
    cli.py                   # the parley command: voice, models|bench, start|stop|restart|status|mute|unmute|say|flush, tui, goto, roots
    control.py               # start/stop/status over launchd and Docker Compose; disk use for status
    roots.py                 # ~/.parley/roots: validation, tool-path checks, compose.override.yaml (mounts, gateway relay)
    gateway_relay.py         # gateway-relay: parleyd's only route to an opt-in AI gateway (CONNECT or TCP, one target)
  host/
    parley-hook              # Claude Code hook
    parley-player            # starts `parley player` (the installed or PARLEY_BIN parley)
    parley-service           # runs voice (kokoro | qwen-*) | mlx-summary | mlx-thread | daemon | player for launchd and dev.sh
    parley-ca                # sourced: trust PARLEY_CA_CERT (a TLS-inspecting proxy's CA) for downloads
    com.parley.daemon.plist  # launchd agent: once at login, start parleyd + forwarder
    com.parley.player.plist  # launchd agent: player
    com.parley.kokoro.plist  # launchd agent: the voice slot, Kokoro or Qwen
    com.parley.mlx-summary.plist  # launchd agent: MLX summary server
    com.parley.mlx-thread.plist   # launchd agent: MLX thread server
  scripts/install-host.sh    # installer: requirements, Kokoro, MLX + model, parley command, hooks, agents, start; --uninstall
  scripts/voice-switch-test.sh  # on a real Mac: switch voices both ways, one server left, say fallback
  scripts/dev.sh             # hooks, MLX, Kokoro and Qwen runtime install, Kokoro benchmark, run everything in a terminal, egress-check
  scripts/screenshots.py     # regenerates docs/img/*.svg from the real TUI, with scripted models (no download, no GPU)
  scripts/litellm-local.sh   # a sealed local LiteLLM (dev/litellm) for testing the AI gateway: up, check, env, down
  dev/litellm/               # its compose.yaml and LiteLLM config (two names for the local MLX thread model)
  tests/                     # unit tests + golden transcripts (synthetic or scrubbed, never real work);
                             # test_golden.py needs the real model (pytest -m model), skipped in CI
                             # fake_mpv.py speaks mpv's IPC for the player and TUI tests
  docs/design.md             # this file
  docs/img/                  # README screenshots (SVG), made by scripts/screenshots.py
```

## Failure modes and fallbacks

Every failure ends in either a plainer voice line or silence, never a blocked Claude Code session.

| Failure | Detected by | Behaviour |
| --- | --- | --- |
| parleyd not running | Hook POST fails | Hook exits 0; Compose restarts the daemon |
| Summary server down or slow | Connection error or summary timeout | Speak the stripper's first sentence, prefixed with the repo name |
| Model rambles or leaks code | Output > 25 words or contains a path/backtick | Re-strip; if still bad, use the plain-trim line |
| Voice server down, or being switched | HTTP error / timeout | Player speaks the sentence with macOS `say` |
| A picked voice doesn't start | No answer from that model in 90 s | `parley voice` puts the one before back |
| Audio device busy or muted | `mpv` non-zero exit | Speak the sentence with `say`; if that fails too, report `failed` and drop the job; never retry forever |
| Burst of finishing sessions | Backlog over cap | One roll-up line naming the repos |
| Hook loop | `stop_hook_active` true | Hook exits 0 without enqueueing |
| Corrupt job file | JSON parse error | Move to `bad/`, continue |

parleyd logs one line per job (repo, kind, path taken: model / trim / say / dropped, latency), which is also the first place to look when tuning prompts. The lines go to stdout (`docker compose logs`) and, timestamped, to `~/.parley/logs/parleyd.log`, which Compose mounts so drop reasons outlive a rebuilt container.

## Build plan

Work through the milestones in order; each one ends in something you can hear or test. One exception: M3, M4 and M5 each need only M2, so M5 (Kokoro) is built first among them, right after M2, to get the real voice in early. The order is M0, M1, M2, M5, M3, M4, M6, M7, M8.

**Where parleyd runs while it is built:** M2–M5 run parleyd natively with `uv run parleyd`, using the same `PARLEY_*` settings and `~/.parley/data`. It moves into Docker at M6, when `Dockerfile`, `compose.yaml` and the forwarder land. Code must not assume either: paths come from `PARLEY_HOME`, model and TTS endpoints from their `PARLEY_*_URL` variables. The `host.docker.internal` defaults in the config table apply inside the container; run natively (no `/.dockerenv`), parleyd defaults them to `127.0.0.1` instead.

- [x] **M0: Spike.** `parley-hook` reads Stop JSON, strips it, and pipes the first sentence straight to `say`. *Done when:* finishing a turn in any repo speaks one line.
- [x] **M1: Stripper.** `strip.py` with unit tests over 10+ realistic synthetic `last_assistant_message` samples (code-heavy, list-heavy, diff, approval request). *Done when:* no output contains backticks, paths or URLs.
- [x] **M2: Spool + daemon + player.** Hook only POSTs; parleyd drains the queue with ordering and TTL; the player plays one clip at a time. *Done when:* three sessions finishing within a second are spoken one after another, never overlapping.
- [x] **M3: Queue rules.** Coalescing, `notify` priority, backlog roll-up. *Done when:* tests cover each rule with synthetic job files.
- [x] **M4: MLX summarizer.** MLX summary server, `llm.py`, prompt, timeout, output guardrails, fallback to trim, `parley models` and `parley bench`. *Done when:* a golden-transcript test shows lines ≤ 20 words starting with the repo name, killing the summary server falls back cleanly, and `parley bench` reports latency for the candidate models on this Mac.
- [x] **M5: Kokoro voice.** TTS client with word timings, `say` fallback. *Done when:* stopping Kokoro switches to `say` with no lost jobs.
- [x] **M6: Install + control.** `compose.yaml`, `install-host.sh`, launchd plist, `parley` CLI (start, stop, restart, status, mute, flush, say). *Done when:* a fresh login starts everything, `parley mute` silences it, `parley stop` brings every piece down and `parley status` shows it, and `parley start` brings it all back healthy.
- [x] **M7: History and replay TUI.** History records, timings, endpoints, `mpv` control, `parley tui`. *Done when:* you can pick yesterday's line, scrub it, click a word to jump there, and open the full message.
- [x] **M8: Deep-dive threads.** Seed builder, read-only tool loop, thread store, egress lockdown, TUI thread pane. *Done when:* pressing `t` on a played line opens a thread that answers from the repo and transcript, and a packet capture shows no traffic leaving the Mac.
- [x] **M9: Threads UX and AI gateway.** Opt-in AI gateway backend (LiteLLM-compatible) with a model switch (`Ctrl+G`) per thread and for parley as a whole, prices in the picker, the model in the thread header, summaries from the thread's own model, the gateway relay and status rows; conclusion as decisions with `Ctrl+Y`; the last reply as the starting block when a thread opens; background summaries with a progress bar; `zz` to centre the current line. *Done when:* a thread switched to a LiteLLM model answers, is summarized and concludes through `gateway-relay`, parleyd itself still has no route out, the gateway test matrix passes, and `scripts/litellm-local.sh check` passes.

- [x] **M10: Callback on select and on new lines.** `PARLEY_CALLBACK` runs your shell function with the line's folder and tmux session and window as JSON. *Done when:* `Enter` or `Tab` from the history list runs a bash or zsh function with that JSON, moving through the list runs nothing, and with `run on new lines` on, the player runs it once for each live line.

- [x] **M11: `parley goto`.** A script moves an open TUI to a session's line by tmux pane, folder or both, and the TUI notes its selected line on its own tmux pane. *Done when:* `parley goto` moves the selection, even out of a search, with no audio and no callback, and `@parley_dir` and `@parley_pane` follow the selection and are unset on quit.

- [x] **M12: Folder groups.** `b` in the history list shows only the highlighted line's folder, and `parley goto --group` does the same for the line it finds. A group is the lines whose `cwd` is exactly that folder, across Claude sessions; `parley goto --dir F --group` takes in `F` and the folders below it. Roll-up lines have no folder. *Done when:* `b` narrows the list and restores it, and `parley goto --group` shows only that group, even out of a search, with subfolders of `--dir` in it and sibling folders out.

- [ ] **M13: Voice slot.** `parley voice` and the settings panel switch between Kokoro and Qwen3-TTS, one server at a time on one port. *Done when:* `scripts/voice-switch-test.sh` passes on a Mac: Kokoro to Qwen and back leaves one server running, each speaks a line with word timings, and `say` speaks while it is stopped.

## Open questions

- ~~Is 4B fast enough?~~ **Yes, and folded into `parley bench`**: 0.32 s median on an M1 Max, far inside the 4 s budget. Each Mac measures its own candidates.
- ~~Inference runtime~~ **Resolved:** MLX only for the first release; Ollama moves to the Roadmap.
- ~~Kokoro install~~ **Resolved:** parley runs its own Kokoro-FastAPI in `~/.parley/kokoro` on port 8890, never another tool's instance. parleyd uses `/dev/captioned_speech`, which returns the mp3 and word timings together.
- ~~Should `notify` interrupt a line being spoken?~~ **Resolved:** no. It waits for the current line, then jumps ahead of queued `stop` lines.
- ~~Per-repo voices?~~ **Resolved:** keep the repo-name prefix; no per-repo voices.
- ~~Notification matcher values~~ **Resolved:** a captured payload confirmed `notification_type: "permission_prompt"` (message "Claude needs your permission"). `elicitation_dialog` stays in the matcher; if the value is wrong it simply never matches.
- ~~Docker network~~ **Resolved:** the `socat` forwarder carries traffic both ways; parleyd stays on the internal network only.
- ~~Do Qwen3.5 tool calls round-trip through `mlx_lm.server`?~~ **Yes** (M8 gate, mlx-lm 0.32.2, `Qwen3.5-9B-MLX-8bit`, M1 Max). With `tools`, `enable_thinking: true` and `max_tokens: 4096`, the first turn ends with `finish_reason: "tool_calls"` and a parsed `tool_calls` entry (JSON string arguments, an id); thinking comes back separately in `message.reasoning`. Sending the assistant turn plus a `tool` message with that id returns a final answer that uses the tool result (3.5 s and 2.9 s per turn). Streaming works too: `reasoning` deltas, then one `tool_calls` delta with `index`, then `finish_reason: "tool_calls"`.
