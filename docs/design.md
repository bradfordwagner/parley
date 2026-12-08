# parley — Design

Every Claude Code session speaks one short sentence when it finishes a turn or needs you. A local voice reads it, sessions queue instead of talking over each other, and a replay TUI lets you scrub back through what was said or open a fully local side thread to dig deeper. Nothing leaves the machine and no tokens are added to the Claude Code conversation.

## Goal and constraints

- **Short and listenable.** One sentence, starting with the repo name, e.g. "api: tests pass, ready for review." No code, diffs, file paths or long lists read aloud.
- **No per-turn token cost.** Nothing is added to the Claude Code conversation. Summaries run on a local model (Ollama + a small Qwen) outside the session.
- **Many sessions, one voice.** Several terminals can finish at once; speech is serialized, in arrival order, with stale items dropped.
- **Never block Claude Code.** The hook POSTs a job and exits immediately; all slow work (summarizing, speech) happens in the daemon.
- **Fully local.** Ollama and Kokoro run natively on the Mac so both use the GPU; only `parleyd` runs as a Docker container. No audio, transcript or thread content leaves the machine.
- **Degrades quietly.** If the summarizer is down, speak a trimmed first sentence; if TTS is down, fall back to macOS `say`; if everything is down, stay silent.
- **Shippable.** One `docker compose up -d` plus one install script.

## Architecture

```mermaid
flowchart TD
    S["Claude Code sessions (one or many)<br/>Stop and Notification hooks, JSON on stdin"]
    H["parley-hook (host shell script)<br/>skips subagents and stop_hook_active,<br/>POSTs the job, exits in milliseconds"]
    Q["Spool in parleyd's volume<br/>one JSON file per job, named by timestamp"]
    D["parleyd (Docker) — the only speaker<br/>takes the oldest job, applies queue rules"]
    R["Queue rules<br/>TTL, newest per session, notify first"]
    O["Summarizer: native Ollama, qwen3.5:4b<br/>strip code and paths, one sentence<br/>starting with the repo name"]
    F["Fallback: plain trim<br/>first sentence of the stripped text"]
    K["Kokoro TTS (native, GPU)<br/>sentence to audio + word timings"]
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

Everything except the GPU workloads ships as one Docker Compose project. On the host: two tiny shell scripts and `mpv`, plus native Ollama and Kokoro so they run on the Mac's GPU.

| Service | Runs as | Notes |
| --- | --- | --- |
| `parleyd` | Docker image built from this repo | HTTP API (`/enqueue`, `/next`, `/health`, history and thread endpoints below). Spool, SQLite and audio in a named volume. |
| Ollama | Native on the host | Uses the Metal GPU. Containers reach it at `host.docker.internal:11434` through the forwarder sidecar. |
| Kokoro | Native Kokoro-FastAPI on the host | PyTorch Apple GPU (MPS) backend. Confirm Mac GPU support, the port and the word-timestamp endpoint when building. |
| forwarder | Tiny sidecar in Compose | The only bridge from parleyd's internal network to the host; passes just the Ollama and Kokoro ports. |

**Why two host scripts remain**

- **Hook (`parley-hook`)**: Claude Code runs hooks on the host, so the hook is a few lines of shell that `curl -m 0.5` POSTs the hook JSON to `localhost:<port>/enqueue` and exits. If the stack is down, the POST fails silently.
- **Player (`parley-player`)**: Docker Desktop containers on macOS can't reach the Mac's speakers, so a small launchd-run loop long-polls `GET /next`, saves the audio, and plays it through a single `mpv` instance with an IPC socket. One player loop means one voice.

**Why Ollama and Kokoro sit outside Docker:** Docker on macOS has no GPU access, so both would fall back to the CPU in a container. Running them natively keeps the gap between a session finishing and hearing it short. The boundary stays clean: `parleyd` only knows `PARLEY_OLLAMA_URL` and `PARLEY_TTS_URL`, so the same image ships unchanged to a Linux box with an NVIDIA GPU, where both can go back into Compose with GPU passthrough. Voice input stays out of this project: Handy with Parakeet already handles dictation into Claude Code.

**Shipping it:** `docker compose up -d` plus `scripts/install-host.sh`, which checks native Ollama and Kokoro are running, pulls the Qwen models, installs `mpv` if missing, copies the two scripts, adds the hooks to `~/.claude/settings.json`, and loads the player's launchd plist.

## Components

| Component | Runs as | Reads | Produces |
| --- | --- | --- | --- |
| `parley-hook` | Short-lived host process per hook event | Hook JSON on stdin | One POST to `/enqueue` |
| Spool | Folder in parleyd's volume | — | Ordered job queue |
| `parleyd` | Docker container (always on) | Oldest job file | Summary, audio, history record |
| Summarizer | Native Ollama | Stripped text + repo name | One spoken sentence |
| Kokoro TTS | Native Kokoro-FastAPI | Sentence | Audio + word timings |
| `parley-player` | launchd agent on the host | `GET /next` | Plays audio via `mpv` |
| `parley` CLI / TUI | Run on demand on the host | parleyd API | Status, mute, replay, threads |

**parley-hook** (Bash + `jq` + `curl`)

- Registered for `Stop` (turn finished) and `Notification` (needs approval or input). Not for `SubagentStop`, so subagents stay silent.
- Reads `session_id`, `cwd`, `transcript_path`, `stop_hook_active`, `last_assistant_message` (Stop) or `message` (Notification).
- Exits 0 immediately if `stop_hook_active` is true, or if `PARLEY_MUTE` is set.
- Never calls Ollama or Kokoro itself.

**Job file** (written by parleyd on `/enqueue`, atomically: `tmp/` then `mv` into `queue/`)

```json
{"ts": 1764287000123, "session": "abc123", "repo": "api", "kind": "stop", "cwd": "/path/to/api", "transcript_path": "/path/to/transcript.jsonl", "text": "<raw last message>"}
```

`repo` = basename of the git root of `cwd` (fall back to basename of `cwd`). `kind` = `stop` or `notify`. File name = `<epoch_ms>-<session_id>.json`.

**parleyd** (Python, single process)

- Watches `queue/` and always takes the lexically oldest file.
- Applies the queue rules, then: strip → summarize → synthesize → hand to the player → record history → delete the job.

**Stripper** (pure function, no model)

- Remove fenced code blocks, inline code, diff hunks, URLs and anything path-shaped (`/`, `~/`, `.py`, `.yaml`…).
- Collapse markdown: drop heading markers, bullets, tables; keep the first ~600 characters of what remains.
- This alone is the fallback voice line, and it also keeps the Ollama prompt tiny.

**Summarizer** (Ollama)

- `POST /api/generate` with `stream: false`, `qwen3.5:4b` by default (`qwen3.5:2b` if you want it faster, `qwen3.5:9b` if lines come out muddled), with thinking turned off (`think: false`) so it answers straight away, and a long `keep_alive` so the model stays warm between turns.
- Prompt: "In one sentence under 20 words, say what the coding assistant did or is asking for. Start with: `<repo>:`. No code, no paths."
- `notify` jobs skip the model: speak `<repo> needs you: <first clause of message>`.
- Hard timeout (default 4 s); on timeout use the stripper output.

**Kokoro TTS**

- Call its OpenAI-style speech endpoint with the sentence and a fixed voice; request word timestamps too (used by the replay TUI).
- Fallback: macOS `say` from the player when parleyd reports TTS is down.

## Multi-session queueing

One daemon is the only thing allowed to make sound, so sessions queue by construction; the rules below decide what gets said and in what order.

1. **Order:** oldest job first. File names start with epoch milliseconds, so a sorted directory listing *is* the queue.
2. **Staleness:** drop any `stop` job older than `PARLEY_TTL` (default 90 s) when it reaches the front. `notify` jobs get a longer TTL (default 10 min), since "needs approval" stays true until you act.
3. **Coalescing:** if a session has several jobs waiting, speak only its newest `stop` job and delete the older ones. A session's `stop` also deletes its own pending `notify`.
4. **Priority:** `notify` jumps ahead of `stop` jobs, because a blocked session is costing you time; a finished one isn't.
5. **Backlog cap:** if more than `PARLEY_MAX_BACKLOG` (default 4) jobs are queued after coalescing, speak one roll-up instead: "3 sessions finished: api, web, dotfiles."
6. **Prefix:** every line starts with the repo name so you know which terminal to look at.
7. **Single instance:** parleyd takes an exclusive lock on its volume at startup and exits if it can't; Compose restarts it if it dies.

The queue is a folder of files, not Redis: plenty for one machine and it survives restarts. Swap in Redis only if several machines ever feed one speaker.

## Replay TUI with synced transcript

`parley tui` lists every message that was played. Pick one to replay it, scrub back and forth while it plays, and click any word in its transcript to jump the audio there.

**What parleyd keeps**

- After each line is played, parleyd saves a history record in SQLite (`history.db` in its volume): id, time, repo, session, kind, the spoken sentence, the original message text, the audio file, and word timings.
- Word timings come from Kokoro. If they're missing, estimate each word's start from its share of the characters.
- Retention: `PARLEY_HISTORY_DAYS` (default 7), then prune records and audio together.

**History endpoints**

| Endpoint | Returns |
| --- | --- |
| `GET /history?repo=&limit=` | Played messages, newest first |
| `GET /history/{id}/audio` | The clip that was played |
| `GET /history/{id}/timings` | Word list with start and end times |
| `POST /history/{id}/full` | Synthesizes the full stripped message (not just the one-liner) with timings, cached |

**The TUI** (Python with Textual, run natively with `uvx`, since it talks to the player)

- **Left pane:** played messages, newest first: time, repo, one-line summary. A live entry appears as each new line plays.
- **Right pane:** the transcript. The current word is highlighted as it plays; click a word to seek there. `f` toggles between the one-line summary and the full message.
- **Bottom bar:** play/pause, position, speed.
- **Keys:** `j`/`k` move, `Enter` play, `Space` pause, `←`/`→` seek 5 s, `[`/`]` speed, `f` full message, `r` filter by repo, `/` search, `t` thread, `q` quit.

**Playback:** the player loop owns the single `mpv` instance; the TUI sends seek and pause commands to the same IPC socket, so live lines and replays never overlap. While you replay, new lines wait in the queue until you finish or press `Esc`.

## Deep-dive threads (fully local)

From any played message, press `t` in the TUI to open a side thread with a local model. It sees that message, the session's recent transcript and the repo (read-only); nothing in it goes back into Claude Code or off the machine.

```mermaid
flowchart TD
    subgraph MAC["Your Mac: no route to the internet"]
        T["Replay TUI: press t on a message<br/>type or dictate with Handy, replies spoken"]
        E["Thread engine (in parleyd)<br/>builds the prompt, runs the tool loop,<br/>saves every turn to local SQLite"]
        SD["Seed context<br/>full message, last turns of the session<br/>transcript, git diff of the repo"]
        M["Ollama: qwen3.5:9b, thinking on<br/>native on the GPU, bound to 127.0.0.1"]
        TL["Read-only tools<br/>read and grep repo files, git log/diff,<br/>search the session transcript"]
        T --> E
        SD --> E
        E <--> M
        M <-- tool calls --> TL
    end
```

**Starting a thread**

- `t` on a history entry opens a thread about that message; `T` opens a blank thread scoped to a repo.
- parleyd builds a seed: the one-line summary, the full original message, the last turns of that session's transcript (via the job's `transcript_path`), and `git log -5` plus `git diff` of the repo. Capped at `PARLEY_THREAD_SEED_TOKENS` (default 16k).

**Read-only tools**

| Tool | What it does |
| --- | --- |
| `read_file(path, lines?)` | Reads a file inside the repo root |
| `grep(pattern, glob?)` | Searches the repo with ripgrep |
| `git(cmd, args)` | Allowlisted `log`, `diff`, `show`, `blame` only |
| `search_transcript(query)` | Finds turns in this session's saved transcript |

No write, shell or network tools. Paths are resolved and rejected if they fall outside the mounted repo roots. Each tool result is truncated (default 4k tokens).

**Model and memory**

- Default `qwen3.5:9b` with thinking on: unlike one-line summaries, deep dives benefit from reasoning. `qwen3.5:4b` if memory is tight. Set with `PARLEY_THREAD_MODEL`; context window 32k.
- Replies stream into the TUI; with voice on, Kokoro reads each reply's opening sentences, and new live messages wait until you close the thread or press `m` to mute it.
- Memory budget on a 32 GB Apple Silicon Mac: the 4B summarizer and the 9B thread model at 4-bit, plus a 32k thread window and Kokoro, come to roughly 10–14 GB. Keep both models resident with `OLLAMA_MAX_LOADED_MODELS=2` and a long `keep_alive`. If memory gets tight, unload the thread model on close (`keep_alive: 0`) rather than shrinking it.

**Keeping it on the machine**

- Ollama listens only on `127.0.0.1`; parleyd refuses model names that point to cloud-hosted models.
- The parleyd container sits on an internal Docker network with no internet route; the forwarder sidecar passes only the Ollama and Kokoro ports to the host.
- Repo folders (`PARLEY_REPO_ROOTS`) and `~/.claude/projects` (transcripts) are mounted read-only.
- Threads live in the same local SQLite file, never synced; kept `PARLEY_THREAD_DAYS` (default 30).

**Bringing findings back, when you choose:** `y` asks the model for a short conclusion, opens it for you to edit, and copies it to the clipboard. You paste it into the main session if and when you want; nothing is sent automatically.

**Thread endpoints**

| Endpoint | Returns |
| --- | --- |
| `POST /threads` | New thread from a `history_id` or a repo |
| `POST /threads/{id}/messages` | Streams the model's reply, including tool steps |
| `GET /threads?repo=` | Past threads, newest first |
| `POST /threads/{id}/conclusion` | Draft hand-off note for the clipboard |

TUI keys in a thread: `Enter` send, `Ctrl+R` regenerate, `y` conclusion to clipboard, `m` mute voice, `Esc` close.

**The trade-off:** the local model only knows the seed and what its tools read. It lacks the main session's full history and Claude Code's broader tools, and a 9B model reasons less well than the main model. Use threads for "what did that change do", "where is X handled", "explain this error"; take decisions back to the main session.

## Config and repo layout

Hooks live in user-level settings so every repo gets them; everything else is configured through environment variables with safe defaults.

**`~/.claude/settings.json`**

```json
{
  "hooks": {
    "Stop": [{ "hooks": [{ "type": "command", "command": "~/.local/bin/parley-hook stop" }] }],
    "Notification": [{ "hooks": [{ "type": "command", "command": "~/.local/bin/parley-hook notify" }] }]
  }
}
```

| Variable | Default | Purpose |
| --- | --- | --- |
| `PARLEY_PORT` | `7777` | parleyd API port on localhost |
| `PARLEY_TTL` | `90` | Seconds before a `stop` job is dropped |
| `PARLEY_NOTIFY_TTL` | `600` | Seconds before a `notify` job is dropped |
| `PARLEY_MAX_BACKLOG` | `4` | Above this, speak one roll-up line |
| `PARLEY_OLLAMA_URL` | `http://host.docker.internal:11434` | Model endpoint |
| `PARLEY_MODEL` | `qwen3.5:4b` | Summarizer model |
| `PARLEY_THREAD_MODEL` | `qwen3.5:9b` | Thread model |
| `PARLEY_SUMMARY_TIMEOUT` | `4` | Seconds before falling back to plain trim |
| `PARLEY_TTS_URL` | your Kokoro server | OpenAI-style speech endpoint |
| `PARLEY_VOICE` | a Kokoro voice | Fixed voice so every session sounds the same |
| `PARLEY_HISTORY_DAYS` | `7` | History retention |
| `PARLEY_THREAD_DAYS` | `30` | Thread retention |
| `PARLEY_THREAD_SEED_TOKENS` | `16000` | Seed cap for threads |
| `PARLEY_REPO_ROOTS` | unset | Folders mounted read-only for threads |
| `PARLEY_MUTE` | unset | Set to silence everything |

**Repo layout**

```
parley/
  README.md
  compose.yaml               # parleyd + forwarder
  Dockerfile                 # parleyd image
  pyproject.toml             # uv-managed, Python 3.12+
  src/parley/
    daemon.py                # parleyd main loop + HTTP API
    queue.py                 # ordering, TTL, coalescing, roll-up
    strip.py                 # markdown/code/path stripper
    summarize.py             # Ollama client + fallback
    tts.py                   # Kokoro client
    history.py               # SQLite history + timings
    threads.py               # seed builder, tool loop, thread store
    tui.py                   # Textual replay + thread UI
    cli.py                   # parley status|mute|unmute|say|flush|tui
  host/
    parley-hook              # Claude Code hook
    parley-player            # mpv player loop
    com.parley.player.plist  # launchd agent
  scripts/install-host.sh    # host setup, checks Ollama/Kokoro
  tests/                     # unit tests + golden transcripts
  docs/design.md             # this file
```

## Failure modes and fallbacks

Every failure ends in either a plainer voice line or silence, never a blocked Claude Code session.

| Failure | Detected by | Behaviour |
| --- | --- | --- |
| parleyd not running | Hook POST fails | Hook exits 0; Compose restarts the daemon |
| Ollama down or slow | Connection error or summary timeout | Speak the stripper's first sentence, prefixed with the repo name |
| Model rambles or leaks code | Output > 25 words or contains a path/backtick | Re-strip; if still bad, use the plain-trim line |
| Kokoro down | HTTP error / timeout | Player speaks the sentence with macOS `say` |
| Audio device busy or muted | `mpv` non-zero exit | Log and drop the job; never retry forever |
| Burst of finishing sessions | Backlog over cap | One roll-up line naming the repos |
| Hook loop | `stop_hook_active` true | Hook exits 0 without enqueueing |
| Corrupt job file | JSON parse error | Move to `bad/`, continue |

parleyd logs one line per job (repo, kind, path taken: model / trim / say / dropped, latency), which is also the first place to look when tuning prompts.

## Build plan

Work through the milestones in order; each one ends in something you can hear or test.

- [ ] **M0: Spike.** `parley-hook` reads Stop JSON, strips it, and pipes the first sentence straight to `say`. *Done when:* finishing a turn in any repo speaks one line.
- [ ] **M1: Stripper.** `strip.py` with unit tests over 10+ real `last_assistant_message` samples (code-heavy, list-heavy, diff, approval request). *Done when:* no output contains backticks, paths or URLs.
- [ ] **M2: Spool + daemon + player.** Hook only POSTs; parleyd drains the queue with ordering and TTL; the player plays one clip at a time. *Done when:* three sessions finishing within a second are spoken one after another, never overlapping.
- [ ] **M3: Queue rules.** Coalescing, `notify` priority, backlog roll-up. *Done when:* tests cover each rule with synthetic job files.
- [ ] **M4: Ollama summarizer.** Prompt, timeout, output guardrails, fallback to trim. *Done when:* a golden-transcript test shows lines ≤ 20 words starting with the repo name, and killing Ollama falls back cleanly.
- [ ] **M5: Kokoro voice.** TTS client with word timings, `say` fallback. *Done when:* stopping Kokoro switches to `say` with no lost jobs.
- [ ] **M6: Install + control.** `compose.yaml`, `install-host.sh`, launchd plist, `parley` CLI (status, mute, flush, say). *Done when:* a fresh login starts everything and `parley mute` silences it.
- [ ] **M7: History and replay TUI.** History records, timings, endpoints, `mpv` control, `parley tui`. *Done when:* you can pick yesterday's line, scrub it, click a word to jump there, and open the full message.
- [ ] **M8: Deep-dive threads.** Seed builder, read-only tool loop, thread store, egress lockdown, TUI thread pane. *Done when:* pressing `t` on a played line opens a thread that answers from the repo and transcript, and a packet capture shows no traffic leaving the Mac.

## Open questions

- Is `qwen3.5:4b` fast enough? Benchmark it against `qwen3.5:2b` on the golden transcripts and keep the smaller one if the lines are just as good.
- Kokoro install: reuse VoiceMode's local Kokoro service, or run Kokoro-FastAPI separately? Confirm the endpoint path, port and word-timestamp support.
- Should `notify` lines interrupt a line already being spoken, or always wait their turn?
- Per-repo voices (one voice per project) instead of a repo-name prefix?
