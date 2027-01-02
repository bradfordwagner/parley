# parley

Spoken summaries for Claude Code sessions, fully local.

Run five Claude Code sessions at once and stop alt-tabbing to see which one finished. When a session finishes a turn or needs you, parley says so out loud, in one short sentence:

> *"api: flaky checkout test fixed with jittered backoff; payment client has the same bug, needs a call."*
>
> *"infra needs you: Claude needs your permission to use Bash"*

Sessions share one voice and wait their turn instead of talking over each other. A local model writes each line and a local voice reads it. No cloud, no extra Claude Code tokens.

**Missed something? Replay it.** `parley tui` lists every line spoken. Pick one to see the full message the session wrote, split into sections. Click any word to hear the line from there.

![parley tui: spoken lines on the left; the selected line's full message on the right, paused mid-sentence with the current word highlighted](docs/img/history.svg)

**Want more than one sentence? Open a thread.** Press `t` on a line and ask a local model about it. The model reads the repo and the session's transcript, read-only, and answers in sections, each with a spoken summary. Nothing goes back into Claude Code or off the Mac.

![a deep-dive thread: the question, the model's thinking and read-only file reads, then an answer in sections with its spoken summary](docs/img/thread.svg)

<sub>Screenshots come from the real TUI with scripted models and made-up sessions; `uv run python scripts/screenshots.py` regenerates them.</sub>

## How it works

- Summaries: MLX + Qwen 3.5, native on the GPU
- Voice: Kokoro or Qwen3-TTS, native on the GPU, one at a time
- Daemon: `parleyd` in Docker
- No data leaves the machine (unless you switch a thread to your own AI gateway); no tokens added to Claude Code

## Requirements

macOS on Apple Silicon (32 GB recommended), with [Homebrew](https://brew.sh), Docker Desktop and Claude Code.

```sh
brew install mpv jq uv espeak-ng
```

- `mpv`: plays every clip through one instance.
- `jq`: parses hook JSON in `parley-hook`.
- `uv`: Python 3.12+ toolchain for the CLI, TUI and the MLX model servers. It downloads its own Python (once, into `uv python dir`), so parley neither needs nor uses a Homebrew Python, and `brew upgrade` can't break it.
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

### Behind a TLS-inspecting proxy

If your network re-signs HTTPS with its own CA (a "man in the middle" proxy), the downloads during install fail with certificate errors. Point parley at that CA before installing, either a PEM file or `keychain` to use the certificates installed in your macOS keychains:

```sh
PARLEY_CA_CERT=~/certs/proxy-ca.pem scripts/install-host.sh
```

The installer keeps the setting in `~/.parley/env` and makes uv, git, pip, Hugging Face, Kokoro's model download and the parleyd image build trust it. The Docker engine pulls base images on its own, so it needs the CA too. With Docker Desktop, trust the CA in Keychain Access and restart Docker Desktop. With Colima, run:

```sh
colima ssh -- sudo sh -c 'cp "$1" /usr/local/share/ca-certificates/parley-ca.crt && update-ca-certificates && systemctl restart docker' sh ~/.parley/certs/parley-ca.crt
```

To stop using it, remove the `PARLEY_CA_CERT` line from `~/.parley/env` and run the installer again.

### Through an SSH bastion

If your network blocks Hugging Face, or its proxy drops the model download (errors such as `UNEXPECTED_EOF_WHILE_READING`), download the models through an SSH host that can reach the internet:

```sh
PARLEY_BASTION=me@bastion.example.com scripts/install-host.sh
```

Any `ssh` destination works, including an alias from `~/.ssh/config` (with its `ProxyJump`, keys and so on). parley opens an `ssh -D` tunnel for the download and closes it afterwards; ssh may ask you to sign in. The bastion needs nothing installed, only SSH with TCP forwarding allowed. The setting is kept in `~/.parley/env`, so `parley models use` uses the tunnel too. It combines with `PARLEY_CA_CERT`, which still covers the other downloads. Check the bastion first with `ssh me@bastion.example.com true`.

To stop using it, remove the `PARLEY_BASTION` line from `~/.parley/env` (an empty `PARLEY_BASTION=` in your shell does not override the file).

Then finish a turn in any new Claude Code session: you hear one line, in a local voice, written by a local model.

| Command | What it does |
| --- | --- |
| `parley status` | One row per piece: the voice, the summary and thread models, parleyd, the forwarder, the player; then disk used by clips, history and logs |
| `parley mute` / `parley unmute` | Quiet; everything stays running and warm |
| `parley stop` / `parley start` | Stop everything to free memory (until the next login), and back |
| `parley restart [piece]` | One of `voice`, `mlx-summary`, `mlx-thread`, `daemon`, `player`, or everything |
| `parley tui` | Replay what was said: the spoken line above the full message in sections, click a word to jump there; `t` opens a deep-dive thread with a local model |
| `parley voice` / `parley voice qwen-0.6b` | See the voice models, or switch to one |
| `parley say` | Speak a test line |
| `parley flush` | Drop every waiting line |
| `parley models` / `parley bench` | See and time the models this Mac can run |
| `parley roots` / `parley roots add FOLDER` / `parley roots rm FOLDER` | The folders deep-dive threads may read, read-only (kept in `~/.parley/roots`) |

Logs are in `~/.parley/logs`: `parleyd.log` (every line spoken or dropped, with the reason), the voice, the summary and thread models, the player. parleyd trims each to its last ~1 MB, hourly.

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

Once installed, the player adds the hooks back within a minute or two if something removes them. To turn that off, which you need if you want `unhooks` to stick, set `PARLEY_ENSURE_HOOKS=off` in `~/.parley/env` and run `parley restart player`.

### Deep-dive threads

In `parley tui`, press `t` on a played line to ask a local model about it. The model reads the repo (read-only) and the session transcript; nothing goes back into Claude Code or off the Mac. The first time a thread needs a folder, parley asks out loud ("parley is requesting permission to read the api folder") and the grant is saved in `~/.parley/roots`. Put your own standing instructions for threads in `~/.parley/thread.md`, or `.parley/thread.md` in a repo.

```sh
parley roots add ~/src/api
parley bench --thread
scripts/dev.sh egress-check
```

`parley bench --thread` times thread models on tool-using questions; `egress-check` shows that parleyd and the model servers have no route off the Mac, and prints a packet-capture command to watch while you use a thread.

#### AI gateway configuration (opt-in)

parley can use models behind an OpenAI-compatible gateway such as LiteLLM, for one thread or for everything. Setup goes in `~/.parley/env`; then run `parley start`:

```sh
export PARLEY_GATEWAY_URL='https://llm.example.com'
export PARLEY_GATEWAY_API_KEY='sk-...'
```

parley asks the gateway which models it serves (`/v1/models`) and what each costs (LiteLLM's `/model/info`), so there is no model list to maintain. `Ctrl+G` opens the picker: **LOCAL** rows are free and stay on the Mac; **GATEWAY** rows show the gateway's price per million tokens and say what will be sent and to which host. A model without a price says "price not listed by the gateway".

- **On the history screen**, `Ctrl+G` picks parley's model. A gateway model there sends every session's text to the gateway: live lines, history summaries, and new threads start on it. If the gateway fails, that line falls back to the local model. The header says `GATEWAY <model> via <host>` while it is on.
- **In a thread**, `Ctrl+G` switches just that thread (escalate for a hard question, then come back). The thread header shows the model, with a red `remote` badge while it runs on the gateway. Its replies are summarized by the same model.

parleyd still has no route out of its own: a `gateway-relay` container reaches only the gateway's host and port, and the key file is readable only by you. `parley status` shows whether the gateway is up and accepts the key. Optional settings: `PARLEY_GATEWAY_MODEL` (where threads start on a Mac with no local thread model), `PARLEY_GATEWAY_MODELS` (show only these models when the gateway lists dozens), `PARLEY_GATEWAY_MAX_WINDOW` (cap on the context window, default 131072).

**Trying it without anything leaving the Mac.** `scripts/litellm-local.sh up` starts a LiteLLM in Docker that serves your local MLX thread model under two names (`qwen-local`, free, and `qwen-pretend-priced`, with a made-up price). LiteLLM sits on an internal network with no route out; two single-target relays connect it to the Mac. `scripts/litellm-local.sh check` proves it can't reach the internet, `scripts/litellm-local.sh env` prints the two `~/.parley/env` lines, and `scripts/litellm-local.sh down` removes it.

`Ctrl+Y` in a thread drafts a conclusion of what the thread decided, ready to paste into the main session.

### Callback for a line

`parley tui` can run a shell function of yours when you press `Enter` on a line, or `Tab` from the list into it. Define it in `~/.zshrc` or `~/.bashrc`. This one jumps to the tmux pane the line came from:

```sh
parley_jump() {
  local pane socket
  pane=$(jq -r '.tmux.pane // empty' <<<"$1")
  socket=$(jq -r '.tmux.socket // empty' <<<"$1")
  [ -z "$pane" ] || tmux -S "$socket" switch-client -t "$pane"
}
```

Then open the settings panel in `parley tui` (`,`), go to `Callback` → `function`, press `Enter` and type `parley_jump`. It applies to the next line, with no restart. (`export PARLEY_CALLBACK=parley_jump` in `~/.parley/env` works too; the panel's value wins.) If you installed parley before callbacks existed, run `scripts/install-host.sh` again first, so the hook records tmux details and `parleyd` keeps them.

The function gets this JSON as `$1` and on stdin:

```json
{"event": "enter", "id": "1764287000123-abc123", "repo": "api", "dir": "/path/to/api", "kind": "stop",
 "text": "api: tests pass.", "claude_session": "abc123",
 "tmux": {"session": "work", "window": "api", "window_index": "2", "pane": "%7", "socket": "/private/tmp/tmux-501/default"}}
```

- `event` is `enter`, `tab` or `new`.
- `dir` is the session's folder; it is empty for a roll-up line.
- `tmux` is `null` outside tmux, for roll-up lines and for lines recorded before callbacks existed.

To run it automatically for every new line, open the settings panel (`,`) and turn `Callback` → `run on new lines` on (off by default). The player then runs it with `"event": "new"`, with the TUI open or closed. If the running player needs a restart first, the TUI says so when you save and offers to restart it. The sample above would then switch panes each time a session finishes; to jump only when you select a line, add this as its first line:

```sh
  [ "$(jq -r .event <<<"$1")" = new ] && return
```

The function runs in an interactive `$SHELL` (bash or zsh; `PARLEY_CALLBACK_SHELL` names another) and is stopped after 10 s. Output and errors go to `~/.parley/logs/callback.log`.

### One folder at a time

Press `b` in `parley tui` to show only the lines from the highlighted line's folder, across Claude sessions. Press `b` again for all lines. After you update, run `scripts/install-host.sh` again so `parleyd` can filter by folder.

### Top, bottom and clearing the list

`gg` and `G` go to the top and bottom of the list, as in vim. `C` clears it: after a `y`, every line that passes the current filters (repo, folder, search) is deleted for good, with its audio. With no filter that is the whole history. Threads are kept, and so is a line still being spoken. After you update, run `scripts/install-host.sh` again so `parleyd` can clear lines.

### Jump the TUI to a session

The other direction: a script moves an open `parley tui` to a session's line.

```bash
parley goto --pane "$TMUX_PANE" --dir "$PWD"
```

Give `--pane`, `--dir` or both. Add `--group` to also show only that folder's lines: with `--dir`, the folder and everything below it; with `--pane` alone, the line's exact folder. `b` shows all lines again. The folder wins over the pane, and a line in a folder below `--dir` counts. The TUI only selects the line: nothing plays and no callback runs.

In tmux, the TUI also sets `@parley_dir` and `@parley_pane` on its own pane to match the selected line, so a script can read them with `tmux display-message -p -t <pane> '#{@parley_dir}'`.

### Choosing the voice model

parley speaks with Kokoro. Qwen3-TTS sounds more natural to some ears and takes longer: about 2.5 s to make a line on an M1 Max, against 0.5 s.

```sh
parley voice
parley voice qwen-0.6b
parley voice kokoro
```

The first shows what is installed and in use. The others switch, or use the settings panel in `parley tui` (`,`, `voice model`). Only the chosen model runs: switching stops one server, then starts the other on the same port, and the macOS voice speaks any line in between. If the new one doesn't start, parley goes back to the one before. The first switch to a Qwen model downloads it (3.3 GB for `qwen-0.6b`, 4.4 GB for `qwen-1.7b`) and needs `ffmpeg` (`brew install ffmpeg`).

Each model keeps its own voice; pick it in the settings panel's `voice` row. Qwen's English ones are `aiden` (the default) and `ryan`.

After you update parley, run `scripts/install-host.sh` again before the first switch. `scripts/voice-switch-test.sh` then checks a switch both ways on your Mac.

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

With the installed parley, add the line to `~/.parley/env` instead (for example `export PARLEY_KOKORO_DEVICE=cpu`) and run `parley restart voice`; the launchd agent reads that file. `scripts/dev.sh run` prints the device it started Kokoro on.

## Status

Building: M0–M8 done (installer, login agents, `parley` command, queue, summary model, Kokoro voice, history and replay TUI, deep-dive threads). Next: threads UX and the AI gateway (M9). See [docs/design.md](docs/design.md) for the architecture and build plan.
