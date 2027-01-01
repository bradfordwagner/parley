#!/usr/bin/env bash
# Development helper until M6 ships the real installer (scripts/install-host.sh).
#
#   scripts/dev.sh hooks     add parley's Claude Code hooks (points at this checkout)
#   scripts/dev.sh unhooks   remove them again
#   scripts/dev.sh kokoro-install   install parley's own Kokoro into ~/.parley/kokoro (once; ~1.3 GB)
#   scripts/dev.sh mlx-install      install MLX and the summary model into ~/.parley (once; ~3 GB)
#   scripts/dev.sh qwen-install     install Qwen3-TTS's runtime into ~/.parley/qwen (`parley voice qwen-0.6b` does this and downloads the model)
#   scripts/dev.sh run       run the summary model and the picked voice (if installed), parleyd and the player; Ctrl-C stops all
#   scripts/dev.sh kokoro    run only Kokoro in this terminal (to test the say fallback, Ctrl-C it)
#   scripts/dev.sh kokoro-bench [DEVICE...]   time Kokoro per device (default: mps cpu) to pick PARLEY_KOKORO_DEVICE
#   scripts/dev.sh say TEXT  queue a line as if a session had finished (needs `run`)
#   scripts/dev.sh burst [N] queue N sessions finishing at once (default 3; over 4 waiting become one roll-up)
#   scripts/dev.sh egress-check   prove parley's pieces have no route off the Mac (M8 Done-when)
set -euo pipefail

repo="$(cd "$(dirname "$0")/.." && pwd)"
# Build every venv on a uv-managed Python. A venv links to its interpreter, and
# `brew upgrade` / `brew cleanup` delete old Homebrew Pythons, which leaves the
# venv (and the launchd service on it) dead with "bad interpreter".
export UV_MANAGED_PYTHON=1
settings="$HOME/.claude/settings.json"
hook="${PARLEY_HOOK_PATH:-$repo/host/parley-hook}"   # the installer points hooks at ~/.parley/bin instead

parley_home="${PARLEY_HOME:-$HOME/.parley}"
# ~/.parley/env is written by `parley models use` and the installer. Load it before
# anything reads PARLEY_*, as host/parley-service does; a value already exported in
# this shell wins over the file.
if [ -f "$parley_home/env" ]; then
  saved="$(for v in ${!PARLEY_@}; do declare -p "$v"; done)"  # declare -p keeps multi-line values (PARLEY_CA_PEM) whole
  . "$parley_home/env"
  eval "$saved"
fi
# A TLS-inspecting proxy's CA (PARLEY_CA_CERT): the install commands write the bundle,
# everything that downloads trusts it.
. "$repo/host/parley-ca"
parley_ca_env "$parley_home"
kokoro_dir="$parley_home/kokoro"
kokoro_tag="v0.10.0"   # Kokoro-FastAPI release, pinned; bump deliberately
kokoro_port="${PARLEY_KOKORO_PORT:-8890}"
kokoro_health="http://127.0.0.1:$kokoro_port/health"
# Where Kokoro runs, in PyTorch's device names: mps (Apple Silicon GPU, the default),
# cpu, cuda (NVIDIA) or rocm (AMD). See "Where Kokoro runs" in the README.
kokoro_device="${PARLEY_KOKORO_DEVICE:-mps}"
torch_device="$kokoro_device"
case "$kokoro_device" in
  mps | cpu) kokoro_extra=cpu ;;   # macOS PyTorch wheels include the Apple GPU (MPS) backend
  cuda) kokoro_extra=gpu ;;        # Linux + NVIDIA: CUDA build of PyTorch
  rocm) kokoro_extra=rocm; torch_device=cuda ;;  # Linux + AMD: ROCm build; PyTorch names ROCm GPUs "cuda"
  *) kokoro_extra= ;;   # rejected by need_device, only by the commands that start or install Kokoro
esac
need_device() {
  [ -n "$kokoro_extra" ] || { echo "PARLEY_KOKORO_DEVICE must be mps, cpu, cuda or rocm (got: $kokoro_device)" >&2; exit 2; }
}

# Run parley's Kokoro in the foreground: the same script the launchd agent uses.
run_kokoro() { exec "$repo/host/parley-service" kokoro; }
# The picked voice model (`parley voice`), Qwen's server from this checkout.
run_voice() { PARLEY_REPO="$repo" exec "$repo/host/parley-service" voice; }

# Qwen3-TTS's runtime, pinned; bump deliberately. The date keeps what they pull in to the versions
# they were tried with.
qwen_dir="$parley_home/qwen"
qwen_packages=("mlx-audio==0.6.13" "mlx==0.33.0")
qwen_before="2026-12-25T00:00:00Z"

# Summary model: parley's own mlx_lm.server, one model per process (see design doc, "Why MLX").
mlx_dir="$parley_home/mlx"
mlx_version="0.32.2"   # mlx-lm release, pinned; bump deliberately
summary_model="${PARLEY_MODEL:-mlx-community/Qwen3.5-4B-MLX-4bit}"
summary_port="${PARLEY_SUMMARY_PORT:-8891}"
summary_health="http://127.0.0.1:$summary_port/v1/models"
thread_model="${PARLEY_THREAD_MODEL:-off}"
thread_port="${PARLEY_THREAD_PORT:-8892}"
thread_health="http://127.0.0.1:$thread_port/v1/models"
export HF_HOME="$parley_home/models"

# Run the summary model server in the foreground: the same script the launchd agent uses.
run_mlx() { PARLEY_MODEL="$1" PARLEY_SUMMARY_PORT="$2" exec "$repo/host/parley-service" mlx-summary; }

# Download a model into ~/.parley/models (HF_HOME) with the MLX environment's Hugging Face client.
fetch_model() {
  "$mlx_dir/bin/python" -c 'import sys; from huggingface_hub import snapshot_download; print(snapshot_download(sys.argv[1]))' "$1"
}

need() { command -v "$1" >/dev/null || { echo "missing: $1 (see README, Requirements)" >&2; exit 1; }; }

# True when a venv's Python runs and is one uv manages. A venv built before UV_MANAGED_PYTHON
# still links to Homebrew's Python and is rebuilt, so `brew cleanup` cannot break it later.
managed_python() {
  local base; base="$("$1" -c 'import sys; print(sys.base_prefix)' 2>/dev/null)" || return 1
  case "$base" in "$(uv python dir)"/*) return 0 ;; *) return 1 ;; esac
}

# Remove parley-hook commands from a hook event's matcher groups. Other hooks in the
# same group are kept; a group is dropped only once nothing is left in it.
drop='def drop: map(if (.hooks | type) == "array"
                then .hooks |= map(select((.command // "") | test("parley-hook") | not))
                  | select(.hooks | length > 0)
                else . end);'

# Write through the path so a symlinked settings.json (dotfiles) stays a symlink.
install_settings() { cat "$settings.tmp" >"$settings" && rm -f "$settings.tmp"; }

case "${1:-}" in
  hooks)
    need jq
    mkdir -p "$(dirname "$settings")"
    [ -f "$settings" ] || echo '{}' >"$settings"
    cp "$settings" "$settings.bak-parley"
    jq --arg h "$hook" "$drop"'
      .hooks.Stop = ((.hooks.Stop // []) | drop) + [{"matcher": "", "hooks": [{"type": "command", "command": ($h + " stop")}]}]
      | .hooks.Notification = ((.hooks.Notification // []) | drop)
          + [{"matcher": "permission_prompt|elicitation_dialog", "hooks": [{"type": "command", "command": ($h + " notify")}]}]
    ' "$settings.bak-parley" >"$settings.tmp"
    # Separate lines, not `jq ... && install_settings`: set -e ignores a failure on
    # the left of &&, which would print the success message below with nothing changed.
    install_settings
    echo "parley hooks installed in $settings (backup: $settings.bak-parley)"
    ;;
  unhooks)
    need jq
    [ -f "$settings" ] || exit 0
    cp "$settings" "$settings.bak-parley"
    jq "$drop"'
        if (.hooks | type) == "object"
        then .hooks |= with_entries(if (.value | type) == "array" then .value |= drop | select(.value | length > 0) else . end)
        else . end' \
      "$settings.bak-parley" >"$settings.tmp"
    install_settings
    echo "parley hooks removed from $settings (backup: $settings.bak-parley)"
    ;;
  mlx-install)
    need uv
    [ "$(uname -s)-$(uname -m)" = Darwin-arm64 ] || { echo "MLX needs a Mac with Apple Silicon" >&2; exit 1; }
    parley_ca_build "$parley_home"; parley_ca_env "$parley_home"
    echo "Installing mlx-lm $mlx_version into $mlx_dir..."
    managed_python "$mlx_dir/bin/python" || uv venv -q --clear --python 3.12 "$mlx_dir"
    VIRTUAL_ENV="$mlx_dir" uv pip install -q "mlx-lm==$mlx_version"
    if [ "${2:-}" = --runtime-only ]; then echo "MLX installed (no model downloaded)"; exit 0; fi
    echo "Downloading $summary_model into $HF_HOME (about 3 GB for the default)..."
    fetch_model "$summary_model" >/dev/null
    echo "Summary model ready. scripts/dev.sh run starts it on port $summary_port."
    ;;
  qwen-install)
    need uv
    [ "$(uname -s)-$(uname -m)" = Darwin-arm64 ] || { echo "MLX needs a Mac with Apple Silicon" >&2; exit 1; }
    parley_ca_build "$parley_home"; parley_ca_env "$parley_home"
    echo "Installing ${qwen_packages[*]} into $qwen_dir..."
    managed_python "$qwen_dir/bin/python" || uv venv -q --clear --python 3.12 "$qwen_dir"
    VIRTUAL_ENV="$qwen_dir" uv pip install -q --exclude-newer "$qwen_before" "${qwen_packages[@]}"
    ;;
  kokoro-install)
    need_device; need git; need uv
    command -v espeak-ng >/dev/null || { echo "missing: espeak-ng (brew install espeak-ng)" >&2; exit 1; }
    parley_ca_build "$parley_home"; parley_ca_env "$parley_home"
    if [ -d "$kokoro_dir/.git" ]; then
      git -C "$kokoro_dir" fetch -q --depth 1 origin tag "$kokoro_tag"
      git -C "$kokoro_dir" -c advice.detachedHead=false checkout -q "$kokoro_tag"
    else
      mkdir -p "$parley_home"
      git -c advice.detachedHead=false clone -q --depth 1 --branch "$kokoro_tag" \
        https://github.com/remsky/Kokoro-FastAPI.git "$kokoro_dir"
    fi
    cd "$kokoro_dir"
    echo "Installing Kokoro-FastAPI $kokoro_tag into $kokoro_dir for $kokoro_device (PyTorch + model, ~1.3 GB on a Mac)..."
    uv sync -q --frozen --extra "$kokoro_extra"   # PyTorch build for PARLEY_KOKORO_DEVICE
    uv run --no-sync python docker/scripts/download_model.py --output api/src/models/v1_0
    echo "Kokoro installed. Start it with: scripts/dev.sh run   (or scripts/dev.sh kokoro)"
    ;;
  kokoro-bench)
    shift
    need curl; need perl
    [ -x "$kokoro_dir/.venv/bin/python" ] || { echo "Kokoro is not installed: scripts/dev.sh kokoro-install" >&2; exit 1; }
    devices=("$@"); [ ${#devices[@]} -gt 0 ] || devices=(mps cpu)
    rounds="${PARLEY_BENCH_ROUNDS:-3}"
    sentences=(
      "api: all forty two tests pass and the branch is ready for review."
      "web: I need your approval to run the database migration before I continue."
      "dotfiles: fixed the off by one in the pager."
      "parley: deployed to staging and the smoke tests are green, then promoting tomorrow."
    )
    bench_port=$((kokoro_port + 7))   # never the Kokoro parley is using
    if curl -s -f -m 1 "http://127.0.0.1:$bench_port/health" >/dev/null; then
      echo "port $bench_port already answers (a Kokoro left from an earlier bench?); stop it first" >&2; exit 1
    fi
    kpid=
    # Stop the temporary Kokoro however the bench ends (error, Ctrl-C), so none is left behind.
    trap '[ -z "$kpid" ] || kill "$kpid" 2>/dev/null || true' EXIT
    trap 'exit 130' INT TERM
    now() { perl -MTime::HiRes=time -e 'printf "%.2f", time'; }
    echo "Timing Kokoro on: ${devices[*]}  ($rounds rounds x ${#sentences[@]} sentences each, after one warm-up)"
    echo "Close or note GPU-heavy apps first: they slow mps/cuda/rocm a lot and the result reflects them."
    echo
    printf '%-6s %8s %8s %8s %8s\n' device start median best worst
    best_dev=""; best_med=""
    for dev in "${devices[@]}"; do
      case "$dev" in mps | cpu | cuda | rocm) ;; *) echo "skip $dev: must be mps, cpu, cuda or rocm" >&2; continue ;; esac
      t0=$(now)
      ( export PARLEY_KOKORO_DEVICE="$dev" PARLEY_KOKORO_PORT="$bench_port"; run_kokoro ) >/dev/null 2>&1 &
      kpid=$!
      ok=
      for _ in $(seq 300); do
        kill -0 $kpid 2>/dev/null || break
        curl -s -f -m 1 "http://127.0.0.1:$bench_port/health" >/dev/null && { ok=1; break; }
        sleep 0.2
      done
      if [ -z "$ok" ]; then
        printf '%-6s %8s   (did not start: is PyTorch installed for %s? see README)\n' "$dev" "-" "$dev"
        kill $kpid 2>/dev/null; wait $kpid 2>/dev/null || true; kpid=; continue
      fi
      start=$(perl -e 'printf "%.2f", $ARGV[0] - $ARGV[1]' "$(now)" "$t0")
      req() {
        curl -s -o /dev/null -w '%{time_total}' "http://127.0.0.1:$bench_port/dev/captioned_speech" \
          -H 'Content-Type: application/json' \
          -d "{\"model\":\"kokoro\",\"voice\":\"${PARLEY_VOICE:-af_heart}\",\"input\":\"$1\",\"response_format\":\"mp3\",\"stream\":false}"
      }
      req "warm up" >/dev/null
      times=()
      for _ in $(seq "$rounds"); do for line in "${sentences[@]}"; do times+=("$(req "$line")"); done; done
      kill $kpid 2>/dev/null; wait $kpid 2>/dev/null || true; kpid=
      read -r med lo hi < <(printf '%s\n' "${times[@]}" | sort -n | awk '{a[NR]=$1} END {print a[int((NR+1)/2)], a[1], a[NR]}')
      printf '%-6s %7.1fs %7.2fs %7.2fs %7.2fs\n' "$dev" "$start" "$med" "$lo" "$hi"
      if [ -z "$best_med" ] || awk -v a="$med" -v b="$best_med" 'BEGIN{exit !(a<b)}'; then best_dev=$dev; best_med=$med; fi
    done
    echo
    if [ -n "$best_dev" ]; then
      echo "Fastest typical time (median): $best_dev. To use it:  export PARLEY_KOKORO_DEVICE=$best_dev"
      echo "A worst time far above the median means the device is shared or busy; cpu is the steady choice then."
    fi
    ;;
  kokoro)
    need_device
    if curl -s -f -m 1 "$kokoro_health" >/dev/null; then
      echo "Kokoro is already running on port $kokoro_port" >&2; exit 1
    fi
    echo "Kokoro starting on 127.0.0.1:$kokoro_port ($kokoro_device; first start loads the model, ~10-30 s). Ctrl-C to stop."
    run_kokoro
    ;;
  run)
    need_device; need uv; need jq; need curl
    cd "$repo"
    uv sync -q
    # Stop everything this script started (parleyd, the player, its curl) on exit.
    trap 'trap - EXIT INT TERM; kill $(jobs -p) 2>/dev/null; wait 2>/dev/null; echo; echo "parley stopped"' EXIT INT TERM
    health="http://127.0.0.1:${PARLEY_PORT:-7777}/health"
    # A second `run` would start a second player against the first parleyd, and two
    # players speak the same line at once. Refuse instead.
    if curl -s -f -m 1 "$health" >/dev/null; then
      echo "parleyd is already running on port ${PARLEY_PORT:-7777}; stop that one first" >&2
      exit 1
    fi
    if curl -s -f -m 1 "$summary_health" >/dev/null; then
      echo "Summary model already running on port $summary_port; using it"
    elif [ -x "$mlx_dir/bin/mlx_lm.server" ]; then
      mkdir -p "$parley_home/logs"
      (run_mlx "$summary_model" "$summary_port") >>"$parley_home/logs/mlx-summary.log" 2>&1 &
      echo "Summary model $summary_model starting on port $summary_port (log: $parley_home/logs/mlx-summary.log); lines use plain trim until it is ready"
    else
      echo "MLX not installed (scripts/dev.sh mlx-install); lines use plain trim"
    fi
    if [ "$thread_model" = "off" ] || [ "$thread_model" = "$summary_model" ]; then
      echo "Thread model: $([ "$thread_model" = off ] && echo "off" || echo "shares the summary server")"
    elif curl -s -f -m 1 "$thread_health" >/dev/null; then
      echo "Thread model already running on port $thread_port; using it"
    elif [ -x "$mlx_dir/bin/mlx_lm.server" ]; then
      mkdir -p "$parley_home/logs"
      (PARLEY_THREAD_MODEL="$thread_model" PARLEY_THREAD_PORT="$thread_port" exec "$repo/host/parley-service" mlx-thread) \
        >>"$parley_home/logs/mlx-thread.log" 2>&1 &
      echo "Thread model $thread_model starting on port $thread_port (log: $parley_home/logs/mlx-thread.log)"
    fi
    if curl -s -f -m 1 "$kokoro_health" >/dev/null; then
      echo "A voice server is already running on port $kokoro_port; using it"
    else
      voice_model="$(cat "$parley_home/data/voice-model" 2>/dev/null || true)"
      case "$voice_model" in qwen-0.6b | qwen-1.7b) ;; *) voice_model=kokoro ;; esac  # as parley-service reads it
      voice_python="$kokoro_dir/.venv/bin/python"
      [ "$voice_model" = kokoro ] || voice_python="$qwen_dir/bin/python"
      if [ -x "$voice_python" ]; then
        mkdir -p "$parley_home/logs"
        (run_voice) >>"$parley_home/logs/voice.log" 2>&1 &
        echo "Voice $voice_model starting on port $kokoro_port (log: $parley_home/logs/voice.log); lines use say until it is ready"
      else
        echo "Voice $voice_model not installed (uv run parley voice $voice_model); lines use say"
      fi
    fi
    "$repo/.venv/bin/parleyd" &
    parleyd_pid=$!
    up=
    for _ in $(seq 50); do
      kill -0 "$parleyd_pid" 2>/dev/null || { echo "parleyd exited during start-up" >&2; exit 1; }
      curl -s -f -m 1 "$health" >/dev/null && { up=1; break; }
      sleep 0.1
    done
    [ -n "$up" ] || { echo "parleyd did not answer on $health" >&2; exit 1; }
    PARLEY_BIN="$repo/.venv/bin/parley" "$repo/host/parley-player" &
    echo "parley running: finish a Claude Code turn to hear it. Ctrl-C to stop."
    wait
    ;;
  burst)
    need jq; need curl
    n="${2:-3}"
    case "$n" in '' | *[!0-9]* | 0*) echo "burst takes a number of sessions, e.g. scripts/dev.sh burst 6" >&2; exit 2 ;; esac
    names=(api web dotfiles infra notes blog docs site cli tui)
    pids=()
    for i in $(seq 1 "$n"); do
      r="${names[$(( (i - 1) % ${#names[@]} ))]}"
      [ "$i" -gt "${#names[@]}" ] && r="$r$i"
      jq -n --arg r "$r" '{session: $r, repo: $r, kind: "stop", text: ("## Done\nThe " + $r + " tests pass in `pytest`.")}' |
        curl -s -f -m 2 -X POST "http://127.0.0.1:${PARLEY_PORT:-7777}/enqueue" -H 'Content-Type: application/json' --data-binary @- -o /dev/null &
      pids+=($!)
    done
    failed=0
    for p in "${pids[@]}"; do wait "$p" || failed=1; done
    if [ "$failed" = 0 ]; then echo "queued $n sessions"; else echo "parleyd is not running (scripts/dev.sh run)" >&2; exit 1; fi
    ;;
  egress-check)
    # 1. parleyd's container: the internet and the host's other ports must be unreachable;
    #    only the forwarder's allowlisted ports answer.
    need docker
    probe='import socket,sys
def ok(h,p):
    s=socket.socket(); s.settimeout(3)
    try: s.connect((h,p)); return True
    except OSError: return False
    finally: s.close()
for h,p in [("1.1.1.1",443),("huggingface.co",443),("host.docker.internal",22)]:
    print(("REACHABLE " if ok(h,p) else "blocked   ")+f"{h}:{p}")
for p in (8890,8891,8892):
    print(("open      " if ok("forwarder",p) else "closed    ")+f"forwarder:{p}")'
    echo "From inside parleyd:"
    out="$(docker compose -f "$repo/compose.yaml" --project-directory "$repo" exec -T parleyd python -c "$probe")"
    echo "$out"
    bad=0
    echo "$out" | grep -q '^REACHABLE' && bad=1
    # 2. The native pieces: listening on 127.0.0.1 only, and no connections to anything else.
    echo
    echo "Native model and voice servers (listeners, then any non-local connections):"
    for port in "$kokoro_port" "$summary_port" "$thread_port"; do
      pid="$(lsof -nP -t -iTCP:"$port" -sTCP:LISTEN 2>/dev/null | head -1 || true)"
      [ -n "$pid" ] || { echo "  port $port: nothing listening"; continue; }
      lsof -nP -a -p "$pid" -iTCP -sTCP:LISTEN | awk 'NR>1 {print "  pid '"$pid"' listens on " $9}'
      remote="$(lsof -nP -a -p "$pid" -i 2>/dev/null | awk 'NR>1 && $9 ~ /->/ && $9 !~ /->127\.0\.0\.1:/ && $9 !~ /->\[::1\]:/ {print "  pid '"$pid"' CONNECTED " $9}')"
      [ -z "$remote" ] || { echo "$remote"; bad=1; }
      lsof -nP -a -p "$pid" -iTCP -sTCP:LISTEN | awk 'NR>1 && $9 !~ /^127\.0\.0\.1:/ && $9 !~ /^\[::1\]:/ {exit 1}' || { echo "  pid $pid listens beyond loopback"; bad=1; }
    done
    echo
    echo "For a packet capture while you use a thread (needs sudo; Ctrl-C to stop), run:"
    echo "  sudo tcpdump -nn -i pktap,all -k NP 'not (host 127.0.0.1 or host ::1)' | grep -Ei 'python|mlx|socat|com.docker|vpnkit|colima'"
    echo "No lines from parley's processes means nothing left the Mac."
    [ "$bad" = 0 ] && echo "egress-check: OK, no route out" || { echo "egress-check: FAILED (see above)" >&2; exit 1; }
    ;;
  say)
    shift
    need jq; need curl
    jq -n --arg t "$*" '{session:"dev", repo:"parley", kind:"stop", text:$t}' |
      curl -s -f -m 2 -X POST "http://127.0.0.1:${PARLEY_PORT:-7777}/enqueue" -H 'Content-Type: application/json' --data-binary @- >/dev/null &&
      echo "queued" || { echo "parleyd is not running (scripts/dev.sh run)" >&2; exit 1; }
    ;;
  *)
    sed -n '2,14p' "$0" | sed 's/^# \{0,1\}//'
    exit 2
    ;;
esac
