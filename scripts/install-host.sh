#!/usr/bin/env bash
# parley installer for macOS on Apple Silicon. Safe to run again (it updates in place).
#
#   scripts/install-host.sh              install or update, then start everything
#   scripts/install-host.sh --yes        same, accepting the recommended model without asking
#   scripts/install-host.sh --uninstall  stop everything, remove the agents, hooks and the parley command
#                                        (keeps ~/.parley: models, Kokoro, history; delete it yourself)
#
# What it touches outside ~/.parley: the hook entries in ~/.claude/settings.json
# (backup kept), symlinks in ~/Library/LaunchAgents, and the `parley` command
# installed with `uv tool` (~/.local/bin/parley).
set -euo pipefail

repo="$(cd "$(dirname "$0")/.." && pwd)"
parley_home="${PARLEY_HOME:-$HOME/.parley}"
agents=(daemon kokoro mlx-summary mlx-thread player)
launch_agents="$HOME/Library/LaunchAgents"
yes=""

say() { printf '\n==> %s\n' "$*"; }
die() { echo "install-host: $*" >&2; exit 1; }

case "${1:-}" in
  --yes | -y) yes=1 ;;
  --uninstall)
    say "Stopping parley"
    command -v parley >/dev/null && parley stop >/dev/null 2>&1 || true
    for a in "${agents[@]}"; do
      launchctl bootout "gui/$(id -u)/com.parley.$a" 2>/dev/null || true
      rm -f "$launch_agents/com.parley.$a.plist"
    done
    (cd "$repo" && docker compose down 2>/dev/null) || true
    say "Removing hooks"
    "$repo/scripts/dev.sh" unhooks
    say "Removing the parley command"
    uv tool uninstall parley 2>/dev/null || true
    echo "Done. ~/.parley is kept (models, Kokoro, history); remove it with: rm -rf $parley_home"
    exit 0
    ;;
  "") ;;
  *) sed -n '2,8p' "$0" | sed 's/^# \{0,1\}//'; exit 2 ;;
esac

say "Checking requirements"
[ "$(uname -s)-$(uname -m)" = Darwin-arm64 ] || die "parley needs macOS on Apple Silicon"
missing=()
for t in mpv jq uv espeak-ng git curl docker; do command -v "$t" >/dev/null || missing+=("$t"); done
if [ ${#missing[@]} -gt 0 ]; then
  echo "Missing: ${missing[*]}"
  echo "Install with: brew install mpv jq uv espeak-ng   (and Docker Desktop or Colima for docker)"
  exit 1
fi
docker info >/dev/null 2>&1 || die "Docker isn't running: start Colima (colima start) or Docker Desktop, then run this again"
if command -v colima >/dev/null && docker context show 2>/dev/null | grep -q colima; then
  brew services list 2>/dev/null | grep -q '^colima.*started' ||
    echo "Note: Colima doesn't start at login yet. For parley to start at login: brew services start colima"
fi
if curl -s -f -m 1 "http://127.0.0.1:${PARLEY_PORT:-7777}/health" >/dev/null &&
  ! (cd "$repo" && docker compose ps --status running --services 2>/dev/null | grep -q parleyd); then
  die "a development parley (scripts/dev.sh run) is running; stop it with Ctrl-C first"
fi
echo "ok"

mkdir -p "$parley_home"/{bin,logs,launchd,data}

say "Kokoro voice"
if [ -x "$parley_home/kokoro/.venv/bin/python" ]; then echo "already installed"; else "$repo/scripts/dev.sh" kokoro-install; fi

say "Summary model"
cd "$repo" && uv sync -q
if [ ! -x "$parley_home/mlx/bin/mlx_lm.server" ]; then
  # Only the runtime here; the model is chosen and downloaded below.
  "$repo/scripts/dev.sh" mlx-install --runtime-only
fi
[ -x "$parley_home/mlx/bin/mlx_lm.server" ] || die "MLX install failed (see scripts/dev.sh mlx-install)"
current="$(uv run --quiet python -c 'from pathlib import Path; from parley import models; import os; print(models.read_env(Path(os.environ.get("PARLEY_HOME") or Path.home() / ".parley")).get("PARLEY_MODEL", ""))')"
if [ -n "$current" ]; then
  model="$current"
  echo "keeping your choice: $model"
else
  recommended="$(uv run --quiet python -c 'from parley import models; print(models.recommend(models.detect().memory_gb).summary)')"
  uv run --quiet parley models | sed -n '1,3p'
  model="$recommended"
  if [ -z "$yes" ] && [ -t 0 ]; then
    read -r -p "Use $recommended for summaries? [Y/n or another repo id] " answer
    case "$answer" in "" | y | Y | yes) ;; n | N | no) die "stopped; run scripts/install-host.sh again and enter a repo id at this prompt";; *) model="$answer" ;; esac
  fi
fi
thread="$(uv run --quiet python -c 'from pathlib import Path; from parley import models; import os; print(models.read_env(Path(os.environ.get("PARLEY_HOME") or Path.home() / ".parley")).get("PARLEY_THREAD_MODEL", ""))')"
if [ -n "$thread" ]; then
  echo "keeping your thread model: $thread"
else
  thread="$(uv run --quiet python -c 'from parley import models; print(models.recommend(models.detect().memory_gb).thread)')"
  if [ -z "$yes" ] && [ -t 0 ]; then
    read -r -p "Use $thread for deep-dive threads? [Y/n, off, or another repo id] " answer
    case "$answer" in "" | y | Y | yes) ;; n | N | no) thread="off" ;; *) thread="$answer" ;; esac
  fi
fi
uv run --quiet parley models use --summary "$model" --thread "$thread"

say "parley command"
uv tool install --quiet --force --editable "$repo"
command -v parley >/dev/null || echo "Note: add ~/.local/bin to your PATH to use the parley command (uv tool update-shell)"

say "Host scripts and settings"
for f in parley-hook parley-player parley-service; do install -m 755 "$repo/host/$f" "$parley_home/bin/$f"; done
uv run --quiet python - "$repo" <<'PY'
import os, sys
from pathlib import Path
from parley import models
home = Path(os.environ.get("PARLEY_HOME") or Path.home() / ".parley")
models.write_env(home, {"PARLEY_REPO": sys.argv[1]})
PY
echo "~/.parley/env: $(grep -c '^export' "$parley_home/env") settings"

say "Claude Code hooks"
PARLEY_HOOK_PATH="$parley_home/bin/parley-hook" "$repo/scripts/dev.sh" hooks

say "Login agents"
path="/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin"
mkdir -p "$launch_agents"
# The thread server gets its own agent only when it has its own model (not off, not
# shared with the summary server on the 16 GB tier).
if [ "$thread" = "off" ] || [ "$thread" = "$model" ]; then
  launchctl bootout "gui/$(id -u)/com.parley.mlx-thread" 2>/dev/null || true
  rm -f "$launch_agents/com.parley.mlx-thread.plist"
  agents=(daemon kokoro mlx-summary player)
fi
for a in "${agents[@]}"; do
  src="$repo/host/com.parley.$a.plist"
  dst="$parley_home/launchd/com.parley.$a.plist"
  sed -e "s#@HOME@#$HOME#g" -e "s#@PARLEY_HOME@#$parley_home#g" -e "s#@PATH@#$path#g" "$src" >"$dst"
  plutil -lint -s "$dst"
  # Reload so an updated plist takes effect.
  launchctl bootout "gui/$(id -u)/com.parley.$a" 2>/dev/null || true
  ln -sf "$dst" "$launch_agents/com.parley.$a.plist"
done
echo "installed: ${agents[*]} (start at login; logs in $parley_home/logs)"
uv run --quiet python -c 'import os; from pathlib import Path; from parley import roots; print("thread folder mounts:", roots.write_override(Path(os.environ.get("PARLEY_HOME") or Path.home() / ".parley")))'

say "Starting parley"
if command -v parley >/dev/null; then parley start; else "$HOME/.local/bin/parley" start; fi

cat <<EOF

parley is installed and running. Finish a turn in any new Claude Code session to hear it.
  parley status       what's running
  parley mute         quiet, everything stays warm
  parley stop         free the memory until the next login or 'parley start'
EOF
