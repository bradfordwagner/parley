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
export UV_MANAGED_PYTHON=1  # venvs survive Homebrew removing a Python (see scripts/dev.sh)
parley_home="${PARLEY_HOME:-$HOME/.parley}"
agents=(daemon kokoro mlx-summary mlx-thread player)  # kokoro: the voice slot, whichever model is picked (`parley voice`)
launch_agents="$HOME/Library/LaunchAgents"
yes=""

say() { printf '\n==> %s\n' "$*"; }
die() { echo "install-host: $*" >&2; exit 1; }
# True when a venv's Python runs and is one uv manages (same check as scripts/dev.sh): a venv
# from an older install still on Homebrew's Python is rebuilt, so `brew cleanup` cannot break it.
managed_python() {
  local base; base="$("$1" -c 'import sys; print(sys.base_prefix)' 2>/dev/null)" || return 1
  case "$base" in "$(uv python dir)"/*) return 0 ;; *) return 1 ;; esac
}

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
    rm -f "$parley_home/bin/parley-hook"   # or a later `parley player` would add the hooks back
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

# ~/.parley/env, as the launch agents read it; a PARLEY_* value exported in this shell wins.
if [ -f "$parley_home/env" ]; then
  saved="$(for v in ${!PARLEY_@}; do declare -p "$v"; done)"  # declare -p keeps multi-line values (PARLEY_CA_PEM) whole
  . "$parley_home/env"
  eval "$saved"
fi

say "Certificates"
# Behind a TLS-inspecting proxy every download below needs the proxy's CA: see host/parley-ca.
. "$repo/host/parley-ca"
# Stored in ~/.parley/env and read later from other folders: keep an absolute path.
case "${PARLEY_CA_CERT:-}" in
  "" | keychain | /*) ;;
  "~" | "~/"*) export PARLEY_CA_CERT="$HOME${PARLEY_CA_CERT#\~}" ;;
  *) export PARLEY_CA_CERT="$PWD/$PARLEY_CA_CERT" ;;
esac
parley_ca_build "$parley_home" || die "fix PARLEY_CA_CERT (a PEM file, or keychain) and run this again"
parley_ca_env "$parley_home"
if [ -n "${PARLEY_CA_CERT:-}" ]; then
  echo "trusting the CA in ${PARLEY_CA_CERT} ($(grep -c -- '-----BEGIN CERTIFICATE-----' "$parley_home/certs/parley-ca.crt") certificates)"
else
  echo "system roots only (set PARLEY_CA_CERT behind a TLS-inspecting proxy)"
fi
if [ -n "${PARLEY_BASTION:-}" ]; then
  echo "models download through an SSH tunnel to ${PARLEY_BASTION} (ssh may ask you to sign in)"
fi

say "Kokoro voice"
if managed_python "$parley_home/kokoro/.venv/bin/python"; then echo "already installed"; else "$repo/scripts/dev.sh" kokoro-install; fi

say "Summary model"
cd "$repo" && uv sync -q
# Check that the venv's Python runs and is uv-managed, not just that the script exists: a venv
# whose interpreter was removed still has an executable mlx_lm.server.
if ! managed_python "$parley_home/mlx/bin/python" || [ ! -x "$parley_home/mlx/bin/mlx_lm.server" ]; then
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
install -m 644 "$repo/host/parley-ca" "$parley_home/bin/parley-ca"
for f in parley-hook parley-player parley-service; do install -m 755 "$repo/host/$f" "$parley_home/bin/$f"; done
uv run --quiet python - "$repo" <<'PY'
import os, sys
from pathlib import Path
from parley import models
home = Path(os.environ.get("PARLEY_HOME") or Path.home() / ".parley")
updates = {"PARLEY_REPO": sys.argv[1]}
for key in ("PARLEY_CA_CERT", "PARLEY_BASTION"):
    if os.environ.get(key):
        updates[key] = os.environ[key]  # kept for later runs, `parley models use` and the agents
models.write_env(home, updates)
PY
# The env file sourced above may name an older checkout; `parley start` below reads this one.
export PARLEY_REPO="$repo"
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

say "Container images"
# Pulled and built here, not inside `parley start`, so a certificate error says what to do.
if ! out="$(cd "$repo" && docker compose pull --quiet --ignore-buildable 2>&1 && docker compose build --quiet 2>&1)"; then
  echo "$out" | tail -n 5
  if echo "$out" | grep -qiE 'x509|certificate'; then
    cat <<EOF

The Docker engine does not trust your proxy's CA. Set PARLEY_CA_CERT (see the README,
"Behind a TLS-inspecting proxy"), run this installer again, then add the CA to the engine:
  Colima:          colima ssh -- sudo sh -c 'cp "\$1" /usr/local/share/ca-certificates/parley-ca.crt && update-ca-certificates && systemctl restart docker' sh $parley_home/certs/parley-ca.crt
  Docker Desktop:  trust the CA in Keychain Access (System keychain, Always Trust), then restart Docker Desktop
EOF
  fi
  die "pulling or building the container images failed"
fi
echo "ok"

say "Starting parley"
if command -v parley >/dev/null; then parley start; else "$HOME/.local/bin/parley" start; fi

cat <<EOF

parley is installed and running. Finish a turn in any new Claude Code session to hear it.
  parley status       what's running
  parley mute         quiet, everything stays warm
  parley stop         free the memory until the next login or 'parley start'
EOF
