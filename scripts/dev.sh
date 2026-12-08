#!/usr/bin/env bash
# Development helper until M6 ships the real installer (scripts/install-host.sh).
#
#   scripts/dev.sh hooks     add parley's Claude Code hooks (points at this checkout)
#   scripts/dev.sh unhooks   remove them again
#   scripts/dev.sh run       run parleyd and the player in this terminal; Ctrl-C stops both
#   scripts/dev.sh say TEXT  queue a line as if a session had finished (needs `run`)
set -euo pipefail

repo="$(cd "$(dirname "$0")/.." && pwd)"
settings="$HOME/.claude/settings.json"
hook="$repo/host/parley-hook"

need() { command -v "$1" >/dev/null || { echo "missing: $1 (see README, Requirements)" >&2; exit 1; }; }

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
  run)
    need uv; need jq; need curl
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
    "$repo/.venv/bin/parleyd" &
    parleyd_pid=$!
    up=
    for _ in $(seq 50); do
      kill -0 "$parleyd_pid" 2>/dev/null || { echo "parleyd exited during start-up" >&2; exit 1; }
      curl -s -f -m 1 "$health" >/dev/null && { up=1; break; }
      sleep 0.1
    done
    [ -n "$up" ] || { echo "parleyd did not answer on $health" >&2; exit 1; }
    "$repo/host/parley-player" &
    echo "parley running: finish a Claude Code turn to hear it. Ctrl-C to stop."
    wait
    ;;
  say)
    shift
    need jq; need curl
    jq -n --arg t "$*" '{session:"dev", repo:"parley", kind:"stop", text:$t}' |
      curl -s -f -m 2 -X POST "http://127.0.0.1:${PARLEY_PORT:-7777}/enqueue" -H 'Content-Type: application/json' --data-binary @- >/dev/null &&
      echo "queued" || { echo "parleyd is not running (scripts/dev.sh run)" >&2; exit 1; }
    ;;
  *)
    sed -n '2,7p' "$0" | sed 's/^# \{0,1\}//'
    exit 2
    ;;
esac
