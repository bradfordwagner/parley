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

case "${1:-}" in
  hooks)
    need jq
    mkdir -p "$(dirname "$settings")"
    [ -f "$settings" ] || echo '{}' >"$settings"
    cp "$settings" "$settings.bak-parley"
    jq --arg h "$hook" '
      def drop: map(select(any(.hooks[]?; .command | test("parley-hook")) | not));
      .hooks.Stop = ((.hooks.Stop // []) | drop) + [{"matcher": "", "hooks": [{"type": "command", "command": ($h + " stop")}]}]
      | .hooks.Notification = ((.hooks.Notification // []) | drop)
          + [{"matcher": "permission_prompt|elicitation_dialog", "hooks": [{"type": "command", "command": ($h + " notify")}]}]
    ' "$settings.bak-parley" >"$settings.tmp" && mv "$settings.tmp" "$settings"
    echo "parley hooks installed in $settings (backup: $settings.bak-parley)"
    ;;
  unhooks)
    need jq
    [ -f "$settings" ] || exit 0
    cp "$settings" "$settings.bak-parley"
    jq 'def drop: map(select(any(.hooks[]?; .command | test("parley-hook")) | not));
        .hooks |= with_entries(.value |= drop | select(.value | length > 0))' \
      "$settings.bak-parley" >"$settings.tmp" && mv "$settings.tmp" "$settings"
    echo "parley hooks removed from $settings (backup: $settings.bak-parley)"
    ;;
  run)
    need uv; need jq; need curl
    cd "$repo"
    uv sync -q
    # Stop everything this script started (parleyd, the player, its curl) on exit.
    trap 'trap - EXIT INT TERM; kill $(jobs -p) 2>/dev/null; wait 2>/dev/null; echo; echo "parley stopped"' EXIT INT TERM
    "$repo/.venv/bin/parleyd" &
    for _ in $(seq 50); do curl -s -m 1 "http://127.0.0.1:${PARLEY_PORT:-7777}/health" >/dev/null && break; sleep 0.1; done
    "$repo/host/parley-player" &
    echo "parley running: finish a Claude Code turn to hear it. Ctrl-C to stop."
    wait
    ;;
  say)
    shift
    need jq; need curl
    jq -n --arg t "$*" '{session:"dev", repo:"parley", kind:"stop", text:$t}' |
      curl -s -m 2 -X POST "http://127.0.0.1:${PARLEY_PORT:-7777}/enqueue" -H 'Content-Type: application/json' --data-binary @- >/dev/null &&
      echo "queued" || { echo "parleyd is not running (scripts/dev.sh run)" >&2; exit 1; }
    ;;
  *)
    sed -n '2,7p' "$0" | sed 's/^# \{0,1\}//'
    exit 2
    ;;
esac
