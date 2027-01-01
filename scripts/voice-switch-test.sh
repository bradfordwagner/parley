#!/usr/bin/env bash
# Try the voice slot for real on this Mac: Kokoro to Qwen and back, with the installed parley.
#
#   scripts/voice-switch-test.sh [qwen-0.6b|qwen-1.7b]     (default qwen-0.6b; you hear three short lines)
#
# For each voice it checks that `parley voice` switches, exactly one voice server is left, a clip
# with word timings comes back, and a line is spoken by that model. Then it stops the voice server
# and checks that macOS `say` speaks instead. The voice you had is put back at the end.
# Needs an updated install (scripts/install-host.sh) and a running, unmuted parley. The first Qwen
# switch downloads it.
set -euo pipefail

parley_home="${PARLEY_HOME:-$HOME/.parley}"
if [ -f "$parley_home/env" ]; then
  saved="$(for v in ${!PARLEY_@}; do declare -p "$v"; done)"
  # shellcheck disable=SC1091
  . "$parley_home/env"
  eval "$saved"
fi
qwen="${1:-qwen-0.6b}"
case "$qwen" in qwen-0.6b | qwen-1.7b) ;; *) sed -n '2,11p' "$0" | sed 's/^# \{0,1\}//'; exit 2 ;; esac
port="${PARLEY_KOKORO_PORT:-8890}"
api="http://127.0.0.1:${PARLEY_PORT:-7777}"
failed=0
ok() { echo "  ok    $*"; }
bad() { echo "  FAIL  $*"; failed=1; }
picked() { cat "$parley_home/data/voice-model" 2>/dev/null || echo kokoro; }
# parley's own voice servers, by their port: another Kokoro on this Mac (VoiceMode's) doesn't count.
servers() { { pgrep -f "(api\.src\.main:app|parley\.qwen_server).*--port $port( |\$)" || true; } | wc -l | tr -d ' '; }

for t in parley jq curl pgrep; do command -v "$t" >/dev/null || { echo "missing: $t" >&2; exit 1; }; done
health="$(curl -s -f -m 3 "$api/health")" || { echo "parleyd isn't answering: parley start" >&2; exit 1; }
[ "$(echo "$health" | jq -r .muted)" = false ] || { echo "parley is muted: parley unmute" >&2; exit 1; }

before="$(picked)"
restore() {
  trap - EXIT INT TERM
  echo; echo "Putting back $before"
  parley start voice >/dev/null 2>&1 || true
  parley voice "$before" || true
  exit "$failed"
}
trap restore EXIT
trap 'failed=1; restore' INT TERM

# Say a line through the whole path and check which voice history says spoke it.
spoken_by() { # <expected voice>
  local tag="switchtest$RANDOM" got=""
  parley say "The voice check $tag is done." >/dev/null
  for _ in $(seq 60); do
    got="$(curl -s -m 3 "$api/history?limit=1&q=$tag" | jq -r '.[0].voice // empty' 2>/dev/null || true)"
    [ -z "$got" ] || break
    sleep 1
  done
  if [ "$got" = "$1" ]; then ok "the line was spoken by $got"; else bad "expected $1 to speak, got: ${got:-nothing in 60 s}"; fi
}

for model in "$qwen" kokoro "$qwen"; do
  echo; echo "== $model"
  if parley voice "$model"; then ok "parley voice $model"; else bad "parley voice $model"; continue; fi
  n="$(servers)"
  if [ "$n" = 1 ]; then ok "one voice server running"; else bad "$n voice servers running"; fi
  running="$(curl -s -m 3 "http://127.0.0.1:$port/health" | jq -r '.voice_model // "kokoro"' || true)"
  if [ "$running" = "$model" ]; then ok "$model answers on port $port"; else bad "${running:-nothing} answers on port $port"; fi
  reply="$(curl -s -m 60 -w '\n%{time_total}' "http://127.0.0.1:$port/dev/captioned_speech" -H 'Content-Type: application/json' \
    -d '{"model":"kokoro","voice":"af_heart","input":"[pause:0.35s]api: all forty two tests pass and the branch is ready for review.","response_format":"mp3","stream":false}')" || reply=""
  words="$(echo "$reply" | sed '$d' | jq -r 'select((.audio | length) > 1000) | .timestamps | length' 2>/dev/null || true)"
  if [ "${words:-0}" -ge 10 ]; then ok "a clip with $words word timings in $(echo "$reply" | tail -1) s"; else bad "no clip, or no word timings (${words:-none})"; fi
  spoken_by "$model"
done

echo; echo "== no voice server"
parley stop voice >/dev/null 2>&1 || true   # its status table exits quietly; what counts is below
n="$(servers)"
if [ "$n" = 0 ]; then ok "no voice server left running"; else bad "$n still running"; fi
spoken_by say

echo; if [ "$failed" = 0 ]; then echo "voice-switch-test: all checks passed"; else echo "voice-switch-test: FAILED (see above; log: $parley_home/logs/voice.log)"; fi
