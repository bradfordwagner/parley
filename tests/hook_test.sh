#!/usr/bin/env bash
# Tests for host/parley-hook (M2: the hook only builds a job and POSTs it).
# Usage: tests/hook_test.sh
set -u
unset CLAUDE_PROJECT_DIR TMUX TMUX_PANE  # set when the tests run inside Claude Code or tmux
here="$(cd "$(dirname "$0")/.." && pwd)"
hook="$here/host/parley-hook"
tmp="$(mktemp -d)"
trap 'rm -rf "$tmp"' EXIT
fail=0

check() { # name expected actual
  if [ "$2" = "$3" ]; then echo "ok   $1"; else echo "FAIL $1"; echo "     want: $2"; echo "     got:  $3"; fail=1; fi
}
job() { PARLEY_HOOK_PRINT=1 "$hook" "$@"; }

repo_dir="$tmp/me.src.api"; mkdir -p "$repo_dir/sub"; git -C "$repo_dir" init -q

out="$(jq -n --arg c "$repo_dir/sub" '{session_id:"s1",cwd:$c,transcript_path:"/t.jsonl",last_assistant_message:"Tests pass."}' | job stop)"
check "stop job" '{"session":"s1","repo":"me.src.api","kind":"stop","cwd":"'"$repo_dir/sub"'","transcript_path":"/t.jsonl","text":"Tests pass."}' "$out"

out="$(jq -n --arg c "$repo_dir" '{session_id:"s2",cwd:$c,message:"Claude needs your permission"}' | job notify | jq -c '{kind,text}')"
check "notify job uses message" '{"kind":"notify","text":"Claude needs your permission"}' "$out"

out="$(jq -n --arg c "$repo_dir" '{session_id:"s1",cwd:$c,stop_hook_active:true}' | job stop)"
check "stop_hook_active sends nothing" "" "$out"

out="$(jq -n --arg c "$repo_dir" '{session_id:"s1",cwd:$c}' | job bogus)"
check "unknown kind sends nothing" "" "$out"

out="$(jq -n --arg c "$repo_dir" '{cwd:$c}' | job stop | jq -r '.session + " " + .text')"
check "missing fields default" "unknown " "$out"

for url in git@github.com:me/api.git https://github.com/me/api https://github.com/me/api.git/; do
  git -C "$repo_dir" remote remove origin 2>/dev/null; git -C "$repo_dir" remote add origin "$url"
  out="$(jq -n --arg c "$repo_dir" '{cwd:$c}' | job stop | jq -r .repo)"
  check "repo from origin ($url)" "api" "$out"
done

out="$(jq -n '{cwd:"/nonexistent/web"}' | job stop | jq -r .repo)"
check "non-git cwd uses folder name" "web" "$out"

# A session started in a folder of repos keeps that folder's name after a `cd` into one.
ws="$tmp/ws"; mkdir -p "$ws/alpha"; git -C "$ws/alpha" init -q; git -C "$ws/alpha" remote add origin git@github.com:me/alpha.git
out="$(jq -n --arg c "$ws/alpha" '{cwd:$c}' | CLAUDE_PROJECT_DIR="$ws" job stop | jq -c '{repo,cwd}')"
check "name from CLAUDE_PROJECT_DIR, cwd kept" '{"repo":"ws","cwd":"'"$ws/alpha"'"}' "$out"
out="$(jq -n --arg c "$ws" '{cwd:$c}' | CLAUDE_PROJECT_DIR="$ws/alpha" job stop | jq -r .repo)"
check "started in a sub-repo keeps its name" "alpha" "$out"

# In tmux, the job says where: a stand-in tmux answers as display-message would.
mkdir -p "$tmp/bin"; printf '#!/bin/sh\necho "work:2:%%7:api: tests"\n' >"$tmp/bin/tmux"; chmod +x "$tmp/bin/tmux"
out="$(jq -n --arg c "$repo_dir" '{cwd:$c}' | PATH="$tmp/bin:$PATH" TMUX="/tmp/sock,1,0" TMUX_PANE="%7" job stop | jq -c .tmux)"
check "tmux session and window" '{"session":"work","window":"api: tests","window_index":"2","pane":"%7","socket":"/tmp/sock"}' "$out"
printf '#!/bin/sh\nexit 1\n' >"$tmp/bin/tmux"
out="$(jq -n --arg c "$repo_dir" '{cwd:$c}' | PATH="$tmp/bin:$PATH" TMUX_PANE="%7" job stop | jq -c 'has("tmux")')"
check "tmux failing still sends the job" "false" "$out"

out="$(printf 'not json' | job stop)"
check "garbage stdin sends nothing" "" "$out"

# parleyd down: the POST fails fast and the hook still exits 0.
start=$(perl -MTime::HiRes=time -e 'printf "%d", time*1000')
jq -n --arg c "$repo_dir" '{cwd:$c,last_assistant_message:"x"}' | PARLEY_PORT=9 "$hook" stop
rc=$?
ms=$(( $(perl -MTime::HiRes=time -e 'printf "%d", time*1000') - start ))
check "exit 0 when parleyd is down" 0 "$rc"
limit="${HOOK_FAST_MS:-600}"  # curl caps at 500 ms; shared CI runners get more via HOOK_FAST_MS
[ "$ms" -lt "$limit" ] && check "returns fast when parleyd is down (${ms} ms)" ok ok || check "returns fast" "<${limit} ms" "${ms} ms"

exit $fail
