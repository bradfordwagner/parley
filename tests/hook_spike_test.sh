#!/usr/bin/env bash
# M0 spike tests for host/parley-hook. Runs the hook in dry-run mode and
# checks the spoken line. Usage: tests/hook_spike_test.sh
set -u
here="$(cd "$(dirname "$0")/.." && pwd)"
hook="$here/host/parley-hook"
tmp="$(mktemp -d)"
trap 'rm -rf "$tmp"' EXIT
export PARLEY_HOME="$tmp/home" PARLEY_DRY_RUN=1
fail=0

check() { # name expected actual
  if [ "$2" = "$3" ]; then echo "ok   $1"; else echo "FAIL $1"; echo "     want: $2"; echo "     got:  $3"; fail=1; fi
}
run() { "$hook" "$1"; }

repo_dir="$tmp/api"; mkdir -p "$repo_dir"; git -C "$repo_dir" init -q
mkdir -p "$repo_dir/sub"

msg=$'## Done\n\nTests pass in `pytest`, ready for review. Then more text.\n\n```py\nprint("x")\n```'
out="$(jq -n --arg m "$msg" --arg c "$repo_dir/sub" '{cwd:$c,last_assistant_message:$m,stop_hook_active:false}' | run stop)"
check "repo from git root, code and heading stripped" "api: Done Tests pass in, ready for review." "$out"

msg='Updated src/parley/strip.py and ~/notes/todo.md, see https://example.com/x for details.'
out="$(jq -n --arg m "$msg" --arg c "$repo_dir" '{cwd:$c,last_assistant_message:$m}' | run stop)"
case "$out" in *"/"*|*"http"*|*".py"*|*".md"*) check "paths and urls removed" "no paths" "$out" ;; *) check "paths and urls removed" ok ok ;; esac

out="$(jq -n --arg c "$repo_dir" '{cwd:$c,last_assistant_message:"x",stop_hook_active:true}' | run stop)"
check "stop_hook_active stays silent" "" "$out"

printf '%s\n' '{"type":"user","message":{"content":"hi"}}' \
  '{"type":"assistant","message":{"content":[{"type":"text","text":"Fixed the flaky login test. Details follow."}]}}' >"$tmp/t.jsonl"
out="$(jq -n --arg c "$repo_dir" --arg t "$tmp/t.jsonl" '{cwd:$c,transcript_path:$t}' | run stop)"
check "falls back to transcript" "api: Fixed the flaky login test." "$out"

printf '%s\n' '{"type":"assistant","message":{"content":[{"type":"text","text":"Old turn line one.\nOld two."}]}}' \
  'not json{' \
  '{"type":"assistant","message":{"content":[{"type":"text","text":"New turn."}]}}' >"$tmp/t2.jsonl"
out="$(jq -n --arg c "$repo_dir" --arg t "$tmp/t2.jsonl" '{cwd:$c,transcript_path:$t}' | run stop)"
check "transcript fallback uses newest turn" "api: New turn." "$out"

out="$(jq -n --arg c "$repo_dir" '{cwd:$c,last_assistant_message:"Updated strip.py today. More."}' | run stop)"
check "bare filename removed" "api: Updated today." "$out"

out="$(jq -n --arg c "$repo_dir" '{cwd:$c,last_assistant_message:"e.g. the parser broke. More."}' | run stop)"
check "e.g. does not end the sentence" "api: for example the parser broke." "$out"

out="$(jq -n --arg c "$repo_dir" '{cwd:$c,last_assistant_message:"Renamed foo_bar_baz and kept **bold** text."}' | run stop)"
check "snake_case kept, emphasis stripped" "api: Renamed foo_bar_baz and kept bold text." "$out"

out="$(jq -n --arg c "$repo_dir" '{cwd:$c,message:"Claude needs your permission to use Bash, then more"}' | run notify)"
check "notify line" "api needs you: Claude needs your permission to use Bash" "$out"

for url in git@github.com:me/parley.git https://github.com/me/parley https://github.com/me/parley.git/; do
  d="$tmp/me.src.parley"; rm -rf "$d"; mkdir -p "$d"; git -C "$d" init -q; git -C "$d" remote add origin "$url"
  out="$(jq -n --arg c "$d" '{cwd:$c,last_assistant_message:"All good."}' | run stop)"
  check "repo from origin remote ($url)" "parley: All good." "$out"
done

out="$(jq -n '{cwd:"/nonexistent/web",last_assistant_message:"All good."}' | run stop)"
check "non-git cwd uses basename" "web: All good." "$out"

ls "$PARLEY_HOME/logs/hook-samples/"*.json >/dev/null 2>&1 && check "payload captured" ok ok || check "payload captured" ok missing

# Non-dry-run must return quickly (work is backgrounded).
unset PARLEY_DRY_RUN
start=$(perl -MTime::HiRes=time -e 'printf "%d", time*1000')
PATH="$tmp/bin:$PATH"; mkdir -p "$tmp/bin"; printf '#!/bin/sh\ntouch "%s/said"\nsleep 2\n' "$tmp" >"$tmp/bin/say"; chmod +x "$tmp/bin/say"
jq -n --arg c "$repo_dir" '{cwd:$c,last_assistant_message:"Slow speech."}' | "$hook" stop
ms=$(( $(perl -MTime::HiRes=time -e 'printf "%d", time*1000') - start ))
# Includes bash/jq/perl start-up, so shared CI runners get a looser limit.
limit="${HOOK_FAST_MS:-300}"
[ "$ms" -lt "$limit" ] && check "hook returns fast (${ms} ms)" ok ok || check "hook returns fast" "<${limit} ms" "${ms} ms"
# Wait for the background job to reach the stub before the trap deletes it,
# or it falls through to the real `say` and speaks during the test run.
for _ in $(seq 50); do [ -e "$tmp/said" ] && break; sleep 0.1; done
[ -e "$tmp/said" ] && check "background job calls say" ok ok || check "background job calls say" ok missing

exit $fail
