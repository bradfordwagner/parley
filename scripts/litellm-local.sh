#!/usr/bin/env bash
# A sealed local LiteLLM gateway for testing parley's AI-gateway support (dev/litellm).
#
#   scripts/litellm-local.sh up       start it on 127.0.0.1:4000 (needs parley/parleyd:local and the MLX thread server)
#   scripts/litellm-local.sh check    prove it can't reach the internet, and that it answers through the relays
#   scripts/litellm-local.sh env      the ~/.parley/env lines that point parley at it
#   scripts/litellm-local.sh down     stop and remove it
set -euo pipefail

here="$(cd "$(dirname "$0")/.." && pwd)"
compose=(docker compose -f "$here/dev/litellm/compose.yaml")
key="${LITELLM_MASTER_KEY:-sk-parley-local}"
url="http://127.0.0.1:4000"

fail() { echo "FAIL: $*" >&2; exit 1; }
ok() { echo "ok:   $*"; }

wait_ready() {
  for _ in $(seq 1 90); do
    if curl -fsS -m 2 -H "Authorization: Bearer $key" "$url/v1/models" >/dev/null 2>&1; then return 0; fi
    sleep 1
  done
  fail "LiteLLM didn't answer on $url within 90 s (${compose[*]} logs litellm)"
}

# Run Python inside the LiteLLM container: an outbound connection that must fail.
blocked() {
  local host="$1" port="$2"
  "${compose[@]}" exec -T litellm python -c "
import socket, sys
try:
    socket.create_connection(('$host', $port), timeout=4).close()
except OSError as e:
    print(type(e).__name__, e); sys.exit(0)
sys.exit(1)" >/dev/null
}

case "${1:-}" in
  up)
    "${compose[@]}" up -d
    wait_ready
    ok "LiteLLM on $url (models: qwen-local, qwen-pretend-priced)"
    ;;
  check)
    wait_ready
    blocked 1.1.1.1 443 || fail "LiteLLM reached 1.1.1.1:443 directly"
    ok "no direct route out (1.1.1.1:443 refused)"
    blocked github.com 443 || fail "LiteLLM resolved and reached github.com"
    ok "no DNS or route to github.com"
    nets="$(docker inspect -f '{{range $k, $v := .NetworkSettings.Networks}}{{$k}} {{end}}' "$("${compose[@]}" ps -q litellm)")"
    [ "$nets" = "parley-litellm_sealed " ] || fail "LiteLLM is on networks: $nets"
    ok "LiteLLM is only on the internal network ($nets)"
    code="$(curl -s -o /dev/null -w '%{http_code}' "$url/v1/models")"
    [ "$code" = 401 ] || fail "LiteLLM answered without the key ($code)"
    ok "the key is required"
    reply="$(curl -fsS -m 120 -H "Authorization: Bearer $key" -H 'Content-Type: application/json' "$url/v1/chat/completions" \
      -d '{"model":"qwen-local","max_tokens":2048,"messages":[{"role":"user","content":"Say the word ready."}],"chat_template_kwargs":{"enable_thinking":false}}')" \
      || fail "no answer from the MLX thread server through LiteLLM (is it running on :8892?)"
    echo "$reply" | grep -qi ready || fail "unexpected answer: $reply"
    ok "answers through litellm -> mlx relay -> the Mac's MLX thread server"
    ;;
  env)
    echo "export PARLEY_GATEWAY_URL='http://localhost:4000'"
    echo "export PARLEY_GATEWAY_API_KEY='$key'"
    ;;
  down)
    "${compose[@]}" down --remove-orphans
    ;;
  *)
    sed -n '2,8p' "$0"; exit 2
    ;;
esac
