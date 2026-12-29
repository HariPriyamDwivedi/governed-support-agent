#!/usr/bin/env bash
# Talks to a running `docker compose` service: health, a question, a refund
# approval, and the refusals that matter.
set -euo pipefail
url=http://127.0.0.1:${PORT:-8000}

token() { docker compose exec -T api python -m support_agent.auth issue "$@"; }
call() { curl -sS --fail-with-body -H 'Content-Type: application/json' "$@"; }
code() { curl -s -o /dev/null -w '%{http_code}' -H 'Content-Type: application/json' "$@"; }
field() { python3 -c "import json,sys; print(json.load(sys.stdin)['$1'])"; }
expect() { [ "$2" = "$3" ] && echo "ok: $1" || { echo "FAIL: $1: expected $2, got $3"; exit 1; }; }

customer=$(token CUST-004)
manager=$(token mgr-asha --approver)

expect "health" ok "$(call $url/health | field status)"
expect "no token is refused" 401 "$(code $url/chat -d '{"question":"hi"}')"
answer=$(call $url/chat -H "Authorization: Bearer $customer" -d '{"question":"How long does express shipping take?"}' | field reply)
case "$answer" in
  *"1 to 2 working days"*) echo "ok: a question is answered" ;;
  *) echo "FAIL: unexpected answer: $answer"; exit 1 ;;
esac

thread=$(call $url/chat -H "Authorization: Bearer $customer" \
  -d '{"question":"I want a refund of 8000 rupees for ORD-10004"}' | field thread_id)
expect "a customer can't approve" 403 \
  "$(code $url/approvals/"$thread" -H "Authorization: Bearer $customer" -d '{"decision":"approve"}')"
expect "a manager can" RFD-0001 \
  "$(call $url/approvals/"$thread" -H "Authorization: Bearer $manager" -d '{"decision":"approve"}' | field refund_request_id)"
expect "runs as a non-root user" 10001 "$(docker compose exec -T api id -u)"
docker compose exec -T api python -m support_agent.audit verify
