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
sql() { docker compose exec -T postgres psql -U support -tAc "$1"; }
expect "the conversation is in Postgres" CUST-004 "$(sql "SELECT customer_id FROM threads WHERE thread_id = '$thread'")"
[ "$(sql "SELECT count(*) > 0 FROM checkpoints WHERE thread_id = '$thread'")" = t ] && echo "ok: its steps are too" || { echo "FAIL: no steps in Postgres"; exit 1; }
[ "$(sql "SELECT count(*) > 0 FROM pg_indexes WHERE indexdef LIKE '%USING hnsw%'")" = t ] && echo "ok: policies are searched in Postgres" || { echo "FAIL: no vector index"; exit 1; }
expect "the web app is served" 200 "$(code $url/)"
signed_in=$(call $url/login -d '{"username":"meera","password":"demo-meera"}' | field token)
expect "a demo customer can sign in" "Meera Iyer" "$(call $url/me -H "Authorization: Bearer $signed_in" | field name)"
photo=$(mktemp)
docker compose exec -T api python -c "
import io, sys
from PIL import Image
out = io.BytesIO(); Image.new('RGB', (40, 40), 'red').save(out, 'JPEG'); sys.stdout.buffer.write(out.getvalue())" > "$photo"
file=$(curl -sS --fail-with-body $url/files -H "Authorization: Bearer $signed_in" --data-binary @"$photo" | field file_id)
rm -f "$photo"
ticket=$(call $url/chat -H "Authorization: Bearer $signed_in" \
  -d "{\"question\":\"The vegetables from ORD-10003 arrived damaged\",\"files\":[\"$file\"]}" | field ticket_id)
expect "a photo goes to a person" TKT- "${ticket:0:4}"
expect "a manager can open it" 200 "$(code $url/files/"$file" -H "Authorization: Bearer $manager")"
expect "another customer can't" 404 "$(code $url/files/"$file" -H "Authorization: Bearer $customer")"
expect "runs as a non-root user" 10001 "$(docker compose exec -T api id -u)"
docker compose exec -T api python -m support_agent.audit verify
