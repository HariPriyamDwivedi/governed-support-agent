# Step 5: API service, Docker and CI — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** The agent runs as a small, safe HTTP service with one command: `docker compose up`. It works with no keys at all. Every push runs the tests, the eval gate, a secret scan, a dependency audit, and a build and smoke test of the image.

**Architecture:** `support_agent/api.py` is a FastAPI app around one `SupportAgent`:
- **Auth:** customers and approvers send signed bearer tokens (`support_agent/auth.py`, HMAC with `SUPPORT_AGENT_SECRET`). The customer id comes from the token, never from the message.
- **Endpoints:**
  - `POST /chat` asks.
  - `POST /approvals/{thread_id}` decides a paused refund, as the approver named in the token.
  - `GET /health` reports readiness.
- **Limits:** a per-customer rate limit and a question-length limit come from `policy.yaml`. A customer can only continue their own conversations.
- **Packaging:** a multi-stage Dockerfile installs from a hash-pinned lockfile and runs as a non-root user, with a health check. `.github/workflows/ci.yml` runs everything on every push and pull request.

**Tech Stack:** FastAPI 0.168, uvicorn 0.58, httpx (tests), uv (lockfile with hashes), Docker and Compose, GitHub Actions (checkout v7, setup-python v7), gitleaks, pip-audit.

**Spec:** `docs/design/2026-12-21-governed-support-agent-design.md` ("Interface": `POST /chat`, `POST /approvals/{thread_id}` with an approver token, `GET /health`, `docker compose up` needs nothing else; step 5 of "Repo"). It also closes gaps listed in `GOVERNANCE.md`: customer identity from login, a per-customer rate limit, and a lockfile with hashes.

## Global Constraints

- `docker compose up` must work with no `.env` (offline fake model) and pick up a Groq key when `.env` has one.
- The customer id is taken only from a verified token. A missing or bad token gets 401; a valid token on someone else's conversation gets 404 (no hint that it exists).
- Error responses never include stack traces, internal state or personal data.
- The image never contains `.env`, databases, the audit log, traces or `.git`.
- The service runs as one process, because the placeholder mapping lives in memory. This is documented, and the move to several workers (a shared store) is listed as a gap.
- The workflow is pushed only after the owner adds the `workflow` permission to the CLI login used for this repo.
- Tests stay offline.

## Review Focus

1. Customer A sends B's `thread_id` with A's own valid token: 404, and B's conversation is untouched. Test in Task 1.
2. A customer token used on `/approvals`: 403, and the refund stays paused. Test in Task 1.
3. A token signed with a different secret, an expired token, or a token with a tampered customer id: all 401. Test in Task 1.
4. The 21st request in a minute from one customer gets 429; another customer is unaffected. Test in Task 1.
5. A model error inside a request: the customer gets the normal "trouble" reply with 200 and a ticket, not a 500 with a traceback. Test in Task 1.

---

### Task 1: Tokens and the FastAPI service

**Files:** Create `support_agent/auth.py`, `support_agent/api.py`, `support_agent/ratelimit.py`. Modify `config/policy.yaml` (`api: {rate_limit_per_minute: 20, max_question_chars: 2000, token_ttl_hours: 24}`), `support_agent/policy.py`, `pyproject.toml` (fastapi, uvicorn[standard]; dev: httpx), `.env.example` (`SUPPORT_AGENT_SECRET`). Test `tests/test_auth.py`, `tests/test_api.py`.

**Interfaces:**
- `auth.issue(subject, role, secret, ttl_hours) -> str` and `auth.verify(token, secret) -> Identity(subject, role)`.
  - Role is `customer` or `approver`.
  - The format is `base64url(json{sub, role, exp}).base64url(hmac_sha256)`.
  - `verify` raises `InvalidToken` on a bad signature, an expired token or bad JSON, and compares signatures in constant time.
- CLI: `python -m support_agent.auth issue CUST-004` and `python -m support_agent.auth issue mgr-asha --approver`.
- Secret: `SUPPORT_AGENT_SECRET`. If it's unset, the service generates a random secret per process and logs a warning, since tokens then die on restart. That's fine for a demo and documented.
- `ratelimit.RateLimiter(per_minute)`: sliding window per key, in memory; `.allow(key) -> bool`.
- `api.create_app(agent: SupportAgent | None = None, secret: str | None = None) -> FastAPI`:
  - `POST /chat`:
    - Body: `{question: str (1..max_question_chars), thread_id: str | None}`.
    - Bearer customer token required.
    - If `thread_id` is missing, a new one is made.
    - If the conversation's saved `customer_id` isn't this customer → 404.
    - Returns `{thread_id, reply, status, ticket_id, refund_request_id, trace_id}`.
  - `POST /approvals/{thread_id}`:
    - Body: `{decision: "approve" | "reject"}`.
    - Bearer approver token required; a customer token → 403.
    - If the conversation isn't waiting for approval → 409.
    - The approver id comes from the token. The policy check still runs, so a signed token for someone not in `approvers` counts as a rejection, as before.
  - `GET /health`:
    - Returns `{status: "ok", mode: "offline" | "live", policy_version: <sha256 of policy.yaml, 12 chars>, tracing: "langfuse" | "local"}`.
    - No auth needed, and no secrets in the response.
  - Unhandled errors → 500 `{"error": "internal error", "trace_id"}`, with no detail in the body.
- Entry point: `uvicorn support_agent.api:app` (`app = create_app()` at module level, built lazily).

- [ ] **Step 1: Failing tests:**
  - auth:
    - `test_issue_and_verify_round_trip`
    - `test_wrong_secret_expired_and_tampered_tokens_fail`
    - `test_roles_are_kept`
  - api:
    - `test_health_needs_no_auth_and_leaks_nothing`
    - `test_chat_requires_a_valid_customer_token`
    - `test_chat_answers_and_returns_a_thread`
    - `test_customer_cannot_continue_someone_elses_thread`
    - `test_customer_id_comes_from_the_token_not_the_message` (CUST-001 asks about ORD-10004 → not found)
    - `test_refund_approval_flow_over_http`
    - `test_customer_token_cannot_approve`
    - `test_approving_a_thread_that_is_not_waiting_is_409`
    - `test_rate_limit_is_per_customer`
    - `test_question_too_long_is_422`
    - `test_model_failure_is_a_normal_reply_not_a_500`
    - `test_unexpected_error_hides_details`
- [ ] **Step 2:** `pytest -q` → new tests FAIL.
- [ ] **Step 3:** Install fastapi, uvicorn and httpx into `.venv`; implement.
- [ ] **Step 4:** `pytest -q` → all pass. Also `uvicorn support_agent.api:app` locally plus curl `/health` and `/chat` with an issued token, to check it by hand.
- [ ] **Step 5:** Commit "Serve the agent over HTTP with signed tokens and per-customer limits".

### Task 2: Lockfile, Dockerfile and Compose

**Files:** Create `requirements.lock`, `Dockerfile`, `docker-compose.yml`, `.dockerignore`. Test `tests/test_packaging.py`.

**Interfaces:**
- `requirements.lock`: `uv pip compile pyproject.toml --generate-hashes --python-version 3.13 -o requirements.lock`, covering runtime dependencies only (the spaCy model included).
- Dockerfile:
  - A builder stage on `python:3.13-slim` that does `pip install --require-hashes -r requirements.lock` into `/opt/venv`, then installs the project with `--no-deps`.
  - A runtime stage on `python:3.13-slim` that copies the venv and the app (`support_agent/`, `config/`, `data/kb`, `data/ontology.yaml`, `data/orders.json`, `evals/`).
  - User `app` (uid 10001), `WORKDIR /app`, writable dirs `/app/var/{db,audit,traces,cache}` set through `SUPPORT_AGENT_DB`, `SUPPORT_AGENT_AUDIT`, `SUPPORT_AGENT_TRACE` and `FASTEMBED_CACHE`.
  - `EXPOSE 8000`, a `HEALTHCHECK` that runs Python's urllib against `/health`, and `CMD ["uvicorn", "support_agent.api:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]`.
- Compose: service `api`, built from `.`, port `8000:8000`, `env_file: {path: .env, required: false}`, a named volume `agent-data:/app/var`, `read_only: true` with `tmpfs: /tmp`, `restart: unless-stopped`.
- `.dockerignore` excludes `.env`, `.venv`, `.git`, `*.sqlite`, `.audit`, `.traces`, `.cache`, `.chroma` and `tests/`.

- [ ] **Step 1: Failing tests** (static checks, since tests can't run Docker):
  - `test_image_runs_as_non_root_with_a_healthcheck`
  - `test_dockerignore_keeps_secrets_and_state_out`
  - `test_lockfile_is_hashed_and_covers_runtime_deps`
  - `test_compose_works_without_env_file`
- [ ] **Step 2:** FAIL. **Step 3:** Write the files; generate the lock with uv (cache in a temp dir, nothing global). **Step 4:** pass.
- [ ] **Step 5:** Commit "Package the service as a non-root Docker image from a hashed lockfile". The real build runs in CI (Task 3); a local build is optional and only if the owner starts Docker.

### Task 3: GitHub Actions

**Files:** Create `.github/workflows/ci.yml`, `.github/dependabot.yml`. Test `tests/test_ci_config.py`.

**Interfaces:**
- `ci.yml`, on push and pull_request to `main`, with `permissions: contents: read`. Jobs:
  1. `test`: Python 3.13, install from the lock plus the project, `pytest -q` (the eval gate included), `python -m evals.run`, upload `evals/report.md` as an artifact.
  2. `security`: gitleaks over the full history, and `pip-audit -r requirements.lock`.
  3. `docker`: build the image, run it, wait for healthy, `curl /health`, issue a token inside the container, `POST /chat`, and check for a 200 with a reply.
- `dependabot.yml`: weekly updates for pip and github-actions.

- [ ] **Step 1: Failing test:** `test_ci_runs_tests_evals_security_and_docker_smoke` (parse the YAML; jobs and key steps are present; permissions are read-only).
- [ ] **Step 2:** FAIL. **Step 3:** Write the files. **Step 4:** pass.
- [ ] **Step 5:** Commit "Run tests, evals, secret scan, dependency audit and a Docker smoke test in CI".

### Task 4: Docs

**Files:** Modify `README.md` (CI badge; "Run the service" with docker compose, issuing tokens and curl examples; status 5/5), `docs/ARCHITECTURE.md` (the service layer; decisions: FastAPI vs Flask and LangServe, HMAC tokens vs JWT and OAuth, an in-memory rate limit vs Redis, one worker, SQLite vs Postgres, building in CI), `GOVERNANCE.md` (LLM03: hashed lockfile, pip-audit, dependabot; LLM10: rate limit; identity from tokens; updated gaps), and the owner's private notes (outside the repo).

- [ ] **Step 1:** Write the docs.
- [ ] **Step 2:** `pytest -q` → pass. Grep for past-employer and personal names in tracked files → none.
- [ ] **Step 3:** Commit "Document the service, Docker and CI".
