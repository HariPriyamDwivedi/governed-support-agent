# Governance

How this agent keeps customers' data private, stays inside its job, and leaves a record of what it decided. Everything below is enforced in code and covered by tests; the gaps are listed at the end.

## Where the rules live

One file, [`config/policy.yaml`](config/policy.yaml), reviewed like code. It is validated at startup, so a typo in a key stops the app instead of being ignored.

| Rule | Key | Today |
|---|---|---|
| Refunds above this need a named approver | `refund_approval_limit` | ₹5,000 |
| Who may approve | `approvers` | `mgr-asha`, `mgr-vikram` (role `refund_approver`) |
| Topics the agent refuses | `blocked_topics` | medical, legal, investment, competitors |
| Prompt-injection score that blocks | `injection_threshold` | 0.5 |
| Per type of personal data: redact or block | `pii` | card numbers block; everything else is redacted |
| Listed places; the model sees the region, never the name | `delivery_areas` | 8 metro, 5 near a metro, 21 other cities, 12 countries |
| Reusing answers to general policy questions; never with an order, refund, place or personal data | `saved_answers` | up to 500, for 24 hours |
| Most a single request may spend on models | `max_cost_usd_per_request` | $0.02 |
| Requests per customer per minute, longest question, token lifetime | `api` | 20, 2,000 characters, 24 hours |
| Models that may be configured at all | `allowed_models` | the OpenAI and Gemini models in `config/models.yaml` |

## What happens to personal data

```
customer's message
   │
   ▼
SupportAgent.ask ── Presidio + spaCy finds names, phones, emails, Aadhaar, PAN,
   │                passport, UPI IDs, IFSC codes, places ...
   │   card number? ─► stop: "please don't share card numbers here" (nothing else runs)
   │
   │   "call me on 98765 43210" ─► "call me on <PHONE_NUMBER_1>"
   │   mapping {<PHONE_NUMBER_1>: "98765 43210"} kept in memory for this conversation only
   ▼
graph, models, checkpointer, tickets, audit log ── see placeholders only
   │
   ▼
reply ── placeholders swapped back to the customer's own values at the very end
```

- Redaction happens before the graph, so there is no code path where a model, a log line or the saved state sees the raw value. Tests read the SQLite checkpoint file and every Postgres session table to check this.
- The same value gets the same placeholder throughout a conversation, so the model can still say "we'll call you on <PHONE_NUMBER_1>".
- Order ids and amounts are never treated as personal data, so "refund 8000 for ORD-10004" still works.
- The mapping is never written down. After a restart, a resumed conversation still works; its reply just shows placeholders.

**Photos, videos and PDFs.** Personal data in a picture can't be swapped for a placeholder, so photos and videos never go to a model; only the customer and approvers can open them, and approvers only once the file is part of a case. Photos are saved again without hidden data such as location. A PDF's text is redacted like a message. The files themselves are kept as sent (`uploads` in the policy: sizes, and deletion after 30 days). File names aren't kept, because they can hold names or numbers.

**The web app** stores chat messages with placeholders. The customer sees their own details; an approver sees "phone number hidden". After a restart the customer sees that too.

## Guardrails

**On the way in** (`guard_input` applies the rules first, before any model; then `guard_model` scores the message while `classify` sorts it, and nothing is looked up, answered or recorded until both are done):
- Prompt injection: rules for the common phrasings ("ignore previous instructions", "you are now…", fake `SYSTEM:` lines, "pretend you are the manager"). When running live, a small OpenAI model scores the text too, and the higher score wins, so it can never overrule the rules.
- Blocked topics from the policy get a polite refusal and no model call.

**On the way out** (`guard_output`, after the answer is written):
- The answer must name a source document it was given. Customers don't see the names: the API removes them after this check, and the saved conversation keeps them.
- It must not contain a raw phone number, email, Aadhaar-shaped or card-shaped number.
- It must not say a refund is approved, processed or credited unless a named approver approved it.

A failed check replaces the answer with "I'm not certain about that, so I've raised a ticket for a person to check."

## Who can do what

- The caller's identity comes from a signed, expiring token, never from the message. A customer can only see and continue their own conversations.
- An approval covers one refund. It is cleared when the next question starts, and a refund can only be decided once, even if two approvers answer together.
- A customer only ever sees their own orders. An order that belongs to someone else gets exactly the same reply as an order that doesn't exist, so the agent can't be used to find out whether an order id is real.
- Big refunds pause the graph (LangGraph `interrupt`). Only someone listed as an approver can approve. Over HTTP anyone else is refused and the refund keeps waiting; in the terminal demo they count as a rejection and are recorded with their id. The refund request stores who approved it.
- `request_refund` checks the approver against the policy itself, so even a buggy caller can't skip approval.
- Refunds of ₹5,000 or less are recorded for support staff to review, never announced as paid. The same request is recorded once. One order's refunds can't pass what was paid, and those without an approver can't add up past the limit, so splitting a big refund doesn't avoid the manager.
- Earlier turns can fill in which order "it" means, never an amount of money or a request for a refund: those must be in the customer's current message. The same goes for the summary of older turns, which only ever helps to reword a follow-up; the model that writes answers never sees it.
- Tools are called by graph nodes on clear triggers, never chosen by the model.

## The audit log

Every request leaves lines in `.audit/audit.jsonl` (or `$SUPPORT_AGENT_AUDIT`):

| Event | What it records |
|---|---|
| `request` | customer id, question length, personal data found (types and counts only) |
| `saved_answer` | nothing more: this reply reused an earlier answer and made no model call |
| `blocked` | why: `pii:CREDIT_CARD`, `prompt_injection`, `topic:medical`, `budget` |
| `compaction` | how many older turns were summarised; its model call has its own `model_call` line |
| `guardrail` | which output checks failed |
| `model_call` | group, model, tokens, cost |
| `tool` | ticket or refund request id, approver |
| `approval` | decision, approver, whether they were allowed to approve |
| `reply` | status, ticket id, refund request id |

Each line carries the hash of the line before it. To check that nobody has edited or removed a line:

```bash
./.venv/bin/python -m support_agent.audit verify
```

It prints `OK` or the first line where the chain breaks.

## OWASP Top 10 for LLM Applications (2025)

| Risk | What's done here | Gap |
|---|---|---|
| LLM01 Prompt injection | Rules + a model score before the message is processed; tools aren't model-chosen; refunds need a named approver whatever the model says | Rules miss new phrasings; injection inside retrieved documents isn't scanned (the documents are ours) |
| LLM02 Sensitive information disclosure | Redaction before the graph; output PII check; order lookups scoped to the customer; audit holds counts only | spaCy's small model misses some names (a lone first name, a town not listed in `delivery_areas`); a placeholder mapping lives in process memory |
| LLM03 Supply chain | Every dependency, the spaCy model included, locked with hashes; audited for known vulnerabilities on every push and weekly; GitHub Actions pinned to commits; model allow-list | No SBOM or image signing. 14 audit entries with no fix available are accepted, with reasons, in `scripts/audit-ignore.txt` |
| LLM04 Data and model poisoning | The knowledge base and ontology are files in this repo, changed only by review | No signing of the knowledge base |
| LLM05 Improper output handling | Output checks before anything is shown; the reply is plain text, never run or rendered as HTML | — |
| LLM06 Excessive agency | Three narrow tools; the graph decides when they run; refund limit and approver checked inside the tool | — |
| LLM07 System prompt leakage | Injection rules catch "show your system prompt"; prompts hold no secrets or keys | A clever paraphrase could still get the model to describe its instructions |
| LLM08 Vector and embedding weaknesses | One table (pgvector) or collection (Chroma) per version of the knowledge base; only our documents are indexed; the database has no open port | No Chroma server: PYSEC-2026-311 lets anyone who can reach one run code, and has no fix |
| LLM09 Misinformation | Answers must cite a given source; weak retrieval means "I don't know"; rule paths explain each answer; 90 eval cases score retrieval, rule paths and "I don't know" on every test run; `--live` adds a faithfulness judge | The citation check is still "names a source"; faithfulness is only measured live (0.807 in the latest run; between 0.789 and 0.895 over five runs, against a 0.8 bar), by the same model that writes the answers |
| LLM10 Unbounded consumption | Per-request cost ceiling; a request limit per customer; a question length limit; one rewrite at most; timeouts on every model call (8 seconds for the answer, then the backup model takes over) and at most one retry | The rate limit is per process and there's no daily spending cap |

## Traces

Traces record each node, model call and tool call with timing, tokens and cost. They only ever see redacted text, because redaction happens before the graph, and inputs and outputs are cut to 300 characters. The eval suite checks every trace file for the personal data in its cases. With Langfuse keys set, the same redacted spans go to Langfuse; nothing else leaves the machine.

## Secrets

- Keys only come from `.env`, which is git-ignored. `.env.example` has empty values.
- `tests/test_no_secrets.py` fails if any tracked file contains a Groq, Google, OpenAI-style, AWS or Langfuse key or a private key, or if `.env`, a database or the audit log is tracked.
- `.pre-commit-config.yaml` runs gitleaks before each commit (`pip install pre-commit && pre-commit install`).

## Known gaps

- Files are not encrypted by the service or scanned for viruses, and videos keep their hidden data. An approver can see personal data that is visible in a photo or PDF.
- The demo sign-in has public passwords. It is off by default, and must stay off anywhere but a demo.
- The hash chain catches edits to the file, not someone who rewrites the whole file and recomputes every hash. In production, ship the lines to append-only storage (for example S3 with Object Lock) or a write-once log service.
- The live injection score comes from a general model that could itself be tricked into a low score, and it falls back to rules on any error. The automated tests cover the rules, not the model's judgement.
- The service issues its own demo tokens. A real deployment verifies its identity provider's, and needs a way to revoke one early.
- The service runs as one process, and rate limits reset when it restarts.
