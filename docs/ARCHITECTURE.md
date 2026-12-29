# Architecture

_Describes the code as of step 5 (API, Docker and CI)._

## In two lines

A LangGraph graph answers customer-support questions for a fictional store, using keyword search, vector search and an ontology of the store's policies, plus the customer's order when one is named. Every model call goes through LiteLLM and is routed by job; tools for orders, tickets and refunds are called by the graph, not chosen by the model. A `SupportAgent` wrapper removes personal data before the graph runs, guard nodes check what comes in and what goes out, and every decision lands in a hash-chained audit log.

## The pieces

```
      api.py (FastAPI): token → who; rate limit; own conversations only      run.py / evals / tests
                                     │ ask(question, customer_id, thread_id) / decide(thread_id, decision, approver)
                                     ▼
┌──────────────────────────── agent.py (SupportAgent) ──────────────────────────────────┐
│ pii.Redactor: Presidio + spaCy ─► card? stop ─► "<PHONE_NUMBER_1>" (mapping in memory) │
│ callbacks: BudgetGuard (cost ceiling), UsageLog, tracer (Langfuse or local JSONL)     │
│ audit.AuditLog: hash-chained JSONL, each request carrying its trace_id                │
└──────────────────────┬─────────────────────────────────────────────▲──────────────────┘
                       │ redacted question, customer_id               │ final → restore PII
                       ▼                                              │
┌──────────────────────────────── graph.py (LangGraph) ─────────────────────────────────┐
│ guard_input ─blocked─► finalize      (injection rules; blocked topics; no model)      │
│ guard_model (guard) + classify (fast; fills in "it" first), at the same time ─► gate  │
│ gate ─guard_model says injection─► finalize;  otherwise:                              │
│             lookup ─► retrieve ─► grade ─good─► generate ─► guard_output ─► approval  │
│             │ tool       │  ▲        │ weak       (smart)     │       (interrupt)     │
│             │            │  └ rewrite◄┘ (fast)                └─otherwise─► finalize ◄┘│
│             ▼            ▼                                              │ tools        │
│     lookup_order   keyword ─┐                                 create_ticket          │
│                    vector  ─┴► fuse (RRF) ─┐                  request_refund         │
│                    ontology ───────────────┴► chunks: ontology first, then search    │
└───────────────────────────────────────────────────────────────────────────────────────┘
   models.py: group → LiteLLM Router (fast = openai/gpt-6-luna,
              smart = gemini/gemini-3.8-flash, smart falls back to fast) or OfflineChatModel
   store.py: SQLite (orders loaded from data/orders.json, scoped by customer_id; tickets; refund_requests)
   sessions.py: Postgres with SUPPORT_AGENT_POSTGRES (docker compose), else SQLite; a paused approval survives a restart
   after the reply, in the background: agent._compact folds turns older than the last three into a summary
   config/policy.yaml: limits, approvers, blocked topics, PII actions, cost ceiling, allowed models
   data/: kb/*.md (16 policy docs), ontology.yaml (entities + relations), orders.json
```

| File | Job |
|---|---|
| `api.py` | `create_app()`: `/chat`, `/approvals/{thread_id}`, `/health`; errors without details |
| `portal.py`, `accounts.py` | The web app's routes and its files; demo sign-in |
| `desk.py`, `files.py` | `Desk`: messages, files and cases, in Postgres or SQLite; what a file is, cleaning photos, reading PDFs |
| `frontend/` | The web app: sign-in, customer chat, manager's queue |
| `auth.py`, `ratelimit.py` | HMAC tokens `issue()` / `verify()`; sliding-window `RateLimiter` |
| `agent.py` | `SupportAgent`: redact → graph → restore; audit events; budget stop; one request at a time per conversation |
| `pii.py` | `Redactor` (Presidio, spaCy `en_core_web_sm`, Indian + custom recognizers), `restore()` |
| `guardrails.py` | `injection_score()`, `blocked_topic()`, `check_answer()` |
| `policy.py` | `Policy` (Pydantic, no unknown keys), `get_policy()` |
| `audit.py`, `budget.py` | `AuditLog.record/verify`, CLI; `BudgetGuard` callback |
| `tracing.py` | `LocalTracer` (graph / node / llm / tool spans), `make_tracer()` picks Langfuse when keys are set |
| `evals/` | `datasets.py` (strict case schema), `run.py` (one fresh DB, checkpoint, audit and trace per case), `scoring.py`, `thresholds.yaml` |
| `graph.py` | State, the nodes, the routing functions, `build_graph()`, `make_checkpointer()`, `compact()` |
| `saved_answers.py` | `is_general()`: may this answer be reused; `SavedAnswers`: in memory, hashed questions, 24 hours |
| `progress.py` | Turns graph steps into fixed progress messages |
| `retriever.py` | Paragraph chunks; TF-IDF search; `fuse()` (reciprocal rank fusion); `is_grounded()` |
| `sessions.py`, `postgres.py` | `open_checkpointer()`, `open_threads()`: Postgres or SQLite; the shared connection pool |
| `vector_store.py` | `PostgresVectorRetriever` (pgvector, HNSW) or `VectorRetriever` (Chroma): one table or collection per version of the knowledge base; cosine similarity |
| `embeddings.py` | `FastEmbedEmbeddings` (bge-small, live) and `HashingEmbeddings` (offline) |
| `ontology.py` | YAML → `networkx` graph; `find_entities()`, `policies_for()`, `chunks_for()` |
| `tools.py`, `store.py` | `lookup_order`, `create_ticket`, `request_refund` on SQLite |
| `models.py`, `offline_model.py`, `usage.py` | Model routing, the offline fake, per-call usage logging (step 1) |

## One request, step by step

Question from customer CUST-003: "Can I return the vegetables from ORD-10003? Call me on 9876543210." (ORD-10003: a Gold customer in a tier-2 city, express delivery, paid by UPI, vegetables and milk.)

0. **SupportAgent.ask**: Presidio finds the phone number. The question becomes "… Call me on <PHONE_NUMBER_1>.", and the mapping stays in memory. An audit `request` line records `{"PHONE_NUMBER": 1}`, never the number. A card number would stop everything here with a safety message.
0. **guard_input**: the rules' injection score is under 0.5, and no blocked topic, so it carries on. No model has seen the message yet.
0. **guard_model** (live): a small model's injection score, worked out while **classify** runs. If it is 0.5 or more, **gate** drops what classify found and ends the turn.
0. **Follow-ups**, the first part of classify: this is the first question, so it passes through with no model call. Later in a conversation, the fast model fills in what "it" means.
1. **classify** (`fast`): intent `other`, order id `ORD-10003`, no refund amount. It falls back to rules if the JSON can't be parsed.
2. **lookup** (tool): `lookup_order("ORD-10003", "CUST-003")` returns the order. An unknown id, or one belonging to another customer, sets `order_missing`. The two cases look the same.
3. **retrieve** (no model):
   - Keyword top 3 and vector top 3 are fused by rank into the top 4.
   - The ontology finds `return` and `perishables` in the question. The order adds `gold`, `tier2`, `express`, `upi` and `perishables` as context.
   - `policies_for` keeps only policies that touch something the customer asked about, scoring 2 per asked-about link and 1 per order link:
     - `no_perishable_returns`: applies to perishables, excludes return
     - `free_express_returns`: applies to gold, covers return
     - `perishable_quality_claim`: applies to perishables
   - Exclusions are always kept.
   - Each policy's document paragraphs become chunks with `method="ontology"` and the rule path in `via`. They go first, and a search hit for the same paragraph is dropped.
4. **grade**: grounded if any ontology chunk exists, or a keyword score is at least 0.25, or a vector score is at least the configured minimum.
5. **generate** (`smart`):
   - Context lines read like `[returns_perishables.md via no_perishable_returns -excludes-> return] Perishables ... cannot be returned once delivered.`
   - The prompt says to cite sources, use rule paths to decide without describing them, and let an exclusion win over a benefit. If the answer depends on something hidden or unknown, such as a redacted city, it gives the rule and says what it depends on.
   - An unknown order gets "I couldn't find order …", and a ticket is flagged with no model call.
6. **guard_output**: the answer names `returns_perishables.md`, has no raw personal data, and promises no refund, so it passes. Otherwise it becomes "I'm not certain about that…" plus a ticket. If the model says it doesn't know and cites nothing, the customer gets the standard "I don't know" and no ticket.
7. **approval** (only for refunds above the limit): `interrupt()`. The graph is saved to SQLite and resumed with `{"decision", "approver"}`. An approver not in the policy counts as a rejection.
_Also in retrieve:_ the customer's own order becomes one more context passage, last, so the answer can say "ORD-10003 was delivered on…" and "where is my order?" has something to answer from.

8. **finalize**: opens a ticket if one is flagged. After an approval, it records a refund request with the approver's id. A refund within the limit is recorded without one, for support staff. It also saves a short copy of the turn for follow-ups.
9. **SupportAgent**: writes `model_call`, `tool` and `reply` audit lines, swaps `<PHONE_NUMBER_1>` back to the customer's number, and returns the reply.

## Decisions and tradeoffs

**Hybrid search, not vector-only.** Customers write "COD", "atta" or an order number; embeddings blur exact tokens like these, and keyword search catches them. Embeddings catch "can't log in" ≈ "password reset" when the words differ. Running both and fusing is a common production pattern, and it costs one extra cheap search. Alternative: vector-only, which is simpler but misses exact terms. Another option is a cross-encoder reranker on top, which is more accurate but adds a model call or a bigger download. That's a candidate once evals show where ranking fails.

**Reciprocal rank fusion, not blending scores.** TF-IDF cosine and embedding similarity are on different scales, so adding them is meaningless without calibration. RRF only uses ranks: a passage that both methods rank highly wins. Cost: it ignores how confident each method was, so grounding uses each method's own threshold separately (`config/retrieval.yaml`).

**An ontology in YAML + networkx, not Neo4j, and not "just RAG".** Similarity search returns passages that look like the question. It can't know that the Gold benefit is cancelled by the perishables rule, or that a tier-2 order matters to an express question. The ontology encodes those links explicitly, reviewable in one file, and the path explains every answer. YAML + networkx is enough at this size, with no server to run, and the file doubles as documentation. Neo4j would be the step up for thousands of entities or for queries the business writes itself, at the cost of another service to run. Cost today: someone has to maintain the aliases and links, and anything not listed is invisible to it.

**Policies must touch the question; the order only adds weight.** An open two-hop walk from every entity pulled in nearly every policy. Requiring a link to something the customer asked about keeps the context small and on topic. Cost: a policy that matters only because of the order (say, COD not being available in a remote region) won't show up unless the question mentions payment.

**Exclusions are never dropped.** The worst failure for a support agent is promising something a rule takes away. Exclusion policies that touch the request survive any cut-off, at the cost of a slightly longer context.

**pgvector in Docker, Chroma without it.** Conversations need Postgres in Docker anyway, so the vectors live there too: one database to run, back up and secure. A Chroma server was built first and dropped, because every release has an unfixed flaw that lets anyone who can reach it run code (PYSEC-2026-311). Without Docker, Chroma runs inside the process and needs no server. A test checks that both find the same policies. There is one table or collection per version of the knowledge base, keyed by a hash of the files and the embedding class, so a changed document can never be served from a stale index. The index is HNSW, not IVFFlat: it needs no training data and stays accurate as rows are added. Cost: slower to build, and approximate once Postgres starts using it.

**fastembed bge-small, live only; hashing embeddings in tests.** bge-small is about 67 MB, runs on CPU and needs no API key or per-call cost. Tests use a deterministic hashing embedding instead of mocking: Chroma, fusion and grounding all run for real, offline and repeatably. Cost: the hashing embedding is lexical, so tests don't measure semantic quality. Evals will, against the real model.

**Tools called by nodes, not chosen by the model.** Looking up an order, opening a ticket and recording a refund have clear triggers (an order id was given, something failed, a manager approved, a small refund was asked for). Letting the model decide when to call them adds a way to get it wrong and a model call, and buys nothing here. Code decides; the tools are still LangChain `@tool`s, so a model-driven agent can use them later. `request_refund` checks the approval limit itself, so even a wrong caller can't skip the manager.

**Redact before the graph, in a wrapper, not inside a node.** If redaction were a node, the raw question would already be in the graph's input state and so in the checkpointer. Redacting outside means no code path anywhere sees the raw value: models, saved state, tickets, logs, traces. Cost: the mapping has to live somewhere. It lives in the wrapper's memory only, so after a restart replies show placeholders instead of values. That's a safe failure.

**Presidio, not regex only, and not an LLM.** Regex handles fixed formats (phones, PAN, IFSC) well and misses names and places. An LLM finds everything but means sending the raw data to a model, which is exactly what we're preventing, and it's slow and costs money. Presidio combines a local NER model (spaCy) for names and places with pattern recognizers that have checksums and context words, and it's easy to add our own (UPI, IFSC, Indian mobile). Cost: spaCy's small model misses some names. The large model (about 400 MB) or a transformer would catch more.

**Placeholders, not masking with `****`.** `<PHONE_NUMBER_1>` keeps meaning ("they gave a phone number"), stays the same across turns, and can be put back for the customer. `****` loses all three.

**Injection: rules first, plus a score from a small model.** Rules are free, instant and explainable, and catch the common attacks. Live, `gpt-6-luna` also scores the message, which catches new wordings the rules miss, such as an attack dressed up as a head-office policy. A general model can itself be tricked, so the higher of the two scores wins: it can add a block, never remove one. Cost: one more small call per message, and a harmless message could be blocked. The real protection is structural, though: tools aren't chosen by the model, and refunds need a named approver whatever the text says.

**The region, not the city.** Whether same-day delivery is available depends on the city, which is redacted. `Redactor.regions` looks each hidden place up in `delivery_areas` (`config/policy.yaml`) before the graph runs, and the model gets only a note such as "<LOCATION_1> is one of our metro cities". Listed cities are always redacted, even where spaCy misses them. Cost: "metro" narrows the customer to eight cities, and that label is saved with the conversation. The list is matched by name, so an unlisted area inside a metro city isn't recognised; the reply points to the pin code check.

**The safety score and the sorting run together.** Each is a model call of 1 to 2 seconds, and neither needs the other's result. Running them at once cut the time before the answer from 2.7 to 1.7 seconds (median of 12 live questions). Cost: a message that only the guard model catches has already been read by the sorting model, and that call is paid for. The sorting model can't call tools or write to the customer, and `gate` waits for both before anything is looked up, answered or recorded.

**Saved answers, by exact repeat only.** An answer to a general policy question is kept for 24 hours and reused for the same words, so a repeat needs no model call. `saved_answers.is_general` decides: a first question that names no person, place or order, asks for no refund, and got an answer that passed every check. The input rules run before a saved answer is used and `guard_output` runs after. Matching by meaning would catch more repeats, but "opened" and "unopened" look alike and have different answers. Cost: a poor answer that passes the checks is repeated until it expires or the service restarts.

**Rules decide when the sorting model is needed.** It only finds an order id, an amount and whether they want a refund now. `nothing_to_sort` skips it when the message has no digits, no number or money words, and only Latin letters. When unsure, the model reads it. The safety score still runs.

**Progress is streamed, the answer isn't.** Measured live, the answer model's full text came at most 0.9 seconds after its first words, and usually within 0.3, so streaming it would save little and would show text before `guard_output` had checked it. `POST /chat/stream` sends fixed progress messages and then the same checked reply as `/chat`.

**Give up on a hanging model early.** Gemini usually answers in 2 to 4 seconds but sometimes hangs. The router used to wait 20 seconds and then try it again, so a customer could wait over 40. Now `smart` gets 8 seconds and a timeout goes straight to the backup (`fast`, another provider). Errors that come back quickly still get one retry. Cost: a slow answer that would have arrived is thrown away, and may still be billed, and the backup writes a few more answers.

**Source tags stay inside.** The model tags each fact with its document and rule path, which the source check, evals and traces rely on but customers can't use. `without_sources` removes them in `api.py`, the last step before a customer reads the reply, so everything before it still sees them.

**Output checks in code.** Citation, leaked-PII and refund-promise checks are regex and set lookups: cheap and certain. Cost: "names a source" isn't "the source supports this claim". That needs evals (step 4).

**Hash-chained JSONL for audit, not a database table.** Append-only lines are easy to ship anywhere, read with any tool and check with a few lines of code. The chain makes an edit or a deleted line visible. Cost: whoever can rewrite the whole file can recompute the chain, so production needs write-once storage behind it.

**Postgres for conversations in Docker, SQLite elsewhere.** Both survive a restart. Postgres is what several workers would need; SQLite needs no server, which suits `run.py` and the tests. Orders, tickets and refunds stay in SQLite for now. Every session lookup is by conversation id, so the primary keys, which start with `thread_id`, are the only indexes needed; the README lists them with timings.

**Policy in YAML with a strict schema.** Rules that compliance or ops might change live in one reviewed file, not scattered constants. Pydantic rejects unknown keys, so `refund_aproval_limit` fails at startup instead of silently falling back to a default.

**Langfuse, with a local JSONL fallback, not LangSmith or Phoenix.** Langfuse is open source, can be self-hosted (a client's data can stay in their cloud), has a free cloud tier and a LangChain callback. LangSmith is the most polished for LangChain, but it's a hosted product, and self-hosting needs an enterprise plan. Phoenix (Arize) is open source and OpenTelemetry-based, a fine choice too; Langfuse's prompt management and session view fit a support agent better. The local tracer means tracing works with no account at all, and it lets the eval suite check traces for leaked personal data.

**Our own scorer, not Ragas or DeepEval.** Most of what matters here is deterministic: was the right document retrieved, did the right rule path fire, was the attack blocked, did a value leak? Those are set lookups, cheap, exact and repeatable. Ragas and DeepEval mostly score with an LLM judge, which costs money, varies run to run, and can't run in a free offline test. The one judged metric, faithfulness, is live-only and uses a plain YES/NO prompt. Ragas's faithfulness metric would be the drop-in upgrade.

**Offline evals gate every change; live evals measure quality.** Offline, the fake model makes runs free and identical, so the suite can live in the tests. It can't judge writing, so offline checks whether the fact the answer needs was in the context. `--live` checks the real answer and adds the judge.

**A held-out set.** The golden, adversarial and PII sets found the bugs that were then fixed, so their 100% says little on its own. The held-out set was written after the fixes and isn't tuned against, with one exception: `h-wrong-item` exposed a missing ontology topic (wrong deliveries) that customers would hit, so it was fixed and no longer counts as unseen. On the other 14, 11 pass offline and 14 passed in the live run. `h-pii-whatsapp` also shaped the answer prompt's wording for partly answered questions, so its live pass isn't unseen evidence either. Those are the honest numbers, and the failures stay listed.

**Judge bias.** The judge is the same model that wrote the answer (`smart`), which tends to approve its own style. Fine for a trend line; for a number a client relies on, use a different model family as judge and spot-check by hand.

**State is reset at the start of every turn.** The checkpointer keeps graph state between questions, which is what lets a refund wait for days. It also meant that an approval from one question was still set for the next, so a second refund was recorded under a manager who never saw it. `guard_input` now clears everything a turn works out for itself (`FRESH_TURN`). The evals missed this because each case was a single question; `tests/test_conversations.py` covers several turns.

**Rewrite the follow-up, don't send the whole chat.** From the second message on, the fast model turns "when was it placed?" into a question that stands alone, using the last three turns cut to 300 characters each. Search needs that anyway, since "it" matches nothing, and the prompts stay small however long the chat gets. Cost: one more small model call per follow-up, and older turns survive only as a summary (next).

**Summarise older turns, after the reply.** The last three turns stay word for word. Once three more have piled up behind them, the fast model folds those into notes of at most 1,200 characters. It runs in the background, so nobody waits; the next question can arrive meanwhile and nothing is lost, because the notes replace only the turns they cover. If the model fails, the turns stay and the next turn tries again. A refund waiting for a manager is never touched. The notes only help to reword a follow-up, and an amount in them can't start a refund. Cost: one small model call every three turns in long chats, and details can be lost.

**Memory can name the order, never the money.** The rewrite is a model's output, so it isn't trusted with refunds. On a follow-up, an amount seen in earlier turns counts only if the customer writes it again, and the current message itself must ask for a refund. Cost: "yes, do that" isn't enough; the customer has to state the amount.

**Small refunds are requests, not payments.** The policy lets support staff approve up to ₹5,000, so the agent records the request and says a person will review it. The checks (same request once, not more than was paid, no splitting past the limit) run in the same database transaction as the insert, so parallel requests can't slip through.

**One request at a time per conversation, many conversations at once.** Endpoints run in a thread pool. Each run has its own trace and cost record, and a lock per conversation means two managers approving together produce one refund and one 409. A question asked while a refund waits gets the "waiting" reply instead of quietly dropping the refund.

**FastAPI, not Flask or LangServe.** Request and response shapes are Pydantic models, so bad input is refused before any code runs and `/docs` comes free. Flask would need that added. LangServe exposes a chain directly, which is the wrong shape here: this API has to hide the graph's state, not publish it.

**Small HMAC tokens, not JWT or OAuth.** The service only needs "who is this, and are they a customer or an approver?", so a signed `{sub, role, exp}` is enough, with one algorithm and nothing to configure wrongly. It stands in for the shop's own login. In production, `verify()` becomes a check of the identity provider's JWTs (issuer, audience, rotating keys) and nothing else changes. The token says who an approver is; `policy.yaml` says whether they may approve today, so removing someone takes effect without waiting for tokens to expire. Cost: no way to revoke a single customer token before it expires (24 hours).

**404, not 403, for someone else's conversation.** A 403 would confirm that it exists. Conversation ids are random and made by the server.

**In-memory rate limit and placeholders, so one worker.** Simple, and right for a demo. With several workers each would count separately, and a reply could land on a worker without the placeholder mapping. The step up is Redis for both, with the mapping encrypted and short-lived, and Postgres for orders and tickets as well as conversations.

**A lockfile with hashes, and CI builds the image.** `requirements.lock` pins every package, including the indirect ones, and pip refuses a file whose hash differs. CI builds the same image from it and runs a real refund through the running container, because static checks can't tell whether it starts. GitHub Actions are pinned to commits, since a tag can be moved.

**Reviewed exceptions, not a muted audit.** The first audit found 14 entries in ChromaDB, orjson and Pillow, none with a fix released. Each was checked: ChromaDB's are in its HTTP server, which never runs here; nothing in a request calls orjson; Pillow's is in an image feature. They're ignored one by one, by id and with the reason, so a new advisory still fails the build.

**Photos go to people, not to a vision model.** A model could describe the damage, and that would save staff time. But everything else here rests on models never seeing raw personal data, and a photo can show a face, an address label or a bank card. So a photo opens a ticket, or joins the refund that is waiting. The step up is a local model that blurs faces and text first, or a provider agreement that allows raw images.

**One list of cases, not separate refunds and tickets.** Both mean "a person must do something", so a manager has one queue. The graph's saved state still decides whether a refund is waiting; a case only shows it.

**React and TypeScript, built to plain files.** The service serves them itself, so there is one address, no cross-site rules to open up and no second server. The page asks for news every four seconds instead of holding a WebSocket open: simpler, and quick enough for people.

**The token lives in the browser tab.** `sessionStorage` lets a customer and a manager be signed in side by side, which suits a demo. A real site would use an HttpOnly cookie from its own login, which page scripts can't read. A strict content policy blocks other sites' scripts meanwhile.

## Known limits

- The service issues its own demo tokens; a real deployment verifies its identity provider's.
- One process only (see above). Nobody is notified when a refund is waiting or decided.
- spaCy's small model misses some names (a first name on its own).
- The audit chain detects edits, not a full rewrite; production needs append-only storage.
- `vector_min_live` (0.70) is a starting guess for bge-small. It needs tuning on an eval set.
- The ontology only knows its listed aliases. A product it has never heard of isn't linked to a category unless the order says so.
- Policies relevant only because of the order, and not the question, are not surfaced (see above).
- The placeholder mapping is in memory, so after a restart replies show placeholders.
- The refund amount comes from the model (or the regex fallback). It can't pass what was paid for the order, but a wrong amount below that is left for the manager or support staff to notice.
