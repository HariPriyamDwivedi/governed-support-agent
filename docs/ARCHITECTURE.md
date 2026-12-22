# Architecture

_Describes the code as of step 2 (knowledge base, hybrid and ontology retrieval, tools). Updated as each step lands._

## In two lines

A LangGraph graph answers customer-support questions for a fictional store, using keyword search, vector search and an ontology of the store's policies, plus the customer's order when one is named. Every model call goes through LiteLLM and is routed by job; tools for orders, tickets and refunds are called by the graph, not chosen by the model.

## The pieces

```
                               run.py / tests
                                     │ invoke(question, config{thread_id, callbacks=[UsageLog]})
                                     ▼
┌──────────────────────────────── graph.py (LangGraph) ─────────────────────────────────┐
│ classify ─► lookup ─► retrieve ─► grade ─good─► generate ─refund>5000─► approval      │
│   (fast)    │ tool       │  ▲        │ weak       (smart)     │       (interrupt)     │
│             │            │  └ rewrite◄┘ (fast)                └─otherwise─► finalize ◄┘│
│             ▼            ▼                                              │ tools        │
│     lookup_order   keyword ─┐                                 create_ticket          │
│                    vector  ─┴► fuse (RRF) ─┐                  request_refund         │
│                    ontology ───────────────┴► chunks: ontology first, then search    │
└───────────────────────────────────────────────────────────────────────────────────────┘
   models.py: group → LiteLLM Router (fast = groq/openai/gpt-oss-20b,
              smart = groq/openai/gpt-oss-120b, smart falls back to fast) or OfflineChatModel
   store.py: SQLite (orders seeded from data/orders.json, tickets, refund_requests)
   data/: kb/*.md (16 policy docs), ontology.yaml (entities + relations), orders.json
```

| File | Job |
|---|---|
| `graph.py` | State, the eight nodes, the two routing functions, `build_graph()` |
| `retriever.py` | Paragraph chunks; TF-IDF search; `fuse()` (reciprocal rank fusion); `is_grounded()` |
| `vector_store.py` | Chroma collection per version of the knowledge base; cosine similarity search |
| `embeddings.py` | `FastEmbedEmbeddings` (bge-small, live) and `HashingEmbeddings` (offline) |
| `ontology.py` | YAML → `networkx` graph; `find_entities()`, `policies_for()`, `chunks_for()` |
| `tools.py`, `store.py` | `lookup_order`, `create_ticket`, `request_refund` on SQLite |
| `models.py`, `offline_model.py`, `usage.py` | Model routing, the offline fake, per-call usage logging (step 1) |

## One request, step by step

Question: "Can I return the vegetables from ORD-10003?" (ORD-10003: a Gold customer in a tier-2 city, express delivery, paid by UPI, vegetables and milk.)

1. **classify** (`fast`): intent `other`, order id `ORD-10003`, no refund amount. It falls back to rules if the JSON can't be parsed.
2. **lookup** (tool): `lookup_order("ORD-10003")` returns the order. An unknown id sets `order_missing`.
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
   - The prompt says to cite sources, explain rule paths, and let an exclusion win over a benefit.
   - An unknown order gets "I couldn't find order …", and a ticket is flagged with no model call.
6. **finalize**: opens a ticket if one is flagged. After a manager approves a refund on a known order, it records a refund request through `request_refund` (approver "manager").

## Decisions and tradeoffs

**Hybrid search, not vector-only.** Customers write "COD", "atta" or an order number; embeddings blur exact tokens like these, and keyword search catches them. Embeddings catch "can't log in" ≈ "password reset" when the words differ. Running both and fusing is a common production pattern, and it costs one extra cheap search. Alternative: vector-only, which is simpler but misses exact terms. Another option is a cross-encoder reranker on top, which is more accurate but adds a model call or a bigger download. That's a candidate once evals show where ranking fails.

**Reciprocal rank fusion, not blending scores.** TF-IDF cosine and embedding similarity are on different scales, so adding them is meaningless without calibration. RRF only uses ranks: a passage that both methods rank highly wins. Cost: it ignores how confident each method was, so grounding uses each method's own threshold separately (`config/retrieval.yaml`).

**An ontology in YAML + networkx, not Neo4j, and not "just RAG".** Similarity search returns passages that look like the question. It can't know that the Gold benefit is cancelled by the perishables rule, or that a tier-2 order matters to an express question. The ontology encodes those links explicitly, reviewable in one file, and the path explains every answer. YAML + networkx is enough at this size, with no server to run, and the file doubles as documentation. Neo4j would be the step up for thousands of entities or for queries the business writes itself, at the cost of another service to run. Cost today: someone has to maintain the aliases and links, and anything not listed is invisible to it.

**Policies must touch the question; the order only adds weight.** An open two-hop walk from every entity pulled in nearly every policy. Requiring a link to something the customer asked about keeps the context small and on topic. Cost: a policy that matters only because of the order (say, COD not being available in a remote region) won't show up unless the question mentions payment.

**Exclusions are never dropped.** The worst failure for a support agent is promising something a rule takes away. Exclusion policies that touch the request survive any cut-off, at the cost of a slightly longer context.

**Chroma, not FAISS or pgvector.** Chroma runs in-process, persists to a folder, stores the text and metadata next to the vectors, and has a LangChain integration. FAISS is a fast index, but you manage persistence and metadata yourself. pgvector is the right choice once there's a Postgres anyway; it's a likely swap at deployment (step 5). Chroma's anonymous usage reporting is switched off. One collection is kept per version of the knowledge base, keyed by a hash of the files and the embedding class, so a changed document can never be served from a stale index.

**fastembed bge-small, live only; hashing embeddings in tests.** bge-small is about 67 MB, runs on CPU and needs no API key or per-call cost. Tests use a deterministic hashing embedding instead of mocking: Chroma, fusion and grounding all run for real, offline and repeatably. Cost: the hashing embedding is lexical, so tests don't measure semantic quality. Evals will, against the real model.

**Tools called by nodes, not chosen by the model.** Looking up an order, opening a ticket and recording a refund have clear triggers (an order id was given, something failed, a manager approved). Letting the model decide when to call them adds a way to get it wrong and a model call, and buys nothing here. Code decides; the tools are still LangChain `@tool`s, so a model-driven agent can use them later. `request_refund` checks the approval limit itself, so even a wrong caller can't skip the manager.

## Known limits

- Nothing checks that the order belongs to the person asking: anyone who types an order id gets that order used in the answer. A real deployment needs the customer's identity from login, and `lookup_order` scoped to it (step 3).
- `vector_min_live` (0.70) is a starting guess for bge-small. It needs tuning on an eval set.
- The ontology only knows its listed aliases. A product it has never heard of isn't linked to a category unless the order says so.
- Policies relevant only because of the order, and not the question, are not surfaced (see above).
- The in-memory checkpointer loses a paused approval if the process stops.
- Ticket summaries store the question as written. PII redaction arrives in step 3.
- The refund amount comes from the model (or the regex fallback) and isn't checked against the order total yet.
