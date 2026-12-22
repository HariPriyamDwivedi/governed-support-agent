# Step 2: Knowledge base, hybrid + ontology retrieval, tools — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Answers come from a real-sized knowledge base for the fictional store "Kirana Cart", found by keyword + vector search plus an ontology that pulls in every policy that applies to the customer's order, tier and region, with tools for orders, refunds and tickets.

**Architecture:** Three retrievers feed one list of chunks. `KeywordRetriever` (today's TF-IDF, chunking by paragraph) and `VectorRetriever` (LangChain `Chroma` over an `Embeddings`) are merged with reciprocal rank fusion. An `Ontology` (YAML → `networkx` graph) finds entities in the question and in the looked-up order and walks up to two hops to the policies that apply; those policies' documents join the chunk list with the graph path attached, so answers can cite both. A new `lookup` node calls the `lookup_order` tool when an order id is given; `finalize` calls `create_ticket` and `request_refund`. Tools are LangChain `@tool`s called by nodes, not chosen by the model.

**Tech Stack:** chromadb + langchain-chroma, fastembed (live only), networkx, sqlite3 (stdlib), LangChain `@tool`.

**Spec:** `docs/design/2026-12-21-governed-support-agent-design.md` ("Ontology RAG", the embeddings/Chroma/tools lines of "LangChain parts").

## Global Constraints

- Tests stay fully offline: no model download, no network, no telemetry. Tests use `HashingEmbeddings` (below); `fastembed` only in live mode.
- Chroma telemetry off (`anonymized_telemetry=False`) everywhere.
- Live embedding model: `BAAI/bge-small-en-v1.5` via fastembed, cached in `.cache/fastembed/` (git-ignored). Downloaded only when the user runs live mode; the first live run prints that it is downloading (~67 MB).
- Facts existing tests rely on stay true in the new knowledge base: express delivery 1 to 2 working days; refunds within 30 days; refunds above 5000 rupees need a support manager's approval.
- Runtime data (`data/runtime.sqlite`, `.chroma/`) is git-ignored and rebuilt from `data/`.
- Everything in `data/` is fictional. No real company, person, phone, email or ID.

## Review Focus

1. An order id that doesn't exist: the agent says it can't find that order and offers a ticket, never invents order details. Test in Task 4.
2. A question that names no entity the ontology knows: retrieval still works from keyword + vector alone; no crash, no empty-path citations. Test in Task 3.
3. An ontology YAML that refers to a missing document or an unknown entity: loading fails with a `ValueError` naming it. Test in Task 3.
4. Two policies that conflict (e.g. Gold free express returns vs "no returns on perishables"): both reach the answer context, the exclusion is not dropped. Test in Task 3.
5. The knowledge base changes: the Chroma index is rebuilt rather than serving stale chunks. Test in Task 2.

---

### Task 1: Kirana Cart knowledge base, ontology data, orders

**Files:**
- Replace: `data/kb/*.md` with 16–18 short docs (one topic each, `# Title` then 2–6 paragraphs). Must include: `refund_policy.md`, `shipping.md`, `accounts.md`, `returns_perishables.md`, `membership_tiers.md` (Silver/Gold/Platinum), `gold_benefits.md`, `express_delivery.md`, `international.md`, `electronics_warranty.md`, `payment_methods.md`, `cancellations.md`, `damaged_items.md`, `delivery_regions.md` (metro vs tier-2 vs remote pin codes), `cod_policy.md`.
- Create: `data/ontology.yaml`, `data/orders.json` (8–10 fake orders `ORD-10001`… with `customer_tier`, `region`, `shipping_method`, `items: [{name, category, price}]`, `placed_on`, `status`).
- Test: `tests/test_data.py`

**Interfaces:**
- Produces: `ontology.yaml` shape:
  ```yaml
  entities:
    gold: {type: CustomerTier, aliases: [gold, gold member]}
    perishables: {type: Category, aliases: [vegetables, fruit, dairy, perishable]}
    express: {type: ShippingMethod, aliases: [express]}
    free_express_returns: {type: Policy, doc: gold_benefits.md}
    no_perishable_returns: {type: Policy, doc: returns_perishables.md}
  relations:
    - [free_express_returns, applies_to, gold]
    - [no_perishable_returns, excludes, perishables]
    - [refund_approval, requires_approval_above, refund_limit_5000]
  ```
  Relation types: `applies_to`, `covers`, `excludes`, `requires_approval_above`. Every `Policy` has a `doc` that exists in `data/kb/`.

- [ ] **Step 1: Write the failing tests** — `test_every_policy_doc_exists`, `test_every_relation_names_known_entities`, `test_orders_reference_known_tiers_regions_and_categories`, `test_kb_keeps_the_facts_tests_rely_on` (asserts the three Global Constraints facts appear in `data/kb/`).
- [ ] **Step 2:** Run `pytest tests/test_data.py -v`. Expected: FAIL.
- [ ] **Step 3:** Write the docs, `ontology.yaml` (about 25–35 entities, 25–40 relations) and `orders.json`.
- [ ] **Step 4:** Run `pytest -q`. Expected: all pass, including the step-1 graph tests.
- [ ] **Step 5:** Commit "Add the Kirana Cart knowledge base, ontology and orders".

### Task 2: Hybrid retrieval (keyword + vector, fused)

**Files:**
- Create: `support_agent/embeddings.py`, `support_agent/vector_store.py`
- Modify: `support_agent/retriever.py` (rename class to `KeywordRetriever`; chunk = paragraph, not line; `Chunk` gains `method: str = "keyword"` and `via: list[str] = []`)
- Test: `tests/test_retrieval.py`

**Interfaces:**
- `embeddings.HashingEmbeddings(dim: int = 512)`: LangChain `Embeddings`; tokens (same tokenizer as the keyword retriever) hashed into `dim` buckets, L2-normalised. Deterministic, offline.
- `embeddings.get_embeddings() -> Embeddings`: `HashingEmbeddings` when `is_offline()`, else `FastEmbedEmbeddings` (a ~15-line wrapper around `fastembed.TextEmbedding("BAAI/bge-small-en-v1.5", cache_dir=".cache/fastembed")`).
- `vector_store.VectorRetriever(kb_dir: Path, embeddings: Embeddings, persist_dir: Path | None = None)`; `.search(query: str, k: int = 3) -> list[Chunk]` with `method="vector"` and score = similarity in [0, 1]. Index rebuilt when the hash of the KB files differs from the one stored with the collection.
- `retriever.fuse(*ranked: list[Chunk], k: int = 4) -> list[Chunk]`: reciprocal rank fusion (`1 / (60 + rank)`), same `(source, text)` merged, keeps each chunk's best raw score and lists every method in `method` (e.g. `"keyword+vector"`).
- `retriever.is_grounded(chunks) -> bool`: true if any keyword score ≥ 0.25 or any vector score ≥ `VECTOR_MIN` (0.55 offline hashing; set from `config/retrieval.yaml` so the live value can differ).

- [ ] **Step 1: Write the failing tests** — `test_hashing_embeddings_are_deterministic_and_normalised`, `test_vector_search_finds_express_delivery`, `test_fuse_merges_duplicates_and_ranks_agreement_first`, `test_index_rebuilds_when_kb_changes` (tmp KB dir, search, edit a file, new `VectorRetriever` sees the new text), `test_grounding_uses_either_method`.
- [ ] **Step 2:** Run `pytest tests/test_retrieval.py -v`. Expected: FAIL.
- [ ] **Step 3:** Implement. Chroma via `langchain_chroma.Chroma` with `chromadb.Settings(anonymized_telemetry=False)`; ephemeral client when `persist_dir` is None.
- [ ] **Step 4:** Run `pytest -q`. Expected: all pass.
- [ ] **Step 5:** Commit "Add hybrid keyword + vector retrieval with rank fusion".

### Task 3: Ontology expansion

**Files:**
- Create: `support_agent/ontology.py`
- Test: `tests/test_ontology.py`

**Interfaces:**
- `Ontology.load(path: Path = ONTOLOGY_PATH, kb_dir: Path = KB_DIR) -> Ontology` — raises `ValueError` naming the missing doc or unknown entity.
- `Ontology.find_entities(text: str) -> list[str]` — alias match, word-bounded, case-insensitive.
- `Ontology.policies_for(entity_ids: list[str], max_hops: int = 2) -> list[PolicyHit]`; `PolicyHit(policy: str, doc: str, path: list[str])` where `path` reads like `["gold", "<-applies_to-", "free_express_returns"]`. Walks both edge directions; `excludes` hits are always kept.
- `Ontology.chunks_for(hits) -> list[Chunk]` — the policy doc's paragraphs with `method="ontology"`, `via=hit.path`, score 1.0.

- [ ] **Step 1: Write the failing tests** — `test_finds_entities_by_alias`, `test_gold_customer_gets_free_express_returns`, `test_perishables_exclusion_survives_alongside_gold_benefit`, `test_two_hops_reach_region_policy_through_order_shipping`, `test_unknown_entities_give_no_hits_and_no_crash`, `test_missing_doc_in_ontology_names_it`.
- [ ] **Step 2:** Run `pytest tests/test_ontology.py -v`. Expected: FAIL.
- [ ] **Step 3:** Implement with `networkx.MultiDiGraph`; BFS over undirected view up to `max_hops`.
- [ ] **Step 4:** Run `pytest -q`. Expected: all pass.
- [ ] **Step 5:** Commit "Add ontology-based policy expansion".

### Task 4: Tools and graph wiring

**Files:**
- Create: `support_agent/tools.py`, `support_agent/store.py`
- Modify: `support_agent/graph.py`, `support_agent/prompts.py`, `support_agent/offline_model.py`, `tests/test_graph.py`
- Test: `tests/test_tools.py`, `tests/test_graph.py`

**Interfaces:**
- `store.Store(path: Path)`: sqlite; tables `orders` (seeded from `data/orders.json` on first open), `tickets`, `refund_requests`. `get_store()` uses `data/runtime.sqlite`; tests pass a `tmp_path`.
- Tools (`@tool`, each reads `get_store()`):
  - `lookup_order(order_id: str) -> dict | None`
  - `create_ticket(summary: str, order_id: str | None = None) -> str` → `"TKT-0001"`…
  - `request_refund(order_id: str, amount: int, approved_by: str | None) -> str` → `"RFD-0001"`; refuses (returns an error string) if `amount > 5000` and `approved_by` is None.
- Graph: `classify → lookup → retrieve → grade → …`.
  - `lookup`: if `order_id`, call `lookup_order`; state gets `order` (dict or None) and `order_missing: bool`.
  - `retrieve`: `fuse(keyword, vector)` + `ontology.chunks_for(policies_for(entities from question + order))`, ontology chunks kept even if fusion cut-off is reached (max 3).
  - `generate`: context lines become `[source] text` and, for ontology chunks, `[source via gold <-applies_to- free_express_returns] text`. If `order_missing`: answer "I couldn't find order <id>. I've raised a ticket so someone can check it." and `needs_ticket=True`, no model call.
  - `finalize`: `needs_ticket` → `create_ticket`, append "Ticket: TKT-…"; approved refund with an order → `request_refund(..., approved_by="manager")`, append "Refund request: RFD-…".
  - `SupportState` gains `order`, `order_missing`, `ticket_id`, `refund_request_id`.

- [ ] **Step 1: Write the failing tests** — tools: `test_lookup_known_and_unknown_order`, `test_ticket_ids_increase`, `test_big_refund_needs_approver`. Graph: `test_order_context_brings_tier_policy` (order of a Gold customer asking about returns → final cites `gold_benefits.md` and the path), `test_unknown_order_raises_ticket_without_model_call`, `test_approved_refund_with_order_creates_refund_request`. Keep all step-1 graph tests passing.
- [ ] **Step 2:** Run `pytest -q`. Expected: the new tests FAIL.
- [ ] **Step 3:** Implement. The offline model's `_answer` must accept the `via` form of context lines.
- [ ] **Step 4:** Run `pytest -q`. Expected: all pass. Then `SUPPORT_AGENT_OFFLINE=1 ./.venv/bin/python run.py "Can I return the vegetables from ORD-10003?"` prints an answer citing the perishables exclusion with its graph path.
- [ ] **Step 5:** Commit "Look up orders and expand policies through the ontology".

### Task 5: Docs

**Files:** `README.md`, `docs/ARCHITECTURE.md`, and the owner's private notes (outside the repo).

- [ ] **Step 1:** README: status line, new layout rows, a "How retrieval works" section, first-live-run download note, known limits.
- [ ] **Step 2:** ARCHITECTURE: updated diagram and request walk-through (with an order id), decisions with alternatives and tradeoffs: hybrid vs vector-only; RRF vs score blending; networkx YAML ontology vs Neo4j vs no graph; hashing embeddings in tests vs mocking; Chroma vs FAISS vs pgvector; tools called by nodes vs model tool-calling.
- [ ] **Step 3:** Private notes: add 6–8 questions with follow-ups on these decisions, checked against the code.
- [ ] **Step 4:** Check no private details in the repo (a grep for past-employer and personal names → no hits). Commit "Document retrieval, ontology and tools".
