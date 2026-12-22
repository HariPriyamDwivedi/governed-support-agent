# Governed support agent

A customer-support agent built with LangGraph, being grown step by step into something you could put in front of a client's customers: model routing, guardrails, PII redaction, an audit trail and evals.

**Status: steps 1 and 2 of 5 done (model layer; knowledge base, retrieval and tools).** See [the design](docs/design/2026-12-21-governed-support-agent-design.md) for where it's going, and [ARCHITECTURE.md](docs/ARCHITECTURE.md) for how it works and why it's built this way.

## What it does today

It's the support agent for **Kirana Cart**, a fictional Indian online store (groceries, electronics, home goods). It answers from 16 policy documents. If you give an order id, it looks the order up and uses what it knows about you: your membership tier, region, delivery method, payment method and what you bought. So "Can I return the vegetables from ORD-10003?" gets the no-returns rule for perishables, even though you're a Gold member with free express returns, and it says which rule applied and why.

It rewrites the question and retries when retrieval is weak. It raises a ticket when it can't help, and it pauses for a manager before promising a refund above ₹5,000.

```
START -> classify -> lookup -> retrieve -> grade
grade --good--> generate
grade --weak--> rewrite -> retrieve        (one retry)
generate --refund > 5000--> approval -> finalize -> END
generate --otherwise-----------------> finalize -> END
```

## How retrieval works

Three sources feed one list of passages:

1. **Keyword search** (TF-IDF): good at exact words like "COD" or "warranty".
2. **Vector search** (Chroma): good at meaning, when the customer's words differ from the document's. Live, it uses the small local model `BAAI/bge-small-en-v1.5` through fastembed. In tests and keyless runs it uses a simple built-in hashing embedding, so nothing is downloaded.
3. **The ontology** (`data/ontology.yaml`): a map of tiers, categories, regions, delivery and payment methods, and the policies linking them, for example `no_perishable_returns -excludes-> return`. It finds those things in the question and in the order, and brings in every policy that touches what was asked. A rule that takes something away (an exclusion) is never dropped, even when a benefit also applies.

Keyword and vector results are merged by **reciprocal rank fusion**. The ontology's passages go first and carry their rule path, so the answer can say `(source: returns_perishables.md via no_perishable_returns -excludes-> return)`.

## Tools

`lookup_order`, `create_ticket` and `request_refund` are LangChain tools backed by a small SQLite database (`data/runtime.sqlite`, seeded from `data/orders.json`). The graph's nodes call them; the model never decides to. An unknown order id gets a ticket, never made-up details. `request_refund` refuses anything above ₹5,000 without an approver.

## The model layer

Every model call goes through [LiteLLM](https://github.com/BerriAI/litellm). Nodes never name a model; they ask for a **group**, and `config/models.yaml` says what each group is:

| Group | Used by | Model (on Groq) |
|---|---|---|
| `fast` | classify, rewrite | `openai/gpt-oss-20b` |
| `smart` | the answer the customer reads | `openai/gpt-oss-120b` |

- If `smart` errors or times out, LiteLLM falls back to `fast`.
- If both fail, the customer gets "I'm having trouble answering right now, so I've raised a ticket for you." and a ticket is opened.
- If the classify step gets back JSON it can't parse, it falls back to simple rules.
- A question with nothing to answer from, an empty question or an unknown order costs no answer-model call.
- Every call is logged with its group, model, tokens, time and cost (`support_agent/usage.py`), and the demo prints them.

## Run it

```bash
python3 -m venv .venv
./.venv/bin/pip install -e ".[dev]"
./.venv/bin/python run.py "How long does express shipping take?"
./.venv/bin/python run.py "Can I return the vegetables from ORD-10003?"   # ontology: perishables exclusion
./.venv/bin/python run.py "Can I get a free return pickup for ORD-10002?" # ontology: Gold benefit
./.venv/bin/python run.py "Where is my order ORD-99999?"                 # unknown order: ticket
./.venv/bin/python run.py "I want a refund of 8000 rupees for ORD-10004" # pauses for approve / reject
./.venv/bin/python -m pytest -q
```

With no API key it runs fully offline on a built-in fake model, which is also what the tests use. To use real models, copy `.env.example` to `.env` and add a free key from [Groq](https://console.groq.com/keys). The first live run downloads the embedding model (about 67 MB) into `.cache/fastembed/`.

## Layout

| Path | What it is |
|---|---|
| `support_agent/graph.py` | State, nodes, conditional edges, the graph |
| `support_agent/retriever.py` | Paragraph chunks, keyword search, rank fusion, the grounding check |
| `support_agent/vector_store.py` | Chroma vector search; rebuilds when the documents change |
| `support_agent/embeddings.py` | fastembed (live) and hashing (offline) embeddings |
| `support_agent/ontology.py` | Loads the ontology, finds entities, picks the policies that apply |
| `support_agent/tools.py`, `store.py` | Order lookup, tickets, refund requests on SQLite |
| `support_agent/models.py` | LiteLLM router and model groups; offline switch |
| `support_agent/offline_model.py` | Deterministic fake model for tests and keyless runs |
| `support_agent/prompts.py`, `schemas.py` | Prompts, and `Intent`, the typed output of classify |
| `support_agent/usage.py` | Callback that records every model call |
| `config/` | Model groups and fallbacks; retrieval thresholds |
| `data/kb/`, `data/ontology.yaml`, `data/orders.json` | The fictional store's policies, ontology and orders |
| `tests/` | 61 tests, all offline |

## Known limits

- Nothing checks that an order belongs to the person asking; a real deployment needs the logged-in customer's id and order lookups scoped to it (step 3).
- The live vector threshold (`vector_min_live` in `config/retrieval.yaml`) is a starting guess. It needs tuning on an eval set (step 4).
- The ontology only knows the words listed as aliases; a product it has never heard of won't be linked to a category unless the order says so.
- The checkpointer is in memory, so a paused approval is lost if the process stops.
- Ticket summaries store the customer's question as written. PII redaction comes in step 3, along with guardrails and an audit log.
- The live Groq path is tested through LiteLLM's mock responses, not against the real API.
