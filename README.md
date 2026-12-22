# Governed support agent

A customer-support agent built with LangGraph, being grown step by step into something you could put in front of a client's customers: model routing, guardrails, PII redaction, an audit trail and evals.

**Status: step 1 of 5 done (model layer).** See [the design](docs/design/2026-12-21-governed-support-agent-design.md) for where it's going, and [ARCHITECTURE.md](docs/ARCHITECTURE.md) for how it works and why it's built this way.

## What it does today

It answers questions from a small set of store policy documents. When retrieval is weak it rewrites the question and tries again. Before promising a refund above ₹5,000 it pauses and waits for a manager to approve or reject.

```
START -> classify -> retrieve -> grade
grade --good--> generate
grade --weak--> rewrite -> retrieve        (one retry)
generate --refund > 5000--> approval -> finalize -> END
generate --otherwise-----------------> finalize -> END
```

## The model layer

Every model call goes through [LiteLLM](https://github.com/BerriAI/litellm). Nodes never name a model; they ask for a **group**, and `config/models.yaml` says what each group is:

| Group | Used by | Model (Groq free tier) |
|---|---|---|
| `fast` | classify, rewrite | `llama-3.1-8b-instant` |
| `smart` | the answer the customer reads | `llama-3.3-70b-versatile` |

- If `smart` errors or times out, LiteLLM falls back to `fast`.
- If both fail, the customer gets "I'm having trouble answering right now, so I've raised a ticket for you." instead of an error.
- If the classify step gets back JSON it can't parse, it falls back to simple rules.
- A question with nothing to answer from, or an empty question, costs no model call at all.
- Every call is logged with its group, model, tokens, time and cost (`support_agent/usage.py`), and the demo prints them.

Switching provider (OpenAI, Anthropic, a local Ollama model) is a change to `config/models.yaml` only.

## Run it

```bash
python3 -m venv .venv
./.venv/bin/pip install -e ".[dev]"
./.venv/bin/python run.py "How long does express shipping take?"
./.venv/bin/python run.py "Can I get my money back?"          # weak match, rewrites and retries
./.venv/bin/python run.py "I want a refund of 8000 rupees"    # pauses for approve / reject
./.venv/bin/python -m pytest -q
```

With no API key it runs fully offline on a built-in fake model, which is also what the tests use. To use real models, copy `.env.example` to `.env` and add a free key from [Groq](https://console.groq.com/keys).

## Layout

| Path | What it is |
|---|---|
| `support_agent/graph.py` | State, nodes, conditional edges, the graph |
| `support_agent/models.py` | LiteLLM router and model groups; offline switch |
| `support_agent/offline_model.py` | Deterministic fake model for tests and keyless runs |
| `support_agent/prompts.py` | All prompts (LangChain `ChatPromptTemplate`s) |
| `support_agent/schemas.py` | `Intent`, the typed output of classify |
| `support_agent/usage.py` | Callback that records every model call |
| `support_agent/retriever.py` | Small TF-IDF retriever over `data/kb/` |
| `config/models.yaml` | Model groups, fallbacks, retries, timeout |
| `data/kb/` | The policy documents the agent answers from |
| `tests/` | 27 tests, all offline |

## Known limits

- Retrieval is still keyword TF-IDF, so it has no sense of meaning. Embeddings, a vector store and a richer knowledge base come in step 2.
- The checkpointer is in memory, so a paused approval is lost if the process stops.
- The live Groq path is tested through LiteLLM's mock responses, not against the real API.
- No guardrails, PII redaction or audit log yet. Those are step 3.
