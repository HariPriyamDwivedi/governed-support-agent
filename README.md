# LangGraph support agent (learning project)

A small customer-support agent I built in December 2026 to learn LangGraph. It answers questions from a few policy documents, retries with a better query when retrieval is weak, and pauses for a manager's approval before a large refund.

## Run it

```bash
python3 -m venv .venv
./.venv/bin/pip install langgraph langchain-core pytest
./.venv/bin/python run.py "How long does express shipping take?"
./.venv/bin/python run.py "Can I get my money back?"          # weak match, rewrites and retries
./.venv/bin/python run.py "I want a refund of 8000 rupees"    # pauses for approve / reject
./.venv/bin/python -m pytest -q
```

It runs fully offline. If `OPENAI_API_KEY` is set and `langchain-openai` is installed, a real model writes the answer instead of the offline fallback.

## The graph

```
START -> classify -> retrieve -> grade
grade --good--> generate
grade --weak--> rewrite -> retrieve        (one retry)
generate --refund > 5000--> approval -> finalize -> END
generate --otherwise-----------------> finalize -> END
```

| File | What it does |
|---|---|
| `agent.py` | State, nodes, conditional edges, the graph |
| `retriever.py` | Small TF-IDF retriever over `docs/` (one line = one chunk) |
| `llm.py` | Answer generation: OpenAI if a key is set, otherwise offline |
| `run.py` | Terminal demo, including resuming after approval |
| `test_agent.py` | 6 tests: direct answer, retry loop, "I don't know", small refund, approve, reject |

## Known limits

- TF-IDF has no sense of meaning. "Express shipping" ranks the "International shipping" line first, and the right line comes second.
- The refund amount is read with a regex, not a model.
- The checkpointer is in memory, so state is lost when the process ends.
