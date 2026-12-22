# Architecture

_Describes the code as of step 1 (model layer). Updated as each step lands._

## In two lines

A LangGraph graph answers customer-support questions from policy documents, retries when retrieval is weak, and pauses for a human before a large refund. Every model call goes through LiteLLM and is routed by job: a small model for the cheap steps, a bigger one for the answer.

## The pieces

```
                         run.py / tests
                               │  invoke(question, config{thread_id, callbacks=[UsageLog]})
                               ▼
┌──────────────────────────── graph.py (LangGraph) ────────────────────────────┐
│                                                                              │
│  classify ──► retrieve ──► grade ──good──► generate ──refund>5000──► approval │
│     │            ▲           │                │                  (interrupt) │
│     │            └─ rewrite ◄┘weak            └──otherwise──► finalize ◄─────┘│
│     │               │                                            │           │
└─────┼───────────────┼────────────────────────────────────────────┼───────────┘
      │ fast          │ fast              smart (generate)          ▼
      ▼               ▼                     ▼                     answer
┌──────────────── models.py: get_chat_model(group) ────────────────┐
│ online:  ChatLiteLLMRouter ──► LiteLLM Router (config/models.yaml)│
│            fast  = groq/openai/gpt-oss-20b                       │
│            smart = groq/openai/gpt-oss-120b, falls back to fast   │
│ offline: OfflineChatModel (rules, no network)                    │
└──────────────────────────────────────────────────────────────────┘
      retriever.py: TF-IDF over data/kb/*.md          usage.py: UsageLog callback
```

| File | Job |
|---|---|
| `support_agent/graph.py` | State, the seven nodes, the two routing functions, `build_graph()` |
| `support_agent/models.py` | Reads `config/models.yaml`, builds the LiteLLM `Router`, hands out a chat model per group, decides online vs offline |
| `support_agent/offline_model.py` | A LangChain chat model that does each job with rules; also `rule_classify`, the fallback when a real model's JSON is unusable |
| `support_agent/prompts.py` | The three prompts as `ChatPromptTemplate`s |
| `support_agent/schemas.py` | `Intent`, the Pydantic shape classify must return |
| `support_agent/usage.py` | `UsageLog`, a LangChain callback that records every model call |
| `support_agent/retriever.py` | TF-IDF search; one line of a document is one chunk |

## One request, step by step

Question: "Can I get my money back?"

1. **classify** (`fast`). Prompt → model → `PydanticOutputParser(Intent)`. Writes `intent="refund"`, `refund_amount=None`, `order_id=None`, `query=question`, `rewrites=0` to state. If the model's reply isn't valid `Intent` JSON, `rule_classify` does it with keywords and a regex instead. An empty question skips the model.
2. **retrieve** (no model). TF-IDF top 3 chunks for `query`, stored as plain dicts so the checkpointer can save them.
3. **grade** (no model). `grounded = top score ≥ 0.25`. Here the words "money back" aren't in the documents, so it's weak.
4. **rewrite** (`fast`). The model turns the question into words the documents use ("... refund"). `rewrites` goes to 1. Back to retrieve; if it's still weak after one retry, it moves on to generate anyway.
5. **generate** (`smart`). Only if something is grounded: the chunks go in as `[source] text` lines and the model must cite them. Nothing grounded → "I don't know based on the documents I have." with no model call. Model failure (after LiteLLM's retry and the smart→fast fallback) → the trouble message and `needs_ticket=True`.
6. **after_generate**. `refund_amount > 5000` → **approval**, which calls `interrupt()`. The graph stops and the checkpointer keeps the state under the `thread_id`. A manager resumes it with `Command(resume="approve" | "reject")`.
7. **finalize** writes `final`.

Throughout, each node passes its `RunnableConfig` to its chain, so the `UsageLog` in the run's callbacks sees every model call: group (from the `group:<name>` tag), model, tokens, latency and cost. For this question that's three calls: fast, fast, smart.

## Decisions and tradeoffs

**LangGraph, not a plain LangChain chain or a ReAct agent.** The flow has a loop (rewrite and retry) and a pause for a person. A chain can't loop or pause. A ReAct agent could, but the model would decide the control flow, which makes cost and behaviour hard to predict and test. Here the graph decides the flow and the model only does the language work. Cost: more code than `create_react_agent`, and new behaviour means a new node or edge.

**LiteLLM between the code and the providers.** Nodes ask for `fast` or `smart`; the YAML says which model that is. One place for retries, timeouts and fallbacks, and swapping Groq for OpenAI, Anthropic or Ollama doesn't touch the graph. Alternatives: provider SDKs directly (every provider change touches code, and each has its own retry and error handling) or OpenRouter (one key for many models, but a hosted middleman and its markup). Cost: one more dependency, and the LangChain adapter (`langchain-litellm`) still reads some Router attributes LiteLLM has deprecated.

**Routing by job instead of one model.** Classify and rewrite are short, structured jobs a small model does well. Only the answer the customer reads goes to the bigger model. On LiteLLM's price list for Groq, the 20B model costs about half as much per token as the 120B one ($0.17 vs $0.33 per million input tokens, $0.36 vs $0.71 output), so two of the three calls in a typical request cost about half. Cost: two models to watch, and a small model can misclassify (the rule fallback and later evals cover that).

**Groq.** It has a free tier and is fast, which suits a demo anyone can run. Alternatives: OpenAI (no free tier) or a local Ollama model (free and private, but a multi-GB download and slower on a laptop). It's a config line, so this choice is cheap to change.

**A text parser for classify, not tool-calling structured output.** `PydanticOutputParser` works with any model that can write JSON, including the offline fake, and a failed parse has an obvious fallback. Tool-calling (`with_structured_output`) is more reliable on models that support it well, so it's a likely upgrade once evals show how often parsing fails.

**An offline fake model instead of mocking HTTP.** `OfflineChatModel` is a real LangChain chat model, so the whole graph, the parsers and the callbacks run exactly as they do live. Tests are fast, free and deterministic, and someone without a key can still run the project. The live path is checked separately with LiteLLM's own `mock_response`, which goes through the real Router and adapter without the network. Cost: the fake's rules are not a model, so it can't tell you about answer quality. That's what evals against real models are for (step 4).

**Degrade, don't crash.** Every model step has a defined failure behaviour: classify falls back to rules, rewrite retries with the original words, generate returns the trouble message and flags a ticket.

## Known limits

- TF-IDF retrieval has no sense of meaning; "express shipping" ranks the international-shipping line first. Embeddings and a vector store come in step 2.
- The checkpointer is in memory, so a paused approval is lost if the process stops.
- The refund amount comes from the model (or the regex fallback). Nothing double-checks it before the approval decision.
- When generate fails on a large refund, the approver still sees the trouble message as the proposed answer.
- A failed rewrite isn't recorded anywhere yet; the audit log comes in step 3.
- No guardrails, PII handling, tracing or evals yet (steps 3 and 4).
