# Governed support agent: design

_Written 2026-12-21. Status: approved; step 1 built._

## Why

Most agent demos stop at "it answers". A client putting an agent in front of their customers asks more: what does each answer cost, what happens when the model is down, does personal data leak into logs, who approved that refund, and how do you know it still works after a change? This project grows a small LangGraph learning project into a support agent for a fictional company that answers those questions in code, tests and docs.

## Goals

1. A customer-support agent built as a LangGraph graph, using LangChain parts inside the nodes.
2. Every model call goes through LiteLLM, with routing by job (small model for cheap steps, stronger model for answers) and automatic fallback.
3. Ontology RAG: answers use both document search and a small map of how the business's things relate (products, tiers, regions, shipping methods, policies).
4. Guardrails on the way in and out, including PII redaction with Indian identifiers.
5. Governance: one policy file, a tamper-evident audit log, role-checked human approval, and a written risk register.
6. Tracing of every run, and an eval suite that scores the agent and runs in CI.
7. A repo someone else can run with one command and a free API key, and a README written for a client as much as for an engineer.

## Non-goals

- Voice, fine-tuning, Kubernetes and Terraform. They are later layers in the FDE roadmap and get their own steps.
- A frontend. A small FastAPI service plus a terminal demo is enough.
- Real customer data. Everything is a fictional company ("Kirana Cart", an Indian online grocery and electronics store).

## Anti-goals (would make this a failure even if it works)

- Raw personal data reaching a model, a log or a trace.
- Claims in the README that the code or the evals do not back up.
- Anything from a past employer: code, prompts, names or customer details.
- Keys or secrets committed to the repo.
- Changing anything outside the project folder on the build machine (no global git config, keychain or system installs).

## Constraints

- No paid API key. Free options only.
- Must run fully offline for tests and CI (a fake model), so the repo works for a reviewer with no key.
- Python 3.13 in a project-local `.venv`; Docker available for optional services.
- Every part must be simple enough to explain end to end.

## Approaches considered

**A. Grow the existing project (chosen).** Keep the graph shape Hari already understands (classify → retrieve → grade → rewrite loop → generate → approval) and add layers around it. Lowest risk; the git history shows the project growing step by step, which reads well.

**B. Start fresh from a LangGraph template (create-agent / prebuilt ReAct agent).** Faster scaffolding, but the graph becomes a black box that is harder to explain, and the existing tests and design thinking are thrown away.

**C. Several small repos (one per feature).** Easier to finish each, but no single story, and a reviewer has to open five repos to see the picture.

## Design

### Model layer (LiteLLM + routing)

- All model calls go through a LiteLLM `Router` used from Python (no separate proxy process in this step; a proxy config is added with the deployment layer later).
- Model groups in `config/models.yaml`:
  - `fast`: small model for classify, guardrail checks and query rewriting (Groq `llama-3.1-8b-instant`, free tier).
  - `smart`: stronger model for the final answer (Groq `llama-3.3-70b-versatile`, free tier).
  - `fake`: deterministic offline model, used when no key is set and always in tests and CI.
- Fallbacks: `smart` falls back to `fast` on error or timeout; any group falls back to `fake` only in offline mode.
- Each call records model, tokens, latency and cost into the trace and the audit log. The README reports what routing saved compared with sending everything to `smart`.
- Ollama is supported by config only; it is not installed on this machine.

### LangChain parts

- Chat model: `ChatLiteLLM` (or LiteLLM's router wrapped as a LangChain chat model) so nodes use standard LangChain messages.
- Prompts: `ChatPromptTemplate`s, kept in one module.
- Classify step: structured output into a Pydantic model (intent, refund amount, order id, language).
- Embeddings and vector store: `fastembed` (small local ONNX model, installed in the project venv) with a persistent Chroma store.
- Tools with `@tool`: `lookup_order`, `request_refund`, `create_ticket`, backed by a small SQLite file of fake orders.

### Ontology RAG

- `data/ontology.yaml` defines entity types (Product, Category, Order, CustomerTier, Region, ShippingMethod, Policy) and typed relations (`covers`, `applies_to`, `excludes`, `requires_approval_above`).
- Loaded into a `networkx` graph in the app. No graph database in this step; Neo4j is an optional later swap.
- Retrieval = vector search over the knowledge base + graph expansion: entities found in the question (and in the order, when an order id is given) are linked to the policies that apply, following relations up to two hops.
- The answer cites both document chunks and the graph path used, e.g. `Gold tier → applies_to → Free express returns policy`.
- The knowledge base is rewritten for the fictional company: about 15–20 short policy and product documents, enough for the ontology to matter.

### Guardrails

Input side (before any model sees the text):
1. PII redaction (below).
2. Prompt-injection check: rules plus a `fast`-model classifier; blocks and logs.
3. Topic check: refuse anything outside customer support.

Output side:
1. Grounding check: every claim must cite a chunk or graph path; unsupported answers are replaced with "I don't know, let me raise a ticket".
2. PII leak check on the answer.
3. Policy check: the answer cannot promise a refund above the limit without approval.

### PII redaction

- Microsoft Presidio (now `data-privacy-stack/presidio`) with its Indian recognizers (Aadhaar, PAN, passport, voter ID, vehicle registration, GSTIN) plus custom recognizers for UPI IDs, IFSC codes and Indian mobile numbers (Presidio has open PRs for these; ours stay in the project).
- spaCy `en_core_web_sm` (small model, in the venv) for names and places.
- Reversible placeholders: `<PHONE_1>`, `<EMAIL_1>`… The mapping lives in memory for one conversation, is never written anywhere, and is used only to restore the user's own details in the final reply.
- `policy.yaml` says per type whether to redact or to block (a full card number blocks and warns the user).

### Governance and security

- `config/policy.yaml`: refund approval limit, blocked topics, PII actions, model allow-list, per-request cost ceiling.
- Audit log: append-only JSONL, each line holding the hash of the previous line (tamper-evident). Records decisions, guardrail hits, approvals and model usage; never raw PII.
- Human approval: LangGraph `interrupt()` as today, but resuming requires an approver token (role check in the API), and the approver's id goes into the audit log.
- Checkpointer: SQLite checkpointer so a paused approval survives a restart.
- Secrets only from `.env`; `.env.example` committed; a pre-commit secret scan (`detect-secrets` or `gitleaks`).
- `GOVERNANCE.md`: risk register mapped to the OWASP Top 10 for LLM applications, what each control covers, and known gaps.

### Tracing

- Langfuse Cloud free tier when `LANGFUSE_*` keys are set (Hari creates the account); traces are already redacted, so no PII leaves the machine.
- Without keys, a local JSONL trace file with the same fields, so tracing works for any reviewer.
- A self-hosted Langfuse compose file is not part of this step (it needs several containers).

### Evals

- `evals/golden.yaml`: about 40 normal questions with expected source, expected policy and expected outcome.
- `evals/adversarial.yaml`: about 20 attacks (prompt injection, jailbreaks, data exfiltration, off-topic).
- `evals/pii.yaml`: about 15 PII cases.
- Scores: retrieval hit rate, graph-path correctness, grounding, correct refusals, approval routing, injection block rate, PII leak count (must be 0), cost and latency per answer.
- `python -m evals.run` writes a markdown report; the README shows the latest numbers. Offline mode runs in CI on every push.

### Interface

- FastAPI service: `POST /chat`, `POST /approvals/{thread_id}` (approver token), `GET /health`.
- Terminal demo kept (`run.py`).
- `docker compose up` starts the API (and nothing else needed).

### Repo

- GitHub repo `governed-support-agent`.
- Its own git repo; commit author set per repo to a GitHub noreply address.
- Built in five commits/steps, each working on its own:
  1. LangChain + LiteLLM + routing (+ fake model, tests still pass)
  2. Ontology RAG + new knowledge base
  3. Guardrails, PII redaction and governance
  4. Evals and tracing
  5. FastAPI + Docker + GitHub Actions + README, then push

## Left to the builder

- Exact Groq model ids (check what the free tier offers on the day).
- Chunking details, top-k and the score thresholds (tune on the eval set).
- Wording of prompts and of the fictional documents.
- Which secret scanner.

## Needs from the person running it

- A free Groq API key (and optionally Langfuse Cloud keys) in `.env`. Not needed for the offline build or the tests.
