# Step 1: Model layer (LangChain + LiteLLM + routing) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Every model call in the support agent goes through LiteLLM, routed by job (`fast` / `smart`) with fallback, using LangChain prompts and parsers inside the LangGraph nodes, and the whole thing still runs offline with a fake model.

**Architecture:** The flat learning project becomes a `support_agent` package with its own git repo. A `models` module reads `config/models.yaml`, builds a LiteLLM `Router`, and hands nodes a LangChain chat model per group (`ChatLiteLLMRouter`), or an `OfflineChatModel` when offline. Nodes build LCEL chains (`prompt | model | parser`) and pass their LangGraph `config` on, so a `UsageLog` callback sees every call with its group, tokens, latency and cost.

**Tech Stack:** Python 3.13, LangGraph 1.x, langchain-core 1.x, langchain-litellm, litellm, PyYAML, pytest.

**Spec:** `docs/design/2026-12-21-governed-support-agent-design.md` (section "Model layer" and "LangChain parts"; embeddings, Chroma and tools move to step 2 with the new knowledge base).

## Global Constraints

- Change nothing outside the project folder: no global git config, keychain or system installs. All packages go in the project `.venv`.
- Git author set for this repo only (no `--global`), using a GitHub noreply address.
- Groups: `fast` = `groq/llama-3.1-8b-instant`, `smart` = `groq/llama-3.3-70b-versatile`; fallback `smart → fast`.
- Offline when `SUPPORT_AGENT_OFFLINE=1` or `GROQ_API_KEY` is unset. Tests always run offline and never touch the network.
- Routing: `classify` and `rewrite` use `fast`; `generate` uses `smart`.
- No keys in the repo; `.env` is git-ignored; `.env.example` committed.

## Review Focus

1. Key set but Groq unreachable or key invalid, and the fallback fails too: the user gets "I'm having trouble answering right now, so I've raised a ticket for you." and the graph finishes, no crash. Test in Task 4.
2. The model returns text that isn't valid JSON for classify: fall back to the rule-based classifier, no crash. Test in Task 4.
3. Refund amounts written as `₹8,000`, `Rs. 8000` or `8000 rupees` all parse to 8000. Test in Task 3.
4. An empty or whitespace-only question: answers "I don't know…" without calling a model. Test in Task 4.
5. `config/models.yaml` missing or naming an unknown group: a clear `ValueError` naming the file or group at startup. Test in Task 2.

---

### Task 1: Own repo, package layout, tests still green

**Files:**
- Create: `support_agent/__init__.py`, `pyproject.toml`, `.env.example`, `tests/__init__.py`
- Move: `agent.py → support_agent/graph.py`, `retriever.py → support_agent/retriever.py`, `test_agent.py → tests/test_graph.py`, `docs/*.md → data/kb/`, `design/ → docs/design/`
- Modify: `run.py`, `.gitignore`, `README.md` (paths only)
- Keep for now: `llm.py → support_agent/llm.py` (removed in Task 4)

**Interfaces:**
- Produces: `support_agent.graph.build_graph(checkpointer=None)`, `support_agent.retriever.TfidfRetriever`, `KB_DIR = <repo>/data/kb`.

- [ ] **Step 1:** `git init` in the project folder; set `user.name` and `user.email` repo-local (no `--global`). Verify: the global git identity is unchanged.
- [ ] **Step 2:** Move files as listed; fix imports (`from support_agent.retriever import …`); `DOCS_DIR` becomes `KB_DIR`.
- [ ] **Step 3:** `pyproject.toml` with deps `langgraph`, `langchain-core`, `langchain-litellm`, `litellm`, `pyyaml`, `python-dotenv`; dev extra `pytest`. Install into `.venv` with `pip install -e ".[dev]"`.
- [ ] **Step 4:** `.env.example` lists `GROQ_API_KEY=`, `SUPPORT_AGENT_OFFLINE=`. `.gitignore` adds `.env`, `*.sqlite`, `.audit/`.
- [ ] **Step 5:** Run `./.venv/bin/python -m pytest -q`. Expected: `6 passed`.
- [ ] **Step 6:** Commit "Restructure into a package with its own repo".

### Task 2: Model config and router

**Files:**
- Create: `config/models.yaml`, `support_agent/models.py`
- Test: `tests/test_models.py`

**Interfaces:**
- Produces:
  - `is_offline() -> bool`
  - `load_model_config(path: Path = CONFIG_PATH) -> dict` (raises `ValueError` naming the path if missing)
  - `build_router(config: dict) -> litellm.Router`
  - `get_chat_model(group: Literal["fast", "smart"]) -> BaseChatModel` (raises `ValueError("Unknown model group: …")`); returns `OfflineChatModel(group=group)` when offline (Task 3), else `ChatLiteLLMRouter(router=…, model_name=group)` tagged `group:<name>`.

`config/models.yaml` shape: `model_list` (LiteLLM format, `model_name` = group, `litellm_params.model` + `api_key: os.environ/GROQ_API_KEY`), `router_settings: {fallbacks: [{smart: [fast]}], num_retries: 1, timeout: 20}`.

- [ ] **Step 1: Write the failing tests**

```python
def test_config_defines_fast_and_smart_with_fallback():
    cfg = load_model_config()
    names = {m["model_name"] for m in cfg["model_list"]}
    assert names == {"fast", "smart"}
    assert {"smart": ["fast"]} in cfg["router_settings"]["fallbacks"]

def test_missing_config_names_the_file(tmp_path):
    with pytest.raises(ValueError, match="nope.yaml"):
        load_model_config(tmp_path / "nope.yaml")

def test_unknown_group_is_rejected():
    with pytest.raises(ValueError, match="Unknown model group: huge"):
        get_chat_model("huge")

def test_offline_when_no_key(monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    assert is_offline()

def test_router_falls_back_from_smart_to_fast():
    cfg = {"model_list": [
        {"model_name": "smart", "litellm_params": {"model": "openai/smart-x", "api_key": "x", "mock_response": "from smart"}},
        {"model_name": "fast", "litellm_params": {"model": "openai/fast-x", "api_key": "x", "mock_response": "from fast"}}],
        "router_settings": {"fallbacks": [{"smart": ["fast"]}], "num_retries": 0}}
    reply = build_router(cfg).completion(model="smart", messages=[{"role": "user", "content": "hi"}], mock_testing_fallbacks=True)
    assert reply.choices[0].message.content == "from fast"
```

- [ ] **Step 2:** Run `pytest tests/test_models.py -v`. Expected: FAIL (import error).
- [ ] **Step 3:** Implement `support_agent/models.py` and `config/models.yaml` per the interface above. `build_router` passes `router_settings` as keyword arguments to `Router`.
- [ ] **Step 4:** Run `pytest tests/test_models.py -v`. Expected: 5 passed (Task 3's `OfflineChatModel` is only imported inside `get_chat_model`, so stub it if needed until Task 3).
- [ ] **Step 5:** Commit "Add LiteLLM router with fast/smart groups and fallback".

### Task 3: Offline model, prompts and classify schema

**Files:**
- Create: `support_agent/offline_model.py`, `support_agent/prompts.py`, `support_agent/schemas.py`
- Test: `tests/test_offline_model.py`

**Interfaces:**
- Produces:
  - `schemas.Intent(BaseModel)`: `intent: Literal["refund", "shipping", "account", "other"]`, `refund_amount: int | None`, `order_id: str | None`.
  - `prompts.CLASSIFY_PROMPT`, `REWRITE_PROMPT`, `ANSWER_PROMPT`: `ChatPromptTemplate`s. Variables: classify `{question}` + `{format_instructions}`; rewrite `{question}`; answer `{question}` + `{context}`.
  - `offline_model.rule_classify(question: str) -> Intent` (the regex/keyword rules, reused as the fallback in Task 4).
  - `offline_model.OfflineChatModel(BaseChatModel)` with field `group: str`. It looks at which prompt it received (a marker line in each system prompt: `TASK: classify` / `TASK: rewrite` / `TASK: answer`) and replies: classify → `Intent` JSON from `rule_classify`; rewrite → question plus synonym words (the current `SYNONYMS` table moves here); answer → the two best context lines with their sources (current offline behaviour). Its `llm_output` reports `{"model_name": "offline-<group>", "token_usage": {prompt_tokens, completion_tokens}}` with tokens estimated as `len(text.split())`.

- [ ] **Step 1: Write the failing tests**

```python
@pytest.mark.parametrize("text", ["I want a refund of 8000 rupees", "refund ₹8,000 please", "Rs. 8000 money back"])
def test_rule_classify_reads_refund_amounts(text):
    intent = rule_classify(text)
    assert intent.intent == "refund" and intent.refund_amount == 8000

def test_offline_model_returns_intent_json_for_classify():
    chain = CLASSIFY_PROMPT.partial(format_instructions="") | OfflineChatModel(group="fast")
    out = chain.invoke({"question": "refund of 2000"})
    assert Intent.model_validate_json(out.content).refund_amount == 2000

def test_offline_rewrite_adds_doc_words():
    out = (REWRITE_PROMPT | OfflineChatModel(group="fast")).invoke({"question": "Can I get my money back?"})
    assert "refund" in out.content

def test_offline_answer_quotes_context_with_source():
    out = (ANSWER_PROMPT | OfflineChatModel(group="smart")).invoke(
        {"question": "q", "context": "[shipping.md] Express takes 1 to 2 working days."})
    assert "1 to 2 working days" in out.content and "shipping.md" in out.content
```

- [ ] **Step 2:** Run `pytest tests/test_offline_model.py -v`. Expected: FAIL (import error).
- [ ] **Step 3:** Implement the three modules per the interface. Amount regex accepts an optional `₹`/`Rs.`/`Rs`/`INR` prefix and comma separators.
- [ ] **Step 4:** Run `pytest tests/test_offline_model.py -v`. Expected: 6 passed.
- [ ] **Step 5:** Commit "Add offline fake model, LangChain prompts and intent schema".

### Task 4: Wire the graph to the router, with usage tracking

**Files:**
- Create: `support_agent/usage.py`
- Modify: `support_agent/graph.py`, `run.py`, `tests/test_graph.py`
- Delete: `support_agent/llm.py`
- Test: `tests/test_graph.py`, `tests/test_usage.py`

**Interfaces:**
- Consumes: `get_chat_model`, prompts, `Intent`, `rule_classify`.
- Produces:
  - `SupportState` gains `intent: str`, `order_id: Optional[str]`, `needs_ticket: bool`.
  - Node signatures become `node(state, config: RunnableConfig) -> dict`; chains are invoked with that `config`.
  - `classify`: `CLASSIFY_PROMPT | get_chat_model("fast") | PydanticOutputParser(Intent)`; on `OutputParserException` use `rule_classify`. Sets `intent`, `refund_amount`, `order_id`.
  - `rewrite`: `REWRITE_PROMPT | get_chat_model("fast") | StrOutputParser()`.
  - `generate`: `ANSWER_PROMPT | get_chat_model("smart") | StrOutputParser()`; on any exception, answer `TROUBLE_MESSAGE = "I'm having trouble answering right now, so I've raised a ticket for you."` and set `needs_ticket: True`.
  - Empty/whitespace question → `final` = "I don't know based on the documents I have." without any model call.
  - `usage.UsageLog(BaseCallbackHandler)`: `.records: list[dict]` with keys `group`, `model`, `prompt_tokens`, `completion_tokens`, `latency_ms`, `cost_usd` (`litellm.cost_per_token`, 0.0 when unknown); `.summary() -> dict` with totals per group.
  - `run.py` prints the usage summary after the answer.

- [ ] **Step 1: Write the failing tests** (keep the existing six; add these)

```python
def test_usage_log_records_groups_per_node():
    log = UsageLog()
    build_graph().invoke({"question": "Can I get my money back?"},
                         {"configurable": {"thread_id": "u1"}, "callbacks": [log]})
    groups = [r["group"] for r in log.records]
    assert groups.count("fast") == 2   # classify + rewrite
    assert groups.count("smart") == 1  # generate

def test_bad_classify_json_falls_back_to_rules(monkeypatch):
    # model returns junk for classify; graph still routes the refund correctly
    ...  # patch get_chat_model("fast") to a FakeListChatModel(responses=["not json", ...])
    assert result["refund_amount"] == 8000

def test_model_failure_gives_trouble_message(monkeypatch):
    ...  # patch get_chat_model("smart") to a model whose invoke raises RuntimeError
    assert result["final"] == TROUBLE_MESSAGE and result["needs_ticket"] is True

def test_empty_question_makes_no_model_call():
    log = UsageLog()
    result = build_graph().invoke({"question": "   "}, {"configurable": {"thread_id": "e1"}, "callbacks": [log]})
    assert "don't know" in result["final"].lower() and log.records == []
```

- [ ] **Step 2:** Run `pytest -q`. Expected: the new tests FAIL, old ones still pass.
- [ ] **Step 3:** Implement `usage.py` and rewire `graph.py`; delete `llm.py`; update `run.py`. The test fixture sets `SUPPORT_AGENT_OFFLINE=1`.
- [ ] **Step 4:** Run `pytest -q`. Expected: all pass (6 old + 4 new + Tasks 2–3).
- [ ] **Step 5:** Run `./.venv/bin/python run.py "Can I get my money back?"`. Expected: an answer mentioning refunds and a usage summary listing `fast` ×2 and `smart` ×1.
- [ ] **Step 6:** Update `README.md`: model layer section (groups, fallback, offline mode, how to add a Groq key). Commit "Route every model call through LiteLLM with usage tracking".

### Task 5: Architecture doc

**Files:**
- Create: `docs/ARCHITECTURE.md`

**Contents, for the code as it stands after step 1** (grows with each later step): what it does in two lines; a diagram of the graph and the model layer; the data flow of one request (question → classify → retrieve → grade → rewrite → generate → approval → answer, with which model group each step uses and what goes into state); decisions, each with the alternatives turned down and the tradeoff (LangGraph vs a plain LangChain chain or a ReAct agent; LiteLLM vs provider SDKs or OpenRouter; routing by job vs one model; Groq vs OpenAI or local Ollama; output parser vs tool-calling structured output; offline fake model vs mocking HTTP); known limits.

- [ ] **Step 1:** Write it from the finished code (read it, don't recall it).
- [ ] **Step 2:** Check every claim against the code and tests; remove anything not built yet.
- [ ] **Step 3:** Commit with "Add architecture and design decisions".
