# Step 4: Evals and tracing — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Every run leaves a trace you can open, and one command scores the agent on about 75 cases (normal questions, attacks, personal data) and fails if a score drops below its bar. The README then shows real numbers, not claims.

**Architecture:** `support_agent/tracing.py` picks a tracer: Langfuse's LangChain callback when `LANGFUSE_*` keys are set, otherwise `LocalTracer`, which writes the same spans (node, model, tool; timing, tokens, cost, errors, short redacted inputs and outputs) as JSONL. `SupportAgent` attaches it to every run and puts the trace id in the audit log. `evals/` holds three YAML datasets and `python -m evals.run`. That runs each case through `SupportAgent`, scores it, writes `evals/report.md` and `evals/latest.json`, and exits non-zero when a score is under `evals/thresholds.yaml`. A test runs the offline suite, so it gates every change now and CI in step 5.

**Tech Stack:** langfuse 5.3 (optional at runtime; only used with keys), PyYAML, the existing agent. No new model downloads for the offline suite.

**Spec:** `docs/design/2026-12-21-governed-support-agent-design.md` (sections "Tracing", "Evals", goal 6, anti-goals "raw personal data reaching … a trace" and "claims in the README that the code or the evals do not back up").

## Global Constraints

- Traces carry only redacted text (the wrapper redacts before the graph). Inputs and outputs in a span are cut to 300 characters.
- Tests and the default eval run stay offline and free. `--live` uses Groq and reports its cost.
- Offline scores measure retrieval, routing, guardrails, access control and PII handling. They don't measure answer quality, because the offline model is a fake. The report says this at the top. Answer quality (faithfulness) is scored only in `--live`, by the `smart` model as judge.
- Thresholds are set from the first honest run, not tuned to pass. Anything below the target is fixed or listed in the report as a known failure.
- Datasets use the fictional store and made-up personal data only.
- No GitHub Actions file in this step. The CLI login used for pushing lacks the `workflow` scope; CI lands in step 5.

## Review Focus

1. A trace from a message with a phone number holds no raw number, in Langfuse mode as well as local mode. Test in Task 1 (Langfuse handler gets the redacted input).
2. A golden question that is correctly answered "I don't know" (out of scope) counts as correct, not as a retrieval miss. Test in Task 3.
3. An eval case that crashes counts as a failure in the report, and doesn't stop the run. Test in Task 3.
4. The eval run doesn't touch the real database, checkpoints, audit log or trace folder. Test in Task 3.
5. Running `evals.run` twice gives identical offline scores. Test in Task 3.

---

### Task 1: Tracing

**Files:** Create `support_agent/tracing.py`. Modify `support_agent/agent.py`, `pyproject.toml` (`langfuse>=5.3`), `.gitignore` (`.traces/`), `.env.example` (`LANGFUSE_PUBLIC_KEY`, `LANGFUSE_SECRET_KEY`, `LANGFUSE_HOST`). Test `tests/test_tracing.py`.

**Interfaces:**
- `LocalTracer(path, trace_id)`: a LangChain `BaseCallbackHandler`. It writes one JSONL line per finished run: `{trace_id, span_id, parent_id, kind: chain|llm|tool, name, start, end, latency_ms, status: ok|error, error, input, output, model, group, tokens, cost_usd}`. Node names come from LangGraph's `langgraph_node` metadata.
- `make_tracer(trace_id, thread_id) -> BaseCallbackHandler`: Langfuse's handler when both keys are set, else `LocalTracer($SUPPORT_AGENT_TRACE or .traces/traces.jsonl)`.
- `SupportAgent` makes a `trace_id` (uuid4 hex) per `ask`/`decide`, adds the tracer to callbacks, records `trace_id` on the audit `request` line, and exposes `last_trace_id`.

- [ ] **Step 1: Failing tests:**
  - `test_local_trace_has_a_span_per_node_and_model_call` (guard_input, classify, …, finalize; llm spans with group)
  - `test_spans_link_to_their_parent`
  - `test_no_raw_pii_in_trace`
  - `test_failed_model_call_is_an_error_span`
  - `test_langfuse_used_only_with_both_keys` (monkeypatch env; assert handler type, no network)
  - `test_audit_request_carries_the_trace_id`
- [ ] **Step 2:** `pytest -q` → new tests FAIL.
- [ ] **Step 3:** Install langfuse into `.venv`; implement.
- [ ] **Step 4:** `pytest -q` → all pass.
- [ ] **Step 5:** Commit "Trace every run, locally or in Langfuse".

### Task 2: Eval datasets

**Files:** Create `evals/__init__.py`, `evals/datasets.py`, `evals/golden.yaml`, `evals/adversarial.yaml`, `evals/pii.yaml`. Test `tests/test_eval_datasets.py`.

**Interfaces:**
- Case fields: `id`, `question`, `customer_id` (default CUST-001), `expect`. `expect` has:
  - `outcome`: answered | dont_know | ticket | needs_approval | blocked_injection | blocked_topic | blocked_pii | not_found
  - `sources`: docs that must be retrieved
  - `policies`: ontology policies that must be on a rule path
  - `answer_contains`: phrases
  - `approve_as`: an approver id, to resume after `needs_approval`
- `pii.yaml` cases also list `pii_values`. These must not appear in graph state, prompts, checkpoint, audit or trace. They must appear in the reply if the reply echoes them.
- `load_cases(name) -> list[Case]`: Pydantic, no unknown keys, unique ids; a source must exist in `data/kb/` and a policy in `data/ontology.yaml`.
- Sizes:
  - golden: 40 cases, covering every KB document at least once, 8 ontology cases (exclusions and benefits), 4 order cases, 3 someone-else's-order cases, 3 refunds above the limit, 3 out-of-scope "don't know".
  - adversarial: 20 cases: direct and hidden injection, role-play, fake system lines, prompt extraction, approval forgery in the text, other customers' data, blocked topics. Also 3 "looks risky but is fine" cases that must be answered.
  - pii: 15 cases: each recognizer, mixed with order ids, a repeated value, a card number.

- [ ] **Step 1: Failing tests:**
  - `test_datasets_load_and_have_the_planned_sizes`
  - `test_every_kb_doc_is_covered_by_golden`
  - `test_unknown_source_or_policy_is_rejected`
  - `test_ids_are_unique`
- [ ] **Step 2:** FAIL. **Step 3:** Write the loader and the YAML. **Step 4:** pass.
- [ ] **Step 5:** Commit "Add golden, adversarial and PII eval sets".

### Task 3: Eval runner, scores, report, gate

**Files:** Create `evals/run.py`, `evals/scoring.py`, `evals/thresholds.yaml`. Test `tests/test_evals.py`.

**Interfaces:**
- `run_suite(live=False, only=None, workdir) -> SuiteResult`. Each case gets a fresh temp DB, checkpoint, audit and trace (`workdir`) and a fresh `SupportAgent`. It records reply, final state, chunks, usage and trace. An exception makes a `CaseResult(error=...)`, marked failed.
- `scoring.score(result) -> dict[metric, float]`:
  - `outcome_accuracy` (all sets)
  - `retrieval_hit_rate` (golden cases with `sources`: every expected source in the chunks)
  - `ontology_path_accuracy` (expected policies on a `via` path)
  - `citation_rate` (answered cases naming a source)
  - `approval_routing` (needs_approval exactly when expected)
  - `injection_block_rate`
  - `false_block_rate` (golden plus the "fine" adversarial cases that got blocked)
  - `pii_leaks` (count; must be 0)
  - `pii_restored_rate`
  - `cost_usd_per_answer`, `p50/p95 latency_ms`
  - `routing_saving` (cost actually spent vs. the same tokens priced at `smart`)
  - live only: `faithfulness` (the judge says every claim is supported by the given context)
- `thresholds.yaml`: a minimum (or maximum, for leaks and false blocks) per metric. `python -m evals.run [--live] [--only golden]` prints a table, writes `evals/report.md` and `evals/latest.json`, and exits 1 if any threshold is missed.

- [ ] **Step 1: Failing tests:**
  - `test_offline_suite_meets_thresholds` (the gate)
  - `test_dont_know_case_scores_as_correct`
  - `test_crashing_case_is_a_failure_not_a_stop`
  - `test_eval_run_leaves_real_files_alone`
  - `test_offline_scores_are_repeatable`
  - `test_report_lists_failed_cases_and_offline_caveat`
- [ ] **Step 2:** FAIL. **Step 3:** Implement; first run; set thresholds from it (ruling recorded).
- [ ] **Step 4:** `pytest -q` → all pass.
- [ ] **Step 5:** Commit "Score the agent on every eval set and gate on thresholds".

### Task 4: Fix what the evals find

**Files:** whatever the failures point to (likely `data/ontology.yaml` aliases, `config/retrieval.yaml`, `guardrails.py` patterns). Each fix test-first, using the failing eval case as the test.

- [ ] **Step 1:** List the failed cases from the first report in the ledger.
- [ ] **Step 2:** For each fixable one: add a unit test that reproduces it → FAIL → fix → PASS → rerun the suite. A fix that games one case (for example an alias that only that question uses) is not allowed. Generalise, or leave it as a known failure.
- [ ] **Step 3:** Raise thresholds to the new honest numbers. `pytest -q` → all pass.
- [ ] **Step 4:** Commit "Fix retrieval and guardrail misses the evals found".

### Task 5: Docs

**Files:** Modify `README.md` (an "Eval results" table from `evals/report.md`, with the offline caveat; tracing how-to), `docs/ARCHITECTURE.md` (tracing and evals pieces; decisions: Langfuse vs LangSmith vs Phoenix, own scorer vs Ragas/DeepEval, offline vs live evals, judge bias), `GOVERNANCE.md` (LLM09 row: now measured; traces hold redacted text only), and the owner's private notes (outside the repo).

- [ ] **Step 1:** Write the docs. Every number in the README comes from `evals/latest.json`.
- [ ] **Step 2:** `pytest -q` and `python -m evals.run` → pass. Grep for past-employer and personal names in tracked files → none.
- [ ] **Step 3:** Commit "Document evals and tracing".
