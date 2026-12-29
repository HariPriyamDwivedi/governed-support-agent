"""SupportAgent: the one way callers talk to the agent.

It removes personal data before the graph sees anything, runs the graph,
and puts the customer's own values back into the reply. The graph, the
models, the saved state, tickets and logs only ever see placeholders.

The placeholder mapping lives in this object's memory, per conversation, and
is never written anywhere. After a restart a resumed conversation still
works; its reply just shows placeholders instead of the customer's values.
"""

from __future__ import annotations

import logging
import threading
import uuid
from concurrent.futures import Future, ThreadPoolExecutor, wait
from dataclasses import dataclass, field
from typing import Any, Literal, Optional

from langgraph.types import Command

from support_agent.audit import AuditLog, get_audit
from support_agent.budget import BudgetExceeded, BudgetGuard
from support_agent.graph import COMPACT_TURNS, TROUBLE_MESSAGE, build_graph, compact
from support_agent.pii import Redactor, restore
from support_agent.policy import get_policy
from support_agent.saved_answers import SavedAnswers, is_general
from support_agent.tools import create_ticket
from support_agent.tracing import make_tracer
from support_agent.usage import UsageLog

log = logging.getLogger("support_agent.agent")
BLOCKED_PII_MESSAGE = (
    "For your safety, please don't share card numbers here. Kirana Cart will never ask for them. "
    "Your message wasn't stored."
)
WAITING_MESSAGE = "A manager needs to approve this refund. We'll update you as soon as they decide."
FILES_ADDED = "Thanks, I've added what you sent to your request."


@dataclass
class Reply:
    text: str
    status: Literal["answered", "needs_approval", "blocked"]
    ticket_id: Optional[str] = None
    refund_request_id: Optional[str] = None
    trace_id: Optional[str] = None
    # The same turn with placeholders still in, which is the only form that may be stored.
    asked: Optional[str] = None  # None if the message itself must not be kept
    redacted: str = ""


class NotWaiting(Exception):
    """A decision came in for a conversation that has no refund waiting."""


@dataclass
class _Run:
    """One request's own trace and costs. Requests run in parallel, so none of
    this can live on the agent."""

    thread_id: str
    trace_id: str
    usage: UsageLog = field(default_factory=UsageLog)


class SupportAgent:
    def __init__(
        self,
        checkpointer=None,
        redactor: Optional[Redactor] = None,
        audit: Optional[AuditLog] = None,
        max_cost_usd: Optional[float] = None,
    ) -> None:
        policy = get_policy()
        self.graph = build_graph(checkpointer)
        self.redactor = redactor or Redactor(policy)
        self.audit = audit or get_audit()
        self.max_cost_usd = policy.max_cost_usd_per_request if max_cost_usd is None else max_cost_usd
        self.saved = SavedAnswers(policy.saved_answers.max_answers, policy.saved_answers.hours)
        self._mappings: dict[str, dict[str, str]] = {}
        # One conversation is handled one request at a time, so a refund can't be
        # decided twice. A fixed pool of locks: memory doesn't grow with threads.
        self._locks = [threading.Lock() for _ in range(256)]
        # Older turns are summarised here, after the reply has gone out.
        self._background = ThreadPoolExecutor(max_workers=2, thread_name_prefix="compact")
        self._compacting: dict[str, Future] = {}
        self._compacting_lock = threading.Lock()
        # The most recent run, for the terminal demo and evals (one at a time).
        self.last_usage: Optional[UsageLog] = None
        self.last_trace_id: Optional[str] = None

    def _lock(self, thread_id: str) -> threading.Lock:
        return self._locks[hash(thread_id) % len(self._locks)]

    def _new_run(self, thread_id: str, trace_id: str | None) -> _Run:
        run = _Run(thread_id, trace_id or uuid.uuid4().hex)
        self.last_usage, self.last_trace_id = run.usage, run.trace_id
        return run

    def _config(self, run: _Run, callbacks: list[Any] | None) -> dict:
        guard = BudgetGuard(self.max_cost_usd, run.usage)
        return {
            "configurable": {"thread_id": run.thread_id},
            "callbacks": [guard, run.usage, make_tracer(run.trace_id), *(callbacks or [])],
            "metadata": {"langfuse_session_id": run.thread_id, "langfuse_tags": ["support-agent"]},
            "run_name": "support_agent",
        }

    def ask(self, question: str, customer_id: str, thread_id: str, callbacks: list[Any] | None = None,
            trace_id: str | None = None, files: list[dict] | None = None) -> Reply:
        """files: what came with the message, each with its kind and, for a PDF, its text."""
        run = self._new_run(thread_id, trace_id)
        with self._lock(thread_id):
            redaction = self.redactor.redact(question, self._mappings.get(thread_id, {}))
            self.audit.record(
                "request", thread_id, customer_id=customer_id, question_chars=len(question), pii=redaction.found,
                trace_id=run.trace_id, files=[f["kind"] for f in files or []],
            )
            if redaction.blocked:
                self.audit.record("blocked", thread_id, reason="pii:" + ",".join(redaction.blocked))
                return self._finish(run, Reply(BLOCKED_PII_MESSAGE, "blocked"))
            if self.waiting(thread_id):
                # Running the graph again would drop the refund that is waiting.
                self._mappings[thread_id] = redaction.mapping
                message = f"{FILES_ADDED} {WAITING_MESSAGE}" if files else WAITING_MESSAGE
                return self._finish(run, Reply(message, "needs_approval", asked=redaction.text))
            attachments, mapping = [], redaction.mapping
            for f in files or []:
                text = self.redactor.redact(f["text"], mapping)
                mapping = text.mapping
                attachments.append({"kind": f["kind"], "text": text.text})
            self._mappings[thread_id] = mapping
            places = self.redactor.regions(redaction.mapping)
            payload = {
                "question": redaction.text, "customer_id": customer_id, "places": places,
                "saved": None if attachments else self.saved.get(redaction.text), "attachments": attachments,
            }
            reply = self._run(run, payload, callbacks)
            reply.asked = redaction.text
            return reply

    def decide(self, thread_id: str, decision: str, approver: str, callbacks: list[Any] | None = None,
               trace_id: str | None = None) -> Reply:
        """Resume a paused refund. Raises NotWaiting if there is nothing to decide."""
        run = self._new_run(thread_id, trace_id)
        with self._lock(thread_id):
            if not self.waiting(thread_id):
                raise NotWaiting(thread_id)
            reply = self._run(run, Command(resume={"decision": decision, "approver": approver}), callbacks)
            state = self.state(thread_id)
            self.audit.record(
                "approval",
                thread_id,
                decision=decision,
                approver=approver,
                valid=not state.get("approval_error"),
                approved=bool(state.get("approved")),
            )
            return reply

    def waiting(self, thread_id: str) -> bool:
        """Is this conversation paused for an approver?"""
        return self.graph.get_state({"configurable": {"thread_id": thread_id}}).next == ("approval",)

    def current(self, thread_id: str) -> Optional[Reply]:
        """The latest reply in a conversation, or None if it has none."""
        if self.waiting(thread_id):
            return Reply(WAITING_MESSAGE, "needs_approval")
        state = self.state(thread_id)
        return self._reply(thread_id, state) if state.get("final") else None

    def _run(self, run: _Run, payload: Any, callbacks: list[Any] | None) -> Reply:
        thread_id = run.thread_id
        try:
            result = self.graph.invoke(payload, self._config(run, callbacks))
        except BudgetExceeded:
            self._audit_model_calls(run)
            self.audit.record("blocked", thread_id, reason="budget", max_cost_usd=self.max_cost_usd)
            ticket = create_ticket.invoke({"summary": "Request stopped: model cost ceiling reached"})
            self.audit.record("tool", thread_id, name="create_ticket", ticket_id=ticket)
            return self._finish(run, Reply(f"{TROUBLE_MESSAGE} Your ticket is {ticket}.", "answered", ticket))
        self._audit_model_calls(run)
        if result.get("reused"):
            self.audit.record("saved_answer", thread_id)
        elif is_general(result):
            self.saved.put(result["question"], result["answer"], result["chunks"])
        if result.get("blocked_reason"):
            self.audit.record("blocked", thread_id, reason=result["blocked_reason"])
        if result.get("guard_reasons"):
            self.audit.record("guardrail", thread_id, check="output", reasons=result["guard_reasons"])
        if result.get("ticket_id"):
            self.audit.record("tool", thread_id, name="create_ticket", ticket_id=result["ticket_id"])
        if result.get("refund_request_id"):
            self.audit.record(
                "tool", thread_id, name="request_refund", refund_request_id=result["refund_request_id"],
                approver=result.get("approver"),
            )
        if len(result.get("older") or []) >= COMPACT_TURNS and "__interrupt__" not in result:
            self._start_compaction(thread_id)
        return self._finish(run, self._reply(thread_id, result))

    def _start_compaction(self, thread_id: str) -> None:
        with self._compacting_lock:
            self._compacting = {t: f for t, f in self._compacting.items() if not f.done()}
            if thread_id not in self._compacting:
                self._compacting[thread_id] = self._background.submit(self._compact, thread_id)

    def _compact(self, thread_id: str) -> None:
        """Fold the older turns into the summary. If anything goes wrong they
        stay as they are, and the next turn tries again."""
        before = self.state(thread_id)
        summary, turns = before.get("summary") or "", before.get("older") or []
        run = _Run(thread_id, uuid.uuid4().hex)
        try:
            shorter = compact(summary, turns, self._config(run, None))
        except Exception as err:
            log.warning("compaction failed: %s trace_id=%s", type(err).__name__, run.trace_id)
            shorter = ""
        with self._lock(thread_id):
            self._audit_model_calls(run)
            now = self.state(thread_id)
            older = now.get("older") or []
            # Leave a refund that is waiting alone, and turns that changed meanwhile.
            if not shorter or self.waiting(thread_id) or older[: len(turns)] != turns:
                return
            self.graph.update_state(
                {"configurable": {"thread_id": thread_id}},
                {"summary": shorter, "older": older[len(turns):]}, as_node="finalize",
            )
            self.audit.record("compaction", thread_id, turns=len(turns), trace_id=run.trace_id)

    def finish_compaction(self) -> None:
        """Wait for summaries that are being written."""
        with self._compacting_lock:
            running = list(self._compacting.values())
        wait(running)

    def close(self) -> None:
        self._background.shutdown(wait=True)

    def _audit_model_calls(self, run: _Run) -> None:
        for r in run.usage.records:
            self.audit.record(
                "model_call", run.thread_id, group=r["group"], model=r["model"],
                tokens=r["prompt_tokens"] + r["completion_tokens"], cost_usd=r["cost_usd"],
            )

    def _finish(self, run: _Run, reply: Reply) -> Reply:
        reply.trace_id = run.trace_id
        reply.redacted = reply.redacted or reply.text
        self.audit.record(
            "reply", run.thread_id, status=reply.status, ticket_id=reply.ticket_id,
            refund_request_id=reply.refund_request_id,
        )
        return reply

    def state(self, thread_id: str) -> dict:
        return dict(self.graph.get_state({"configurable": {"thread_id": thread_id}}).values)

    def _reply(self, thread_id: str, result: dict) -> Reply:
        if "__interrupt__" in result:
            return Reply(WAITING_MESSAGE, "needs_approval")
        return Reply(self.restore(thread_id, result["final"]), "answered", result.get("ticket_id"),
                     result.get("refund_request_id"), redacted=result["final"])

    def restore(self, thread_id: str, text: str) -> str:
        """Put the customer's own details back. For that customer's eyes only."""
        return restore(text, self._mappings.get(thread_id, {}))
