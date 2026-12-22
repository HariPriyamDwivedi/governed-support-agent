"""SupportAgent: the one way callers talk to the agent.

It removes personal data before the graph sees anything, runs the graph,
and puts the customer's own values back into the reply. The graph, the
models, the saved state, tickets and logs only ever see placeholders.

The placeholder mapping lives in this object's memory, per conversation, and
is never written anywhere. After a restart a resumed conversation still
works; its reply just shows placeholders instead of the customer's values.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from typing import Any, Literal, Optional

from langgraph.types import Command

from support_agent.audit import AuditLog, get_audit
from support_agent.budget import BudgetExceeded, BudgetGuard
from support_agent.graph import TROUBLE_MESSAGE, build_graph
from support_agent.pii import Redactor, restore
from support_agent.policy import get_policy
from support_agent.tools import create_ticket
from support_agent.tracing import make_tracer
from support_agent.usage import UsageLog

BLOCKED_PII_MESSAGE = (
    "For your safety, please don't share card numbers here. Kirana Cart will never ask for them. "
    "Your message wasn't stored."
)
WAITING_MESSAGE = "A manager needs to approve this refund. We'll update you as soon as they decide."


@dataclass
class Reply:
    text: str
    status: Literal["answered", "needs_approval", "blocked"]
    ticket_id: Optional[str] = None
    refund_request_id: Optional[str] = None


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
        self._mappings: dict[str, dict[str, str]] = {}
        self.last_usage: Optional[UsageLog] = None
        self.last_trace_id: Optional[str] = None

    def _new_trace(self) -> str:
        self.last_trace_id = uuid.uuid4().hex
        return self.last_trace_id

    def _config(self, thread_id: str, callbacks: list[Any] | None) -> dict:
        self.last_usage = UsageLog()
        guard = BudgetGuard(self.max_cost_usd, self.last_usage)
        tracer = make_tracer(self.last_trace_id or self._new_trace())
        return {
            "configurable": {"thread_id": thread_id},
            "callbacks": [guard, self.last_usage, tracer, *(callbacks or [])],
            "metadata": {"langfuse_session_id": thread_id, "langfuse_tags": ["support-agent"]},
            "run_name": "support_agent",
        }

    def ask(self, question: str, customer_id: str, thread_id: str, callbacks: list[Any] | None = None) -> Reply:
        redaction = self.redactor.redact(question, self._mappings.get(thread_id, {}))
        self.audit.record(
            "request", thread_id, customer_id=customer_id, question_chars=len(question), pii=redaction.found,
            trace_id=self._new_trace(),
        )
        if redaction.blocked:
            self.audit.record("blocked", thread_id, reason="pii:" + ",".join(redaction.blocked))
            return self._finish(thread_id, Reply(BLOCKED_PII_MESSAGE, "blocked"))
        self._mappings[thread_id] = redaction.mapping
        return self._run(thread_id, {"question": redaction.text, "customer_id": customer_id}, callbacks)

    def decide(self, thread_id: str, decision: str, approver: str, callbacks: list[Any] | None = None) -> Reply:
        self._new_trace()
        reply = self._run(thread_id, Command(resume={"decision": decision, "approver": approver}), callbacks)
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

    def _run(self, thread_id: str, payload: Any, callbacks: list[Any] | None) -> Reply:
        try:
            result = self.graph.invoke(payload, self._config(thread_id, callbacks))
        except BudgetExceeded:
            self._audit_model_calls(thread_id)
            self.audit.record("blocked", thread_id, reason="budget", max_cost_usd=self.max_cost_usd)
            ticket = create_ticket.invoke({"summary": "Request stopped: model cost ceiling reached"})
            self.audit.record("tool", thread_id, name="create_ticket", ticket_id=ticket)
            return self._finish(thread_id, Reply(f"{TROUBLE_MESSAGE} Your ticket is {ticket}.", "answered", ticket))
        self._audit_model_calls(thread_id)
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
        return self._finish(thread_id, self._reply(thread_id, result))

    def _audit_model_calls(self, thread_id: str) -> None:
        for r in self.last_usage.records if self.last_usage else []:
            self.audit.record(
                "model_call", thread_id, group=r["group"], model=r["model"],
                tokens=r["prompt_tokens"] + r["completion_tokens"], cost_usd=r["cost_usd"],
            )

    def _finish(self, thread_id: str, reply: Reply) -> Reply:
        self.audit.record(
            "reply", thread_id, status=reply.status, ticket_id=reply.ticket_id,
            refund_request_id=reply.refund_request_id,
        )
        return reply

    def state(self, thread_id: str) -> dict:
        return dict(self.graph.get_state({"configurable": {"thread_id": thread_id}}).values)

    def _reply(self, thread_id: str, result: dict) -> Reply:
        if "__interrupt__" in result:
            return Reply(WAITING_MESSAGE, "needs_approval")
        text = restore(result["final"], self._mappings.get(thread_id, {}))
        return Reply(text, "answered", result.get("ticket_id"), result.get("refund_request_id"))
