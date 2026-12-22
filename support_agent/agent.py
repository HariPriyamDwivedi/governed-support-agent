"""SupportAgent: the one way callers talk to the agent.

It removes personal data before the graph sees anything, runs the graph,
and puts the customer's own values back into the reply. The graph, the
models, the saved state, tickets and logs only ever see placeholders.

The placeholder mapping lives in this object's memory, per conversation, and
is never written anywhere. After a restart a resumed conversation still
works; its reply just shows placeholders instead of the customer's values.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal, Optional

from langgraph.types import Command

from support_agent.graph import build_graph
from support_agent.pii import Redactor, restore
from support_agent.policy import get_policy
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
    def __init__(self, checkpointer=None, redactor: Optional[Redactor] = None) -> None:
        self.graph = build_graph(checkpointer)
        self.redactor = redactor or Redactor(get_policy())
        self._mappings: dict[str, dict[str, str]] = {}
        self.last_usage: Optional[UsageLog] = None

    def _config(self, thread_id: str, callbacks: list[Any] | None) -> dict:
        self.last_usage = UsageLog()
        return {"configurable": {"thread_id": thread_id}, "callbacks": [self.last_usage, *(callbacks or [])]}

    def ask(self, question: str, customer_id: str, thread_id: str, callbacks: list[Any] | None = None) -> Reply:
        redaction = self.redactor.redact(question, self._mappings.get(thread_id, {}))
        if redaction.blocked:
            return Reply(BLOCKED_PII_MESSAGE, "blocked")
        self._mappings[thread_id] = redaction.mapping
        result = self.graph.invoke(
            {"question": redaction.text, "customer_id": customer_id}, self._config(thread_id, callbacks)
        )
        return self._reply(thread_id, result)

    def decide(self, thread_id: str, decision: str, approver: str, callbacks: list[Any] | None = None) -> Reply:
        result = self.graph.invoke(
            Command(resume={"decision": decision, "approver": approver}), self._config(thread_id, callbacks)
        )
        return self._reply(thread_id, result)

    def state(self, thread_id: str) -> dict:
        return dict(self.graph.get_state({"configurable": {"thread_id": thread_id}}).values)

    def _reply(self, thread_id: str, result: dict) -> Reply:
        if "__interrupt__" in result:
            return Reply(WAITING_MESSAGE, "needs_approval")
        text = restore(result["final"], self._mappings.get(thread_id, {}))
        return Reply(text, "answered", result.get("ticket_id"), result.get("refund_request_id"))
