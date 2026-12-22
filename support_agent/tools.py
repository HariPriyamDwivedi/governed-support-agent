"""Tools the agent can use. They are LangChain tools, but the graph's nodes
call them, not the model: which tool runs, and when, is decided in code.
"""

from __future__ import annotations

from typing import Optional

from langchain_core.tools import tool

from support_agent.store import get_store

REFUND_APPROVAL_LIMIT = 5000  # matches data/kb/refund_policy.md


@tool
def lookup_order(order_id: str) -> Optional[dict]:
    """Look up an order by its id (for example ORD-10001). Returns None if it doesn't exist."""
    return get_store().get_order(order_id)


@tool
def create_ticket(summary: str, order_id: Optional[str] = None) -> str:
    """Open a support ticket for a person to follow up. Returns the ticket id."""
    return get_store().add_ticket(summary, order_id)


@tool
def request_refund(order_id: str, amount: int, approved_by: Optional[str] = None) -> str:
    """Record a refund request. Refunds above 5000 rupees need an approver."""
    store = get_store()
    if store.get_order(order_id) is None:
        return f"Refused: no order {order_id}."
    if amount > REFUND_APPROVAL_LIMIT and not approved_by:
        return f"Refused: refunds above {REFUND_APPROVAL_LIMIT} rupees need a manager's approval."
    return store.add_refund_request(order_id, amount, approved_by)
