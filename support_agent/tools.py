"""Tools the agent can use. They are LangChain tools, but the graph's nodes
call them, not the model: which tool runs, and when, is decided in code.
"""

from __future__ import annotations

from typing import Optional

from langchain_core.tools import tool

from support_agent.policy import get_policy
from support_agent.store import get_store


@tool
def lookup_order(order_id: str, customer_id: Optional[str]) -> Optional[dict]:
    """Look up one of this customer's orders by id (for example ORD-10001).
    Returns None if it doesn't exist or belongs to someone else."""
    return get_store().get_order(order_id, customer_id)


@tool
def create_ticket(summary: str, order_id: Optional[str] = None) -> str:
    """Open a support ticket for a person to follow up. Returns the ticket id."""
    return get_store().add_ticket(summary, order_id)


@tool
def request_refund(order_id: str, amount: int, approved_by: Optional[str] = None) -> str:
    """Record a refund request. Refunds above the policy limit need a named approver."""
    store, policy = get_store(), get_policy()
    if not store.order_exists(order_id):
        return f"Refused: no order {order_id}."
    if amount > policy.refund_approval_limit and not policy.is_approver(approved_by):
        return f"Refused: refunds above {policy.refund_approval_limit} rupees need an approver named in the policy."
    return store.add_refund_request(order_id, amount, approved_by)
