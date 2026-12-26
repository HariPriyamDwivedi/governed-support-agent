"""Typed output of the classify step."""

from __future__ import annotations

from typing import Literal, Optional

from pydantic import BaseModel, Field


class Intent(BaseModel):
    intent: Literal["refund", "shipping", "account", "other"] = Field(
        description="What the customer wants help with."
    )
    refund_amount: Optional[int] = Field(
        default=None, description="Refund amount in rupees, only if the customer asks for a refund and names one."
    )
    wants_refund_now: Optional[bool] = Field(
        default=None,
        description="True only if the customer is asking for money back now. "
        "False for questions about how refunds work or about a refund already asked for.",
    )
    order_id: Optional[str] = Field(default=None, description="Order id such as ORD-12345, if given.")
