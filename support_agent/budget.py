"""Stops a request once its model calls have cost as much as the policy allows."""

from __future__ import annotations

from typing import Any

from langchain_core.callbacks import BaseCallbackHandler

from support_agent.usage import UsageLog


class BudgetExceeded(RuntimeError):
    pass


class BudgetGuard(BaseCallbackHandler):
    """Checked before every model call. raise_error makes LangChain let the
    exception through instead of logging and carrying on."""

    raise_error = True

    def __init__(self, max_usd: float, usage: UsageLog) -> None:
        self.max_usd = max_usd
        self.usage = usage

    def spent(self) -> float:
        return sum(r["cost_usd"] for r in self.usage.records)

    def on_chat_model_start(self, serialized: Any, messages: Any, **kwargs: Any) -> None:
        if self.spent() >= self.max_usd:
            raise BudgetExceeded(f"spent ${self.spent():.6f} of ${self.max_usd:.6f}")
