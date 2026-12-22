"""Records every model call: which group, which model, tokens, time and cost.

Pass a UsageLog in the run's callbacks; LangGraph hands it to every node and
the nodes pass it to their chains, so no node needs to know it exists.
"""

from __future__ import annotations

import time
from typing import Any
from uuid import UUID

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.outputs import LLMResult


def _cost_usd(model: str, prompt_tokens: int, completion_tokens: int) -> float:
    if model.startswith("offline-") or model == "unknown":
        return 0.0
    try:
        import litellm

        litellm.suppress_debug_info = True

        prompt_cost, completion_cost = litellm.cost_per_token(
            model=model, prompt_tokens=prompt_tokens, completion_tokens=completion_tokens
        )
        return float(prompt_cost + completion_cost)
    except Exception:  # unknown model (e.g. the offline fake): no price
        return 0.0


def group_from_tags(tags: list[str] | None) -> str:
    return next((t.split(":", 1)[1] for t in (tags or []) if t.startswith("group:")), "unknown")


def llm_result_info(response: LLMResult) -> dict:
    """Model, tokens and cost from a finished call, wherever the provider put them."""
    out = response.llm_output or {}
    message = getattr(response.generations[0][0], "message", None) if response.generations and response.generations[0] else None
    meta = getattr(message, "response_metadata", None) or {}
    tokens = getattr(message, "usage_metadata", None) or {}
    usage = out.get("token_usage") or {}
    if not isinstance(usage, dict):  # LiteLLM hands back a Usage object
        usage = {"prompt_tokens": getattr(usage, "prompt_tokens", 0), "completion_tokens": getattr(usage, "completion_tokens", 0)}
    prompt = int(tokens.get("input_tokens") or usage.get("prompt_tokens") or 0)
    completion = int(tokens.get("output_tokens") or usage.get("completion_tokens") or 0)
    model = str(meta.get("model_name") or out.get("model_name") or out.get("model") or "unknown")
    cost = meta.get("response_cost")
    return {
        "model": model,
        "prompt_tokens": prompt,
        "completion_tokens": completion,
        "cost_usd": float(cost) if cost is not None else _cost_usd(model, prompt, completion),
    }


class UsageLog(BaseCallbackHandler):
    def __init__(self) -> None:
        self.records: list[dict] = []
        self._started: dict[UUID, tuple[float, str]] = {}

    def on_chat_model_start(self, serialized: Any, messages: Any, *, run_id: UUID, tags: list[str] | None = None, **kwargs: Any) -> None:
        self._started[run_id] = (time.perf_counter(), group_from_tags(tags))

    def on_llm_end(self, response: LLMResult, *, run_id: UUID, **kwargs: Any) -> None:
        started, group = self._started.pop(run_id, (time.perf_counter(), "unknown"))
        self.records.append(
            {"group": group, **llm_result_info(response), "latency_ms": round((time.perf_counter() - started) * 1000, 1)}
        )

    def summary(self) -> dict:
        totals: dict[str, dict] = {}
        for r in self.records:
            for key in (r["group"], "total"):
                t = totals.setdefault(key, {"calls": 0, "tokens": 0, "latency_ms": 0.0, "cost_usd": 0.0})
                t["calls"] += 1
                t["tokens"] += r["prompt_tokens"] + r["completion_tokens"]
                t["latency_ms"] += r["latency_ms"]
                t["cost_usd"] += r["cost_usd"]
        return totals
