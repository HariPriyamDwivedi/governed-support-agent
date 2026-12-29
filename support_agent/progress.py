"""Tells the customer what is happening while they wait.

Fixed messages only, picked by which step is starting. The answer itself is
never sent early: it must pass guard_output first.
"""

from __future__ import annotations

from typing import Any, Callable, Optional

from langchain_core.callbacks import BaseCallbackHandler

STEPS = {
    "guard_input": "Reading your question",
    "lookup": "Looking up your order",
    "retrieve": "Finding the right policy",
    "generate": "Writing your answer",
    "guard_output": "Checking the answer",
}


class Progress(BaseCallbackHandler):
    def __init__(self, tell: Callable[[str], None]) -> None:
        self.tell = tell
        self._last: Optional[str] = None

    def on_chain_start(self, serialized: Any, inputs: Any, *, name: Optional[str] = None,
                       metadata: Optional[dict] = None, **kwargs: Any) -> None:
        if name not in STEPS or name != (metadata or {}).get("langgraph_node"):
            return
        if name == "lookup" and not inputs.get("order_id"):
            return
        if STEPS[name] != self._last:  # one message even if the search is retried
            self._last = STEPS[name]
            self.tell(self._last)
