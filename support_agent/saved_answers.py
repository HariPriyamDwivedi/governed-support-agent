"""Answers to general policy questions, kept so a repeat needs no model call.

Only an exact repeat counts (ignoring capitals, spacing and end punctuation).
Matching by meaning would be faster still, but "opened" and "unopened" look
alike and have different answers.

Kept in memory only, so a restart, which is what a changed policy or document
needs anyway, also clears them. The question is stored as a hash.
"""

from __future__ import annotations

import hashlib
import threading
import time
from collections import OrderedDict
from typing import Callable, Optional

from support_agent.offline_model import DONT_KNOW
from support_agent.pii import PLACEHOLDER


def _key(question: str) -> str:
    plain = " ".join(question.casefold().split()).strip(" ?!.,")
    return hashlib.sha256(plain.encode()).hexdigest()


def is_general(state: dict) -> bool:
    """May this finished turn be reused for anyone? Only if it is a first
    question that names nobody, no place and no order, asks for no refund, and
    got an answer that passed every check."""
    personal = ("order_id", "order", "order_missing", "refund_amount", "wants_refund", "refund_request_id", "places", "attachments")
    trouble = ("blocked_reason", "guard_reasons", "needs_ticket", "ticket_id", "needs_approval")
    return bool(
        state.get("grounded")
        and state.get("answer") not in (None, "", DONT_KNOW)
        and len(state.get("history") or []) == 1
        and not PLACEHOLDER.search(state["question"])
        and not any(state.get(k) for k in personal + trouble)
    )


class SavedAnswers:
    def __init__(self, max_answers: int, hours: float, clock: Callable[[], float] = time.monotonic) -> None:
        self.max_answers, self.seconds, self.clock = max_answers, hours * 3600, clock
        self._lock = threading.Lock()
        self._answers: OrderedDict[str, tuple[float, dict]] = OrderedDict()

    def __len__(self) -> int:
        return len(self._answers)

    def get(self, question: str) -> Optional[dict]:
        key = _key(question)
        with self._lock:
            when, saved = self._answers.get(key, (0.0, None))
            if saved is not None and self.clock() - when >= self.seconds:
                del self._answers[key]
                return None
            return saved

    def put(self, question: str, answer: str, chunks: list[dict]) -> None:
        with self._lock:
            self._answers.pop(_key(question), None)
            self._answers[_key(question)] = (self.clock(), {"answer": answer, "chunks": chunks})
            while len(self._answers) > self.max_answers:
                self._answers.popitem(last=False)  # the oldest
