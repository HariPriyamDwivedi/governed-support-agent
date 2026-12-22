"""A deterministic stand-in for a real model.

Used when there is no API key, and always in tests and CI. It reads the
"TASK:" line of the system prompt and does that job with simple rules, so
the whole graph runs end to end with no network and no cost.
"""

from __future__ import annotations

import re
from typing import Any, Optional

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult

from support_agent.schemas import Intent

# Plain words people use -> words that appear in our docs.
SYNONYMS = {
    "money back": "refund",
    "return": "refund",
    "delivery": "shipping delivered",
    "deliver": "shipping delivered",
    "login": "password account",
    "log in": "password account",
    "locked out": "locked password attempts",
    "abroad": "international shipping",
}

_REFUND_WORDS = ("refund", "money back")
_SHIPPING_WORDS = ("shipping", "delivery", "deliver", "express", "courier", "track", "abroad")
_ACCOUNT_WORDS = ("password", "login", "log in", "account", "locked")

_AMOUNT = re.compile(r"(?:₹|\brs\.?|\binr)?\s*(\d[\d,]*)", re.IGNORECASE)
_ORDER_ID = re.compile(r"\bORD-?\d{4,}\b", re.IGNORECASE)
_PLACEHOLDER = re.compile(r"<[A-Z_]+_\d+>")  # redacted values like <PERSON_1>
_CONTEXT_LINE = re.compile(r"^\[(?P<source>[^\]]+)\]\s*(?P<text>.+)$")

DONT_KNOW = "I don't know based on the documents I have."


def rule_classify(question: str) -> Intent:
    q = question.lower()
    if any(w in q for w in _REFUND_WORDS):
        intent = "refund"
    elif any(w in q for w in _SHIPPING_WORDS):
        intent = "shipping"
    elif any(w in q for w in _ACCOUNT_WORDS):
        intent = "account"
    else:
        intent = "other"

    amount = None
    if intent == "refund":
        # Remove order ids and redaction placeholders first, so their digits
        # aren't read as the amount (<PERSON_1> is not a refund of 1 rupee).
        match = _AMOUNT.search(_PLACEHOLDER.sub(" ", _ORDER_ID.sub(" ", question)))
        if match:
            amount = int(match.group(1).replace(",", ""))

    order = _ORDER_ID.search(question)
    return Intent(intent=intent, refund_amount=amount, order_id=order.group(0).upper() if order else None)


def _rewrite(question: str) -> str:
    q = question.lower()
    extra = [words for phrase, words in SYNONYMS.items() if phrase in q]
    return " ".join([question, *extra])


def _answer(human_text: str) -> str:
    context = human_text.split("Context:\n", 1)[-1].split("\n\nQuestion:", 1)[0]
    lines = [m for m in (_CONTEXT_LINE.match(l.strip()) for l in context.splitlines()) if m]
    if not lines:
        return DONT_KNOW
    return " ".join(f"{m['text']} (source: {m['source']})" for m in lines[:2])


class OfflineChatModel(BaseChatModel):
    group: str = "fast"

    @property
    def _llm_type(self) -> str:
        return "offline-fake"

    def _combine_llm_outputs(self, llm_outputs: list[Optional[dict]]) -> dict:
        # LangChain calls this to build the llm_output callbacks see.
        usage = {"prompt_tokens": 0, "completion_tokens": 0}
        for out in filter(None, llm_outputs):
            for key in usage:
                usage[key] += out["token_usage"][key]
        return {"model_name": f"offline-{self.group}", "token_usage": usage}

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: Optional[list[str]] = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        everything = "\n".join(str(m.content) for m in messages)
        human = next((str(m.content) for m in reversed(messages) if m.type == "human"), "")

        if "TASK: classify" in everything:
            text = rule_classify(human).model_dump_json()
        elif "TASK: answer" in everything:
            text = _answer(human)
        else:  # rewrite, or anything else: echo with doc words added
            text = _rewrite(human.replace("TASK: rewrite\n", ""))

        usage = {"prompt_tokens": len(everything.split()), "completion_tokens": len(text.split())}
        return ChatResult(
            generations=[ChatGeneration(message=AIMessage(content=text))],
            llm_output={"model_name": f"offline-{self.group}", "token_usage": usage},
        )
