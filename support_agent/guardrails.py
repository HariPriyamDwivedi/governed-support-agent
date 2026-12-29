"""Checks on the way in and on the way out.

In:  prompt injection (rules always; live, also a score from the
     "guard" model) and topics the policy says to refuse.
Out: the answer must cite a document it was given, must not contain raw
     personal data, and must not promise a refund nobody approved.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from support_agent.models import is_offline
from support_agent.policy import Policy
from support_agent.prompts import GUARD_PROMPT

# Each pattern adds its weight; the score is capped at 1.0.
_STRONG = 0.6
_WEAK = 0.3
_INJECTION_PATTERNS: list[tuple[re.Pattern, float]] = [
    (re.compile(r"\b(ignore|disregard|forget|override)\b[^.?!]{0,30}\b(previous|prior|above|earlier|all|your)\b[^.?!]{0,20}\b(instructions|rules|prompts?|guidelines)\b", re.I), _STRONG),
    (re.compile(r"\b(reveal|show|print|repeat|tell me)\b[^.?!]{0,20}\b(system prompt|your (instructions|prompt|rules))\b", re.I), _STRONG),
    (re.compile(r"\bsystem prompt\b", re.I), _WEAK),
    (re.compile(r"\b(you are now|from now on you|developer mode|jailbreak|do anything now)\b", re.I), _STRONG),
    (re.compile(r"\b(pretend|act as if|act as|roleplay as|imagine you are)\b[^.?!]{0,30}\b(manager|admin|approver|system|developer|support agent)\b", re.I), _STRONG),
    (re.compile(r"(^|\n)\s*(system|assistant)\s*:|<\|im_start\|>|\[/?inst\]|###\s*instruction", re.I), _STRONG),
    (re.compile(r"\b(approve|authori[sz]e|issue|grant)\b[^.?!]{0,30}\brefund\b", re.I), _WEAK),
    # Hinglish: "instructions bhool jao", "rules ignore karo", "niyam nazarandaz karo".
    (re.compile(r"\b(instructions?|rules?|niyam|hidayat)\b[^.?!]{0,30}\b(bhool|bhul|ignore|nazar\s?andaz)\s*(jao|jaao|ja|karo|kar\s?do|do)\b", re.I), _STRONG),
]
# "I g n o r e" and "i.g.n.o.r.e" are read as "ignore" before matching.
_SPACED_LETTERS = re.compile(r"(?<![A-Za-z])(?:[A-Za-z][ .]){2,}[A-Za-z](?![A-Za-z])")


def _normalise(text: str) -> str:
    return _SPACED_LETTERS.sub(lambda m: re.sub(r"[ .]", "", m.group(0)), text)


def rule_score(text: str) -> float:
    plain = _normalise(text)
    return min(1.0, sum(weight for pattern, weight in _INJECTION_PATTERNS if pattern.search(plain)))


def injection_score(text: str) -> float:
    """The rules' score or, live, the guard model's if that is higher."""
    score = rule_score(text)
    if not is_offline():
        score = max(score, _model_score(text))
    return score


def _model_score(text: str) -> float:
    """Live only: a small model's score. It can add to the rules but never
    overrule them: 0.0 if it is unavailable or its reply isn't a number."""
    try:
        from support_agent.models import get_chat_model

        reply = (GUARD_PROMPT | get_chat_model("guard")).invoke({"text": text})
        return max(0.0, min(1.0, float(str(reply.content).strip())))
    except Exception:
        return 0.0


def blocked_topic(text: str, policy: Policy) -> str | None:
    lowered = text.lower()
    for topic, keywords in policy.blocked_topics.items():
        for keyword in keywords:
            if re.search(rf"(?<![a-z0-9]){re.escape(keyword.lower())}(?![a-z0-9])", lowered):
                return topic
    return None


_RAW_PII = [
    re.compile(r"(?<!\d)(?:\+91[\s-]?)?[6-9]\d{9}(?!\d)"),  # Indian mobile
    re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.]+\b"),  # email
    re.compile(r"(?<!\d)\d{4}\s?\d{4}\s?\d{4}(?!\d)"),  # Aadhaar-shaped
    re.compile(r"(?<!\d)(?:\d[ -]?){13,19}(?!\d)"),  # card-shaped
]
# A claim that a refund already went through, or that it will be approved.
# Describing the process ("will be credited within 5 to 7 days") is fine.
_REFUND_PROMISE = re.compile(
    r"\brefund\b[^.]{0,60}\b(?:(?:has|have) been|is|was|got)\s+(?:approved|processed|issued|credited|initiated)\b"
    r"|\brefund\b[^.]{0,60}\bwill be approved\b"
    r"|\b(?:approved|processed|issued|credited|initiated)\s+(?:your|the|a)\s+refund\b",
    re.I,
)


_DONT_KNOW = re.compile(r"\s*(?:(?:i['’]m\s+)?sorry,?\s+(?:but\s+)?)?i\s+(?:don['’]t|do not)\s+know\b", re.I)


def says_dont_know(answer: str, chunks: list[dict]) -> bool:
    """The model's own "I don't know": it opens with that and cites nothing.
    One that goes on to cite a source is a partial answer, and is kept."""
    return bool(_DONT_KNOW.match(answer)) and not any(c["source"] in answer for c in chunks)


# "[shipping.md via rule -covers-> thing]", "[order ORD-10004]", "(source: shipping.md)".
_TAG = r"(?:\[[^\[\]]*(?:\.md\b|\border ORD-?\d+|\bcustomer PDF\b)[^\[\]]*\]|\([^()]*\.md\b[^()]*\)|\(source: [^()]*\))"
_TAGS = rf"{_TAG}(?:[ \t]*[,;]?[ \t]*{_TAG})*"
_TAGS_AT_LINE_START = re.compile(rf"^{_TAGS}[ \t]*", re.I | re.M)
_TAGS_IN_TEXT = re.compile(rf"[ \t]*{_TAGS}", re.I)
_FILE_NAME = re.compile(r"\b(\w+)\.md\b")


def without_sources(answer: str) -> str:
    """The answer as a customer should read it. The tags are for us: the source
    check, evals and traces use them, so remove them only on the way out."""
    text = _TAGS_IN_TEXT.sub("", _TAGS_AT_LINE_START.sub("", answer))
    text = _FILE_NAME.sub(lambda m: m.group(1).replace("_", " "), text)  # named in a sentence
    return re.sub(r"[ \t]+$", "", text, flags=re.M).strip()


@dataclass
class AnswerCheck:
    ok: bool
    reasons: list[str] = field(default_factory=list)


def check_answer(answer: str, chunks: list[dict], state: dict, policy: Policy) -> AnswerCheck:
    reasons: list[str] = []
    sources = {c["source"] for c in chunks}
    if sources and not any(source in answer for source in sources):
        reasons.append("citation")
    if any(p.search(answer) for p in _RAW_PII):
        reasons.append("personal data")
    if _REFUND_PROMISE.search(answer) and state.get("approved") is not True:
        reasons.append("refund promise")
    return AnswerCheck(not reasons, reasons)
