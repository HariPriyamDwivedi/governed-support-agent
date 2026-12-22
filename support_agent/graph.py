r"""A customer-support agent built with LangGraph.

Flow:
    classify -> retrieve -> grade --(weak)--> rewrite -> retrieve (one retry)
                                  \--(good or out of retries)--> generate
    generate --(big refund)--> approval (pauses for a human) -> finalize
             \--(otherwise)----------------------------------> finalize

Every model call goes through LiteLLM (see models.py), picked by job:
classify and rewrite use the cheap "fast" group, generate uses "smart".
Nodes take the run's config and pass it to their chains, so callbacks such
as UsageLog see every call.
"""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
from typing import Optional, TypedDict

from langchain_core.exceptions import OutputParserException
from langchain_core.output_parsers import PydanticOutputParser, StrOutputParser
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt

from support_agent.models import get_chat_model
from support_agent.offline_model import DONT_KNOW, rule_classify
from support_agent.prompts import ANSWER_PROMPT, CLASSIFY_PROMPT, REWRITE_PROMPT
from support_agent.retriever import Chunk, KeywordRetriever
from support_agent.schemas import Intent

KB_DIR = Path(__file__).resolve().parent.parent / "data" / "kb"
MIN_SCORE = 0.25          # below this, retrieval is treated as weak
MAX_REWRITES = 1          # how many times we retry with a rewritten query
REFUND_APPROVAL_LIMIT = 5000  # matches data/kb/refund_policy.md
TROUBLE_MESSAGE = "I'm having trouble answering right now, so I've raised a ticket for you."

retriever = KeywordRetriever(KB_DIR)
_intent_parser = PydanticOutputParser(pydantic_object=Intent)


class SupportState(TypedDict, total=False):
    question: str
    query: str
    intent: str
    order_id: Optional[str]
    chunks: list[dict]  # {"source", "text", "score"}
    grounded: bool
    rewrites: int
    answer: str
    needs_ticket: bool
    refund_amount: Optional[int]
    approved: Optional[bool]
    final: str


# ── nodes ────────────────────────────────────────────────────────────────────

def classify(state: SupportState, config: RunnableConfig) -> dict:
    """Intent, refund amount and order id, from the fast model."""
    question = state["question"]
    if not question.strip():
        return {"query": question, "rewrites": 0, "intent": "other", "refund_amount": None, "order_id": None}

    chain = CLASSIFY_PROMPT.partial(format_instructions=_intent_parser.get_format_instructions()) | get_chat_model("fast") | _intent_parser
    try:
        intent = chain.invoke({"question": question}, config)
    except OutputParserException:
        intent = rule_classify(question)  # the model's JSON was unusable: fall back to rules
    return {
        "query": question,
        "rewrites": 0,
        "intent": intent.intent,
        "refund_amount": intent.refund_amount if intent.intent == "refund" else None,
        "order_id": intent.order_id,
    }


def retrieve(state: SupportState) -> dict:
    # Keep state as plain dicts so the checkpointer can save it safely.
    return {"chunks": [asdict(c) for c in retriever.search(state["query"], k=3)]}


def grade(state: SupportState) -> dict:
    """Is the best chunk relevant enough to answer from?"""
    chunks = state.get("chunks") or []
    top = chunks[0]["score"] if chunks else 0.0
    return {"grounded": top >= MIN_SCORE}


def rewrite(state: SupportState, config: RunnableConfig) -> dict:
    """Ask the fast model for a query in the words our documents use."""
    if not state["question"].strip():
        return {"query": state["question"], "rewrites": state.get("rewrites", 0) + 1}
    chain = REWRITE_PROMPT | get_chat_model("fast") | StrOutputParser()
    try:
        query = chain.invoke({"question": state["question"]}, config).strip() or state["question"]
    except Exception:
        query = state["question"]  # a failed rewrite just means one more try with the same words
    return {"query": query, "rewrites": state.get("rewrites", 0) + 1}


def generate(state: SupportState, config: RunnableConfig) -> dict:
    chunks = [Chunk(**c) for c in state["chunks"]] if state.get("grounded") else []
    if not chunks:
        return {"answer": DONT_KNOW, "needs_ticket": False}  # nothing to answer from: no model call

    context = "\n".join(f"[{c.source}] {c.text}" for c in chunks)
    chain = ANSWER_PROMPT | get_chat_model("smart") | StrOutputParser()
    try:
        return {"answer": chain.invoke({"question": state["question"], "context": context}, config), "needs_ticket": False}
    except Exception:
        return {"answer": TROUBLE_MESSAGE, "needs_ticket": True}


def approval(state: SupportState) -> dict:
    """Pause the graph until a person approves or rejects the refund."""
    decision = interrupt(
        {
            "reason": f"Refund of {state['refund_amount']} rupees is above {REFUND_APPROVAL_LIMIT}",
            "proposed_answer": state["answer"],
            "options": ["approve", "reject"],
        }
    )
    return {"approved": str(decision).strip().lower() == "approve"}


def finalize(state: SupportState) -> dict:
    if state.get("approved") is False:
        return {"final": "A manager reviewed this refund and did not approve it. Support will contact you."}
    if state.get("approved") is True:
        return {"final": "Refund approved by a manager. " + state["answer"]}
    return {"final": state["answer"]}


# ── routing ──────────────────────────────────────────────────────────────────

def after_grade(state: SupportState) -> str:
    if state.get("grounded"):
        return "generate"
    if state.get("rewrites", 0) < MAX_REWRITES:
        return "rewrite"
    return "generate"  # give up gracefully: generate will say "I don't know"


def after_generate(state: SupportState) -> str:
    amount = state.get("refund_amount")
    if amount is not None and amount > REFUND_APPROVAL_LIMIT:
        return "approval"
    return "finalize"


# ── graph ────────────────────────────────────────────────────────────────────

def build_graph(checkpointer=None):
    g = StateGraph(SupportState)
    g.add_node("classify", classify)
    g.add_node("retrieve", retrieve)
    g.add_node("grade", grade)
    g.add_node("rewrite", rewrite)
    g.add_node("generate", generate)
    g.add_node("approval", approval)
    g.add_node("finalize", finalize)

    g.add_edge(START, "classify")
    g.add_edge("classify", "retrieve")
    g.add_edge("retrieve", "grade")
    g.add_conditional_edges("grade", after_grade, ["generate", "rewrite"])
    g.add_edge("rewrite", "retrieve")
    g.add_conditional_edges("generate", after_generate, ["approval", "finalize"])
    g.add_edge("approval", "finalize")
    g.add_edge("finalize", END)

    # A checkpointer is required for interrupt(): it saves state so we can resume.
    return g.compile(checkpointer=checkpointer or InMemorySaver())
