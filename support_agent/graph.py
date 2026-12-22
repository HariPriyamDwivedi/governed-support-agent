r"""A small support agent built with LangGraph.

Flow:
    classify -> retrieve -> grade --(weak)--> rewrite -> retrieve (one retry)
                                  \--(good or out of retries)--> generate
    generate --(big refund)--> approval (pauses for a human) -> finalize
             \--(otherwise)----------------------------------> finalize

What it shows:
- Shared state passed between nodes (SupportState).
- Conditional edges and a loop (rewrite and retry when retrieval is weak).
- Human-in-the-loop with interrupt(): the run pauses, is saved by the
  checkpointer, and resumes later with Command(resume=...).
"""

from __future__ import annotations

import re
from dataclasses import asdict
from pathlib import Path
from typing import Optional, TypedDict

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt

from support_agent.llm import generate_answer
from support_agent.retriever import Chunk, TfidfRetriever

KB_DIR = Path(__file__).resolve().parent.parent / "data" / "kb"
MIN_SCORE = 0.25          # below this, retrieval is treated as weak
MAX_REWRITES = 1          # how many times we retry with a rewritten query
REFUND_APPROVAL_LIMIT = 5000  # matches docs/refund_policy.md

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

retriever = TfidfRetriever(KB_DIR)


class SupportState(TypedDict, total=False):
    question: str
    query: str
    chunks: list[dict]  # {"source", "text", "score"}
    grounded: bool
    rewrites: int
    answer: str
    refund_amount: Optional[int]
    approved: Optional[bool]
    final: str


# ── nodes ────────────────────────────────────────────────────────────────────

def classify(state: SupportState) -> dict:
    """Spot a refund request and its amount, e.g. 'refund 8000 rupees'."""
    q = state["question"].lower()
    amount = None
    if "refund" in q or "money back" in q:
        match = re.search(r"(\d[\d,]*)", q)
        if match:
            amount = int(match.group(1).replace(",", ""))
    return {"query": state["question"], "rewrites": 0, "refund_amount": amount}


def retrieve(state: SupportState) -> dict:
    # Keep state as plain dicts so the checkpointer can save it safely.
    return {"chunks": [asdict(c) for c in retriever.search(state["query"], k=3)]}


def grade(state: SupportState) -> dict:
    """Is the best chunk relevant enough to answer from?"""
    chunks = state.get("chunks") or []
    top = chunks[0]["score"] if chunks else 0.0
    return {"grounded": top >= MIN_SCORE}


def rewrite(state: SupportState) -> dict:
    """Add words our docs actually use, then try retrieval again."""
    q = state["question"].lower()
    extra = [words for phrase, words in SYNONYMS.items() if phrase in q]
    return {
        "query": state["question"] + " " + " ".join(extra),
        "rewrites": state.get("rewrites", 0) + 1,
    }


def generate(state: SupportState) -> dict:
    chunks = [Chunk(**c) for c in state["chunks"]] if state.get("grounded") else []
    return {"answer": generate_answer(state["question"], chunks)}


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
