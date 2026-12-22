import os
import uuid

import pytest
from langgraph.types import Command

from support_agent.graph import build_graph


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    # Tests always use the offline answer, so they never call a paid API.
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)


def run(graph, payload, thread):
    return graph.invoke(payload, {"configurable": {"thread_id": thread}})


def test_direct_answer_without_rewrite():
    graph = build_graph()
    result = run(graph, {"question": "How long does express shipping take?"}, "t1")
    assert result["rewrites"] == 0
    assert "1 to 2 working days" in result["final"]


def test_weak_retrieval_triggers_rewrite_then_answers():
    graph = build_graph()
    # "money back" is not a word in the docs; the rewrite adds "refund".
    result = run(graph, {"question": "Can I get my money back?"}, "t2")
    assert result["rewrites"] == 1
    assert "refund" in result["final"].lower()


def test_unknown_question_says_i_dont_know():
    graph = build_graph()
    result = run(graph, {"question": "What is the CEO's favourite colour?"}, "t3")
    assert "don't know" in result["final"].lower()


def test_small_refund_does_not_pause():
    graph = build_graph()
    result = run(graph, {"question": "I want a refund of 2000 rupees"}, "t4")
    assert "__interrupt__" not in result
    assert result.get("approved") is None


@pytest.mark.parametrize("decision, expected", [("approve", True), ("reject", False)])
def test_big_refund_pauses_and_resumes(decision, expected):
    graph = build_graph()
    thread = str(uuid.uuid4())

    paused = run(graph, {"question": "I want a refund of 8000 rupees"}, thread)
    assert "__interrupt__" in paused
    assert "8000" in paused["__interrupt__"][0].value["reason"]

    # Resume the same thread later: the checkpointer kept the state.
    done = run(graph, Command(resume=decision), thread)
    assert done["approved"] is expected
    if expected:
        assert done["final"].startswith("Refund approved")
    else:
        assert "did not approve" in done["final"]
