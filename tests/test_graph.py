import os
import uuid

import pytest
from langgraph.types import Command

from langchain_core.language_models import BaseChatModel
from langchain_core.language_models.fake_chat_models import FakeListChatModel

import support_agent.graph as graph_module
from support_agent.graph import TROUBLE_MESSAGE, build_graph
from support_agent.offline_model import OfflineChatModel
from support_agent.usage import UsageLog


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    # Tests always use the offline fake model, so they never call an API.
    monkeypatch.setenv("SUPPORT_AGENT_OFFLINE", "1")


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


class BrokenChatModel(BaseChatModel):
    """Stands in for a provider that is down: every call raises."""

    @property
    def _llm_type(self) -> str:
        return "broken"

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        raise RuntimeError("provider unavailable")


def use_models(monkeypatch, fast, smart):
    monkeypatch.setattr(graph_module, "get_chat_model", lambda group: {"fast": fast, "smart": smart}[group])


def test_usage_log_records_groups_per_node():
    log = UsageLog()
    build_graph().invoke(
        {"question": "Can I get my money back?"},
        {"configurable": {"thread_id": "u1"}, "callbacks": [log]},
    )
    groups = [r["group"] for r in log.records]
    assert groups.count("fast") == 2  # classify + rewrite
    assert groups.count("smart") == 1  # generate


def test_bad_classify_json_falls_back_to_rules(monkeypatch):
    use_models(monkeypatch, fast=FakeListChatModel(responses=["not json"] * 3), smart=OfflineChatModel(group="smart"))
    result = run(build_graph(), {"question": "I want a refund of 8000 rupees"}, "b1")
    assert result["intent"] == "refund"
    assert result["refund_amount"] == 8000


def test_model_failure_gives_trouble_message(monkeypatch):
    use_models(monkeypatch, fast=OfflineChatModel(group="fast"), smart=BrokenChatModel())
    result = run(build_graph(), {"question": "How long does express shipping take?"}, "f1")
    assert result["final"] == TROUBLE_MESSAGE
    assert result["needs_ticket"] is True


def test_empty_question_makes_no_model_call():
    log = UsageLog()
    result = build_graph().invoke({"question": "   "}, {"configurable": {"thread_id": "e1"}, "callbacks": [log]})
    assert "don't know" in result["final"].lower()
    assert log.records == []
