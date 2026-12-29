"""Long conversations: recent turns stay word for word, older ones become a
short summary, written after the reply so nobody waits for it."""

import json
import threading

import pytest

from support_agent.agent import SupportAgent
from support_agent.audit import AuditLog
from support_agent.graph import COMPACT_TURNS, HISTORY_TURNS, SUMMARY_CHARS
from support_agent.offline_model import OfflineChatModel

SHIPPING = "How long does express shipping take?"
LONG = HISTORY_TURNS + COMPACT_TURNS


@pytest.fixture(autouse=True)
def offline(monkeypatch, tmp_path):
    monkeypatch.setenv("SUPPORT_AGENT_OFFLINE", "1")
    monkeypatch.setenv("SUPPORT_AGENT_DB", str(tmp_path / "runtime.sqlite"))


@pytest.fixture(scope="module")
def redactor():
    from support_agent.pii import Redactor
    from support_agent.policy import get_policy

    return Redactor(get_policy())


@pytest.fixture
def agent(redactor, tmp_path):
    made = SupportAgent(redactor=redactor, audit=AuditLog(tmp_path / "audit.jsonl"))
    yield made
    made.close()


def chat(agent, thread, *questions):
    for question in questions:
        reply = agent.ask(question, "CUST-004", thread)
        agent.finish_compaction()
    return reply


def when_compacting(monkeypatch, do):
    real = OfflineChatModel._generate

    def fake(self, messages, *args, **kwargs):
        if "TASK: compact" in str(messages[0].content):
            do()
        return real(self, messages, *args, **kwargs)

    monkeypatch.setattr(OfflineChatModel, "_generate", fake)


def test_an_order_from_long_ago_is_still_understood(agent):
    chat(agent, "c1", "Where is my order ORD-10004?", *[SHIPPING] * (LONG + 2))
    assert "ORD-10004" not in repr(agent.state("c1")["history"])
    chat(agent, "c1", "When was it placed?")
    assert agent.state("c1")["order_id"] == "ORD-10004"


def test_memory_stays_small_and_holds_no_personal_data(agent):
    chat(agent, "c2", "Where is my order ORD-10004? Call 9876543210", *[SHIPPING] * (LONG * 2))
    state = agent.state("c2")
    assert len(state["history"]) == HISTORY_TURNS and len(state["older"]) < COMPACT_TURNS
    assert 0 < len(state["summary"]) <= SUMMARY_CHARS
    assert "9876543210" not in repr(state)


def test_a_short_conversation_is_not_summarised(agent):
    chat(agent, "c3", *[SHIPPING] * (LONG - 1))
    assert not agent.state("c3").get("summary")


def test_an_amount_in_the_summary_never_moves_money(agent, monkeypatch):
    from tests.test_follow_ups import rewriter_says

    chat(agent, "c4", "What if I ask for a refund of 500 rupees for ORD-10004?", *[SHIPPING] * (LONG + 1))
    assert "500" in agent.state("c4")["summary"]
    rewriter_says(monkeypatch, "I want a refund of 500 rupees for ORD-10004")
    reply = chat(agent, "c4", "Yes, I want the refund for it")
    assert reply.refund_request_id is None and not agent.waiting("c4")


def test_the_reply_does_not_wait_and_new_turns_are_kept(agent, monkeypatch):
    started, release = threading.Event(), threading.Event()
    when_compacting(monkeypatch, lambda: (started.set(), release.wait(10)))
    for _ in range(LONG):
        agent.ask(SHIPPING, "CUST-004", "c5")  # returns although the summary is stuck
    assert started.wait(5) and not agent.state("c5").get("summary")
    agent.ask("What are the Gold member benefits?", "CUST-004", "c5")
    release.set()
    agent.finish_compaction()
    state = agent.state("c5")
    assert state["summary"] and "Gold member" in state["history"][-1]["question"]
    assert len(state["older"]) == 1  # moved out of the recent turns meanwhile, not lost


def test_a_failed_summary_loses_nothing_and_is_tried_again(agent, monkeypatch):
    broken = [True]

    def fail():
        if broken[0]:
            raise RuntimeError("model down")

    when_compacting(monkeypatch, fail)
    assert chat(agent, "c6", "Where is my order ORD-10004?", *[SHIPPING] * (LONG - 1)).status == "answered"
    state = agent.state("c6")
    assert not state.get("summary") and state["older"][0]["order_id"] == "ORD-10004"
    broken[0] = False
    chat(agent, "c6", SHIPPING)
    assert "ORD-10004" in agent.state("c6")["summary"]


def test_a_refund_waiting_for_a_manager_is_left_alone(agent, monkeypatch):
    started, release = threading.Event(), threading.Event()
    when_compacting(monkeypatch, lambda: (started.set(), release.wait(10)))
    for _ in range(LONG):
        agent.ask(SHIPPING, "CUST-004", "c7")
    assert started.wait(5)
    agent.ask("I want a refund of 8000 rupees for ORD-10004", "CUST-004", "c7")
    release.set()
    agent.finish_compaction()
    assert agent.waiting("c7")
    assert agent.decide("c7", "approve", "mgr-asha").refund_request_id
    agent.finish_compaction()
    assert agent.state("c7")["summary"]


def test_the_summary_call_is_audited(agent):
    chat(agent, "c8", *[SHIPPING] * LONG)
    events = [json.loads(line) for line in agent.audit.path.read_text().splitlines()]
    done = [i for i, e in enumerate(events) if e["event"] == "compaction"]
    assert len(done) == 1 and events[done[0]]["turns"] == COMPACT_TURNS
    assert events[done[0] - 1]["event"] == "model_call" and SHIPPING not in repr(events)


def test_a_long_message_is_never_cut_inside_a_number():
    from support_agent.graph import HISTORY_CHARS, _flat

    text = "x" * (HISTORY_CHARS - 3) + " 999 rupees"
    kept = _flat(text)
    assert len(kept) <= HISTORY_CHARS and kept.endswith("x …")
    assert _flat("above 999 rupees") == "above 999 rupees"
