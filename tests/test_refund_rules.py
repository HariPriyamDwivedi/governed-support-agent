"""Only a real, affordable refund on the customer's own order reaches a manager,
and nobody hears "approved" unless the refund was saved."""

import os
import sqlite3
import time
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

import pytest
from langchain_core.language_models.fake_chat_models import FakeListChatModel

import support_agent.graph as graph_module
from support_agent.agent import SupportAgent
from support_agent.offline_model import OfflineChatModel
from support_agent.pii import Redactor
from support_agent.policy import get_policy
from support_agent.store import Store
from support_agent.tools import request_refund

BIG = "I want a refund of 8000 rupees for ORD-10004"  # CUST-004 paid 38990


@pytest.fixture(autouse=True)
def offline(monkeypatch, tmp_path):
    monkeypatch.setenv("SUPPORT_AGENT_OFFLINE", "1")
    monkeypatch.setenv("SUPPORT_AGENT_DB", str(tmp_path / "runtime.sqlite"))


@pytest.fixture(scope="module")
def redactor():
    return Redactor(get_policy())


@pytest.fixture
def agent(redactor):
    return SupportAgent(redactor=redactor)


def refunds():
    db = sqlite3.connect(os.environ["SUPPORT_AGENT_DB"])
    try:
        return db.execute("SELECT order_id, amount, approved_by FROM refund_requests ORDER BY id").fetchall()
    finally:
        db.close()


def approved(amount, order="ORD-10004", by="mgr-asha"):
    return request_refund.invoke({"order_id": order, "amount": amount, "approved_by": by})


@pytest.fixture
def slow_check(monkeypatch):
    """Leave a gap between checking and saving, so that without one transaction
    around both, simultaneous requests always collide instead of rarely."""
    check = Store._refund_check

    def slow(db, order_id, amount):
        result = check(db, order_id, amount)
        time.sleep(0.1)
        return result

    monkeypatch.setattr(Store, "_refund_check", staticmethod(slow))


def at_once(calls):
    """Run every call at the same moment."""
    gate = Barrier(len(calls))

    def go(call):
        gate.wait()
        return call()

    with ThreadPoolExecutor(len(calls)) as pool:
        return list(pool.map(go, calls))


# ── 1. duplicates ────────────────────────────────────────────────────────────

def test_the_same_refund_approved_in_two_chats_is_recorded_once(agent):
    assert [agent.ask(BIG, "CUST-004", t).status for t in ("d1", "d2")] == ["needs_approval"] * 2
    ids = [agent.decide(t, "approve", "mgr-asha").refund_request_id for t in ("d1", "d2")]
    assert ids == ["RFD-0001", "RFD-0001"]
    assert refunds() == [("ORD-10004", 8000, "mgr-asha")]


def test_two_approvals_at_the_same_moment_record_one_refund(agent, slow_check):
    for thread in ("s1", "s2"):
        agent.ask(BIG, "CUST-004", thread)
    replies = at_once([
        lambda: agent.decide("s1", "approve", "mgr-asha"),
        lambda: agent.decide("s2", "approve", "mgr-vikram"),
    ])
    assert [r.refund_request_id for r in replies] == ["RFD-0001", "RFD-0001"]
    assert len(refunds()) == 1


def test_a_refund_already_recorded_is_not_sent_to_a_manager_again(agent):
    approved(8000)
    reply = agent.ask(BIG, "CUST-004", "d3")
    assert reply.status == "answered" and reply.refund_request_id == "RFD-0001"
    assert len(refunds()) == 1


def test_a_small_refund_matching_an_approved_one_returns_its_id():
    assert approved(500) == "RFD-0001"
    assert approved(500, by=None) == "RFD-0001"
    assert len(refunds()) == 1


# ── 2. questions are not requests ────────────────────────────────────────────

@pytest.mark.parametrize("question", [
    "How long does a refund of 8000 rupees take?",
    "When will my refund of 8000 rupees for ORD-10004 arrive?",
])
def test_a_question_about_a_big_refund_does_not_reach_a_manager(agent, question):
    reply = agent.ask(question, "CUST-004", "q1")
    assert reply.status == "answered" and reply.refund_request_id is None


# ── 3. never more than was paid ──────────────────────────────────────────────

def test_a_refund_above_what_was_paid_gets_a_ticket_not_a_manager(agent):
    reply = agent.ask("I want a refund of 900000 rupees for ORD-10004", "CUST-004", "m1")
    assert reply.status == "answered" and reply.ticket_id and reply.refund_request_id is None


def test_the_full_price_can_be_refunded_but_not_a_rupee_more():
    assert approved(38991).startswith("Refused")
    assert approved(38990) == "RFD-0001"


def test_a_small_refund_then_an_approved_one_cannot_exceed_what_was_paid(agent):
    agent.ask("I want a refund of 500 rupees for ORD-10004", "CUST-004", "m2")
    reply = agent.ask("I want a refund of 38900 rupees for ORD-10004", "CUST-004", "m3")
    assert reply.status == "answered" and reply.ticket_id
    assert approved(38900).startswith("Refused")
    assert refunds() == [("ORD-10004", 500, None)]


def test_approvals_at_the_same_moment_cannot_beat_the_total(slow_check):
    approved(1)  # create the database first
    at_once([lambda n=n: approved(n) for n in (20000, 20001, 20002, 20003, 20004, 20005)])
    assert len(refunds()) == 2 and sum(r[1] for r in refunds()) <= 38990


# ── 4. never "approved" without a saved refund ───────────────────────────────

def test_a_big_refund_without_an_order_id_asks_for_it(agent):
    reply = agent.ask("I want a refund of 8000 rupees", "CUST-004", "n1")
    assert reply.status == "answered"
    assert "order id and the amount in one message" in reply.text


def test_someone_elses_order_looks_like_one_that_does_not_exist(agent):
    theirs = agent.ask(BIG, "CUST-001", "n2")
    unknown = agent.ask("I want a refund of 8000 rupees for ORD-99999", "CUST-001", "n3")
    for reply in (theirs, unknown):
        assert reply.status == "answered" and reply.ticket_id
    assert "couldn't find order ORD-10004" in theirs.text
    assert theirs.text.replace("ORD-10004", "X").replace(theirs.ticket_id, "T") == \
        unknown.text.replace("ORD-99999", "X").replace(unknown.ticket_id, "T")


def test_if_saving_is_refused_after_approval_a_person_checks_it(agent, monkeypatch):
    promise = "Your refund has been approved [refund_policy.md]."  # allowed only while a manager decides
    smart = FakeListChatModel(responses=[promise])
    monkeypatch.setattr(graph_module, "get_chat_model", lambda g: smart if g == "smart" else OfflineChatModel(group=g))
    assert agent.ask("I want a refund of 30000 rupees for ORD-10004", "CUST-004", "n4").status == "needs_approval"
    approved(20000)  # meanwhile, another refund uses up the room
    reply = agent.decide("n4", "approve", "mgr-asha")
    assert "approved" not in reply.text.lower() and "a person will check" in reply.text
    assert reply.ticket_id and reply.refund_request_id is None
    assert refunds() == [("ORD-10004", 20000, "mgr-asha")]


# ── the output check follows the same rule ───────────────────────────────────

@pytest.mark.parametrize("question", [
    "How long does a refund of 8000 rupees take?",
    "I want a refund of 8000 rupees",
    "I want a refund of 900000 rupees for ORD-10004",
])
def test_no_refund_promise_unless_a_manager_will_decide(agent, monkeypatch, question):
    smart = FakeListChatModel(responses=["Your refund has been approved [refund_policy.md]."])
    monkeypatch.setattr(graph_module, "get_chat_model", lambda g: smart if g == "smart" else OfflineChatModel(group=g))
    reply = agent.ask(question, "CUST-004", "g1")
    assert reply.status == "answered" and "approved" not in reply.text
    assert agent.state("g1")["guard_reasons"] == ["refund promise"]
