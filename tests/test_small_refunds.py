"""Refunds up to the limit are recorded for support staff, once, and never beyond what was paid."""

import os
import sqlite3
from concurrent.futures import ThreadPoolExecutor

import pytest

from support_agent.agent import SupportAgent
from support_agent.offline_model import rule_classify
from support_agent.tools import request_refund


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
def agent(redactor):
    return SupportAgent(redactor=redactor)


def refunds():
    db = sqlite3.connect(os.environ["SUPPORT_AGENT_DB"])
    try:
        return db.execute("SELECT order_id, amount, approved_by FROM refund_requests").fetchall()
    finally:
        db.close()


def ask_refund(amount, order="ORD-10004", by=None):
    return request_refund.invoke({"order_id": order, "amount": amount, "approved_by": by})


def test_a_small_refund_is_recorded_and_the_customer_gets_its_id(agent):
    reply = agent.ask("I want a refund of 500 rupees for ORD-10004", "CUST-004", "s1")
    assert reply.status == "answered" and reply.refund_request_id == "RFD-0001"
    assert "RFD-0001" in reply.text and "500" in reply.text and "ORD-10004" in reply.text
    assert refunds() == [("ORD-10004", 500, None)]


def test_a_refund_at_the_limit_needs_no_manager(agent):
    assert agent.ask("Refund 5000 rupees for ORD-10004", "CUST-004", "s2").refund_request_id == "RFD-0001"


def test_repeating_the_request_does_not_record_it_twice(agent):
    first = agent.ask("I want a refund of 500 rupees for ORD-10004", "CUST-004", "s3")
    again = agent.ask("I want a refund of 500 rupees for ORD-10004", "CUST-004", "s4")
    assert first.refund_request_id == again.refund_request_id == "RFD-0001"
    assert len(refunds()) == 1


@pytest.mark.parametrize("question", [
    "When will my refund of 500 rupees for ORD-10004 arrive?",
    "Has the 500 rupees refund for ORD-10004 been processed?",
    "What is the status of my 500 rupees refund on ORD-10004?",
])
def test_asking_about_a_refund_does_not_request_one(agent, question):
    assert agent.ask(question, "CUST-004", "s5").refund_request_id is None
    assert refunds() == []


@pytest.mark.parametrize("question", [
    "Can I get a refund of 500 rupees for ORD-10004?",
    "The box was open when it arrived, refund 500 rupees for ORD-10004",
])
def test_polite_or_wordy_requests_still_count(question):
    assert rule_classify(question).wants_refund_now is True


def test_a_refund_above_the_order_total_goes_to_a_person(agent):
    reply = agent.ask("I want a refund of 4999 rupees for ORD-10001", "CUST-001", "s6")  # paid 649
    assert reply.refund_request_id is None and reply.ticket_id
    assert refunds() == []


def test_someone_elses_order_is_never_refunded(agent):
    reply = agent.ask("I want a refund of 500 rupees for ORD-10004", "CUST-001", "s7")
    assert reply.refund_request_id is None and refunds() == []


def test_no_order_id_asks_for_one(agent):
    reply = agent.ask("I want a refund of 500 rupees", "CUST-004", "s8")
    assert reply.refund_request_id is None and "order id" in reply.text.lower()


def test_small_refunds_cannot_add_up_to_more_than_was_paid():
    assert ask_refund(400, "ORD-10001") == "RFD-0001"
    assert ask_refund(300, "ORD-10001").startswith("Refused")
    assert ask_refund(249, "ORD-10001") == "RFD-0002"


def test_small_refunds_cannot_add_up_past_the_approval_limit():
    assert ask_refund(3000) == "RFD-0001"
    assert ask_refund(2500).startswith("Refused")


def test_zero_or_negative_refunds_are_refused():
    assert ask_refund(0).startswith("Refused") and ask_refund(-5).startswith("Refused")


def test_requests_at_the_same_moment_cannot_beat_the_total():
    ask_refund(1, "ORD-10001")  # create the database first
    with ThreadPoolExecutor(6) as pool:
        list(pool.map(lambda n: ask_refund(n, "ORD-10001"), [300, 310, 320, 330, 340, 350]))
    assert sum(r[1] for r in refunds()) <= 649
