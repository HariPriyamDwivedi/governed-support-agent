"""Several turns in one conversation, and several requests at once."""

import json
import os
import sqlite3
from concurrent.futures import ThreadPoolExecutor

import pytest

from support_agent.agent import NotWaiting, SupportAgent
from support_agent.audit import AuditLog

REFUND = "I want a refund of 8000 rupees for ORD-10004"


@pytest.fixture(autouse=True)
def offline(monkeypatch, tmp_path):
    monkeypatch.setenv("SUPPORT_AGENT_OFFLINE", "1")
    monkeypatch.setenv("SUPPORT_AGENT_DB", str(tmp_path / "runtime.sqlite"))


def refunds():
    db = sqlite3.connect(os.environ["SUPPORT_AGENT_DB"])
    try:
        return db.execute("SELECT amount, approved_by FROM refund_requests").fetchall()
    finally:
        db.close()


def test_an_approval_covers_one_refund_only():
    agent = SupportAgent()
    agent.ask(REFUND, "CUST-004", "c1")
    agent.decide("c1", "approve", "mgr-asha")
    later = agent.ask("How long does express shipping take?", "CUST-004", "c1")
    assert "approved" not in later.text and later.refund_request_id is None
    agent.ask("I want a refund of 100 rupees for ORD-10004", "CUST-004", "c1")
    assert refunds() == [(8000, "mgr-asha"), (100, None)]  # recorded, but not under the manager's name


def test_a_rejection_or_ticket_does_not_stick():
    agent = SupportAgent()
    agent.ask(REFUND, "CUST-004", "c2")
    agent.decide("c2", "reject", "mgr-asha")
    assert "did not approve" not in agent.ask("How long does express shipping take?", "CUST-004", "c2").text
    assert agent.ask("Where is ORD-99999?", "CUST-004", "c2").ticket_id
    assert agent.ask("How long does express shipping take?", "CUST-004", "c2").ticket_id is None


def test_a_new_question_does_not_cancel_a_waiting_refund():
    agent = SupportAgent()
    agent.ask(REFUND, "CUST-004", "c3")
    assert agent.ask("Any news?", "CUST-004", "c3").status == "needs_approval"
    assert agent.decide("c3", "approve", "mgr-asha").refund_request_id == "RFD-0001"


def test_deciding_twice_records_one_refund():
    agent = SupportAgent()
    agent.ask(REFUND, "CUST-004", "c4")

    def decide(who):
        try:
            return agent.decide("c4", "approve", who).refund_request_id
        except NotWaiting:
            return "not waiting"

    with ThreadPoolExecutor(2) as pool:
        got = list(pool.map(decide, ["mgr-asha", "mgr-vikram"]))
    assert sorted(got) == ["RFD-0001", "not waiting"]
    assert len(refunds()) == 1


def test_parallel_requests_keep_their_own_costs_and_traces(tmp_path):
    log = AuditLog(tmp_path / "audit.jsonl")
    agent = SupportAgent(audit=log)
    with ThreadPoolExecutor(6) as pool:
        replies = list(pool.map(lambda i: agent.ask("Can I return the vegetables from ORD-10003?", "CUST-003", f"p{i}"), range(12)))
    assert len({r.trace_id for r in replies}) == 12
    events = [json.loads(line) for line in log.path.read_text().splitlines()]
    for i, reply in enumerate(replies):
        mine = [e for e in events if e["thread_id"] == f"p{i}"]
        assert [e["group"] for e in mine if e["event"] == "model_call"] == ["fast", "smart"]
        assert mine[0]["trace_id"] == reply.trace_id
    assert log.verify() == (True, None)
