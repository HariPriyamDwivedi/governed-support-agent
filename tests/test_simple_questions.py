"""The sorting model only finds an order id, a refund amount and whether they
want it now. A question that can't hold any of those skips it."""

import pytest

from support_agent.agent import SupportAgent
from support_agent.offline_model import nothing_to_sort


@pytest.mark.parametrize("question", [
    "How do I reset my password?", "Which cities get same-day delivery?", "Is same-day delivery available in <LOCATION_1>?",
    "You sent me the wrong product", "Call me on <PHONE_NUMBER_12> about cash on delivery",
])
def test_simple_questions_skip_the_sorting_model(question):
    assert nothing_to_sort(question)


@pytest.mark.parametrize("question", [
    "Where is ORD-10004?", "Where is order 10004?", "How do refunds work?", "I want my money back",
    "Give me eight thousand rupees", "Mujhe paanch hazaar wapas chahiye", "paisa wapas karo", "Reimburse me please",
    "Please approve it", "Where is my order O R D one two three four five?", "मुझे पैसे वापस चाहिए", "Send me ५००० rupees",
])
def test_anything_that_may_hold_an_order_or_money_is_still_sorted(question):
    assert not nothing_to_sort(question)


def test_a_simple_question_makes_one_model_call(monkeypatch, tmp_path):
    monkeypatch.setenv("SUPPORT_AGENT_OFFLINE", "1")
    monkeypatch.setenv("SUPPORT_AGENT_DB", str(tmp_path / "runtime.sqlite"))
    agent = SupportAgent()
    agent.ask("How long does express shipping take?", "CUST-001", "q1")
    assert [r["group"] for r in agent.last_usage.records] == ["smart"]
    agent.ask("Can I return the vegetables from ORD-10003?", "CUST-003", "q2")
    assert [r["group"] for r in agent.last_usage.records] == ["fast", "smart"]
