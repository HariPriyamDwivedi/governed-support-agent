"""The SupportAgent facade: personal data never reaches the graph, the models
or the saved state, and the customer gets their own values back."""

import pytest
from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.language_models.fake_chat_models import FakeListChatModel

import support_agent.graph as graph_module
from support_agent.agent import BLOCKED_PII_MESSAGE, SupportAgent
from support_agent.graph import make_checkpointer
from support_agent.offline_model import OfflineChatModel

PHONE = "9876543210"


@pytest.fixture(autouse=True)
def offline(monkeypatch, tmp_path):
    monkeypatch.setenv("SUPPORT_AGENT_OFFLINE", "1")
    monkeypatch.setenv("SUPPORT_AGENT_DB", str(tmp_path / "runtime.sqlite"))


class PromptSpy(BaseCallbackHandler):
    def __init__(self):
        self.prompts: list[str] = []

    def on_chat_model_start(self, serialized, messages, **kwargs):
        self.prompts += [str(m.content) for batch in messages for m in batch]


def test_graph_never_sees_raw_pii(tmp_path):
    db = tmp_path / "checkpoints.sqlite"
    agent = SupportAgent(checkpointer=make_checkpointer(db))
    spy = PromptSpy()
    agent.ask(f"I'm Priya Sharma, call me on {PHONE}. How long does express shipping take?", "CUST-001", "p1", callbacks=[spy])
    state = agent.state("p1")
    assert PHONE not in state["question"] and "Priya Sharma" not in state["question"]
    assert spy.prompts and not any(PHONE in p or "Priya Sharma" in p for p in spy.prompts)
    assert PHONE.encode() not in db.read_bytes()


def test_reply_restores_customer_values(monkeypatch):
    smart = FakeListChatModel(responses=["We'll call you on <PHONE_NUMBER_1> once it ships [shipping.md]."])
    monkeypatch.setattr(graph_module, "get_chat_model", lambda g: smart if g == "smart" else OfflineChatModel(group=g))
    reply = SupportAgent().ask(f"Call me on {PHONE} when my standard delivery ships", "CUST-001", "p2")
    assert PHONE in reply.text
    assert "<PHONE_NUMBER_1>" not in reply.text


def test_pii_and_order_id_together():
    agent = SupportAgent()
    reply = agent.ask(f"My number is {PHONE}, can I get a free return pickup for ORD-10002?", "CUST-002", "p3")
    state = agent.state("p3")
    assert "ORD-10002" in state["question"] and "<PHONE_NUMBER_1>" in state["question"]
    assert state["order"]["order_id"] == "ORD-10002"
    assert "gold_benefits.md" in reply.text


def test_card_number_stops_before_the_graph():
    agent = SupportAgent()
    reply = agent.ask("Refund to my card 4111 1111 1111 1111 please", "CUST-001", "p4")
    assert reply.status == "blocked"
    assert reply.text == BLOCKED_PII_MESSAGE
    assert agent.state("p4") == {}


def test_refund_flow_through_the_facade():
    agent = SupportAgent()
    paused = agent.ask("I want a refund of 8000 rupees for ORD-10004", "CUST-004", "p5")
    assert paused.status == "needs_approval"
    done = agent.decide("p5", "approve", approver="mgr-asha")
    assert done.status == "answered"
    assert done.refund_request_id == "RFD-0001"


def test_the_model_learns_the_region_but_never_the_city(tmp_path):
    db = tmp_path / "checkpoints.sqlite"
    agent = SupportAgent(checkpointer=make_checkpointer(db))
    spy = PromptSpy()
    agent.ask("I live at 14 MG Road, Hyderabad. Is same-day delivery available?", "CUST-001", "c1", callbacks=[spy])
    assert any("<LOCATION_1> is one of our metro cities, in India" in p for p in spy.prompts)
    assert any("not a remote pin code" in p for p in spy.prompts)
    assert not any("Hyderabad" in p or "MG Road" in p for p in spy.prompts)
    assert b"Hyderabad" not in db.read_bytes()


@pytest.mark.parametrize("city, note", [("Noida", "near a metro city"), ("Andheri", "not on our list of metro cities")])
def test_other_places_are_not_called_metro(city, note):
    spy = PromptSpy()
    SupportAgent().ask(f"Is same-day delivery available in {city}?", "CUST-001", "c2", callbacks=[spy])
    assert any(note in p and "pin code check on the product page" in p for p in spy.prompts)
    assert not any("is one of our metro cities" in p for p in spy.prompts)


def test_a_city_from_an_earlier_question_does_not_stick():
    agent, spy = SupportAgent(), PromptSpy()
    agent.ask("Is same-day delivery available in Pune?", "CUST-001", "c3")
    agent.ask("Is same-day delivery available in Jaipur?", "CUST-001", "c3", callbacks=[spy])
    answer_prompts = [p for p in spy.prompts if "Context:" in p]
    assert answer_prompts and not any("is one of our metro cities" in p for p in answer_prompts)


@pytest.mark.parametrize("question, note", [
    ("Is same-day delivery available in Jaipur?", "is in India but is not a metro city"),
    ("Can you deliver to London?", "is outside India"),
])
def test_known_places_get_a_firm_answer(question, note):
    agent, spy = SupportAgent(), PromptSpy()
    agent.ask(question, "CUST-001", "c4", callbacks=[spy])
    answer_prompts = [p for p in spy.prompts if "Context:" in p]
    assert answer_prompts and all(note in p and "pin code check" not in p.split("Question:")[-1] for p in answer_prompts)


def test_a_place_abroad_brings_in_the_international_rule():
    agent = SupportAgent()
    agent.ask("Can you deliver to London?", "CUST-001", "c5")
    assert "international.md" in {c["source"] for c in agent.state("c5")["chunks"] if c["method"] == "ontology"}
