import json

import pytest
from langchain_core.language_models.fake_chat_models import FakeListChatModel

import support_agent.graph as graph_module
import support_agent.tracing as tracing
from support_agent.agent import SupportAgent
from support_agent.audit import AuditLog
from support_agent.offline_model import OfflineChatModel

PHONE = "9876543210"


@pytest.fixture(autouse=True)
def offline(monkeypatch, tmp_path):
    monkeypatch.setenv("SUPPORT_AGENT_OFFLINE", "1")
    monkeypatch.setenv("SUPPORT_AGENT_DB", str(tmp_path / "runtime.sqlite"))
    monkeypatch.setenv("SUPPORT_AGENT_TRACE", str(tmp_path / "traces.jsonl"))
    monkeypatch.delenv("LANGFUSE_PUBLIC_KEY", raising=False)
    monkeypatch.delenv("LANGFUSE_SECRET_KEY", raising=False)


def spans(tmp_path, trace_id):
    lines = (tmp_path / "traces.jsonl").read_text().splitlines()
    return [s for s in map(json.loads, lines) if s["trace_id"] == trace_id]


def test_local_trace_has_a_span_per_node_and_model_call(tmp_path):
    agent = SupportAgent()
    agent.ask("How long does express shipping take for 2 items?", "CUST-001", "tr1")
    got = spans(tmp_path, agent.last_trace_id)
    nodes = {s["name"] for s in got if s["kind"] == "node"}
    assert {"guard_input", "classify", "lookup", "retrieve", "grade", "generate", "guard_output", "finalize"} <= nodes
    llm = [s for s in got if s["kind"] == "llm"]
    assert [s["group"] for s in llm] == ["fast", "smart"]
    assert all(s["latency_ms"] >= 0 and s["status"] == "ok" for s in got)
    assert any(s["kind"] == "graph" for s in got)


def test_spans_link_to_their_parent(tmp_path):
    agent = SupportAgent()
    agent.ask("How long does express shipping take?", "CUST-001", "tr2")
    got = spans(tmp_path, agent.last_trace_id)
    by_id = {s["span_id"]: s for s in got}
    root = next(s for s in got if s["kind"] == "graph")
    assert root["parent_id"] is None
    smart = next(s for s in got if s["kind"] == "llm" and s["group"] == "smart")
    assert by_id[smart["parent_id"]]["name"] == "generate"
    for s in got:
        if s is not root:
            assert s["parent_id"] in by_id


def test_no_raw_pii_in_trace(tmp_path):
    agent = SupportAgent()
    agent.ask(f"Call me on {PHONE}, how long does express shipping take?", "CUST-001", "tr3")
    text = (tmp_path / "traces.jsonl").read_text()
    assert PHONE not in text
    assert "<PHONE_NUMBER_1>" in text


def test_failed_model_call_is_an_error_span(tmp_path, monkeypatch):
    class Broken(FakeListChatModel):
        def _call(self, *args, **kwargs):
            raise RuntimeError("provider down")

    broken = Broken(responses=["x"])
    monkeypatch.setattr(graph_module, "get_chat_model", lambda g: broken if g == "smart" else OfflineChatModel(group=g))
    agent = SupportAgent()
    agent.ask("How long does express shipping take?", "CUST-001", "tr4")
    errors = [s for s in spans(tmp_path, agent.last_trace_id) if s["status"] == "error"]
    assert errors and "provider down" in errors[0]["error"]


def test_paused_approval_is_not_an_error(tmp_path):
    agent = SupportAgent()
    agent.ask("I want a refund of 8000 rupees for ORD-10004", "CUST-004", "tr5")
    approval = next(s for s in spans(tmp_path, agent.last_trace_id) if s["name"] == "approval")
    assert approval["status"] == "interrupted"


def test_langfuse_used_only_with_both_keys(monkeypatch):
    made = {}

    class FakeHandler:
        def __init__(self, *, public_key=None, trace_context=None):
            made.update(public_key=public_key, trace_context=trace_context)

    monkeypatch.setattr(tracing, "_langfuse_handler_class", lambda: FakeHandler)
    assert isinstance(tracing.make_tracer("ab" * 16), tracing.LocalTracer)
    monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", "pk-lf-test")
    assert isinstance(tracing.make_tracer("ab" * 16), tracing.LocalTracer)
    monkeypatch.setenv("LANGFUSE_SECRET_KEY", "sk-lf-test")
    handler = tracing.make_tracer("ab" * 16)
    assert isinstance(handler, FakeHandler)
    assert made == {"public_key": "pk-lf-test", "trace_context": {"trace_id": "ab" * 16}}


def test_audit_request_carries_the_trace_id(tmp_path):
    log = AuditLog(tmp_path / "audit.jsonl")
    agent = SupportAgent(audit=log)
    agent.ask("How long does express shipping take?", "CUST-001", "tr6")
    request = json.loads(log.path.read_text().splitlines()[0])
    assert request["trace_id"] == agent.last_trace_id and len(agent.last_trace_id) == 32
