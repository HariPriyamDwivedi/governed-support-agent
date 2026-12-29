"""POST /chat/stream: progress messages, then the same checked reply as /chat."""

import json

import pytest

import support_agent.graph as graph_module
from tests.test_api import PHONE, REFUND, SHIPPING, agent, ask, auth, client, redactor  # noqa: F401  (fixtures)

ORDER = {"question": "Can I return the vegetables from ORD-10003?"}


def stream(client, body, who="CUST-001"):
    r = client.post("/chat/stream", json=body, headers=auth(who))
    assert r.status_code == 200 and r.headers["content-type"].startswith("text/event-stream")
    events = []
    for block in r.text.strip().split("\n\n"):
        event, data = block.split("\n")
        events.append((event.removeprefix("event: "), json.loads(data.removeprefix("data: "))))
    return events


def test_progress_comes_first_and_the_reply_last(client):
    events = stream(client, ORDER, "CUST-003")
    assert [e for e, _ in events[:-1]] == ["progress"] * (len(events) - 1) and events[-1][0] == "reply"
    said = [d["message"] for e, d in events if e == "progress"]
    assert said == ["Reading your question", "Looking up your order", "Finding the right policy", "Writing your answer", "Checking the answer"]


def test_the_reply_is_the_same_as_from_chat(client):
    plain = ask(client, ORDER, "CUST-003").json()
    streamed = stream(client, ORDER, "CUST-003")[-1][1]
    changes = {"thread_id", "trace_id"}
    assert {k: v for k, v in streamed.items() if k not in changes} == {k: v for k, v in plain.items() if k not in changes}
    assert client.get(f"/chat/{streamed['thread_id']}", headers=auth("CUST-003")).json()["reply"] == streamed["reply"]


def test_progress_never_carries_the_answer_or_personal_data(client):
    events = stream(client, REFUND, "CUST-004")
    assert events[-1][1]["status"] == "needs_approval"
    assert PHONE not in json.dumps(events) and "rupees" not in json.dumps(events[:-1])
    assert all(set(d) == {"message"} for e, d in events if e == "progress")


def test_no_order_means_no_order_message(client):
    assert "Looking up your order" not in json.dumps(stream(client, SHIPPING))


def test_the_same_doors_are_locked(client):
    assert client.post("/chat/stream", json=SHIPPING).status_code == 401
    thread = ask(client).json()["thread_id"]
    r = client.post("/chat/stream", json={**SHIPPING, "thread_id": thread}, headers=auth("CUST-002"))
    assert r.status_code == 404
    codes = [client.post("/chat/stream", json=SHIPPING, headers=auth("CUST-005")).status_code for _ in range(21)]
    assert codes[-1] == 429 and codes[0] == 200


def test_a_crash_ends_the_stream_without_leaking(client, monkeypatch):
    def broken(*args, **kwargs):
        raise RuntimeError(f"secret {PHONE}")

    monkeypatch.setattr(graph_module.ontology, "find_entities", broken)
    events = stream(client, SHIPPING)
    assert events[-1][0] == "error" and set(events[-1][1]) == {"error", "trace_id"}
    assert PHONE not in json.dumps(events)
