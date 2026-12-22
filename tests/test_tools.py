import pytest

from support_agent.tools import create_ticket, lookup_order, request_refund


@pytest.fixture(autouse=True)
def fresh_db(tmp_path, monkeypatch):
    monkeypatch.setenv("SUPPORT_AGENT_DB", str(tmp_path / "runtime.sqlite"))


def test_lookup_known_and_unknown_order():
    order = lookup_order.invoke({"order_id": "ORD-10003"})
    assert order["customer_tier"] == "gold"
    assert {i["category"] for i in order["items"]} == {"perishables"}
    assert lookup_order.invoke({"order_id": "ORD-99999"}) is None


def test_lookup_is_case_insensitive():
    assert lookup_order.invoke({"order_id": "ord-10001"})["order_id"] == "ORD-10001"


def test_ticket_ids_increase():
    first = create_ticket.invoke({"summary": "late parcel"})
    second = create_ticket.invoke({"summary": "wrong item", "order_id": "ORD-10001"})
    assert (first, second) == ("TKT-0001", "TKT-0002")


def test_big_refund_needs_approver():
    refused = request_refund.invoke({"order_id": "ORD-10004", "amount": 8000, "approved_by": None})
    assert refused.startswith("Refused")
    assert request_refund.invoke({"order_id": "ORD-10004", "amount": 8000, "approved_by": "manager"}) == "RFD-0001"
    assert request_refund.invoke({"order_id": "ORD-10001", "amount": 649, "approved_by": None}) == "RFD-0002"


def test_refund_for_unknown_order_is_refused():
    assert request_refund.invoke({"order_id": "ORD-99999", "amount": 100, "approved_by": None}).startswith("Refused")
