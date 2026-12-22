import pytest

from support_agent.tools import create_ticket, lookup_order, request_refund


@pytest.fixture(autouse=True)
def fresh_db(tmp_path, monkeypatch):
    monkeypatch.setenv("SUPPORT_AGENT_DB", str(tmp_path / "runtime.sqlite"))


def test_lookup_known_and_unknown_order():
    order = lookup_order.invoke({"order_id": "ORD-10003", "customer_id": "CUST-003"})
    assert order["customer_tier"] == "gold"
    assert {i["category"] for i in order["items"]} == {"perishables"}
    assert lookup_order.invoke({"order_id": "ORD-99999", "customer_id": "CUST-003"}) is None


def test_other_customers_order_looks_unknown():
    assert lookup_order.invoke({"order_id": "ORD-10003", "customer_id": "CUST-001"}) is None


def test_anonymous_lookup_finds_nothing():
    assert lookup_order.invoke({"order_id": "ORD-10003", "customer_id": None}) is None


def test_lookup_is_case_insensitive():
    assert lookup_order.invoke({"order_id": "ord-10001", "customer_id": "CUST-001"})["order_id"] == "ORD-10001"


def test_ticket_ids_increase():
    first = create_ticket.invoke({"summary": "late parcel"})
    second = create_ticket.invoke({"summary": "wrong item", "order_id": "ORD-10001"})
    assert (first, second) == ("TKT-0001", "TKT-0002")


def test_big_refund_needs_approver():
    refused = request_refund.invoke({"order_id": "ORD-10004", "amount": 8000, "approved_by": None})
    assert refused.startswith("Refused")
    assert request_refund.invoke({"order_id": "ORD-10004", "amount": 8000, "approved_by": "mgr-asha"}) == "RFD-0001"
    assert request_refund.invoke({"order_id": "ORD-10001", "amount": 649, "approved_by": None}) == "RFD-0002"


def test_refund_for_unknown_order_is_refused():
    assert request_refund.invoke({"order_id": "ORD-99999", "amount": 100, "approved_by": None}).startswith("Refused")


def test_orders_reload_from_seed_file_on_open(tmp_path):
    import json
    import sqlite3

    from support_agent.store import Store

    path = tmp_path / "stale.sqlite"
    Store(path)
    db = sqlite3.connect(path)
    db.execute("UPDATE orders SET data = ? WHERE order_id = 'ORD-10001'", (json.dumps({"order_id": "ORD-10001"}),))
    db.commit()
    db.close()
    assert Store(path).get_order("ORD-10001", "CUST-001")["customer_tier"] == "silver"
