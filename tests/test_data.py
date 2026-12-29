"""Checks on the fictional company's data, so a typo there fails loudly."""

import json
from pathlib import Path

import yaml

DATA = Path(__file__).resolve().parent.parent / "data"
KB = DATA / "kb"


def load_ontology():
    return yaml.safe_load((DATA / "ontology.yaml").read_text())


def test_every_policy_doc_exists():
    for name, entity in load_ontology()["entities"].items():
        if entity["type"] == "Policy":
            assert (KB / entity["doc"]).exists(), f"{name} points to missing {entity['doc']}"


def test_every_relation_names_known_entities():
    onto = load_ontology()
    known = set(onto["entities"])
    allowed = {"applies_to", "covers", "excludes", "requires_approval_above"}
    for src, rel, dst in onto["relations"]:
        assert src in known and dst in known, f"unknown entity in {src} {rel} {dst}"
        assert rel in allowed, f"unknown relation {rel}"


def test_orders_reference_known_tiers_regions_and_categories():
    known = set(load_ontology()["entities"])
    orders = json.loads((DATA / "orders.json").read_text())
    assert len(orders) >= 8
    for order in orders:
        assert order["customer_tier"] in known
        assert order["region"] in known
        assert order["shipping_method"] in known
        for item in order["items"]:
            assert item["category"] in known


def test_kb_keeps_the_facts_tests_rely_on():
    text = " ".join(p.read_text() for p in KB.glob("*.md"))
    assert "1 to 2 working days" in text
    assert "within 30 days" in text
    assert "Refunds above 5000 rupees need approval from a support manager" in text


def test_kb_has_enough_documents():
    assert len(list(KB.glob("*.md"))) >= 14


def test_the_delivery_policy_names_the_same_metro_cities_as_the_config():
    from support_agent.policy import get_policy

    cities = list(get_policy().delivery_areas.metro)
    text = (KB / "delivery_regions.md").read_text()
    assert len(cities) == 8 and all(city in text for city in cities)
