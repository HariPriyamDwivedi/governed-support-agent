import pytest

from support_agent.ontology import Ontology

ORDER_10003 = ["gold", "tier2", "express", "upi", "perishables"]  # Gold customer, vegetables and milk


@pytest.fixture(scope="module")
def onto():
    return Ontology.load()


def names(hits):
    return [h.policy for h in hits]


def test_finds_entities_by_alias(onto):
    found = onto.find_entities("I'm a Gold member, can I return the vegetables?")
    assert {"gold", "return", "perishables"} <= set(found)


def test_aliases_match_whole_words_only(onto):
    assert "cod" not in onto.find_entities("Enter the pin codes on the product page")


def test_gold_customer_gets_free_express_returns(onto):
    hits = onto.policies_for(["return"], context=["gold", "metro", "electronics"])
    assert "free_express_returns" in names(hits)


def test_perishables_exclusion_survives_alongside_gold_benefit(onto):
    hits = onto.policies_for(onto.find_entities("can I return the vegetables?"), context=ORDER_10003)
    assert "no_perishable_returns" in names(hits)
    assert "free_express_returns" in names(hits)
    exclusion = next(h for h in hits if h.policy == "no_perishable_returns")
    assert "no_perishable_returns -excludes-> return" in exclusion.path


def test_remote_order_asking_for_express_gets_the_exclusion(onto):
    hits = onto.policies_for(onto.find_entities("Can I get express delivery?"), context=["silver", "remote", "standard"])
    express = next(h for h in hits if h.policy == "express_service")
    assert "express_service -excludes-> remote" in express.path


def test_unknown_entities_give_no_hits_and_no_crash(onto):
    assert onto.find_entities("What is the CEO's favourite colour?") == []
    assert onto.policies_for([], context=[]) == []


def test_chunks_carry_the_path_and_source(onto):
    hits = onto.policies_for(["perishables", "return"])
    chunks = onto.chunks_for(hits)
    assert chunks and all(c.method == "ontology" and c.via for c in chunks)
    assert any(c.source == "returns_perishables.md" for c in chunks)
    assert len({(c.source, c.text) for c in chunks}) == len(chunks)


def test_missing_doc_in_ontology_names_it(tmp_path):
    bad = tmp_path / "ontology.yaml"
    bad.write_text("entities:\n  p: {type: Policy, doc: nowhere.md}\nrelations: []\n")
    with pytest.raises(ValueError, match="nowhere.md"):
        Ontology.load(bad)


def test_unknown_entity_in_relation_names_it(tmp_path):
    bad = tmp_path / "ontology.yaml"
    bad.write_text("entities:\n  gold: {type: CustomerTier, aliases: [gold]}\nrelations:\n  - [ghost, applies_to, gold]\n")
    with pytest.raises(ValueError, match="ghost"):
        Ontology.load(bad)


def test_a_policy_named_in_the_question_ranks_first(onto):
    found = onto.find_entities("can I get a free return pickup for my headphones?")
    hits = onto.policies_for(found, context=["gold", "metro", "electronics"])
    assert hits[0].policy == "free_express_returns"


def test_a_named_policy_with_no_asked_links_still_shows_its_path(onto):
    hits = onto.policies_for(onto.find_entities("What is priority support?"))
    hit = next(h for h in hits if h.policy == "priority_support")
    assert hit.path == ["priority_support -applies_to-> platinum"]


def test_tier_questions_bring_in_the_tier_rules(onto):
    hits = onto.policies_for(onto.find_entities("How do I become a Gold member?"))
    assert "tier_upgrade" in [h.policy for h in hits]


@pytest.mark.parametrize("complaint", [
    "My parcel came with the wrong thing inside",
    "This is not what I ordered",
    "I received a different item than I ordered",
    "These are the wrong products!",
])
def test_a_wrong_delivery_brings_in_the_claims_rule(onto, complaint):
    hits = onto.policies_for(onto.find_entities(complaint))
    assert [h.doc for h in hits] == ["damaged_items.md"]
    assert hits[0].path == ["wrong_item_claim -covers-> wrong_item"]


@pytest.mark.parametrize("other", [
    "I typed the wrong password",
    "I gave you the wrong address",
    "Can I exchange it for a different item?",
])
def test_other_kinds_of_wrong_are_not_a_wrong_delivery(onto, other):
    assert "wrong_item" not in onto.find_entities(other)


@pytest.mark.parametrize("question", [
    "Can I get my order today?", "Can it be delivered today?", "Do you have delivery today?", "Will it arrive today?",
])
def test_wanting_it_today_means_same_day_delivery(question):
    assert "same_day" in Ontology.load().find_entities(question)


@pytest.mark.parametrize("question", ["I ordered it today, can I cancel?", "My refund was approved today", "Today my TV broke"])
def test_other_uses_of_today_are_not_same_day_delivery(question):
    assert "same_day" not in Ontology.load().find_entities(question)


def test_asking_which_cities_brings_in_the_city_list():
    onto = Ontology.load()
    chunks = onto.chunks_for(onto.policies_for(onto.find_entities("Which cities get same-day delivery?")))
    assert any("Mumbai" in c.text for c in chunks) and any(c.source == "express_delivery.md" for c in chunks)
