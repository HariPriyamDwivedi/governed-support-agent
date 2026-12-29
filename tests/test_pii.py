"""All values here are made up. The Aadhaar number only passes the checksum;
4111 1111 1111 1111 is the standard test card number."""

import pytest

from support_agent.pii import Redactor, restore
from support_agent.policy import get_policy


@pytest.fixture(scope="module")
def redactor():
    return Redactor(get_policy())


def test_redacts_indian_mobile_email_and_name(redactor):
    r = redactor.redact("Hi, I'm Priya Sharma, call me on 9876543210 or mail priya.s@example.com", {})
    assert "9876543210" not in r.text and "priya.s@example.com" not in r.text and "Priya Sharma" not in r.text
    assert "<PHONE_NUMBER_1>" in r.text and "<EMAIL_ADDRESS_1>" in r.text and "<PERSON_1>" in r.text
    assert r.found == {"PERSON": 1, "PHONE_NUMBER": 1, "EMAIL_ADDRESS": 1}


def test_aadhaar_pan_upi_ifsc(redactor):
    r = redactor.redact(
        "My aadhaar is 2345 6789 0124, PAN ABCPK1234F, refund to UPI priya@okaxis, IFSC HDFC0001234", {}
    )
    for raw in ("2345 6789 0124", "ABCPK1234F", "priya@okaxis", "HDFC0001234"):
        assert raw not in r.text
    assert {"IN_AADHAAR", "IN_PAN", "UPI_ID", "IFSC_CODE"} <= set(r.found)


def test_order_ids_and_amounts_are_not_pii(redactor):
    text = "Refund of 8000 rupees for ORD-10004 please"
    assert redactor.redact(text, {}).text == text


def test_same_value_same_placeholder(redactor):
    mapping: dict[str, str] = {}
    first = redactor.redact("call 9876543210", mapping)
    second = redactor.redact("again, 9876543210, or 9123456780", first.mapping)
    assert "<PHONE_NUMBER_1>" in second.text and "<PHONE_NUMBER_2>" in second.text
    assert second.text.count("<PHONE_NUMBER_1>") == 1


def test_card_number_is_blocked(redactor):
    r = redactor.redact("my card is 4111 1111 1111 1111", {})
    assert r.blocked == ["CREDIT_CARD"]
    assert "4111" not in r.text


def test_restore_round_trip(redactor):
    original = "Call me on 9876543210 about ORD-10002"
    r = redactor.redact(original, {})
    assert restore(r.text, r.mapping) == original


def test_order_id_is_never_taken_for_a_place(redactor):
    text = "can I get a free return pickup for ORD-10002?"
    assert redactor.redact(text, {}).text == text


def test_street_address_is_redacted(redactor):
    for text, street in [
        ("I live at 14 MG Road, Bengaluru", "14 MG Road"),
        ("Deliver to Flat 3B, 22 Linking Road please", "22 Linking Road"),
        ("Address: 7 Gandhi Nagar, Sector 4", "7 Gandhi Nagar"),
    ]:
        r = redactor.redact(text, {})
        assert street not in r.text, r.text
        assert "STREET_ADDRESS" in r.found


def test_the_stores_own_country_is_not_redacted(redactor):
    assert redactor.redact("Do you ship outside India?", {}).text == "Do you ship outside India?"
    assert "Dubai" not in redactor.redact("Do you ship to Dubai?", {}).text


@pytest.mark.parametrize("city", ["Mumbai", "Delhi", "Bengaluru", "Bangalore", "Hyderabad", "Chennai", "Kolkata",
                                  "Calcutta", "Ahmedabad", "Pune", "pune", "Noida", "Navi Mumbai"])
def test_listed_cities_are_always_redacted(redactor, city):
    for text in (f"Is same-day delivery available in {city}?", f"I live at 14 MG Road, {city}. Is it available?"):
        r = redactor.redact(text, {})
        assert city not in r.text and "Navi" not in r.text, r.text
        assert "<LOCATION_1>" in r.text


@pytest.mark.parametrize("text, regions", [
    ("Same-day in Pune?", ["metro"]),
    ("Same-day in bangalore?", ["metro"]),
    ("I live at 14 MG Road, Bengaluru, Karnataka.", ["metro"]),
    ("Same-day in Navi Mumbai?", ["near_metro"]),  # not Mumbai
    ("Same-day in Jaipur?", ["not_metro"]),
    ("Same-day from Mumbai to Jaipur?", ["metro", "not_metro"]),
    ("Is same-day delivery available in Andheri?", ["other"]),  # inside Mumbai: we can't tell
    ("Do you ship to Dubai?", ["abroad"]),
    ("Do you ship to the UK?", ["abroad"]),
    ("I'm at 14 Delhi Road, is same-day available?", []),  # a street, not the city
    ("I'm on Delhi Road, is same-day available?", []),
    ("Mail me at pune@example.com", []),
])
def test_places_are_sorted_into_regions_before_they_are_hidden(redactor, text, regions):
    found = list(redactor.regions(redactor.redact(text, {}).mapping).values())
    assert found[:len(regions)] == regions and ("metro" in found) == ("metro" in regions)
