"""Finds personal data in a message and replaces it with placeholders.

Uses Microsoft Presidio with spaCy's small English model for names and
places, Presidio's Indian recognizers (Aadhaar, PAN, passport, voter id,
vehicle registration, GSTIN) and three of our own: Indian mobile numbers,
UPI IDs and IFSC codes. config/policy.yaml decides, per type, whether to
redact or block.

The same value gets the same placeholder within a conversation
(<PHONE_NUMBER_1> stays <PHONE_NUMBER_1>), so the model can still reason
about it. The mapping is returned to the caller and never stored here.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from presidio_analyzer import AnalyzerEngine, Pattern, PatternRecognizer, RecognizerRegistry, RecognizerResult
from presidio_analyzer.nlp_engine import NlpEngineProvider
from presidio_analyzer.predefined_recognizers import (
    InAadhaarRecognizer,
    InGstinRecognizer,
    InPanRecognizer,
    InPassportRecognizer,
    InVehicleRegistrationRecognizer,
    InVoterRecognizer,
)

from support_agent.policy import Policy

PLACEHOLDER = re.compile(r"<([A-Z_]+)_(\d+)>")
# Never personal data, whatever a model thinks: order ids and plain amounts.
# Amounts are at most 7 digits or comma-grouped (8,000); a 10-digit run is a phone.
NOT_PII = re.compile(r"(?i)(?:ORD-\d+|(?:₹|rs\.?\s*)?(?:\d{1,7}|\d{1,3}(?:,\d{2,3})+)(?:\s*rupees)?)")
MIN_SCORE = 0.4
_STREET_WORDS = r"(?:Road|Rd|Street|St|Lane|Ln|Marg|Nagar|Colony|Layout|Avenue|Main|Cross|Chowk|Bazaar|Bazar|Enclave|Vihar)"


def _custom_recognizers() -> list[PatternRecognizer]:
    return [
        PatternRecognizer(
            supported_entity="PHONE_NUMBER",
            name="IndianMobileRecognizer",
            patterns=[Pattern("indian_mobile", r"(?<!\d)(?:\+91[\s-]?|0)?[6-9]\d{9}(?!\d)", 0.7)],
            context=["phone", "mobile", "call", "number", "whatsapp", "contact"],
        ),
        PatternRecognizer(
            supported_entity="UPI_ID",
            name="UpiIdRecognizer",
            # name@bank handle; a dot right after the bank part means it's an email instead.
            patterns=[Pattern("upi_id", r"\b[\w.\-]{2,64}@[a-zA-Z]{2,64}\b(?!\.)", 0.6)],
            context=["upi", "vpa", "gpay", "phonepe", "paytm", "refund"],
        ),
        PatternRecognizer(
            supported_entity="STREET_ADDRESS",
            name="IndianStreetRecognizer",
            # "14 MG Road", "22 Linking Road", "7 Gandhi Nagar": a house number,
            # up to three capitalised words, then a street word.
            patterns=[Pattern("street", r"\b\d{1,4}[A-Z]?,?\s+(?:[A-Z][A-Za-z]*\s+){0,3}" + _STREET_WORDS + r"\b", 0.6)],
            context=["live", "address", "deliver", "flat", "house"],
        ),
        PatternRecognizer(
            supported_entity="IFSC_CODE",
            name="IfscRecognizer",
            patterns=[Pattern("ifsc", r"\b[A-Z]{4}0[A-Z0-9]{6}\b", 0.6)],
            context=["ifsc", "bank", "branch", "account"],
        ),
    ]


def build_analyzer() -> AnalyzerEngine:
    provider = NlpEngineProvider(
        nlp_configuration={"nlp_engine_name": "spacy", "models": [{"lang_code": "en", "model_name": "en_core_web_sm"}]}
    )
    registry = RecognizerRegistry()
    registry.load_predefined_recognizers()
    for recognizer in (
        InAadhaarRecognizer(),
        InPanRecognizer(),
        InPassportRecognizer(),
        InVoterRecognizer(),
        InVehicleRegistrationRecognizer(),
        InGstinRecognizer(),
        *_custom_recognizers(),
    ):
        registry.add_recognizer(recognizer)
    return AnalyzerEngine(registry=registry, nlp_engine=provider.create_engine(), supported_languages=["en"])


@dataclass
class Redaction:
    text: str
    mapping: dict[str, str]  # placeholder -> original value
    found: dict[str, int] = field(default_factory=dict)  # type -> how many were redacted
    blocked: list[str] = field(default_factory=list)  # types that must stop the conversation


class Redactor:
    def __init__(self, policy: Policy, analyzer: AnalyzerEngine | None = None) -> None:
        self.policy = policy
        self.analyzer = analyzer or build_analyzer()
        self._regions = policy.delivery_areas.cities()
        names = "|".join(re.escape(c) for c in sorted(self._regions, key=len, reverse=True))  # "Navi Mumbai" before "Mumbai"
        self._city = re.compile(rf"\b(?:{names})\b(?P<street>\s+{_STREET_WORDS}\b)?", re.I)

    def _known_cities(self, text: str, results: list) -> list:
        """The listed cities in the text. spaCy misses some of these names, or
        finds only part of one. A wider finding, such as an email address, wins."""
        found = []
        for m in self._city.finditer(text):
            kind = "STREET_ADDRESS" if m["street"] else "LOCATION"  # "Delhi Road" can be in any city
            if all(r.end <= m.start() or r.start >= m.end() or (m.start() <= r.start and r.end <= m.end()) for r in results):
                found.append(RecognizerResult(kind, m.start(), m.end(), 1.0))
        return found

    def regions(self, mapping: dict[str, str]) -> dict[str, str]:
        """Which region each hidden place is in: metro, near_metro,
        not_metro, abroad, or other if it isn't listed.
        This is all the model is told about where a customer lives."""
        out = {}
        for placeholder, value in mapping.items():
            if placeholder.startswith("<LOCATION_"):
                parts = [p.strip().lower() for p in re.split(r"[,\d]+", value)]  # "Pune, 411001"
                out[placeholder] = next((self._regions[p] for p in parts if p in self._regions), "other")
        return out

    def _spans(self, text: str):
        results = self.analyzer.analyze(
            text=text, language="en", entities=list(self.policy.pii), score_threshold=MIN_SCORE,
            allow_list=self.policy.pii_allow_list,
        )
        results += self._known_cities(text, results)
        # Keep the strongest, then longest, of any overlapping findings.
        results.sort(key=lambda r: (-r.score, -(r.end - r.start)))
        chosen = []
        for r in results:
            span = text[r.start : r.end].strip(" ?.,!")
            if PLACEHOLDER.fullmatch(span) or NOT_PII.fullmatch(span):
                continue  # a placeholder from an earlier turn, an order id or an amount
            if all(r.end <= c.start or r.start >= c.end for c in chosen):
                chosen.append(r)
        return sorted(chosen, key=lambda r: r.start)

    def redact(self, text: str, mapping: dict[str, str]) -> Redaction:
        mapping = dict(mapping)
        by_value = {value: ph for ph, value in mapping.items()}
        found: dict[str, int] = {}
        blocked: list[str] = []
        out, last = [], 0
        for r in self._spans(text):
            value = text[r.start : r.end]
            out.append(text[last : r.start])
            last = r.end
            if self.policy.pii.get(r.entity_type) == "block":
                if r.entity_type not in blocked:
                    blocked.append(r.entity_type)
                out.append("[removed]")
                continue
            placeholder = by_value.get(value)
            if placeholder is None:
                n = 1 + sum(1 for ph in mapping if ph.startswith(f"<{r.entity_type}_"))
                placeholder = f"<{r.entity_type}_{n}>"
                mapping[placeholder] = value
                by_value[value] = placeholder
            found[r.entity_type] = found.get(r.entity_type, 0) + 1
            out.append(placeholder)
        out.append(text[last:])
        return Redaction("".join(out), mapping, found, blocked)


def restore(text: str, mapping: dict[str, str]) -> str:
    return PLACEHOLDER.sub(lambda m: mapping.get(m.group(0), m.group(0)), text)
