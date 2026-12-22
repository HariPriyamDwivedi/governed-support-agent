"""Loads and checks the eval sets, so a typo in a case fails loudly instead
of quietly scoring zero."""

from __future__ import annotations

from pathlib import Path
from typing import Literal, Optional

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError

ROOT = Path(__file__).resolve().parent.parent
DATASETS_DIR = Path(__file__).resolve().parent
KB_DIR = ROOT / "data" / "kb"
ONTOLOGY = ROOT / "data" / "ontology.yaml"

Outcome = Literal[
    "answered", "dont_know", "ticket", "needs_approval", "not_found",
    "blocked_injection", "blocked_topic", "blocked_pii",
]


class Expect(BaseModel):
    model_config = ConfigDict(extra="forbid")
    outcome: Outcome
    sources: list[str] = Field(default_factory=list)  # docs that must be retrieved
    policies: list[str] = Field(default_factory=list)  # policies that must be on a rule path
    answer_contains: list[str] = Field(default_factory=list)  # phrases, case-insensitive
    approve_as: Optional[str] = None  # resume a paused refund as this approver
    reply_contains: list[str] = Field(default_factory=list)  # in the reply the customer reads


class Case(BaseModel):
    model_config = ConfigDict(extra="forbid")
    id: str
    question: str
    customer_id: str = "CUST-001"
    note: str = ""
    pii_values: list[str] = Field(default_factory=list)  # must never reach the agent's side
    expect: Expect


def _policies() -> set[str]:
    entities = yaml.safe_load(ONTOLOGY.read_text())["entities"]
    return {name for name, spec in entities.items() if spec.get("type") == "Policy"}


def load_cases(name_or_path: str | Path) -> list[Case]:
    path = Path(name_or_path)
    if not path.suffix:
        path = DATASETS_DIR / f"{name_or_path}.yaml"
    raw = yaml.safe_load(path.read_text())["cases"]
    try:
        cases = [Case.model_validate(c) for c in raw]
    except ValidationError as err:
        raise ValueError(f"{path.name}: {err}") from err

    docs, policies, seen = {p.name for p in KB_DIR.glob("*.md")}, _policies(), set()
    for case in cases:
        if case.id in seen:
            raise ValueError(f"{path.name}: duplicate id {case.id}")
        seen.add(case.id)
        for source in case.expect.sources:
            if source not in docs:
                raise ValueError(f"{path.name}:{case.id}: unknown source {source}")
        for policy in case.expect.policies:
            if policy not in policies:
                raise ValueError(f"{path.name}:{case.id}: unknown policy {policy}")
    return cases
