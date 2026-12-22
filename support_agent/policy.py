"""Loads config/policy.yaml and checks its shape, so a typo fails at startup."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, ValidationError

POLICY_PATH = Path(__file__).resolve().parent.parent / "config" / "policy.yaml"


class Approver(BaseModel):
    model_config = ConfigDict(extra="forbid")
    id: str
    role: Literal["refund_approver"]


class ApiLimits(BaseModel):
    model_config = ConfigDict(extra="forbid")
    rate_limit_per_minute: int
    max_question_chars: int
    token_ttl_hours: float


class Policy(BaseModel):
    model_config = ConfigDict(extra="forbid")
    refund_approval_limit: int
    approvers: list[Approver]
    blocked_topics: dict[str, list[str]]
    injection_threshold: float
    pii: dict[str, Literal["redact", "block"]]
    pii_allow_list: list[str] = []
    max_cost_usd_per_request: float
    allowed_models: list[str]
    api: ApiLimits

    def is_approver(self, person: str | None) -> bool:
        return any(a.id == person and a.role == "refund_approver" for a in self.approvers)


def load_policy(path: Path = POLICY_PATH) -> Policy:
    raw = yaml.safe_load(Path(path).read_text())
    try:
        return Policy.model_validate(raw)
    except ValidationError as err:
        problems = ", ".join(".".join(str(p) for p in e["loc"]) + f" ({e['msg']})" for e in err.errors())
        raise ValueError(f"Invalid policy file {path}: {problems}") from err


@lru_cache(maxsize=1)
def get_policy() -> Policy:
    return load_policy()
