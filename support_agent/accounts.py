"""Demo sign-in for the web app: a name and password in, a signed token out.

Off unless SUPPORT_AGENT_DEMO_LOGIN=1, because the passwords in
config/demo_accounts.yaml are public. It stands in for the shop's own login.
"""

from __future__ import annotations

import hmac
import os
from functools import lru_cache
from pathlib import Path
from typing import Literal, Optional

import yaml
from pydantic import BaseModel, ConfigDict

PATH = Path(__file__).resolve().parent.parent / "config" / "demo_accounts.yaml"


class Account(BaseModel):
    model_config = ConfigDict(extra="forbid")
    username: str
    password: str
    name: str
    role: Literal["customer", "approver"]
    id: str
    about: str


def enabled() -> bool:
    return os.environ.get("SUPPORT_AGENT_DEMO_LOGIN", "").strip() == "1"


@lru_cache(maxsize=1)
def accounts() -> list[Account]:
    return [Account.model_validate(a) for a in yaml.safe_load(PATH.read_text())]


def sign_in(username: str, password: str) -> Optional[Account]:
    found = next((a for a in accounts() if a.username == username.strip().lower()), None)
    # Compare something either way, so timing doesn't show which names exist.
    right = hmac.compare_digest((found.password if found else "").encode(), password.encode())
    return found if found and right else None


def name_of(person: str) -> str:
    return next((a.name for a in accounts() if a.id == person), person)
