"""Signed bearer tokens that say who is calling: a customer or an approver.

    python -m support_agent.auth issue CUST-004
    python -m support_agent.auth issue mgr-asha --approver

A token is base64url(json{sub, role, exp}) + "." + base64url(HMAC-SHA256).
It stands in for the shop's own login: a real deployment would verify the
tokens its identity provider issues and keep the rest of the service as is.

The secret is $SUPPORT_AGENT_SECRET. Without one, a random secret is made on
first use and kept in a private file, so the demo works with no setup.
"""

from __future__ import annotations

import argparse
import base64
import binascii
import hashlib
import hmac
import json
import os
import secrets
import time
from dataclasses import dataclass
from pathlib import Path

ROLES = ("customer", "approver")
MIN_SECRET_CHARS = 32
DEFAULT_SECRET_FILE = Path(__file__).resolve().parent.parent / ".secret" / "token.key"


class InvalidToken(Exception):
    pass


@dataclass(frozen=True)
class Identity:
    subject: str
    role: str


def _encode(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).rstrip(b"=").decode()


def _sign(body: str, secret: str) -> str:
    return _encode(hmac.new(secret.encode(), body.encode(), hashlib.sha256).digest())


def issue(subject: str, role: str, secret: str, ttl_hours: float) -> str:
    if role not in ROLES:
        raise ValueError(f"role must be one of {ROLES}")
    claims = {"sub": subject, "role": role, "exp": int(time.time() + ttl_hours * 3600)}
    body = _encode(json.dumps(claims).encode())
    return f"{body}.{_sign(body, secret)}"


def verify(token: str, secret: str) -> Identity:
    body, dot, signature = token.partition(".")
    # Check the signature before reading anything inside the token.
    if not dot or not hmac.compare_digest(_sign(body, secret).encode(), signature.encode()):
        raise InvalidToken("bad signature")
    try:
        claims = json.loads(base64.urlsafe_b64decode(body + "=" * (-len(body) % 4)))
        subject, role, expires = claims["sub"], claims["role"], claims["exp"]
    except (binascii.Error, ValueError, KeyError, TypeError) as err:
        raise InvalidToken("bad contents") from err
    if role not in ROLES or not subject:
        raise InvalidToken("bad contents")
    if expires <= time.time():
        raise InvalidToken("expired")
    return Identity(subject, role)


def load_secret() -> str:
    secret = os.environ.get("SUPPORT_AGENT_SECRET", "").strip()
    if not secret:
        path = Path(os.environ.get("SUPPORT_AGENT_SECRET_FILE") or DEFAULT_SECRET_FILE)
        path.parent.mkdir(parents=True, exist_ok=True)
        try:
            # O_EXCL: if two processes start together, only one creates it.
            with os.fdopen(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "w") as f:
                f.write(secrets.token_urlsafe(48))
        except FileExistsError:
            pass
        secret = path.read_text().strip()
    if len(secret) < MIN_SECRET_CHARS:
        raise ValueError(f"The token secret must be at least {MIN_SECRET_CHARS} characters")
    return secret


def main() -> None:
    from dotenv import load_dotenv

    from support_agent.policy import get_policy

    parser = argparse.ArgumentParser(description="Issue a demo token.")
    parser.add_argument("command", choices=["issue"])
    parser.add_argument("subject", help="a customer id (CUST-004) or an approver id (mgr-asha)")
    parser.add_argument("--approver", action="store_true")
    args = parser.parse_args()
    load_dotenv()
    print(issue(args.subject, "approver" if args.approver else "customer", load_secret(), get_policy().api.token_ttl_hours))


if __name__ == "__main__":
    main()
