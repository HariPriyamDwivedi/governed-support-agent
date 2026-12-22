import stat

import pytest

from support_agent.auth import Identity, InvalidToken, issue, load_secret, verify

SECRET = "s" * 40


def test_issue_and_verify_round_trip():
    assert verify(issue("CUST-004", "customer", SECRET, 1), SECRET) == Identity("CUST-004", "customer")


def test_roles_are_kept():
    assert verify(issue("mgr-asha", "approver", SECRET, 1), SECRET).role == "approver"
    with pytest.raises(ValueError):
        issue("x", "admin", SECRET, 1)


def test_wrong_secret_expired_and_tampered_tokens_fail():
    good = issue("CUST-001", "customer", SECRET, 1)
    other = issue("CUST-004", "customer", "t" * 40, 1)
    bad = [
        other,
        issue("CUST-001", "customer", SECRET, -1),
        other.split(".")[0] + "." + good.split(".")[1],  # someone else's body, my signature
        "", "x", "a.b", "a.b.c", good + "x", "é.é", good.split(".")[0] + ".",
    ]
    for token in bad:
        with pytest.raises(InvalidToken):
            verify(token, SECRET)


def test_secret_is_created_once_and_private(tmp_path, monkeypatch):
    monkeypatch.delenv("SUPPORT_AGENT_SECRET", raising=False)
    monkeypatch.setenv("SUPPORT_AGENT_SECRET_FILE", str(tmp_path / "s" / "token.key"))
    first = load_secret()
    assert len(first) >= 32 and load_secret() == first
    assert stat.S_IMODE((tmp_path / "s" / "token.key").stat().st_mode) == 0o600


def test_short_secret_is_refused(monkeypatch):
    monkeypatch.setenv("SUPPORT_AGENT_SECRET", "short")
    with pytest.raises(ValueError, match="32"):
        load_secret()
