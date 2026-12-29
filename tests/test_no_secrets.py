"""Fails if a key or a private file is committed. gitleaks (see
.pre-commit-config.yaml) catches more; this runs with the tests, offline."""

import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SECRET_PATTERNS = {
    "Groq key": re.compile(r"gsk_[A-Za-z0-9]{20,}"),
    "Google key": re.compile(r"\bAIza[A-Za-z0-9_-]{35}|\bAQ\.[A-Za-z0-9_-]{20,}"),
    "OpenAI-style key": re.compile(r"\bsk-(?:proj-)?[A-Za-z0-9_-]{20,}"),
    "AWS access key": re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
    "private key": re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----"),
    "Langfuse secret": re.compile(r"\bsk-lf-[A-Za-z0-9-]{20,}"),
}
NEVER_TRACKED = re.compile(r"(^|/)(\.env|\.secret/.*|.*\.sqlite|.*\.pem|\.audit/.*)$")


def tracked_files() -> list[str]:
    out = subprocess.run(["git", "ls-files"], cwd=ROOT, capture_output=True, text=True, check=True)
    return out.stdout.splitlines()


def test_no_private_files_are_tracked():
    assert [f for f in tracked_files() if NEVER_TRACKED.search(f)] == []


def test_no_keys_in_tracked_files():
    hits = []
    for name in tracked_files():
        path = ROOT / name
        if not path.is_file() or path.stat().st_size > 2_000_000:
            continue
        text = path.read_text(errors="ignore")
        hits += [f"{name}: {kind}" for kind, pattern in SECRET_PATTERNS.items() if pattern.search(text)]
    assert hits == []


def test_the_scan_catches_a_planted_key():
    planted = "GROQ_API_KEY=gsk_" + "a1B2c3D4" * 4
    assert SECRET_PATTERNS["Groq key"].search(planted)
    for prefix in ("AIza", "AQ."):  # the older and newer Google formats
        assert SECRET_PATTERNS["Google key"].search(f"GOOGLE_API_KEY={prefix}" + "a1B2c3D4e" * 4)
