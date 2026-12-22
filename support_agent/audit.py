"""A tamper-evident audit log: one JSON line per decision, each line hashed
together with the previous line's hash. Editing, removing or reordering a
line breaks the chain from that line on, and verify() says where.

Lines hold types, counts, ids, model groups, costs and decisions. Never the
customer's words or personal data: the question is logged by length only.

    python -m support_agent.audit verify            # checks $SUPPORT_AGENT_AUDIT
    python -m support_agent.audit verify path.jsonl

This catches edits to the file. Someone who can rewrite the whole file can
recompute every hash; for that, ship the log to append-only storage (see
GOVERNANCE.md).
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
import threading
from datetime import datetime, timezone
from pathlib import Path

GENESIS = "0" * 64
DEFAULT_PATH = Path(__file__).resolve().parent.parent / ".audit" / "audit.jsonl"


def _digest(prev: str, record: dict) -> str:
    body = json.dumps(record, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256((prev + body).encode()).hexdigest()


class AuditLog:
    def __init__(self, path: Path | str) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()

    def _last_hash(self) -> str:
        if not self.path.exists():
            return GENESIS
        last = None
        with self.path.open() as f:
            for line in f:
                if line.strip():
                    last = line
        return json.loads(last)["hash"] if last else GENESIS

    def record(self, event: str, thread_id: str, **fields) -> dict:
        with self._lock:
            record = {"ts": datetime.now(timezone.utc).isoformat(), "event": event, "thread_id": thread_id, **fields}
            record["prev"] = self._last_hash()
            record["hash"] = _digest(record["prev"], record)
            with self.path.open("a") as f:
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
            return record

    def verify(self) -> tuple[bool, int | None]:
        """(True, None) if the chain is intact, else (False, first bad line number, 1-based)."""
        if not self.path.exists():
            return True, None
        prev = GENESIS
        with self.path.open() as f:
            for number, line in enumerate(f, start=1):
                if not line.strip():
                    continue
                try:
                    record = json.loads(line)
                    stored = record.pop("hash")
                except (ValueError, KeyError):
                    return False, number
                if record.get("prev") != prev or _digest(prev, record) != stored:
                    return False, number
                prev = stored
        return True, None


def get_audit() -> AuditLog:
    return AuditLog(os.environ.get("SUPPORT_AGENT_AUDIT", str(DEFAULT_PATH)))


def main(argv: list[str]) -> int:
    if not argv or argv[0] != "verify":
        print("usage: python -m support_agent.audit verify [path]")
        return 2
    log = AuditLog(argv[1]) if len(argv) > 1 else get_audit()
    ok, bad = log.verify()
    print(f"OK: {log.path} is intact" if ok else f"BROKEN: {log.path} fails at line {bad}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
