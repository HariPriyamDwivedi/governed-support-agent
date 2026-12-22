import os

# LiteLLM downloads its model price list on import unless told to use the
# bundled copy. Tests must never touch the network.
os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")

import pytest


@pytest.fixture(autouse=True)
def _private_audit_log(monkeypatch, tmp_path):
    # Every test writes its audit trail to its own temp file, never .audit/.
    monkeypatch.setenv("SUPPORT_AGENT_AUDIT", str(tmp_path / "audit.jsonl"))
