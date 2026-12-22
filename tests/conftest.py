import os

# LiteLLM downloads its model price list on import unless told to use the
# bundled copy. Tests must never touch the network.
os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")

import pytest


@pytest.fixture(autouse=True)
def _private_logs_and_traces(monkeypatch, tmp_path):
    # Every test writes its audit trail to its own temp file, never .audit/.
    monkeypatch.setenv("SUPPORT_AGENT_AUDIT", str(tmp_path / "audit.jsonl"))
    monkeypatch.setenv("SUPPORT_AGENT_TRACE", str(tmp_path / "traces.jsonl"))
    # A developer's Langfuse keys must never make tests send traces.
    monkeypatch.delenv("LANGFUSE_PUBLIC_KEY", raising=False)
    monkeypatch.delenv("LANGFUSE_SECRET_KEY", raising=False)
