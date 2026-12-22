import pytest
import yaml

from support_agent.models import build_router
from support_agent.policy import POLICY_PATH, load_policy


def test_policy_loads_with_the_rules():
    policy = load_policy()
    assert policy.refund_approval_limit == 5000
    assert policy.is_approver("mgr-asha")
    assert not policy.is_approver("random-person")
    assert policy.pii["CREDIT_CARD"] == "block"
    assert policy.max_cost_usd_per_request > 0


def test_policy_rejects_unknown_keys(tmp_path):
    raw = yaml.safe_load(POLICY_PATH.read_text())
    raw["refund_aproval_limit"] = 1  # typo
    bad = tmp_path / "policy.yaml"
    bad.write_text(yaml.safe_dump(raw))
    with pytest.raises(ValueError, match="refund_aproval_limit"):
        load_policy(bad)


def test_router_rejects_model_outside_allow_list():
    cfg = {"model_list": [{"model_name": "fast", "litellm_params": {"model": "openai/gpt-4o", "api_key": "x"}}]}
    with pytest.raises(ValueError, match="openai/gpt-4o"):
        build_router(cfg)
