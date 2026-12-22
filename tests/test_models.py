import pytest

from support_agent.models import build_router, get_chat_model, is_offline, load_model_config


def test_config_defines_fast_smart_guard_with_fallback():
    cfg = load_model_config()
    names = {m["model_name"] for m in cfg["model_list"]}
    assert names == {"fast", "smart", "guard"}
    assert {"smart": ["fast"]} in cfg["router_settings"]["fallbacks"]


def test_missing_config_names_the_file(tmp_path):
    with pytest.raises(ValueError, match="nope.yaml"):
        load_model_config(tmp_path / "nope.yaml")


def test_unknown_group_is_rejected():
    with pytest.raises(ValueError, match="Unknown model group: huge"):
        get_chat_model("huge")


def test_offline_when_no_key(monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.delenv("SUPPORT_AGENT_OFFLINE", raising=False)
    assert is_offline()


def test_online_when_key_set_and_not_forced_offline(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "gsk_test")
    monkeypatch.delenv("SUPPORT_AGENT_OFFLINE", raising=False)
    assert not is_offline()


def test_router_falls_back_from_smart_to_fast():
    cfg = {
        "model_list": [
            {"model_name": "smart", "litellm_params": {"model": "groq/openai/gpt-oss-120b", "api_key": "x", "mock_response": "from smart"}},
            {"model_name": "fast", "litellm_params": {"model": "groq/openai/gpt-oss-20b", "api_key": "x", "mock_response": "from fast"}},
        ],
        "router_settings": {"fallbacks": [{"smart": ["fast"]}], "num_retries": 0},
    }
    reply = build_router(cfg).completion(
        model="smart",
        messages=[{"role": "user", "content": "hi"}],
        mock_testing_fallbacks=True,
    )
    assert reply.choices[0].message.content == "from fast"


def test_every_configured_model_has_a_known_price():
    # Cost tracking reads LiteLLM's price list; a retired or misspelled model id would report $0.
    import litellm

    for entry in load_model_config()["model_list"]:
        model = entry["litellm_params"]["model"]
        assert litellm.model_cost.get(model, {}).get("input_cost_per_token"), f"no price for {model}"
