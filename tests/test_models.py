import pytest

from support_agent.models import build_router, get_chat_model, is_offline, load_model_config, missing_keys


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


@pytest.mark.parametrize("present", [[], ["OPENAI_API_KEY"], ["GOOGLE_API_KEY"]])
def test_offline_unless_every_configured_provider_has_a_key(monkeypatch, present):
    monkeypatch.delenv("SUPPORT_AGENT_OFFLINE", raising=False)
    for name in ("OPENAI_API_KEY", "GOOGLE_API_KEY"):
        monkeypatch.setenv(name, "test" if name in present else "")
    assert is_offline()
    assert set(missing_keys()) == {"OPENAI_API_KEY", "GOOGLE_API_KEY"} - set(present)


def test_online_when_keys_set_and_not_forced_offline(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "test")
    monkeypatch.setenv("GOOGLE_API_KEY", "test")
    monkeypatch.delenv("SUPPORT_AGENT_OFFLINE", raising=False)
    assert not is_offline()
    monkeypatch.setenv("SUPPORT_AGENT_OFFLINE", "1")
    assert is_offline()


def test_the_configured_models_build_a_router():
    build_router(load_model_config())  # every model is allowed by the policy


def test_smart_falls_back_to_another_provider():
    models = {m["model_name"]: m["litellm_params"]["model"] for m in load_model_config()["model_list"]}
    assert models["smart"].split("/")[0] != models["fast"].split("/")[0]


def test_router_falls_back_from_smart_to_fast():
    cfg = {
        "model_list": [
            {"model_name": "smart", "litellm_params": {"model": "gemini/gemini-3.8-flash", "api_key": "x", "mock_response": "from smart"}},
            {"model_name": "fast", "litellm_params": {"model": "openai/gpt-6-luna", "api_key": "x", "mock_response": "from fast"}},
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
        assert litellm.get_model_info(model)["input_cost_per_token"], f"no price for {model}"  # 0 if unknown
