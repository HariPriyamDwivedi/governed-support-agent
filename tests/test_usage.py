from langchain_core.messages import HumanMessage

from support_agent.offline_model import OfflineChatModel
from support_agent.usage import UsageLog


def test_usage_log_records_one_call():
    log = UsageLog()
    model = OfflineChatModel(group="fast", tags=["group:fast"])
    model.invoke([HumanMessage("TASK: rewrite\nwhere is my order")], config={"callbacks": [log]})
    (record,) = log.records
    assert record["group"] == "fast"
    assert record["model"] == "offline-fast"
    assert record["prompt_tokens"] > 0
    assert record["latency_ms"] >= 0
    assert record["cost_usd"] == 0.0


def test_summary_totals_per_group():
    log = UsageLog()
    for group in ("fast", "fast", "smart"):
        model = OfflineChatModel(group=group, tags=[f"group:{group}"])
        model.invoke([HumanMessage("TASK: rewrite\nhi")], config={"callbacks": [log]})
    summary = log.summary()
    assert summary["fast"]["calls"] == 2
    assert summary["smart"]["calls"] == 1
    assert summary["total"]["calls"] == 3


def test_usage_log_reads_the_live_router_path():
    # The real ChatLiteLLMRouter, with LiteLLM's built-in mock reply instead of the network.
    from langchain_litellm import ChatLiteLLMRouter

    from support_agent.models import build_router

    router = build_router({
        "model_list": [{"model_name": "fast", "litellm_params": {"model": "groq/llama-3.1-8b-instant", "api_key": "x", "mock_response": "ok"}}],
        "router_settings": {"num_retries": 0},
    })
    log = UsageLog()
    ChatLiteLLMRouter(router=router, model_name="fast", tags=["group:fast"]).invoke("hi", config={"callbacks": [log]})
    (record,) = log.records
    assert record["group"] == "fast"
    assert "llama-3.1-8b-instant" in record["model"]
    assert record["prompt_tokens"] > 0
