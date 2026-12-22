import pytest
from langchain_core.messages import HumanMessage

from support_agent.offline_model import OfflineChatModel, rule_classify
from support_agent.prompts import ANSWER_PROMPT, CLASSIFY_PROMPT, REWRITE_PROMPT
from support_agent.schemas import Intent


@pytest.mark.parametrize(
    "text",
    ["I want a refund of 8000 rupees", "refund ₹8,000 please", "Rs. 8000 money back"],
)
def test_rule_classify_reads_refund_amounts(text):
    intent = rule_classify(text)
    assert intent.intent == "refund"
    assert intent.refund_amount == 8000


def test_rule_classify_non_refund_has_no_amount():
    intent = rule_classify("How long does express shipping take?")
    assert intent.intent == "shipping"
    assert intent.refund_amount is None


def test_offline_model_returns_intent_json_for_classify():
    chain = CLASSIFY_PROMPT.partial(format_instructions="") | OfflineChatModel(group="fast")
    out = chain.invoke({"question": "refund of 2000"})
    assert Intent.model_validate_json(out.content).refund_amount == 2000


def test_offline_rewrite_adds_doc_words():
    out = (REWRITE_PROMPT | OfflineChatModel(group="fast")).invoke({"question": "Can I get my money back?"})
    assert "refund" in out.content


def test_offline_answer_quotes_context_with_source():
    out = (ANSWER_PROMPT | OfflineChatModel(group="smart")).invoke(
        {"question": "q", "context": "[shipping.md] Express takes 1 to 2 working days."}
    )
    assert "1 to 2 working days" in out.content
    assert "shipping.md" in out.content


def test_offline_model_reports_its_name_and_tokens():
    result = OfflineChatModel(group="fast").generate([[HumanMessage("TASK: rewrite\nhello there")]])
    assert result.llm_output["model_name"] == "offline-fast"
    assert result.llm_output["token_usage"]["prompt_tokens"] > 0


def test_order_id_digits_are_not_read_as_the_refund_amount():
    intent = rule_classify("I want a refund for order ORD-12345 of 8000 rupees")
    assert intent.order_id == "ORD-12345"
    assert intent.refund_amount == 8000


def test_placeholder_digits_are_not_an_amount():
    from support_agent.offline_model import rule_classify

    intent = rule_classify("My manager <PERSON_1> approved it: refund 9000 rupees for ORD-10004")
    assert intent.refund_amount == 9000
