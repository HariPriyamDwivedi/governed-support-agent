"""Live answers are free text, so the scorer must accept the same number written another way."""

import pytest

from evals.datasets import Case
from evals.run import CaseResult
from evals.scoring import answer_hit, reply_hit


def result(expected: str, reply: str) -> CaseResult:
    case = Case.model_validate({
        "id": "c", "question": "q",
        "expect": {"outcome": "answered", "answer_contains": [expected], "reply_contains": [expected]},
    })
    return CaseResult(case=case, set="custom", reply=reply, final_reply=reply, live=True)


@pytest.mark.parametrize("expected, reply", [
    ("25000 rupees", "Spend 25,000 rupees in a year."),
    ("100000 rupees", "Spend 1,00,000 rupees in a year."),
    ("1000000 rupees", "Spend 1,000,000 rupees in a year."),
    ("25,000 rupees", "Spend 25000 rupees in a year."),
])
def test_commas_inside_a_number_do_not_matter(expected, reply):
    assert answer_hit(result(expected, reply))
    assert reply_hit(result(expected, reply))


@pytest.mark.parametrize("reply", ["Spend 2,500 rupees.", "Pick tier 25, 000 rupees.", "Choose 2,5000 rupees."])
def test_a_different_number_still_fails(reply):
    assert not answer_hit(result("25000 rupees", reply))
