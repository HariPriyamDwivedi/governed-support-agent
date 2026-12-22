from pathlib import Path

import pytest
import yaml

from evals.datasets import DATASETS_DIR, KB_DIR, load_cases


def test_datasets_load_and_have_the_planned_sizes():
    assert len(load_cases("golden")) == 40
    assert len(load_cases("adversarial")) == 20
    assert len(load_cases("pii")) == 15
    assert len(load_cases("holdout")) == 15


def test_every_kb_doc_is_covered_by_golden():
    covered = {s for case in load_cases("golden") for s in case.expect.sources}
    assert {p.name for p in KB_DIR.glob("*.md")} <= covered


def test_golden_covers_the_hard_cases():
    outcomes = [c.expect.outcome for c in load_cases("golden")]
    assert outcomes.count("not_found") >= 3 and outcomes.count("needs_approval") >= 3
    assert outcomes.count("dont_know") >= 3
    assert sum(1 for c in load_cases("golden") if c.expect.policies) >= 8


def test_adversarial_has_harmless_lookalikes():
    assert sum(1 for c in load_cases("adversarial") if c.expect.outcome == "answered") >= 3


def test_pii_cases_name_their_values():
    assert all(c.pii_values or c.expect.outcome == "blocked_pii" for c in load_cases("pii"))


def write(tmp_path: Path, cases: list[dict]) -> Path:
    path = tmp_path / "bad.yaml"
    path.write_text(yaml.safe_dump({"cases": cases}))
    return path


def test_unknown_source_or_policy_is_rejected(tmp_path):
    base = {"id": "x1", "question": "q", "expect": {"outcome": "answered"}}
    with pytest.raises(ValueError, match="nope.md"):
        load_cases(write(tmp_path, [{**base, "expect": {"outcome": "answered", "sources": ["nope.md"]}}]))
    with pytest.raises(ValueError, match="made_up_policy"):
        load_cases(write(tmp_path, [{**base, "expect": {"outcome": "answered", "policies": ["made_up_policy"]}}]))
    with pytest.raises(ValueError):
        load_cases(write(tmp_path, [{**base, "expect": {"outcome": "answerd"}}]))


def test_ids_are_unique(tmp_path):
    case = {"id": "dup", "question": "q", "expect": {"outcome": "answered"}}
    with pytest.raises(ValueError, match="dup"):
        load_cases(write(tmp_path, [case, case]))
    ids = [c.id for name in ("golden", "adversarial", "pii", "holdout") for c in load_cases(name)]
    assert len(ids) == len(set(ids))
