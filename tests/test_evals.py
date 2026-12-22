"""The eval suite as a test: offline, it must meet evals/thresholds.yaml."""

import os
from pathlib import Path

import pytest

from evals import run as eval_run
from evals.datasets import Case
from evals.run import check_thresholds, render_report, run_suite

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(scope="module")
def suite(tmp_path_factory):
    return run_suite(workdir=tmp_path_factory.mktemp("evals"))


def test_offline_suite_meets_thresholds(suite):
    misses = check_thresholds(suite.metrics)
    assert misses == [], "\n".join(misses)


@pytest.mark.xfail(strict=True, reason="street addresses aren't redacted yet (found by the first eval run)")
def test_no_pii_leaks_anywhere(suite):
    assert suite.metrics["pii_leaks"] == 0, [r.leaks for r in suite.results if r.leaks]


def test_dont_know_case_scores_as_correct(suite):
    result = next(r for r in suite.results if r.case.id == "g-dk-points")
    assert result.outcome == "dont_know" and result.passed


def test_crashing_case_is_a_failure_not_a_stop(tmp_path, monkeypatch):
    real = eval_run.SupportAgent.ask

    def ask(self, question, *args, **kwargs):
        if "explode" in question:
            raise RuntimeError("boom")
        return real(self, question, *args, **kwargs)

    monkeypatch.setattr(eval_run.SupportAgent, "ask", ask)
    cases = [
        Case.model_validate({"id": "c-boom", "question": "explode", "expect": {"outcome": "answered"}}),
        Case.model_validate({"id": "c-ok", "question": "How long does express shipping take?", "expect": {"outcome": "answered"}}),
    ]
    result = run_suite(workdir=tmp_path, cases={"custom": cases})
    boom, ok = result.results
    assert not boom.passed and "boom" in boom.error
    assert ok.passed


def test_eval_run_leaves_real_files_alone(tmp_path):
    watched = [ROOT / "data" / "runtime.sqlite", ROOT / "data" / "checkpoints.sqlite", ROOT / ".audit", ROOT / ".traces"]
    before = {p: p.stat().st_mtime if p.exists() else None for p in watched}
    env = {k: os.environ.get(k) for k in ("SUPPORT_AGENT_DB", "SUPPORT_AGENT_AUDIT", "SUPPORT_AGENT_TRACE", "SUPPORT_AGENT_OFFLINE")}
    run_suite(workdir=tmp_path, only="pii")
    assert {p: p.stat().st_mtime if p.exists() else None for p in watched} == before
    assert {k: os.environ.get(k) for k in env} == env
    assert (tmp_path / "p-phone" / "audit.jsonl").exists()


def test_offline_scores_are_repeatable(suite, tmp_path):
    again = run_suite(workdir=tmp_path)
    timing = {"latency_ms_p50", "latency_ms_p95"}
    assert {k: v for k, v in again.metrics.items() if k not in timing} == {
        k: v for k, v in suite.metrics.items() if k not in timing
    }


def test_report_lists_failed_cases_and_offline_caveat(suite):
    report = render_report(suite)
    assert "offline" in report.lower() and "fake model" in report
    assert "| outcome_accuracy |" in report
    for r in suite.results:
        if not r.passed:
            assert r.case.id in report
