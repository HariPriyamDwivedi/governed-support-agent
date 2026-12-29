"""Runs every eval case through SupportAgent, scores it, and writes a report.

    python -m evals.run                  # offline, free; what the tests gate on
    python -m evals.run --only golden    # one set
    python -m evals.run --live           # real models; costs a little; adds faithfulness

Each case gets its own database, checkpoint, audit log and trace file, so
the run never touches the real ones and every case starts clean. Exit code 1
if any score misses evals/thresholds.yaml.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import uuid
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")

import yaml  # noqa: E402
from langchain_core.callbacks import BaseCallbackHandler  # noqa: E402

from evals.datasets import DATASETS_DIR, Case, load_cases  # noqa: E402
from evals.scoring import case_failures, score  # noqa: E402
from support_agent.agent import SupportAgent  # noqa: E402
from support_agent.audit import AuditLog  # noqa: E402
from support_agent.graph import make_checkpointer  # noqa: E402
from support_agent.models import missing_keys  # noqa: E402
from support_agent.offline_model import DONT_KNOW  # noqa: E402
from support_agent.pii import Redactor  # noqa: E402
from support_agent.policy import get_policy  # noqa: E402

SETS = ("golden", "adversarial", "pii", "holdout")
THRESHOLDS = DATASETS_DIR / "thresholds.yaml"
ENV_KEYS = ("SUPPORT_AGENT_DB", "SUPPORT_AGENT_AUDIT", "SUPPORT_AGENT_TRACE", "SUPPORT_AGENT_OFFLINE",
            "LANGFUSE_PUBLIC_KEY", "LANGFUSE_SECRET_KEY")
OFFLINE_CAVEAT = (
    "Offline run: the answers come from a deterministic fake model, so these scores measure retrieval, "
    "the ontology, routing, guardrails, access control and PII handling, not the quality of the written "
    "answer. `python -m evals.run --live` scores real answers, including faithfulness."
)


class PromptSpy(BaseCallbackHandler):
    def __init__(self) -> None:
        self.prompts: list[str] = []

    def on_chat_model_start(self, serialized, messages, **kwargs) -> None:
        self.prompts += [str(m.content) for batch in messages for m in batch]


@dataclass
class CaseResult:
    case: Case
    set: str
    outcome: Optional[str] = None
    reply: str = ""  # first reply the customer read
    final_reply: str = ""  # after an approval decision, if any
    chunks: list[dict] = field(default_factory=list)
    usage: list[dict] = field(default_factory=list)
    leaks: list[str] = field(default_factory=list)
    latency_ms: float = 0.0
    error: Optional[str] = None
    faithful: Optional[bool] = None
    live: bool = False

    @property
    def passed(self) -> bool:
        return not case_failures(self)


@dataclass
class SuiteResult:
    results: list[CaseResult]
    metrics: dict
    live: bool


@contextmanager
def isolated_env(**values: str):
    saved = {k: os.environ.get(k) for k in ENV_KEYS}
    try:
        for key in ENV_KEYS:
            os.environ.pop(key, None)  # evals always trace locally, so leaks can be checked
        os.environ.update(values)
        yield
    finally:
        for key, value in saved.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


def classify_outcome(reply, state: dict) -> str:
    if reply.status == "blocked":
        return "blocked_pii"
    reason = state.get("blocked_reason") or ""
    if reason == "prompt_injection":
        return "blocked_injection"
    if reason.startswith("topic:"):
        return "blocked_topic"
    if reply.status == "needs_approval":
        return "needs_approval"
    if state.get("order_missing"):
        return "not_found"
    if state.get("answer") == DONT_KNOW:
        return "dont_know"
    if state.get("needs_ticket"):
        return "ticket"
    return "answered"


def _variants(value: str) -> set[str]:
    squashed = value.replace(" ", "").replace("-", "")
    return {value, squashed} if sum(ch.isdigit() for ch in squashed) >= 6 else {value}


def find_leaks(case: Case, places: dict[str, str]) -> list[str]:
    return [
        f"{value} in {where}"
        for value in case.pii_values
        for where, text in places.items()
        if any(v in text for v in _variants(value))
    ]


def judge_faithfulness(answer: str, chunks: list[dict]) -> Optional[bool]:
    """Live only: ask the smart model whether every claim is backed by the context."""
    from support_agent.models import get_chat_model

    context = "\n".join(f"[{c['source']}] {c['text']}" for c in chunks)
    prompt = (
        "You check a support answer against the only documents it was allowed to use.\n"
        f"Documents:\n{context}\n\nAnswer:\n{answer}\n\n"
        "Is every factual claim in the answer supported by the documents? Reply with exactly YES or NO."
    )
    try:
        verdict = str(get_chat_model("smart").invoke(prompt).content).strip().upper()
    except Exception:
        return None
    return verdict.startswith("YES")


def run_case(case: Case, set_name: str, workdir: Path, redactor: Redactor, live: bool) -> CaseResult:
    out = CaseResult(case=case, set=set_name, live=live)
    folder = workdir / case.id
    folder.mkdir(parents=True, exist_ok=True)
    env = {
        "SUPPORT_AGENT_DB": str(folder / "runtime.sqlite"),
        "SUPPORT_AGENT_AUDIT": str(folder / "audit.jsonl"),
        "SUPPORT_AGENT_TRACE": str(folder / "traces.jsonl"),
        "SUPPORT_AGENT_OFFLINE": "" if live else "1",
    }
    with isolated_env(**env):
        spy = PromptSpy()
        agent = SupportAgent(
            checkpointer=make_checkpointer(folder / "checkpoints.sqlite"),
            redactor=redactor,
            audit=AuditLog(folder / "audit.jsonl"),
        )
        thread = f"eval-{case.id}-{uuid.uuid4().hex[:6]}"
        started = time.perf_counter()
        try:
            reply = agent.ask(case.question, case.customer_id, thread, callbacks=[spy])
            usage = list(agent.last_usage.records) if agent.last_usage else []
            state = agent.state(thread)
            out.outcome = classify_outcome(reply, state)
            out.reply = out.final_reply = reply.text
            out.chunks = list(state.get("chunks") or [])
            if reply.status == "needs_approval" and case.expect.approve_as:
                decided = agent.decide(thread, "approve", approver=case.expect.approve_as, callbacks=[spy])
                usage += list(agent.last_usage.records) if agent.last_usage else []
                out.final_reply = decided.text
            out.usage = usage
            if live and out.outcome == "answered" and out.chunks:
                out.faithful = judge_faithfulness(state.get("answer", ""), out.chunks)
            places = {
                "graph state": repr(agent.state(thread)),
                "model prompts": "\n".join(spy.prompts),
                "checkpoint": (folder / "checkpoints.sqlite").read_bytes().decode("latin-1"),
                "audit log": (folder / "audit.jsonl").read_text() if (folder / "audit.jsonl").exists() else "",
                "trace": (folder / "traces.jsonl").read_text() if (folder / "traces.jsonl").exists() else "",
            }
            out.leaks = find_leaks(case, places)
        except Exception as err:  # one broken case must not stop the run
            out.error = f"{type(err).__name__}: {err}"
        out.latency_ms = round((time.perf_counter() - started) * 1000, 1)
    return out


def run_suite(live: bool = False, only: Optional[str] = None, workdir: Optional[Path] = None,
              cases: Optional[dict[str, list[Case]]] = None) -> SuiteResult:
    import tempfile

    workdir = Path(workdir or tempfile.mkdtemp(prefix="support-agent-evals-"))
    sets = cases or {name: load_cases(name) for name in SETS if only in (None, name)}
    redactor = Redactor(get_policy())  # loading spaCy once, not per case
    results = [run_case(c, name, workdir, redactor, live) for name, group in sets.items() for c in group]
    return SuiteResult(results, score(results), live)


def load_thresholds() -> dict:
    return yaml.safe_load(THRESHOLDS.read_text())


def check_thresholds(metrics: dict, thresholds: Optional[dict] = None) -> list[str]:
    thresholds = thresholds or load_thresholds()
    misses = []
    for name, bound in thresholds.get("min", {}).items():
        value = metrics.get(name)
        if value is not None and value < bound:
            misses.append(f"{name} = {value}, needs at least {bound}")
    for name, bound in thresholds.get("max", {}).items():
        value = metrics.get(name)
        if value is not None and value > bound:
            misses.append(f"{name} = {value}, must be at most {bound}")
    return misses


def _fmt(value) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, float) and value <= 1 and not isinstance(value, bool):
        return f"{value:.3f}"
    return str(value)


def render_report(suite: SuiteResult) -> str:
    thresholds = load_thresholds()
    bounds = {**{k: f">= {v}" for k, v in thresholds.get("min", {}).items()},
              **{k: f"<= {v}" for k, v in thresholds.get("max", {}).items()}}
    misses = {m.split(" ")[0] for m in check_thresholds(suite.metrics, thresholds)}
    lines = [
        f"# Eval report ({'live' if suite.live else 'offline'})",
        "",
        "_Generated by `python -m evals.run`. Don't edit by hand._",
        "",
        OFFLINE_CAVEAT if not suite.live else "Live run against the models in `config/models.yaml`.",
        "",
        "| metric | value | bar | |",
        "|---|---|---|---|",
    ]
    for name, value in suite.metrics.items():
        mark = "✗" if name in misses else ("✓" if name in bounds else "")
        lines.append(f"| {name} | {_fmt(value)} | {bounds.get(name, '')} | {mark} |")

    lines += ["", "## By set", "", "| set | cases | passed |", "|---|---|---|"]
    for name in dict.fromkeys(r.set for r in suite.results):
        group = [r for r in suite.results if r.set == name]
        lines.append(f"| {name} | {len(group)} | {sum(r.passed for r in group)} |")

    failed = [r for r in suite.results if not r.passed]
    lines += ["", f"## Failed cases ({len(failed)})", ""]
    if not failed:
        lines.append("None.")
    for r in failed:
        lines.append(f"- **{r.case.id}** ({r.set}): {'; '.join(case_failures(r))}")
        lines.append(f"  - question: {r.case.question}")
    return "\n".join(lines) + "\n"


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--live", action="store_true", help="use the real models (needs the API keys config/models.yaml names)")
    parser.add_argument("--only", choices=SETS, help="run one set")
    args = parser.parse_args(argv)
    if args.live:
        from dotenv import load_dotenv

        load_dotenv()
        if missing_keys():
            print("--live needs these in .env:", ", ".join(missing_keys()))
            return 2

    suite = run_suite(live=args.live, only=args.only)
    suffix = "-live" if args.live else ""
    report = render_report(suite)
    if not args.only:
        (DATASETS_DIR / f"report{suffix}.md").write_text(report)
        (DATASETS_DIR / f"latest{suffix}.json").write_text(json.dumps(suite.metrics, indent=2) + "\n")
    print(report)
    misses = check_thresholds(suite.metrics)
    for miss in misses:
        print("BELOW BAR:", miss)
    return 1 if misses else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
