"""Try the agent from the terminal.

    python run.py "How long does delivery take?"
    python run.py --customer CUST-003 "Can I return the vegetables from ORD-10003?"
    python run.py --customer CUST-004 "I want a refund of 8000 rupees for ORD-10004"   # pauses for approval

Personal data in the question is replaced with placeholders before the agent
sees it; the reply puts your own values back.
"""

from __future__ import annotations

import os
import sys
import uuid

from dotenv import load_dotenv

from support_agent.agent import SupportAgent
from support_agent.graph import ROOT, make_checkpointer
from support_agent.models import is_offline
from support_agent.tracing import flush, langfuse_enabled


def main() -> None:
    load_dotenv()
    args = sys.argv[1:]
    customer = "CUST-001"
    if len(args) >= 2 and args[0] == "--customer":
        customer, args = args[1], args[2:]
    question = " ".join(args) or "How long does delivery take?"
    thread = str(uuid.uuid4())

    agent = SupportAgent(checkpointer=make_checkpointer(ROOT / "data" / "checkpoints.sqlite"))
    print("Mode:    ", "offline fake model" if is_offline() else "live (OpenAI and Gemini via LiteLLM)")
    print("Customer:", customer)

    reply = agent.ask(question, customer, thread)
    while reply.status == "needs_approval":
        state = agent.state(thread)
        print("\n-- Needs approval --")
        print("Refund:  ", state.get("refund_amount"), "rupees for", state.get("order_id"))
        approver = input("approver id (e.g. mgr-asha): ").strip()
        decision = input("approve / reject? ").strip() or "reject"
        reply = agent.decide(thread, decision, approver)

    print("\nAgent saw:", agent.state(thread).get("question", "(nothing: blocked before the agent)"))
    print("Reply:    ", reply.text)

    print("\nTrace:    ", agent.last_trace_id, "(Langfuse)" if langfuse_enabled() else f"({os.environ.get('SUPPORT_AGENT_TRACE', '.traces/traces.jsonl')})")
    flush()

    usage = agent.last_usage
    if usage and usage.records:
        print("\nModel calls:")
        for r in usage.records:
            print(f"  {r['group']:<5} {r['model']:<32} {r['prompt_tokens']:>5}+{r['completion_tokens']:<5} tokens "
                  f"{r['latency_ms']:>7.1f} ms  ${r['cost_usd']:.6f}")
        total = usage.summary()["total"]
        print(f"  total {total['calls']} calls, {total['tokens']} tokens, ${total['cost_usd']:.6f}")


if __name__ == "__main__":
    main()
