"""Try the agent from the terminal.

    python run.py "How long does delivery take?"
    python run.py --customer CUST-004 "I want a refund of 8000 rupees for ORD-10004"   # pauses for approval
"""

from __future__ import annotations

import sys
import uuid

from langgraph.types import Command

from dotenv import load_dotenv

from support_agent.graph import ROOT, build_graph, make_checkpointer
from support_agent.models import is_offline
from support_agent.usage import UsageLog


def main() -> None:
    load_dotenv()
    args = sys.argv[1:]
    customer = "CUST-001"
    if len(args) >= 2 and args[0] == "--customer":
        customer, args = args[1], args[2:]
    question = " ".join(args) or "How long does delivery take?"
    graph = build_graph(make_checkpointer(ROOT / "data" / "checkpoints.sqlite"))
    usage = UsageLog()
    config = {"configurable": {"thread_id": str(uuid.uuid4())}, "callbacks": [usage]}
    print("Mode:", "offline fake model" if is_offline() else "live (Groq via LiteLLM)")

    print("Customer:", customer)
    result = graph.invoke({"question": question, "customer_id": customer}, config)

    # If the graph hit interrupt(), it stops and reports what it is waiting for.
    while "__interrupt__" in result:
        request = result["__interrupt__"][0].value
        print("\n-- Needs approval --")
        print("Reason:  ", request["reason"])
        print("Proposed:", request["proposed_answer"])
        approver = input("approver id (e.g. mgr-asha): ").strip()
        decision = input("approve / reject? ").strip() or "reject"
        result = graph.invoke(Command(resume={"decision": decision, "approver": approver}), config)

    print("\nQuery used:", result["query"])
    print("Rewrites:  ", result["rewrites"])
    print("Answer:    ", result["final"])

    print("\nModel calls:")
    for r in usage.records:
        print(f"  {r['group']:<5} {r['model']:<32} {r['prompt_tokens']:>5}+{r['completion_tokens']:<5} tokens "
              f"{r['latency_ms']:>7.1f} ms  ${r['cost_usd']:.6f}")
    total = usage.summary().get("total")
    if total:
        print(f"  total {total['calls']} calls, {total['tokens']} tokens, ${total['cost_usd']:.6f}")


if __name__ == "__main__":
    main()
