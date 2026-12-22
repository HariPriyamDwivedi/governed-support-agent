"""Try the agent from the terminal.

    python run.py "How long does delivery take?"
    python run.py "I want a refund of 8000 rupees"   # pauses for approval
"""

from __future__ import annotations

import sys
import uuid

from langgraph.types import Command

from support_agent.graph import build_graph


def main() -> None:
    question = " ".join(sys.argv[1:]) or "How long does delivery take?"
    graph = build_graph()
    config = {"configurable": {"thread_id": str(uuid.uuid4())}}

    result = graph.invoke({"question": question}, config)

    # If the graph hit interrupt(), it stops and reports what it is waiting for.
    while "__interrupt__" in result:
        request = result["__interrupt__"][0].value
        print("\n-- Needs approval --")
        print("Reason:  ", request["reason"])
        print("Proposed:", request["proposed_answer"])
        decision = input("approve / reject? ").strip() or "reject"
        result = graph.invoke(Command(resume=decision), config)

    print("\nQuery used:", result["query"])
    print("Rewrites:  ", result["rewrites"])
    print("Answer:    ", result["final"])


if __name__ == "__main__":
    main()
