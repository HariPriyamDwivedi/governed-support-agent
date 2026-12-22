"""Traces of every run: which nodes ran, which models and tools they called,
how long each took, tokens, cost and errors.

With LANGFUSE_PUBLIC_KEY and LANGFUSE_SECRET_KEY set, traces go to Langfuse
(Cloud or self-hosted, LANGFUSE_HOST). Otherwise LocalTracer writes the same
spans as JSONL to $SUPPORT_AGENT_TRACE (default .traces/traces.jsonl), so
tracing works for anyone who clones the repo.

Traces only ever see redacted text: SupportAgent removes personal data
before the graph runs. Inputs and outputs are also cut to a short preview.
"""

from __future__ import annotations

import json
import os
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional
from uuid import UUID

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.outputs import LLMResult

from support_agent.usage import group_from_tags, llm_result_info

PREVIEW_CHARS = 300
DEFAULT_PATH = Path(__file__).resolve().parent.parent / ".traces" / "traces.jsonl"
INTERRUPTS = ("GraphInterrupt", "NodeInterrupt")


def _preview(value: Any) -> str:
    text = value if isinstance(value, str) else repr(value)
    return text if len(text) <= PREVIEW_CHARS else text[:PREVIEW_CHARS] + "…"


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


class LocalTracer(BaseCallbackHandler):
    """Writes one JSON line per finished span. Kinds: graph (the whole run),
    node (a LangGraph node), llm, tool. LangChain's inner plumbing (prompt
    templates, parsers, channel writes) is skipped; its children are attached
    to the nearest span that is kept."""

    def __init__(self, path: Path | str, trace_id: str) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.trace_id = trace_id
        self._lock = threading.Lock()
        self._open: dict[UUID, dict] = {}
        self._parent: dict[UUID, Optional[UUID]] = {}
        self._kept: set[UUID] = set()

    # ── bookkeeping ──────────────────────────────────────────────────────
    def _kept_ancestor(self, run_id: Optional[UUID]) -> Optional[str]:
        while run_id is not None and run_id not in self._kept:
            run_id = self._parent.get(run_id)
        return run_id.hex if run_id else None

    def _start(self, run_id: UUID, parent_run_id: Optional[UUID], kind: Optional[str], name: str, **fields: Any) -> None:
        self._parent[run_id] = parent_run_id
        if kind is None:
            return  # plumbing: remembered for parent links only
        self._kept.add(run_id)
        self._open[run_id] = {
            "trace_id": self.trace_id,
            "span_id": run_id.hex,
            "parent_id": self._kept_ancestor(parent_run_id),
            "kind": kind,
            "name": name,
            "start": _now(),
            "_t0": time.perf_counter(),
            **fields,
        }

    def _end(self, run_id: UUID, status: str, **fields: Any) -> None:
        span = self._open.pop(run_id, None)
        if span is None:
            return
        t0 = span.pop("_t0")
        span.update(end=_now(), latency_ms=round((time.perf_counter() - t0) * 1000, 1), status=status, **fields)
        with self._lock, self.path.open("a") as f:
            f.write(json.dumps(span, ensure_ascii=False, default=str) + "\n")

    def _error(self, run_id: UUID, error: BaseException) -> None:
        if type(error).__name__ in INTERRUPTS:
            self._end(run_id, "interrupted")
        else:
            self._end(run_id, "error", error=_preview(f"{type(error).__name__}: {error}"))

    # ── chains: the graph and its nodes ──────────────────────────────────
    def on_chain_start(self, serialized: Any, inputs: Any, *, run_id: UUID, parent_run_id: Optional[UUID] = None,
                       metadata: Optional[dict] = None, name: Optional[str] = None, **kwargs: Any) -> None:
        name = name or (serialized or {}).get("name") or "chain"
        node = (metadata or {}).get("langgraph_node")
        if parent_run_id is None:
            kind = "graph"
        elif node and name == node:
            kind = "node"
        else:
            kind = None
        self._start(run_id, parent_run_id, kind, name, input=_preview(inputs))

    def on_chain_end(self, outputs: Any, *, run_id: UUID, **kwargs: Any) -> None:
        self._end(run_id, "ok", output=_preview(outputs))

    def on_chain_error(self, error: BaseException, *, run_id: UUID, **kwargs: Any) -> None:
        self._error(run_id, error)

    # ── models ───────────────────────────────────────────────────────────
    def on_chat_model_start(self, serialized: Any, messages: Any, *, run_id: UUID, parent_run_id: Optional[UUID] = None,
                            tags: Optional[list[str]] = None, **kwargs: Any) -> None:
        group = group_from_tags(tags)
        text = "\n".join(str(m.content) for batch in messages for m in batch)
        self._start(run_id, parent_run_id, "llm", f"model:{group}", group=group, input=_preview(text))

    def on_llm_end(self, response: LLMResult, *, run_id: UUID, **kwargs: Any) -> None:
        info = llm_result_info(response)
        text = response.generations[0][0].text if response.generations and response.generations[0] else ""
        self._end(
            run_id, "ok", output=_preview(text), model=info["model"],
            tokens=info["prompt_tokens"] + info["completion_tokens"], cost_usd=info["cost_usd"],
        )

    def on_llm_error(self, error: BaseException, *, run_id: UUID, **kwargs: Any) -> None:
        self._error(run_id, error)

    # ── tools ────────────────────────────────────────────────────────────
    def on_tool_start(self, serialized: Any, input_str: str, *, run_id: UUID, parent_run_id: Optional[UUID] = None,
                      **kwargs: Any) -> None:
        name = (serialized or {}).get("name") or kwargs.get("name") or "tool"
        self._start(run_id, parent_run_id, "tool", name, input=_preview(input_str))

    def on_tool_end(self, output: Any, *, run_id: UUID, **kwargs: Any) -> None:
        self._end(run_id, "ok", output=_preview(output))

    def on_tool_error(self, error: BaseException, *, run_id: UUID, **kwargs: Any) -> None:
        self._error(run_id, error)


def _langfuse_handler_class():
    from langfuse.langchain import CallbackHandler

    return CallbackHandler


def langfuse_enabled() -> bool:
    return bool(os.environ.get("LANGFUSE_PUBLIC_KEY") and os.environ.get("LANGFUSE_SECRET_KEY"))


def make_tracer(trace_id: str) -> BaseCallbackHandler:
    """Langfuse when both keys are set, else a local JSONL tracer."""
    if langfuse_enabled():
        return _langfuse_handler_class()(
            public_key=os.environ["LANGFUSE_PUBLIC_KEY"], trace_context={"trace_id": trace_id}
        )
    return LocalTracer(os.environ.get("SUPPORT_AGENT_TRACE", str(DEFAULT_PATH)), trace_id)


def flush() -> None:
    """Send any buffered Langfuse spans before the process exits."""
    if langfuse_enabled():
        from langfuse import get_client

        get_client().flush()
