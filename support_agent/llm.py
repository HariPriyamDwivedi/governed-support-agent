"""Answer generation.

If OPENAI_API_KEY is set and langchain-openai is installed, a real model writes
the answer from the retrieved chunks. Otherwise an offline fallback stitches the
best chunks together, so the graph can be run and tested without any key.
"""

from __future__ import annotations

import os

from support_agent.retriever import Chunk

SYSTEM_PROMPT = (
    "You are a support assistant. Answer only from the context. "
    "If the context does not contain the answer, say you don't know."
)


def _context(chunks: list[Chunk]) -> str:
    return "\n".join(f"[{c.source}] {c.text}" for c in chunks)


def generate_answer(question: str, chunks: list[Chunk]) -> str:
    if not chunks:
        return "I don't know based on the documents I have."

    if os.getenv("OPENAI_API_KEY"):
        try:
            from langchain_openai import ChatOpenAI

            model = ChatOpenAI(model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"), temperature=0)
            reply = model.invoke(
                [
                    ("system", SYSTEM_PROMPT),
                    ("human", f"Context:\n{_context(chunks)}\n\nQuestion: {question}"),
                ]
            )
            return str(reply.content)
        except ImportError:
            pass  # fall back to the offline answer below

    # Offline fallback: quote the two best chunks with their sources.
    return " ".join(f"{c.text} (source: {c.source})" for c in chunks[:2])
