"""Vector search over the knowledge base, stored in Chroma.

The index is rebuilt whenever the knowledge base changes: a hash of the
documents is stored with the collection and compared on startup.
Chroma's anonymous usage reporting is turned off.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import chromadb
from chromadb.config import Settings
from langchain_chroma import Chroma
from langchain_core.embeddings import Embeddings

from support_agent.retriever import Chunk, read_paragraphs

COLLECTION = "kirana_kb"


def kb_hash(kb_dir: Path, embeddings: Embeddings) -> str:
    h = hashlib.sha256(type(embeddings).__name__.encode())
    for path in sorted(Path(kb_dir).glob("*.md")):
        h.update(path.name.encode())
        h.update(path.read_bytes())
    return h.hexdigest()[:16]


class VectorRetriever:
    def __init__(self, kb_dir: Path, embeddings: Embeddings, persist_dir: Path | None = None) -> None:
        settings = Settings(anonymized_telemetry=False, allow_reset=True)
        if persist_dir is None:
            client = chromadb.EphemeralClient(settings=settings)
        else:
            client = chromadb.PersistentClient(path=str(persist_dir), settings=settings)

        digest = kb_hash(kb_dir, embeddings)
        name = f"{COLLECTION}_{digest}"
        # One collection per KB version: drop older ones, reuse a matching one.
        for existing in client.list_collections():
            existing_name = getattr(existing, "name", existing)
            if existing_name.startswith(COLLECTION) and existing_name != name:
                client.delete_collection(existing_name)
        fresh = name not in [getattr(c, "name", c) for c in client.list_collections()]

        self._store = Chroma(
            client=client,
            collection_name=name,
            embedding_function=embeddings,
            collection_metadata={"hnsw:space": "cosine"},
        )
        if fresh:
            chunks = read_paragraphs(kb_dir)
            if chunks:
                self._store.add_texts([c.text for c in chunks], metadatas=[{"source": c.source} for c in chunks])

    def search(self, query: str, k: int = 3) -> list[Chunk]:
        hits = self._store.similarity_search_with_relevance_scores(query, k=k)
        return [
            Chunk(doc.metadata["source"], doc.page_content, round(max(0.0, min(1.0, score)), 3), "vector")
            for doc, score in hits
        ]
