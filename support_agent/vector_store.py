"""Vector search over the knowledge base.

With SUPPORT_AGENT_POSTGRES set (docker compose does this) the vectors are in
Postgres, through its pgvector extension. Otherwise they are in Chroma, inside
this process, so run.py and the tests need no server.

The index is rebuilt whenever the knowledge base changes: a hash of the
documents is stored with the collection and compared on startup.
Chroma's anonymous usage reporting is turned off.
"""

from __future__ import annotations

import hashlib
import math
from pathlib import Path

import chromadb
from chromadb.config import Settings
from langchain_chroma import Chroma
from langchain_core.embeddings import Embeddings

from support_agent import postgres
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


class PostgresVectorRetriever:
    """One table per version of the documents, named after their hash, so a
    changed document can never be answered from old text.

    The HNSW index finds the nearest vectors without comparing every row. It
    pays off with thousands of chunks; with the few dozen here, Postgres reads
    the table instead, which is quicker still and exact."""

    def __init__(self, kb_dir: Path, embeddings: Embeddings) -> None:
        self._embeddings = embeddings
        self.table = f"kb_{kb_hash(kb_dir, embeddings)}"
        self.search_sql = (
            f"SELECT source, body, embedding <=> %s::vector AS distance FROM {self.table} "
            "ORDER BY embedding <=> %s::vector LIMIT %s"
        )
        with postgres.pool().connection() as db:
            old = "SELECT tablename FROM pg_tables WHERE schemaname = current_schema() AND tablename LIKE 'kb\\_%'"
            tables = [row["tablename"] for row in db.execute(old)]
            if self.table not in tables:
                chunks = read_paragraphs(kb_dir)
                vectors = embeddings.embed_documents([c.text for c in chunks])
                db.execute("CREATE EXTENSION IF NOT EXISTS vector SCHEMA public")
                with db.transaction():  # all of it or none, so a crash can't leave half an index
                    db.execute(
                        f"CREATE TABLE {self.table} (id INTEGER GENERATED ALWAYS AS IDENTITY PRIMARY KEY, "
                        f"source TEXT NOT NULL, body TEXT NOT NULL, embedding vector({len(vectors[0])}) NOT NULL)"
                    )
                    with db.cursor() as cur:
                        cur.executemany(
                            f"INSERT INTO {self.table} (source, body, embedding) VALUES (%s, %s, %s::vector)",
                            [(c.source, c.text, str(v)) for c, v in zip(chunks, vectors)],
                        )
                    db.execute(
                        f"CREATE INDEX {self.table}_embedding_idx ON {self.table} USING hnsw (embedding vector_cosine_ops)"
                    )
            for name in tables:
                if name != self.table:
                    db.execute(f"DROP TABLE {name}")

    def search(self, query: str, k: int = 3) -> list[Chunk]:
        vector = str(self._embeddings.embed_query(query))
        with postgres.pool().connection() as db:
            rows = db.execute(self.search_sql, (vector, vector, k)).fetchall()
        return [Chunk(r["source"], r["body"], _score(r["distance"]), "vector") for r in rows]


def _score(distance: float) -> float:
    """1 is the same, 0 is unrelated. Text with no known words has no direction to compare: NaN."""
    return 0.0 if math.isnan(distance) else round(max(0.0, min(1.0, 1 - distance)), 3)
