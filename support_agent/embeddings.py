"""Embeddings for vector search.

Live: fastembed's BAAI/bge-small-en-v1.5, a small local ONNX model (about
67 MB, downloaded on first use into .cache/fastembed). Offline and in tests:
HashingEmbeddings, a deterministic bag-of-words vector, so nothing is
downloaded and results are repeatable.
"""

from __future__ import annotations

import hashlib
import math
import os
from pathlib import Path

from langchain_core.embeddings import Embeddings

from support_agent.models import is_offline
from support_agent.retriever import tokenize

CACHE_DIR = Path(os.environ.get("SUPPORT_AGENT_MODEL_CACHE") or Path(__file__).resolve().parent.parent / ".cache" / "fastembed")
LIVE_MODEL = "BAAI/bge-small-en-v1.5"


class HashingEmbeddings(Embeddings):
    def __init__(self, dim: int = 512) -> None:
        self.dim = dim

    def _embed(self, text: str) -> list[float]:
        vec = [0.0] * self.dim
        for token in tokenize(text):
            bucket = int(hashlib.md5(token.encode()).hexdigest(), 16) % self.dim
            vec[bucket] += 1.0
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [v / norm for v in vec]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed(text)


class FastEmbedEmbeddings(Embeddings):
    def __init__(self, model_name: str = LIVE_MODEL, cache_dir: Path = CACHE_DIR) -> None:
        from fastembed import TextEmbedding

        if not any(Path(cache_dir).glob("**/*.onnx")):
            print(f"Downloading embedding model {model_name} (about 67 MB, first run only)...")
        self._model = TextEmbedding(model_name=model_name, cache_dir=str(cache_dir))

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [v.tolist() for v in self._model.embed(texts)]

    def embed_query(self, text: str) -> list[float]:
        return next(iter(self._model.query_embed(text))).tolist()


def get_embeddings() -> Embeddings:
    return HashingEmbeddings() if is_offline() else FastEmbedEmbeddings()
