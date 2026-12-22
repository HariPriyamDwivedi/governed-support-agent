"""A tiny TF-IDF retriever over the markdown files in docs/.

Each sentence (one line in the docs) is a chunk. No external services, so the
whole project runs offline.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "to", "of", "in", "on", "for", "and",
    "or", "can", "i", "my", "me", "do", "does", "how", "what", "when", "it",
    "be", "by", "from", "with", "after", "once", "yet", "not", "their",
    "get", "got", "cannot", "can't", "you", "your", "want", "need", "please",
    "any", "this", "that", "will", "should", "if", "there", "why", "back",
}


def stem(word: str) -> str:
    """Very small stemmer: 'refunds' -> 'refund', 'orders' -> 'order'."""
    if len(word) > 3 and word.endswith("s") and not word.endswith("ss"):
        return word[:-1]
    return word


def tokenize(text: str) -> list[str]:
    words = re.findall(r"[a-z0-9]+", text.lower())
    return [stem(w) for w in words if len(w) > 1 and w not in STOPWORDS]


@dataclass
class Chunk:
    source: str
    text: str
    score: float = 0.0


class TfidfRetriever:
    def __init__(self, docs_dir: str | Path):
        self.chunks: list[Chunk] = []
        for path in sorted(Path(docs_dir).glob("*.md")):
            for line in path.read_text().splitlines():
                line = line.strip()
                if line and not line.startswith("#"):
                    self.chunks.append(Chunk(source=path.name, text=line))

        self._tokens = [tokenize(c.text) for c in self.chunks]
        n = len(self.chunks)
        df = Counter(word for toks in self._tokens for word in set(toks))
        # Smoothed inverse document frequency.
        self.idf = {w: math.log((1 + n) / (1 + d)) + 1 for w, d in df.items()}
        self._vectors = [self._vector(toks) for toks in self._tokens]

    def _vector(self, tokens: list[str]) -> dict[str, float]:
        tf = Counter(tokens)
        return {w: count * self.idf.get(w, 0.0) for w, count in tf.items()}

    @staticmethod
    def _cosine(a: dict[str, float], b: dict[str, float]) -> float:
        dot = sum(v * b.get(w, 0.0) for w, v in a.items())
        na = math.sqrt(sum(v * v for v in a.values()))
        nb = math.sqrt(sum(v * v for v in b.values()))
        return dot / (na * nb) if na and nb else 0.0

    def search(self, query: str, k: int = 3) -> list[Chunk]:
        q = self._vector(tokenize(query))
        scored = [
            Chunk(c.source, c.text, round(self._cosine(q, v), 3))
            for c, v in zip(self.chunks, self._vectors)
        ]
        scored.sort(key=lambda c: c.score, reverse=True)
        return [c for c in scored[:k] if c.score > 0]
