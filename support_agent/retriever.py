"""Keyword search (TF-IDF) over the knowledge base, plus the helpers that
combine it with vector search: reciprocal rank fusion and the grounding check.

A chunk is one paragraph of a document (headings are skipped). No external
services, so it runs offline.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import yaml

RETRIEVAL_CONFIG = Path(__file__).resolve().parent.parent / "config" / "retrieval.yaml"

STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "to", "of", "in", "on", "for", "and",
    "or", "can", "i", "my", "me", "do", "does", "how", "what", "when", "it",
    "be", "by", "from", "with", "after", "once", "yet", "not", "their",
    "get", "got", "cannot", "can't", "you", "your", "want", "need", "please",
    "any", "this", "that", "will", "should", "if", "there", "why", "back",
}


def stem(word: str) -> str:
    """Very small stemmer, applied the same way to questions and documents:
    'refunds' -> 'refund', 'shipping' -> 'ship', 'locked' -> 'lock'."""
    if len(word) > 5 and word.endswith("ing"):
        word = word[:-3]
        if word[-1] == word[-2] and word[-1] not in "aeiouls":
            word = word[:-1]  # shipp -> ship, but keep 'call', 'pass'
    elif len(word) > 4 and word.endswith("ed"):
        word = word[:-2]
        if word[-1] == word[-2] and word[-1] not in "aeiouls":
            word = word[:-1]
    elif len(word) > 3 and word.endswith("s") and not word.endswith("ss"):
        word = word[:-1]
    if len(word) > 4 and word.endswith("e"):
        word = word[:-1]  # arrive, arrives, arrived -> arriv
    return word


PLACEHOLDER = re.compile(r"<[A-Z_]+_\d+>")


def title_of(source: str) -> str:
    """'payment_methods.md' -> 'payment methods'. File names are the documents' titles."""
    return source.removesuffix(".md").replace("_", " ")


def tokenize(text: str) -> list[str]:
    words = re.findall(r"[a-z0-9]+", PLACEHOLDER.sub(" ", text).lower())
    return [stem(w) for w in words if len(w) > 1 and w not in STOPWORDS]


@dataclass
class Chunk:
    source: str
    text: str
    score: float = 0.0
    method: str = "keyword"  # keyword, vector, ontology, or a "+" mix after fusion
    via: list[str] = field(default_factory=list)  # ontology path that brought it in


def read_paragraphs(kb_dir: str | Path) -> list[Chunk]:
    """Split every markdown file into paragraphs, skipping headings."""
    chunks = []
    for path in sorted(Path(kb_dir).glob("*.md")):
        for block in re.split(r"\n\s*\n", path.read_text()):
            text = " ".join(line.strip() for line in block.splitlines() if not line.strip().startswith("#")).strip()
            if text:
                chunks.append(Chunk(source=path.name, text=text))
    return chunks


class KeywordRetriever:
    def __init__(self, kb_dir: str | Path):
        self.chunks: list[Chunk] = read_paragraphs(kb_dir)

        # Each paragraph is indexed with its document's title, so "accepts UPI,
        # debit and credit cards" is found for "which payment methods…".
        self._tokens = [tokenize(f"{title_of(c.source)} {c.text}") for c in self.chunks]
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


def fuse(*ranked_lists: list[Chunk], k: int = 4, rrf_k: int = 60) -> list[Chunk]:
    """Reciprocal rank fusion: a chunk ranked high by several methods wins.

    Scores from different methods aren't comparable (TF-IDF cosine vs embedding
    similarity), so only ranks are combined. Each merged chunk keeps its best
    raw score and lists every method that found it.
    """
    merged: dict[tuple[str, str], Chunk] = {}
    rrf: dict[tuple[str, str], float] = {}
    for ranked in ranked_lists:
        for rank, chunk in enumerate(ranked):
            key = (chunk.source, chunk.text)
            rrf[key] = rrf.get(key, 0.0) + 1.0 / (rrf_k + rank + 1)
            if key not in merged:
                merged[key] = Chunk(chunk.source, chunk.text, chunk.score, chunk.method, list(chunk.via))
            else:
                m = merged[key]
                m.score = max(m.score, chunk.score)
                methods = m.method.split("+")
                if chunk.method not in methods:
                    m.method = "+".join(sorted(methods + [chunk.method], key=["keyword", "vector", "ontology"].index))
    order = sorted(merged, key=lambda key: rrf[key], reverse=True)
    return [merged[key] for key in order[:k]]


def thresholds(path: Path = RETRIEVAL_CONFIG) -> dict:
    return yaml.safe_load(Path(path).read_text())


def coverage(query: str, text: str) -> float:
    """Share of the question's search words that appear in the passage."""
    asked = set(tokenize(query))
    return len(asked & set(tokenize(text))) / len(asked) if asked else 0.0


def is_grounded(chunks: list[Chunk], config: dict | None = None, query: str | None = None) -> bool:
    """Is any chunk strong enough, by the standard of the method that found it?
    A keyword hit also has to share enough of the question's words: one
    common word ("delivery") isn't enough to answer "are you hiring
    delivery partners?"."""
    cfg = config or thresholds()
    from support_agent.models import is_offline

    vector_min = cfg["vector_min_offline"] if is_offline() else cfg["vector_min_live"]
    for c in chunks:
        methods = c.method.split("+")
        if "ontology" in methods or "order" in methods:
            return True  # a rule that applies, or the customer's own order record
        if "keyword" in methods and c.score >= cfg["keyword_min"]:
            if query is None or coverage(query, f"{title_of(c.source)} {c.text}") >= cfg.get("keyword_min_coverage", 0.0):
                return True
        if "vector" in methods and c.score >= vector_min:
            return True
    return False
