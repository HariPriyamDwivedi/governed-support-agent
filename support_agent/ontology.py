"""The store's ontology: what things exist and how policies relate to them.

data/ontology.yaml lists entities (tiers, categories, regions, shipping and
payment methods, actions, policies) and relations such as
`no_perishable_returns -excludes-> return`. It is loaded into a networkx graph.

Given the entities in a question and in the customer's order, policies_for()
returns the policies linked to them, with the links as a readable path, so the
answer can cite why a rule applies. A policy must touch something the customer
asked about, or be named by them ("free return pickup"); the order only adds weight. Exclusions that touch the request are
always kept, so a benefit never hides a rule that takes it away.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

import networkx as nx
import yaml

from support_agent.retriever import Chunk, read_paragraphs

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
ONTOLOGY_PATH = DATA_DIR / "ontology.yaml"
KB_DIR = DATA_DIR / "kb"


@dataclass
class PolicyHit:
    policy: str
    doc: str
    path: list[str] = field(default_factory=list)  # e.g. "no_perishable_returns -excludes-> return"
    score: int = 0
    excludes: bool = False


class Ontology:
    def __init__(self, graph: nx.MultiDiGraph, aliases: dict[str, list[str]], kb_dir: Path) -> None:
        self.graph = graph
        self.kb_dir = kb_dir
        self._patterns = [
            (entity, re.compile(rf"(?<![a-z0-9]){re.escape(a.lower())}(?![a-z0-9])"))
            for entity, names in aliases.items()
            for a in names
        ]

    @classmethod
    def load(cls, path: Path = ONTOLOGY_PATH, kb_dir: Path = KB_DIR) -> "Ontology":
        raw = yaml.safe_load(Path(path).read_text())
        entities = raw.get("entities") or {}
        graph = nx.MultiDiGraph()
        aliases: dict[str, list[str]] = {}
        for name, spec in entities.items():
            if spec.get("type") == "Policy":
                doc = spec.get("doc")
                if not doc or not (Path(kb_dir) / doc).exists():
                    raise ValueError(f"Policy {name} points to a missing document: {doc}")
            graph.add_node(name, **spec)
            aliases[name] = spec.get("aliases") or []
        for src, rel, dst in raw.get("relations") or []:
            for end in (src, dst):
                if end not in entities:
                    raise ValueError(f"Relation {src} {rel} {dst} names an unknown entity: {end}")
            graph.add_edge(src, dst, relation=rel)
        return cls(graph, aliases, Path(kb_dir))

    def find_entities(self, text: str) -> list[str]:
        lowered = text.lower()
        found: list[str] = []
        for entity, pattern in self._patterns:
            if entity not in found and pattern.search(lowered):
                found.append(entity)
        return found

    def _edges(self, policy: str) -> list[tuple[str, str]]:
        return [(dst, data["relation"]) for _, dst, data in self.graph.out_edges(policy, data=True)]

    def policies_for(self, question: list[str], context: list[str] = (), limit: int = 3) -> list[PolicyHit]:
        asked, known = set(question), set(question) | set(context)
        hits: list[PolicyHit] = []
        for node, spec in self.graph.nodes(data=True):
            if spec.get("type") != "Policy":
                continue
            edges = self._edges(node)
            named = node in asked  # the customer named this policy ("free return pickup")
            if not named and not any(dst in asked for dst, _ in edges):
                continue  # the customer didn't ask about anything this policy touches
            touched = [(dst, rel) for dst, rel in edges if dst in known]
            if named and not touched:
                touched = list(edges)  # show what the named policy is about
            hits.append(
                PolicyHit(
                    policy=node,
                    doc=spec["doc"],
                    path=[f"{node} -{rel}-> {dst}" for dst, rel in touched],
                    score=(3 if named else 0) + sum(2 if dst in asked else 1 for dst, _ in touched),
                    excludes=any(rel == "excludes" for _, rel in touched),
                )
            )
        hits.sort(key=lambda h: (h.score, h.excludes), reverse=True)
        top = hits[:limit]
        top += [h for h in hits[limit:] if h.excludes]  # never drop a rule that takes something away
        return top

    def chunks_for(self, hits: list[PolicyHit]) -> list[Chunk]:
        chunks: list[Chunk] = []
        seen: set[tuple[str, str]] = set()
        paragraphs = read_paragraphs(self.kb_dir)
        for hit in hits:
            for p in paragraphs:
                key = (p.source, p.text)
                if p.source == hit.doc and key not in seen:
                    seen.add(key)
                    chunks.append(Chunk(p.source, p.text, 1.0, "ontology", list(hit.path)))
        return chunks
