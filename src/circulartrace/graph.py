"""Amendment-graph parser and lineage tracker for regulatory circulars.

Parses phrases like "supersedes X", "amends X", "repeals X", and "clarifies X"
into a NetworkX DAG so retrieval knows which circulars are active vs. stale.
"""

from __future__ import annotations

import re
from typing import Any
import networkx as nx

CIRCULAR_ID_RE = r"(?:RBI|SEBI|GST)-[A-Z]+-\d{4}-\d{3}"
RELATION_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("supersedes", re.compile(rf"\bsupersedes\s+({CIRCULAR_ID_RE})", re.I)),
    ("repeals", re.compile(rf"\brepeals\s+({CIRCULAR_ID_RE})", re.I)),
    ("amends", re.compile(rf"\bamends\s+({CIRCULAR_ID_RE})", re.I)),
    ("clarifies", re.compile(rf"\bclarifies\s+({CIRCULAR_ID_RE})", re.I)),
]


class AmendmentGraph:
    """Directed graph where edge (new -> old) indicates new modifies/replaces old."""

    def __init__(self, circulars: list[dict[str, Any]]) -> None:
        self.graph = nx.DiGraph()
        self.docs: dict[str, dict[str, Any]] = {}
        for doc in circulars:
            self.add_circular(doc)

    def add_circular(self, doc: dict[str, Any]) -> list[tuple[str, str, str]]:
        doc_id = doc["id"]
        self.docs[doc_id] = doc
        self.graph.add_node(doc_id, date=doc.get("date", ""), regulator=doc.get("regulator", ""))
        added_edges: list[tuple[str, str, str]] = []
        text = f"{doc.get('title', '')} {doc.get('text', '')}"
        for rel, pattern in RELATION_PATTERNS:
            for target_id in pattern.findall(text):
                target = target_id.upper()
                if target != doc_id:
                    self.graph.add_edge(doc_id, target, relation=rel)
                    added_edges.append((doc_id, target, rel))
        return added_edges

    def superseded_by(self, circular_id: str) -> list[str]:
        """Return newer circular IDs that supersede or repeal circular_id."""
        if circular_id not in self.graph:
            return []
        return [
            src
            for src, _, data in self.graph.in_edges(circular_id, data=True)
            if data.get("relation") in {"supersedes", "repeals"}
        ]

    def is_active(self, circular_id: str) -> bool:
        return len(self.superseded_by(circular_id)) == 0

    def latest_replacement(self, circular_id: str) -> str:
        """Follow supersede/repeal pointers forward to the currently active circular."""
        cur = circular_id
        visited = {cur}
        while True:
            newer = self.superseded_by(cur)
            if not newer:
                return cur
            nxt = sorted(newer, key=lambda cid: self.docs.get(cid, {}).get("date", ""))[-1]
            if nxt in visited:
                return cur
            visited.add(nxt)
            cur = nxt

    def lineage(self, circular_id: str) -> dict[str, Any]:
        """Return full backward/forward amendment history for a circular."""
        if circular_id not in self.graph:
            return {"id": circular_id, "found": False}
        outgoing = [
            {"target": dst, "relation": data.get("relation")}
            for _, dst, data in self.graph.out_edges(circular_id, data=True)
        ]
        incoming = [
            {"source": src, "relation": data.get("relation")}
            for src, _, data in self.graph.in_edges(circular_id, data=True)
        ]
        return {
            "id": circular_id,
            "found": True,
            "is_active": self.is_active(circular_id),
            "latest_active_id": self.latest_replacement(circular_id),
            "modifies": outgoing,
            "modified_by": incoming,
        }
