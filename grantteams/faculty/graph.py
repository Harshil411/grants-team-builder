"""Co-authorship graph: the "Graph" half of the hybrid retrieval design.

1,600+ CoS publications have two or more CoS faculty on them, which is a real
collaboration network. We use it for one question vector search cannot answer: "have
these proposed team members actually worked together?" (team cohesion).

A plain dict of pair counts is all the graph this needs — one hop, no traversal — so
no graph database is required (see README: RAG vs GraphRAG). Papers with more than
`max_authors` authors (large physics collaborations list 100+ names) do not create
edges, because sharing a 100-author byline is not evidence of working together.
"""
from __future__ import annotations

from itertools import combinations

import pandas as pd


def pair_key(a: str, b: str) -> str:
    return f"{a}|{b}" if a < b else f"{b}|{a}"


def build_coauthor_counts(pubs: pd.DataFrame, max_authors: int = 25) -> dict[str, int]:
    counts: dict[str, int] = {}
    small = pubs[(pubs["n_authors"] <= max_authors) & (pubs["faculty_ids"].map(len) >= 2)]
    for fids in small["faculty_ids"]:
        for a, b in combinations(sorted(set(fids)), 2):
            k = pair_key(a, b)
            counts[k] = counts.get(k, 0) + 1
    return counts


def cohesion(team: list[str] | tuple[str, ...], counts: dict[str, int], cap: int = 3) -> float:
    """Mean over member pairs of min(joint papers, cap)/cap, in [0, 1]. A team where
    every pair has co-authored 3+ papers scores 1.0; total strangers score 0.0."""
    members = sorted(set(team))
    if len(members) < 2:
        return 0.0
    pairs = list(combinations(members, 2))
    return sum(min(counts.get(pair_key(a, b), 0), cap) / cap for a, b in pairs) / len(pairs)


def collaborators_in(team: list[str], fid: str, counts: dict[str, int]) -> dict[str, int]:
    """Joint-paper counts between `fid` and the other members (for explanations)."""
    return {m: counts.get(pair_key(fid, m), 0) for m in team
            if m != fid and counts.get(pair_key(fid, m), 0) > 0}
