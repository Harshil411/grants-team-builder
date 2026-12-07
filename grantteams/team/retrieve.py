"""Per-area hybrid retrieval (multi-query decomposition).

One query per expertise area, not one query for the whole solicitation: a single
embedding of a long, multi-topic call collapses onto its dominant topic, and the
minority discipline's experts never reach the pool (the same failure the Lab 3
year-decomposition fixed). Department filters are pushed INTO both retrievers:
include/exclude restrict the search, and a required department whose experts are all
crowded out of the top hits gets its own restricted search (see retrieve_for_areas).
"""
from __future__ import annotations

from ..faculty.index import FacultyIndex, Hit
from .models import TeamConstraints


def effective_areas(profile_areas: list[str], constraints: TeamConstraints) -> list[str]:
    removed = {a.lower() for a in constraints.removed_areas}
    areas = [a for a in profile_areas if a.lower() not in removed]
    for extra in constraints.extra_areas:
        e = extra.strip().lower()
        if e and e not in areas:
            areas.append(e)
    return sorted(dict.fromkeys(areas))


def search_departments(index: FacultyIndex, constraints: TeamConstraints) -> list[str] | None:
    """Departments both retrievers search (None = all). An excluded department is searched
    as "every other department", so a paper co-authored with an allowed department still
    counts. Locked members' departments stay searchable: an explicit choice keeps its
    evidence."""
    inc, exc = constraints.include_departments, set(constraints.exclude_departments)
    if not inc and not exc:
        return None
    allowed = {d for d in (inc or index.dept_codes) if d not in exc}
    authors = index.authors
    allowed |= {authors.at[f, "dept_code"] for f in constraints.locked if f in authors.index}
    return sorted(allowed)


def retrieve_for_areas(index: FacultyIndex, areas: list[str], constraints: TeamConstraints,
                       cfg: dict, extra_departments: list[str] = ()
                       ) -> tuple[dict[str, list[Hit]], dict[str, float]]:
    """`extra_departments` each get an additional search restricted to that department,
    merged into the hits. The pipeline asks for it only for a required department that the
    normal search leaves with no qualified candidate: it gives that department deeper
    evidence than everyone else, which is right only when the alternative is no team."""
    r = cfg["retrieval"]
    depts = search_departments(index, constraints)
    required = [d for d in sorted(extra_departments) if depts is None or d in depts]

    def search(area: str, departments: list[str] | None) -> list[Hit]:
        return index.hybrid_search(area, dense_k=r["dense_k"], bm25_k=r["bm25_k"],
                                   rrf_k=r["rrf_k"], keep=r["fused_keep"],
                                   departments=departments)

    hits_by_area: dict[str, list[Hit]] = {}
    best: dict[str, float] = {}
    for area in areas:
        hits = search(area, depts) if depts != [] else []   # [] = no department allowed
        for d in required:
            seen = {h.eid for h in hits}
            hits += [h for h in search(area, [d]) if h.eid not in seen]
        hits_by_area[area] = hits
        best[area] = round(max((h.cosine for h in hits), default=0.0), 4)
    return hits_by_area, best
