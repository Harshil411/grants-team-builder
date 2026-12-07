"""Shared fixtures: small synthetic candidates/teams so tests run without the index."""
from __future__ import annotations

import pandas as pd
import pytest

from grantteams.config import load_scoring_config
from grantteams.team.models import (AreaFit, Candidate, Evidence, TeamConstraints, TeamMember,
                                    TeamResult)

AREAS = ["area a", "area b", "area c"]


def make_candidate(fid: str, rels: dict[str, float], *, dept="mathematics", pi=True,
                   strength=0.5, name=None, covered_min=0.3) -> Candidate:
    fits = {a: AreaFit(area=a, rel=rels.get(a, 0.0), n_support=3 if rels.get(a, 0) >= covered_min
                       else 0, best_cosine=0.5, covered=rels.get(a, 0) >= covered_min,
                       eids=[f"{fid}-{a}-1", f"{fid}-{a}-2"])
            for a in AREAS}
    covered = sorted([a for a, f in fits.items() if f.covered], key=lambda a: (-fits[a].rel, a))
    overall = sum(f.rel for f in fits.values()) / len(AREAS)
    return Candidate(faculty_id=fid, name=name or f"Person, {fid}", department=dept.title(),
                     dept_code=dept, rank="Professor" if pi else "Postdoctoral Associate",
                     rank_band="senior" if pi else "early", pi_eligible=pi, id_conflict=False,
                     strength=strength, strength_parts={"h5_pct_within_band": 0.5,
                                                        "top_journal_quartile": 0.5,
                                                        "relevant_citation_pct": 0.5},
                     overall_rel=overall, areas=fits, covered_areas=covered,
                     primary_area=max(AREAS, key=lambda a: (fits[a].rel, a)),
                     metrics={"h5_index": 5, "top_journal_quartile_pct": 50}, flags=[])


@pytest.fixture
def cfg():
    return load_scoring_config()


@pytest.fixture
def cands():
    return {
        "f1": make_candidate("f1", {"area a": 0.9}, strength=0.6),
        "f2": make_candidate("f2", {"area b": 0.8}, dept="chemistry", strength=0.5),
        "f3": make_candidate("f3", {"area c": 0.7}, dept="physics", strength=0.4),
        "f4": make_candidate("f4", {"area a": 0.85, "area b": 0.4}, strength=0.7),
        "f5": make_candidate("f5", {"area c": 0.75}, dept="physics", pi=False, strength=0.9),
        "f6": make_candidate("f6", {"area b": 0.6, "area c": 0.5}, dept="chemistry",
                             strength=0.3),
    }


class FakePubs:
    """Minimal stand-in for the publications DataFrame used by assemble_evidence."""

    def __init__(self):
        self.loc = self

    def __getitem__(self, eid):
        return {"title": f"Paper {eid}", "year": 2023, "source_title": "Journal",
                "doi": f"10.1/{eid}", "link": "", "cited_by": 3, "abstract": "Abstract."}


@pytest.fixture
def pubs():
    return FakePubs()


@pytest.fixture
def team_result():
    """A 2-person team with evidence E1 (f1) and E2 (f2)."""
    c1 = make_candidate("f1", {"area a": 0.9}, name="Smith, Alice")
    c2 = make_candidate("f2", {"area b": 0.8}, name="Jones, Bob", dept="chemistry")
    ev = [Evidence(id="E1", eid="x1", faculty_id="f1", area="area a", title="T1", year=2021,
                   venue="J", doi="", link="", cosine=0.5, weight=0.4, cited_by=1, snippet=""),
          Evidence(id="E2", eid="x2", faculty_id="f2", area="area b", title="T2", year=2019,
                   venue="J", doi="", link="", cosine=0.5, weight=0.4, cited_by=1, snippet="")]
    members = [TeamMember(faculty_id="f1", role="PI", candidate=c1, reasons=[],
                          evidence_ids=["E1"], collaborators={}, alternates=[]),
               TeamMember(faculty_id="f2", role="Co-PI", candidate=c2, reasons=[],
                          evidence_ids=["E2"], collaborators={}, alternates=[])]
    return TeamResult(status="ok", opp_id="1", areas=["area a", "area b"], members=members,
                      evidence=ev, constraints=TeamConstraints())


@pytest.fixture
def authors():
    return pd.DataFrame({"name": ["Smith, Alice", "Jones, Bob", "Garcia, Carol",
                                  "Zhu, Hongxiao", "Zhu, Wei", "Postdoc, Pat"],
                         "department": ["Mathematics", "Chemistry", "Physics", "Statistics",
                                        "Physics", "Physics"],
                         "rank": ["Professor", "Associate Professor", "Professor", "Professor",
                                  "Assistant Professor", "Postdoctoral Associate"],
                         "pi_eligible": [True, True, True, True, True, False]},
                        index=["f1", "f2", "f3", "f4", "f5", "f6"])
