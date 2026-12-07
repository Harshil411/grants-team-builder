"""Department filters are pushed into retrieval; an unmet required department gets its own search."""
from __future__ import annotations

import pandas as pd

from grantteams.config import load_scoring_config
from grantteams.faculty.index import Hit
from grantteams.team.models import TeamConstraints
from grantteams.team.retrieve import retrieve_for_areas, search_departments


class FakeIndex:
    dept_codes = ["chemistry", "mathematics", "physics", "statistics"]
    authors = pd.DataFrame({"dept_code": ["physics", "statistics"]}, index=["fp", "fs"])

    def __init__(self):
        self.calls = []

    def hybrid_search(self, query, *, departments=None, **kw):
        self.calls.append(departments)
        if departments == ["statistics"]:
            return [Hit("shared", 0.5, 0.01, 1, None), Hit("stat-only", 0.45, 0.01, 2, 1)]
        return [Hit("shared", 0.5, 0.02, 1, 1), Hit("top", 0.6, 0.02, 2, None)]


def test_no_filter_searches_everything():
    assert search_departments(FakeIndex(), TeamConstraints()) is None


def test_exclusion_searches_every_other_department():
    c = TeamConstraints(exclude_departments=["chemistry"])
    assert search_departments(FakeIndex(), c) == ["mathematics", "physics", "statistics"]


def test_include_minus_exclude_plus_locked_departments():
    c = TeamConstraints(include_departments=["mathematics", "chemistry"],
                        exclude_departments=["chemistry"], locked=["fp"])
    assert search_departments(FakeIndex(), c) == ["mathematics", "physics"]


def test_requiring_a_department_alone_adds_no_search():
    # the extra search runs only when the pipeline asks (no qualified candidate otherwise),
    # so a required department never gets deeper evidence than the people it is compared with
    idx = FakeIndex()
    retrieve_for_areas(idx, ["area a"], TeamConstraints(require_departments=["statistics"]),
                       load_scoring_config())
    assert idx.calls == [None]


def test_extra_department_gets_its_own_search_and_merges_unique_hits():
    idx = FakeIndex()
    hits, best = retrieve_for_areas(idx, ["area a"], TeamConstraints(), load_scoring_config(),
                                    extra_departments=["statistics"])
    assert idx.calls == [None, ["statistics"]]
    assert [h.eid for h in hits["area a"]] == ["shared", "top", "stat-only"]
    assert best["area a"] == 0.6


def test_extra_department_outside_the_filter_is_not_searched():
    idx = FakeIndex()
    retrieve_for_areas(idx, ["area a"], TeamConstraints(include_departments=["mathematics"]),
                       load_scoring_config(), extra_departments=["statistics"])
    assert idx.calls == [["mathematics"]]
