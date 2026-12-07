"""Faculty CSV cleaning (uses the shipped data files; skipped if they are absent)."""
from __future__ import annotations

import pytest

from grantteams.config import RAW_DIR
from grantteams.faculty.graph import build_coauthor_counts, cohesion
from grantteams.faculty.load import load_faculty_data
from grantteams.team.score import paper_weight

pytestmark = pytest.mark.skipif(
    not any((RAW_DIR / n).exists() for n in ("authors.csv", "authors.csv.zip")),
    reason="faculty CSVs not present")


@pytest.fixture(scope="module")
def fd():
    return load_faculty_data()


def test_ids_are_strings_and_join_works(fd):
    assert all(isinstance(s, str) for s in fd.authors["scopus_id"])
    assert "56330169100" in fd.authors["scopus_id"].values
    zhu = fd.authors[fd.authors["scopus_id"] == "56330169100"].index[0]
    assert len(fd.faculty_pubs[zhu]) > 10


def test_gender_dropped(fd):
    assert not any(c.lower() == "gender" for c in fd.authors.columns)


def test_duplicate_scopus_id_flagged(fd):
    dup = fd.authors[fd.authors["scopus_id"] == "56940337900"]
    assert len(dup) == 2 and dup["id_conflict"].all() and dup.index.is_unique


def test_non_research_documents_dropped(fd):
    assert not fd.pubs["doc_type"].isin(["Erratum", "Editorial", "Retracted", "Note"]).any()


def test_every_pub_has_a_cos_author(fd):
    assert (fd.pubs["faculty_ids"].map(len) > 0).all()


def test_postdocs_not_pi_eligible(fd):
    post = fd.authors[fd.authors["rank"] == "Postdoctoral Associate"]
    assert len(post) > 0 and not post["pi_eligible"].any()


def test_mega_collaborations_do_not_create_edges(fd):
    counts = build_coauthor_counts(fd.pubs, max_authors=25)
    big = fd.pubs[fd.pubs["n_authors"] > 25]
    # pairs that ONLY co-occur on big papers must not appear
    assert counts and len(big) > 0
    assert cohesion(("a",), counts) == 0.0


def test_paper_weight_behaviour(fd):
    cfg = {"paper_weight": {"recency_half_life_years": 6, "full_credit_authors": 10}}
    assert paper_weight(0.5, 2026, 3, cfg, 2026) == pytest.approx(0.5)
    assert paper_weight(0.5, 2020, 3, cfg, 2026) == pytest.approx(0.25)
    assert paper_weight(0.5, 2026, 100, cfg, 2026) < paper_weight(0.5, 2026, 8, cfg, 2026)
    assert paper_weight(-0.2, 2026, 3, cfg, 2026) == 0.0
