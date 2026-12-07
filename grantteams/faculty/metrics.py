"""Per-author and per-paper metrics, computed in code (exact computation, never by
the model — issue 8 / code-execution-as-reasoning).

  h5_pct_band      percentile of H5 index WITHIN the author's rank band. Comparing an
                   assistant professor with assistant professors (not with 30-year full
                   professors) limits the seniority bias of raw h-indices (Module 15).
  top_q            share of the author's output in top-quartile journals (0..1): the
                   only journal-prestige signal the data provides (no per-journal SJR).
  cite_pct         per-paper citation percentile within (department, year), a crude
                   field-and-age normalisation: a 2024 maths paper is not compared with
                   a 2012 biology paper.

Missing values are imputed with the band/department median and FLAGGED, so the UI can
say "H5 not reported — neutral value used" instead of silently penalising someone.
"""
from __future__ import annotations

import pandas as pd

from .load import FacultyData


def _pct_rank(s: pd.Series) -> pd.Series:
    return s.rank(pct=True, method="average")


def compute_author_metrics(fd: FacultyData) -> pd.DataFrame:
    a = fd.authors.copy()
    a["metric_flags"] = [[] for _ in range(len(a))]

    # H5 percentile within rank band, missing -> band median (flagged).
    h5 = a["h5_index"].copy()
    band_median = a.groupby("rank_band")["h5_index"].transform("median")
    missing_h5 = h5.isna()
    h5 = h5.fillna(band_median).fillna(a["h5_index"].median())
    a["h5_filled"] = h5
    a["h5_pct_band"] = a.assign(_h5=h5).groupby("rank_band")["_h5"].transform(_pct_rank)
    for fid in a.index[missing_h5]:
        a.at[fid, "metric_flags"] = a.at[fid, "metric_flags"] + ["H5 index not reported (band median used)"]

    # Top-journal share, missing -> department median (flagged).
    tq = a["top_journal_quartile_pct"].copy()
    missing_tq = tq.isna()
    tq = tq.fillna(a.groupby("department")["top_journal_quartile_pct"].transform("median"))
    a["top_q"] = (tq.fillna(tq.median()) / 100.0).clip(0, 1)
    for fid in a.index[missing_tq]:
        a.at[fid, "metric_flags"] = a.at[fid, "metric_flags"] + ["top-journal share not reported "
                                                    "(department median used)"]
    for fid in a.index[a["id_conflict"]]:
        a.at[fid, "metric_flags"] = a.at[fid, "metric_flags"] + [
            "Scopus ID shared with another person: publications cannot be attributed "
            "reliably, so this person is excluded from automatic selection"]
    return a


def compute_pub_metrics(fd: FacultyData) -> pd.DataFrame:
    p = fd.pubs.copy()
    dept_of = fd.authors["department"].to_dict()

    def main_dept(fids: list[str]) -> str:
        depts = sorted(dept_of.get(f, "") for f in fids)
        # most common CoS department on the paper; ties broken alphabetically
        return max(sorted(set(depts)), key=depts.count) if depts else ""

    p["main_dept"] = p["faculty_ids"].map(main_dept)
    grp = p.groupby(["main_dept", "year"])["cited_by"]
    p["cite_pct"] = grp.rank(pct=True, method="average")
    # small (dept, year) cells are noisy -> fall back to the year-wide percentile
    small = grp.transform("size") < 10
    p.loc[small, "cite_pct"] = p.groupby("year")["cited_by"].rank(pct=True)[small]
    p["cite_pct"] = p["cite_pct"].fillna(0.5)
    return p
