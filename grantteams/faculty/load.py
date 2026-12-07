"""Load and clean the VT College of Science faculty data (requirement 8).

Sources (data/raw/):
  authors.csv(.zip)       one row per faculty member, metrics from the VT library
  publications.csv(.zip)  Scopus export of their publications, with abstracts

Data-quality decisions (each one is explained in the README):
  * Every ID column is read as a STRING. pandas would otherwise turn the Scopus ID
    56940337900 into a float and the join to "Author(s) ID" would silently fail.
  * The Gender column is dropped at load time: a protected attribute must never be
    able to influence ranking or appear in a prompt (Module 15).
  * Two different people share Scopus ID 56940337900. Their publications cannot be
    told apart, so both are flagged `id_conflict` and excluded from AUTOMATIC selection
    (the user can still add them manually).
  * Errata, editorials, notes and retracted items are not research evidence -> dropped.
  * The data model carries a `college` column throughout, so other VT colleges can be
    added later for interdisciplinary solicitations — the college is a parameter
    (`COLLEGE` env var, requirement 8).
"""
from __future__ import annotations

import os
import re
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from ..config import RAW_DIR, load_scoring_config

AUTHOR_COLUMNS = {
    "Author": "name",
    "Scopus ID": "scopus_id",
    "H-Index": "h_index",
    "H5 Index": "h5_index",
    "Scholarly Output": "scholarly_output",
    "Citation Count": "citation_count",
    "Corporate Collaboration %": "corporate_collab_pct",
    "International Collaboration %": "international_collab_pct",
    "Top Journal Quartile %": "top_journal_quartile_pct",
    "Appointment Type": "appointment_type",
    "Class Description": "class_description",
    "Rank": "rank",
    "Tenure": "tenure",
    "College": "college",
    "Department": "department",
    "Functional Title": "functional_title",
    "Hire Date": "hire_date",
}
NUMERIC_AUTHOR_COLS = ["h_index", "h5_index", "scholarly_output", "citation_count",
                       "corporate_collab_pct", "international_collab_pct",
                       "top_journal_quartile_pct"]


@dataclass
class FacultyData:
    authors: pd.DataFrame            # index = faculty_id
    pubs: pd.DataFrame               # index = eid
    pub_faculty: dict[str, list[str]]    # eid -> faculty_ids (CoS authors on the paper)
    faculty_pubs: dict[str, list[str]]   # faculty_id -> eids

    @property
    def departments(self) -> list[str]:
        return sorted(self.authors["department"].dropna().unique().tolist())


def _find(name: str) -> Path:
    """Prefer the extracted CSV, fall back to the shipped .zip (pandas reads both)."""
    for candidate in (RAW_DIR / name, RAW_DIR / f"{name}.zip"):
        if candidate.exists():
            return candidate
    raise FileNotFoundError(f"{name} not found in {RAW_DIR} (expected {name} or {name}.zip)")


def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")


def dept_code(department: str) -> str:
    """'School of Neuroscience' -> 'school_of_neuroscience' (Chroma metadata key)."""
    return re.sub(r"[^a-z0-9]+", "_", department.lower()).strip("_")


def load_authors(path: Path | None = None) -> pd.DataFrame:
    raw = pd.read_csv(path or _find("authors.csv"), dtype=str, encoding="utf-8-sig",
                      keep_default_na=False)
    df = raw.drop(columns=[c for c in raw.columns if c.strip().lower() == "gender"])
    df = df.rename(columns=AUTHOR_COLUMNS)[list(AUTHOR_COLUMNS.values())]
    for col in df.columns:
        df[col] = df[col].astype(str).str.strip()
    for col in NUMERIC_AUTHOR_COLS:
        df[col] = pd.to_numeric(df[col].replace("", None), errors="coerce")

    # Scopus IDs shared by more than one person -> unique faculty_id + conflict flag.
    dup = df["scopus_id"].duplicated(keep=False)
    df["id_conflict"] = dup
    df["faculty_id"] = df["scopus_id"]
    df.loc[dup, "faculty_id"] = df.loc[dup, "scopus_id"] + "~" + df.loc[dup, "name"].map(_slug)
    df = df.drop_duplicates("faculty_id").set_index("faculty_id", drop=False)
    df.index.name = None

    # Requirement 8: the college is a parameter (COLLEGE env var; default = College of
    # Science). Other colleges' faculty can be added to authors.csv and selected here.
    college = os.environ.get("COLLEGE", "College of Science").strip()
    if college and college.lower() != "all":
        chosen = df[df["college"].str.lower() == college.lower()]
        if chosen.empty:
            raise ValueError(f"COLLEGE={college!r} matches no faculty; available: "
                             f"{sorted(df['college'].unique())}")
        df = chosen

    cfg = load_scoring_config()
    band_of = {rank: band for band, ranks in cfg["rank_bands"].items() for rank in ranks}
    df["rank_band"] = df["rank"].map(band_of).fillna("other")
    df["pi_eligible"] = df["rank"].isin(set(cfg["pi_eligible_ranks"]))
    df["is_postdoc"] = df["rank"].str.contains("Postdoc", case=False)
    df["dept_code"] = df["department"].map(dept_code)
    return df.sort_index()


SCOPUS_UPDATE = "publications_scopus_update.csv"


def load_publications(authors: pd.DataFrame, path: Path | None = None
                      ) -> tuple[pd.DataFrame, dict[str, list[str]], dict[str, list[str]]]:
    raw = pd.read_csv(path or _find("publications.csv"), dtype=str, keep_default_na=False)
    update = RAW_DIR / SCOPUS_UPDATE
    if path is None and update.exists():
        # Newer publications pulled from the Scopus API (scripts/refresh_scopus.py).
        # The base CSV wins on duplicates because it carries the full author list.
        extra = pd.read_csv(update, dtype=str, keep_default_na=False)
        raw = pd.concat([raw, extra[[c for c in extra.columns if c in raw.columns]]],
                        ignore_index=True).drop_duplicates("EID", keep="first")
        raw = raw.fillna("")
    cfg = load_scoring_config()
    drop_types = set(cfg["publications"]["drop_document_types"])
    df = raw[~raw["Document Type"].isin(drop_types)].copy()

    df = df.rename(columns={
        "Title": "title", "Year": "year", "Source title": "source_title",
        "Cited by": "cited_by", "DOI": "doi", "Link": "link", "Abstract": "abstract",
        "Author Keywords": "author_keywords", "Index Keywords": "index_keywords",
        "Document Type": "doc_type", "EID": "eid", "ISSN": "issn",
        "Author(s) ID": "author_ids", "Authors": "authors_short"})
    df["year"] = pd.to_numeric(df["year"], errors="coerce").astype("Int64")
    df["cited_by"] = pd.to_numeric(df["cited_by"].replace("", "0"), errors="coerce") \
        .fillna(0).astype(int)
    for col in ("title", "abstract", "author_keywords", "index_keywords", "source_title"):
        df[col] = df[col].astype(str).str.strip()
    # Scopus marks a missing abstract with this placeholder.
    df.loc[df["abstract"].str.startswith("[No abstract available]"), "abstract"] = ""
    df["scopus_ids"] = df["author_ids"].map(
        lambda s: [x.strip() for x in s.split(";") if x.strip()])
    df["n_authors"] = df["scopus_ids"].map(len).clip(lower=1)

    # Map each paper to the CoS faculty on it (one Scopus ID may map to 2 people).
    by_scopus: dict[str, list[str]] = {}
    for fid, sid in zip(authors["faculty_id"], authors["scopus_id"]):
        by_scopus.setdefault(sid, []).append(fid)
    df["faculty_ids"] = df["scopus_ids"].map(
        lambda ids: sorted({f for sid in ids for f in by_scopus.get(sid, [])}))
    df = df[df["faculty_ids"].map(len) > 0]
    df = df.drop_duplicates("eid").set_index("eid", drop=False)
    df.index.name = None

    pub_faculty = df["faculty_ids"].to_dict()
    faculty_pubs: dict[str, list[str]] = {}
    for eid, fids in pub_faculty.items():
        for f in fids:
            faculty_pubs.setdefault(f, []).append(eid)
    for f in faculty_pubs:
        faculty_pubs[f].sort()
    keep = ["eid", "title", "year", "source_title", "cited_by", "doi", "link", "abstract",
            "author_keywords", "index_keywords", "doc_type", "issn", "n_authors",
            "faculty_ids", "authors_short"]
    return df[keep].sort_index(), pub_faculty, faculty_pubs


def load_faculty_data() -> FacultyData:
    authors = load_authors()
    pubs, pub_faculty, faculty_pubs = load_publications(authors)
    authors["n_pubs"] = authors["faculty_id"].map(lambda f: len(faculty_pubs.get(f, [])))
    return FacultyData(authors=authors, pubs=pubs, pub_faculty=pub_faculty,
                       faculty_pubs=faculty_pubs)
