"""Paper-level evidence -> faculty-level fit, computed entirely in code.

For each expertise area a of the solicitation and each faculty member f:

    w(paper)  = cosine * recency * authorship                     (one paper's weight)
    rel(f, a) = 1 - prod_{i in top-3}(1 - w_i)                     (soft-OR)

Soft-OR rewards a member with SEVERAL strong papers on the area, but saturates: it
neither lets a prolific author win by volume (a plain sum would) nor lets one lucky
paper decide (a plain max would).

    covers(f, a)  <=>  >= 2 distinct papers with raw cosine >= tau, AND the two
                       independent retrievers agree on at least one of them: it is also
                       a BM25 (keyword) hit for the area, or its cosine is >= tau_strong.
                       One embedding model's opinion alone is weak evidence
                       ("10 Principles", #1/#4): e.g. quasar-outflow papers score 0.46
                       against "atmospheric dynamics" but share no keywords with it.

    strength(f) = 0.50 * H5 percentile within rank band
                + 0.25 * share of output in top-quartile journals
                + 0.25 * mean field-year citation percentile of the RELEVANT papers

All numbers come from config/scoring.yaml; nothing here is decided by a model.
"""
from __future__ import annotations

import math
from collections import defaultdict
from datetime import date

import numpy as np

from ..faculty.index import FacultyIndex, Hit
from .models import AreaFit, Candidate, TeamConstraints


def paper_weight(cosine: float, year, n_authors: int, cfg: dict, ref_year: int) -> float:
    pw = cfg["paper_weight"]
    try:
        y = int(year)
    except (TypeError, ValueError):
        y = 0
    age = max(0, ref_year - y) if y > 0 else 15
    recency = 0.5 ** (age / pw["recency_half_life_years"])
    full = pw["full_credit_authors"]
    authorship = min(1.0, math.log2(1 + full) / math.log2(1 + max(1, n_authors)))
    return max(0.0, cosine) * recency * authorship


def _metric(v):
    if v is None:
        return None
    try:
        if isinstance(v, float) and np.isnan(v):
            return None
    except TypeError:
        return None
    return float(v) if isinstance(v, (float, np.floating)) else int(v) \
        if isinstance(v, (int, np.integer)) else v


def build_candidates(index: FacultyIndex, areas: list[str], hits_by_area: dict[str, list[Hit]],
                     constraints: TeamConstraints, cfg: dict,
                     ref_year: int | None = None) -> dict[str, Candidate]:
    """Aggregate retrieved papers into one Candidate per eligible faculty member."""
    ref_year = ref_year or date.today().year
    rel_cfg = cfg["relevance"]
    tau = rel_cfg["min_cosine"]
    tau_strong = rel_cfg.get("strong_cosine", 1.0)
    need_lexical = rel_cfg.get("require_lexical_agreement", False)
    top_k = rel_cfg["top_papers_per_area"]
    min_support = rel_cfg["min_supporting_papers"]
    sw = cfg["strength"]

    authors = index.authors
    pubs = index.pubs
    locked = set(constraints.locked)
    excluded = set(constraints.excluded)
    inc = set(constraints.include_departments)
    exc = set(constraints.exclude_departments)

    def eligible(fid: str) -> bool:
        if fid in locked:
            return True                      # a user's explicit choice always wins
        if fid in excluded:
            return False
        a = authors.loc[fid]
        if a["id_conflict"]:
            return False                     # unattributable publications
        if inc and a["dept_code"] not in inc:
            return False
        if exc and a["dept_code"] in exc:
            return False
        return True

    # area -> fid -> [(weight, cosine, eid)]; lexical[area] = eids that BM25 also found
    per: dict[str, dict[str, list]] = defaultdict(lambda: defaultdict(list))
    lexical: dict[str, set[str]] = {a: {h.eid for h in hs if h.bm25_rank is not None}
                                    for a, hs in hits_by_area.items()}
    for area, hits in hits_by_area.items():
        for h in hits:
            if h.cosine is None or math.isnan(h.cosine):
                continue
            row = pubs.loc[h.eid]
            w = paper_weight(h.cosine, row["year"], int(row["n_authors"]), cfg, ref_year)
            for fid in index.pub_faculty.get(h.eid, []):
                if fid in authors.index and eligible(fid):
                    per[area][fid].append((w, h.cosine, h.eid))

    fids = sorted({f for area in per for f in per[area]} | {f for f in locked
                                                           if f in authors.index})
    cands: dict[str, Candidate] = {}
    for fid in fids:
        a = authors.loc[fid]
        fits: dict[str, AreaFit] = {}
        relevant_eids: set[str] = set()
        for area in areas:
            lst = sorted(per[area].get(fid, []), key=lambda x: (-round(x[0], 12), x[2]))
            top = lst[:top_k]
            rel = 1.0 - float(np.prod([1.0 - w for w, _, _ in top])) if top else 0.0
            support = sorted({eid for _, c, eid in lst if c >= tau})
            agreed = any(eid in lexical.get(area, set()) or c >= tau_strong
                         for _, c, eid in lst if c >= tau)
            fits[area] = AreaFit(area=area, rel=round(rel, 6), n_support=len(support),
                                 best_cosine=round(max((c for _, c, _ in lst), default=0.0), 4),
                                 covered=len(support) >= min_support
                                 and (agreed or not need_lexical),
                                 eids=[eid for _, _, eid in top])
            relevant_eids.update(eid for _, _, eid in top)
        covered = sorted([ar for ar, fit in fits.items() if fit.covered],
                         key=lambda ar: (-fits[ar].rel, ar))
        overall = float(np.mean([fits[ar].rel for ar in areas])) if areas else 0.0
        cite = float(np.mean([pubs.loc[e, "cite_pct"] for e in relevant_eids])) \
            if relevant_eids else 0.5
        parts = {"h5_pct_within_band": float(a["h5_pct_band"]),
                 "top_journal_quartile": float(a["top_q"]),
                 "relevant_citation_pct": cite}
        strength = sum(sw[k] * v for k, v in parts.items())
        primary = max(areas, key=lambda ar: (fits[ar].rel, ar)) if areas else ""
        cands[fid] = Candidate(
            faculty_id=fid, name=a["name"], department=a["department"],
            dept_code=a["dept_code"], rank=a["rank"], rank_band=a["rank_band"],
            pi_eligible=bool(a["pi_eligible"]), id_conflict=bool(a["id_conflict"]),
            strength=round(strength, 6), strength_parts={k: round(v, 4) for k, v in parts.items()},
            overall_rel=round(overall, 6), areas=fits, covered_areas=covered,
            primary_area=primary,
            metrics={"h_index": _metric(a["h_index"]), "h5_index": _metric(a["h5_index"]),
                     "scholarly_output": _metric(a["scholarly_output"]),
                     "citation_count": _metric(a["citation_count"]),
                     "top_journal_quartile_pct": _metric(a["top_journal_quartile_pct"]),
                     "n_pubs_in_corpus": int(a["n_pubs"])},
            flags=list(a["metric_flags"]))
    return cands
