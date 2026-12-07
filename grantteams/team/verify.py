"""Code verifier for the team explanation (Chain-of-Verification, answered by CODE).

The course's CoVe pattern asks independent check questions against the source data.
Here every check question has an exact, programmatic answer, so the model is never
asked to grade itself (no sycophancy, issue 6). Checks:

  1. membership   the narrative describes exactly the selected members — no additions,
                  no omissions, no duplicates;
  2. roles        each role equals the role assigned by code;
  3. citations    every [E#] cited (inline or in evidence_ids) exists AND belongs to
                  THAT member's evidence packet — no borrowing another person's paper;
  4. grounding    every member cites at least one evidence item (traceability, requirement 9);
  5. numbers      no digits except [E#], years and title numbers of that member's evidence
                  (metrics are shown by code, never restated by the model);
  6. names        no faculty member outside the team is named;
  7. length       contributions <= 400 chars, summary <= 1,200 chars;
  8. support      the content words of each contribution must mostly appear in the
                  titles / abstracts / areas of the papers it cites (a deterministic
                  claim-vs-cited-abstract check, Mitigation 1); the team summary's must
                  appear in the team's papers, areas or the solicitation. This check is HELD OUT of
                  the generation prompt ("10 Principles" #7): the model is never told how
                  support is measured, so it cannot write to the test.

A non-empty error list triggers ONE repair attempt, then the deterministic template.
"""
from __future__ import annotations

import re

import pandas as pd

from .models import TeamNarrative, TeamResult

_CITE_GROUP = re.compile(r"\[(\s*E\d+\s*(?:[,;]\s*E\d+\s*)*)\]")
_NUM = re.compile(r"\d+(?:[.,]\d+)*")


def _cited(text: str) -> list[str]:
    out = []
    for grp in _CITE_GROUP.findall(text or ""):
        out.extend(x.strip() for x in re.split(r"[,;]", grp) if x.strip())
    return out


def _strip_citations(text: str) -> str:
    return _CITE_GROUP.sub(" ", text or "")


def _name_patterns(authors: pd.DataFrame, exclude: set[str]) -> list[tuple[str, re.Pattern]]:
    pats = []
    for fid, name in authors["name"].items():
        if fid in exclude or "," not in name:
            continue
        last, first = [x.strip() for x in name.split(",", 1)]
        first_tok = first.split()[0] if first.split() else ""
        if len(last) < 3 or not first_tok:
            continue
        # "First Last" or "Last, First" — full names only, to avoid false positives on
        # common surnames that also appear in paper titles.
        pats.append((name, re.compile(
            rf"\b({re.escape(first_tok)}\s+(?:\w\.\s+)?{re.escape(last)}|"
            rf"{re.escape(last)},\s*{re.escape(first_tok)})\b", re.I)))
    return pats


_NAME_CACHE: dict[int, list] = {}

# Words that carry no factual content in a contribution ("brings expertise in …").
_GENERIC = set("""about across advance advances advancing also among analyses analysis
analyze apply applying approach approaches area areas based bring brings broad build
building capabilities capability complement complementary complements contribute
contributes contributing contribution core critical deep demonstrated design designs
develop developed developing development directly drawing enable enables enabling
enhance essential establish evidence evidenced expert expertise extensive field fields
focus focused focuses foundational frameworks from including integrate integrates
integrating investigator investigators into lead leading leads lend leverage leverages
make member members methods needs novel offer offers perspective perspectives personnel
pi plus program project projects provide provides providing proposal relevant research
researcher role senior shown skills solicitation solicitation's specific strength
strengths strong study studies support supports team their these this through tools
uses using various with within work works""".split())
_WORD = re.compile(r"[a-z][a-z\-]{3,}")


def _stems(text: str) -> set[str]:
    """Crude, deterministic stems: lowercase words >= 4 letters, first 6 characters."""
    return {w[:6] for w in _WORD.findall((text or "").lower()) if w not in _GENERIC}


def support_ratio(claim: str, evidence_text: str, extra_ok: set[str] = frozenset()) -> tuple[float, list[str]]:
    """Share of the claim's content stems found in the cited evidence (1.0 = all)."""
    claim_stems = _stems(_strip_citations(claim)) - extra_ok
    if not claim_stems:
        return 1.0, []
    ev = _stems(evidence_text)
    missing = sorted(claim_stems - ev)
    return 1 - len(missing) / len(claim_stems), missing


SUPPORT_MIN = 0.5       # calibrated on verified narratives (see README, evaluation)
SUPPORT_MIN_TERMS = 5   # very short contributions are not scored


def verify(narr: TeamNarrative, team: TeamResult, authors: pd.DataFrame,
           check_support: bool = True, solicitation: str = "") -> list[str]:
    errors: list[str] = []
    roles = {m.faculty_id: m.role for m in team.members}
    packets = {m.faculty_id: set(m.evidence_ids) for m in team.members}
    ev = {e.id: e for e in team.evidence}
    # Numbers a member's text may contain: years of, and numbers inside the titles of,
    # that member's OWN evidence (e.g. "COVID-19", "5G networks"). Nothing else.
    years_of = {f: {str(ev[e].year) for e in ids if ev[e].year}
                | {n for e in ids for n in _NUM.findall(ev[e].title)}
                for f, ids in packets.items()}
    all_years = set().union(*years_of.values()) if years_of else set()

    # 1. membership
    seen = [m.faculty_id for m in narr.members]
    for f in sorted(set(seen) - set(roles)):
        errors.append(f"describes faculty_id {f}, who is NOT on the selected team")
    for f in sorted(set(roles) - set(seen)):
        errors.append(f"omits team member faculty_id {f}")
    dups = sorted({f for f in seen if seen.count(f) > 1})
    if dups:
        errors.append(f"describes faculty_id(s) more than once: {', '.join(dups)}")

    for m in narr.members:
        if m.faculty_id not in roles:
            continue
        # 2. roles
        if m.role.strip().lower() != roles[m.faculty_id].lower():
            errors.append(f"{m.faculty_id}: role '{m.role}' differs from the assigned role "
                          f"'{roles[m.faculty_id]}'")
        # 3. citations belong to this member
        cited = set(_cited(m.contribution)) | {e.strip() for e in m.evidence_ids}
        for e in sorted(cited):
            if e not in ev:
                errors.append(f"{m.faculty_id}: cites {e}, which does not exist")
            elif e not in packets[m.faculty_id]:
                errors.append(f"{m.faculty_id}: cites {e}, which is another member's evidence")
        # 4. grounding
        if not (cited & packets[m.faculty_id]) and packets[m.faculty_id]:
            errors.append(f"{m.faculty_id}: contribution cites none of this member's evidence")
        # 5. numbers
        for num in _NUM.findall(_strip_citations(m.contribution)):
            if num not in years_of.get(m.faculty_id, set()):
                errors.append(f"{m.faculty_id}: states the number '{num}', which the "
                              f"application cannot verify (do not write numbers)")
        # 8. support: claims vs the abstracts this member cites (held-out check)
        if check_support:
            own = [ev[e] for e in cited if e in ev and e in packets[m.faculty_id]]
            member = next(x for x in team.members if x.faculty_id == m.faculty_id)
            text = " ".join([e.title + " " + e.snippet + " " + e.area for e in own]
                            + member.candidate.covered_areas)
            name_stems = _stems(member.candidate.name + " " + member.candidate.department
                                + " " + member.candidate.rank)
            ratio, missing = support_ratio(m.contribution, text, name_stems)
            n_terms = len(_stems(_strip_citations(m.contribution)) - name_stems)
            if n_terms >= SUPPORT_MIN_TERMS and ratio < SUPPORT_MIN:
                errors.append(f"{m.faculty_id}: some statements are not supported by the cited "
                              f"papers — describe only what the cited titles and abstracts "
                              f"show (unsupported: {', '.join(missing[:6])})")
        # 7. length
        if len(m.contribution) > 400:
            errors.append(f"{m.faculty_id}: contribution is {len(m.contribution)} characters, "
                          f"over the 400-character maximum (aim for 280)")

    for num in _NUM.findall(_strip_citations(narr.team_summary)):
        if num not in all_years:
            errors.append(f"team_summary states the number '{num}' (do not write numbers)")
    for e in _cited(narr.team_summary):
        if e not in ev:
            errors.append(f"team_summary cites {e}, which does not exist")
    if len(narr.team_summary) > 1200:
        errors.append("team_summary is too long")
    # 8. support, for the summary: against ALL the team's evidence and areas, plus the
    # solicitation (a summary legitimately restates the call's goals)
    if check_support:
        names = _stems(" ".join(m.candidate.name + " " + m.candidate.department + " "
                                + m.candidate.rank for m in team.members))
        corpus = " ".join([e.title + " " + e.snippet + " " + e.area for e in team.evidence]
                          + team.areas + [a for m in team.members
                                          for a in m.candidate.covered_areas] + [solicitation])
        ratio, missing = support_ratio(narr.team_summary, corpus, names)
        n_terms = len(_stems(_strip_citations(narr.team_summary)) - names)
        if n_terms >= SUPPORT_MIN_TERMS and ratio < SUPPORT_MIN:
            errors.append(f"team_summary: some statements are not supported by the team's "
                          f"papers or the solicitation — describe only what they show "
                          f"(unsupported: {', '.join(missing[:6])})")

    # 6. names of non-members
    key = id(authors)
    if key not in _NAME_CACHE:
        _NAME_CACHE.clear()
        _NAME_CACHE[key] = _name_patterns(authors, set())
    text = " ".join([narr.team_summary] + [m.contribution for m in narr.members] + narr.gaps)
    team_names = {m.candidate.name for m in team.members}
    for name, pat in _NAME_CACHE[key]:
        if name not in team_names and pat.search(text):
            errors.append(f"names {name}, who is not on the team")
    return errors
