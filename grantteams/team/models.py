"""Typed data contracts for the team-building pipeline.

Two kinds of models live here:
  * LLM output schemas (SolicitationProfile, TeamNarrative, RouterDecision) — kept
    deliberately simple (strings, lists, enums) because the served model's constrained
    decoding handles simple schemas most reliably; lengths are enforced in CODE.
  * Internal results (Candidate, TeamResult, ...) — produced by deterministic code and
    serialised into the session file, so a refreshed browser restores exactly the same
    team (requirement 12).
"""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

Role = Literal["PI", "Co-PI", "Senior Personnel"]


# ------------------------------------------------------------ LLM output schemas ----
class SolicitationProfile(BaseModel):
    """What the solicitation needs (written by the fast model): expertise areas become
    retrieval queries; stated team constraints become validated defaults in code."""
    expertise_areas: list[str] = Field(
        description="3-6 distinct research expertise areas, short noun phrases (2-6 words)")
    keywords: list[str] = Field(description="up to 12 technical terms")
    summary: str = Field(description="one sentence describing the research goal")
    min_team_size: int | None = Field(
        None, description="minimum number of investigators the solicitation REQUIRES, if stated")
    max_team_size: int | None = Field(
        None, description="maximum number of investigators allowed, if stated")
    constraints: list[str] = Field(
        default_factory=list,
        description="up to 5 short team/eligibility rules stated in the solicitation, e.g. "
                    "'PI must hold a faculty appointment'; empty if none are stated")


class MemberNarrative(BaseModel):
    faculty_id: str
    role: str
    contribution: str = Field(description="<= 280 characters, cites evidence as [E#]")
    evidence_ids: list[str]


class TeamNarrative(BaseModel):
    team_summary: str
    members: list[MemberNarrative]
    gaps: list[str]


class RouterDecision(BaseModel):
    """Follow-up message -> one intent with arguments. The model only CLASSIFIES; code
    validates every argument (names and departments are fuzzy-matched against the real
    data) and applies the change."""
    intent: Literal["swap_or_remove", "change_departments", "resize", "add_area",
                    "change_role", "reset", "question", "unclear"]
    remove_people: list[str] = Field(default_factory=list,
                                     description="team members to remove or replace")
    replace: bool = Field(False, description="true if removed people should be replaced")
    add_people: list[str] = Field(default_factory=list,
                                  description="faculty the user explicitly wants added")
    only_departments: list[str] = Field(default_factory=list,
                                        description="restrict the WHOLE team to these")
    require_departments: list[str] = Field(default_factory=list,
                                           description="team must include someone from these")
    exclude_departments: list[str] = Field(default_factory=list)
    team_size: int | None = None
    new_areas: list[str] = Field(default_factory=list)
    role_person: str = Field("", description="team member whose role should change")
    new_role: str = Field("", description="PI, Co-PI or Senior Personnel")
    max_per_department: int | None = None
    require_nsf: bool = Field(False, description="true if the user wants new members with "
                                                 "NSF experience / NSF funding / NSF awards")
    question: str = ""


# ------------------------------------------------------------ pipeline state --------
class ProfileRecord(BaseModel):
    """A FROZEN solicitation profile: computed once, saved to data/profiles/, reused
    until the solicitation text, prompt version or model changes (reproducibility)."""
    opp_id: str
    profile: SolicitationProfile
    source: Literal["llm", "keyword-fallback", "user-edited"]
    text_hash: str
    prompt_version: str
    model: str
    created_at: str


class TeamConstraints(BaseModel):
    """Everything the user can steer. Applied by code, never interpreted by the model."""
    team_size: int | None = None
    include_departments: list[str] = Field(default_factory=list)   # dept codes: ONLY these
    require_departments: list[str] = Field(default_factory=list)   # at least one member each
    exclude_departments: list[str] = Field(default_factory=list)
    locked: list[str] = Field(default_factory=list)                # faculty_ids
    excluded: list[str] = Field(default_factory=list)
    extra_areas: list[str] = Field(default_factory=list)
    removed_areas: list[str] = Field(default_factory=list)
    max_per_department: int | None = None       # None -> config default
    role_overrides: dict[str, Role] = Field(default_factory=dict)  # faculty_id -> role
    # "someone with NSF experience": every NEW (non-kept) member must hold at least one
    # NSF award at Virginia Tech (public NSF Award Search API; see faculty/funding.py)
    require_nsf: bool = False

    def describe(self, dept_names: dict[str, str], names: dict[str, str]) -> list[str]:
        out = []
        if self.team_size:
            out.append(f"team size fixed at {self.team_size}")
        if self.include_departments:
            out.append("only departments: " + ", ".join(
                dept_names.get(d, d) for d in self.include_departments))
        if self.require_departments:
            out.append("must include someone from: " + ", ".join(
                dept_names.get(d, d) for d in self.require_departments))
        if self.exclude_departments:
            out.append("excluding departments: " + ", ".join(
                dept_names.get(d, d) for d in self.exclude_departments))
        if self.locked:
            out.append("must include: " + ", ".join(names.get(f, f) for f in self.locked))
        if self.excluded:
            out.append("must not include: " + ", ".join(names.get(f, f) for f in self.excluded))
        if self.extra_areas:
            out.append("added areas: " + ", ".join(self.extra_areas))
        if self.removed_areas:
            out.append("dropped areas: " + ", ".join(self.removed_areas))
        if self.max_per_department:
            out.append(f"at most {self.max_per_department} per department")
        for fid, role in sorted(self.role_overrides.items()):
            out.append(f"{names.get(fid, fid)} as {role}")
        if self.require_nsf:
            out.append("new members must hold NSF awards at Virginia Tech")
        return out


class Evidence(BaseModel):
    id: str                 # "E1", "E2", ... assigned deterministically
    eid: str                # Scopus EID
    faculty_id: str
    area: str
    title: str
    year: int | None
    venue: str
    doi: str
    link: str
    cosine: float
    weight: float
    cited_by: int
    snippet: str


class AreaFit(BaseModel):
    area: str
    rel: float              # soft-OR relevance in [0, 1]
    n_support: int          # distinct papers with cosine >= tau
    best_cosine: float
    covered: bool
    eids: list[str]         # top supporting papers (by weight)


class Candidate(BaseModel):
    faculty_id: str
    name: str
    department: str
    dept_code: str
    rank: str
    rank_band: str
    pi_eligible: bool
    id_conflict: bool
    strength: float
    strength_parts: dict[str, float]
    overall_rel: float
    areas: dict[str, AreaFit]
    covered_areas: list[str]
    primary_area: str
    metrics: dict[str, float | int | None]
    flags: list[str]


class TeamMember(BaseModel):
    faculty_id: str
    role: Role
    candidate: Candidate
    reasons: list[str]            # code-generated, fact-checked-by-construction
    evidence_ids: list[str]
    collaborators: dict[str, int] # joint (<=25-author) papers with other members
    alternates: list[str]         # next-best faculty_ids for a swap


class TeamResult(BaseModel):
    status: Literal["ok", "partial", "no_match"]
    opp_id: str
    areas: list[str]
    members: list[TeamMember] = Field(default_factory=list)
    uncovered_areas: list[str] = Field(default_factory=list)   # no CoS evidence at all
    team_gaps: list[str] = Field(default_factory=list)         # coverable, not covered by team
    objective: float = 0.0
    objective_parts: dict[str, float] = Field(default_factory=dict)
    evidence: list[Evidence] = Field(default_factory=list)
    messages: list[str] = Field(default_factory=list)
    constraints: TeamConstraints = Field(default_factory=TeamConstraints)
    pool_size: int = 0
    pool_ids: list[str] = Field(default_factory=list)   # who was considered (contestability)
    scoring_hash: str = ""
    best_cosines: dict[str, float] = Field(default_factory=dict)
    # faculty_id -> verified NSF awards at VT; filled only when funding was looked up
    funding: dict[str, list[dict]] = Field(default_factory=dict)

    @property
    def member_ids(self) -> list[str]:
        return [m.faculty_id for m in self.members]

    def signature(self) -> tuple:
        """Identity of a team for reproducibility checks: members + roles."""
        return tuple(sorted((m.faculty_id, m.role) for m in self.members))


class Explanation(BaseModel):
    """The text shown with a team: verified LLM narrative, or the code template."""
    source: Literal["llm", "llm-repaired", "template"]
    narrative: TeamNarrative
    verification_errors: list[str] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)
