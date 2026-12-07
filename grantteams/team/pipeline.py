"""The build-a-team workflow: a FIXED sequence owned by code, not by the model.

    analyze (LLM, frozen) -> retrieve -> score -> select -> narrate (LLM) -> verify
                                                                      \\-> repair once
                                                                       \\-> template

Agency level: deterministic workflow (README, "parsimonious design"). The model is
called at most 3 times per build (analyze is usually a cache/profile hit, narrate, and
at most one repair), and never decides what happens next. Steps 2-4 involve no model at
all, so the same profile + constraints + data + scoring config always yield the
identical team.
"""
from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass, field

from ..config import load_scoring_config
from ..faculty.funding import FundingUnavailable, NSFAwards
from ..faculty.index import FacultyIndex
from ..llm import LLMClient, LLMOutputError, LLMUnavailable
from ..tracing import Budget, BudgetExceeded
from . import analyze as analyze_mod
from .models import Explanation, ProfileRecord, TeamConstraints, TeamResult
from ..export import log_build
from .narrate import narrate, template_hash, template_narrative
from .retrieve import effective_areas, retrieve_for_areas
from .score import build_candidates
from .select import select_team
from .verify import verify


Progress = Callable[[str, str], None]   # (step id, human-readable message)


def _say(progress: Progress | None, step: str, message: str) -> None:
    """Report a pipeline step to the UI (step indicators, ui-ux-pro-max: Progress
    Indicators). Never lets a UI error break a build."""
    if progress is not None:
        try:
            progress(step, message)
        except Exception:
            pass


def profile_size_bounds(profile: ProfileRecord | None) -> tuple[int | None, int | None]:
    """Team-size limits STATED in the solicitation (extracted by the analyze step),
    validated in code: ignored unless 1 <= min <= max <= 8."""
    if profile is None:
        return None, None
    lo, hi = profile.profile.min_team_size, profile.profile.max_team_size
    lo = lo if isinstance(lo, int) and 1 <= lo <= 8 else None
    hi = hi if isinstance(hi, int) and 1 <= hi <= 8 else None
    if lo and hi and lo > hi:
        return None, None
    return lo, hi


@dataclass
class BuildOutput:
    team: TeamResult
    explanation: Explanation | None
    profile: ProfileRecord
    usage: dict = field(default_factory=dict)
    elapsed_s: float = 0.0


class TeamPipeline:
    def __init__(self, index: FacultyIndex, llm: LLMClient | None, cfg: dict | None = None,
                 log_source: str = "app", funding: NSFAwards | None = None):
        self.index = index
        self.llm = llm
        self.cfg = cfg or load_scoring_config()
        self.log_source = log_source
        self.funding = funding or NSFAwards()   # used only for "NSF experience" requests

    # ---- helpers -------------------------------------------------------------------
    @property
    def dept_names(self) -> dict[str, str]:
        a = self.index.authors
        return dict(zip(a["dept_code"], a["department"]))

    @property
    def names(self) -> dict[str, str]:
        return self.index.authors["name"].to_dict()

    def describe_constraints(self, c: TeamConstraints) -> list[str]:
        return c.describe(self.dept_names, self.names)

    # ---- pure code: retrieve + score + select ----------------------------------------
    def select(self, opp_id: str, profile_areas: list[str], constraints: TeamConstraints,
               size_bounds: tuple[int | None, int | None] | None = None,
               progress: Progress | None = None) -> TeamResult:
        areas = effective_areas(profile_areas, constraints)
        if not areas:
            return TeamResult(status="no_match", opp_id=opp_id, areas=[],
                              constraints=constraints,
                              messages=["There are no expertise areas to search for. Add at "
                                        "least one."])
        _say(progress, "retrieve", f"Searching {self.index.manifest['n_publications']:,} "
                                   f"papers for {len(areas)} expertise areas")
        hits, best = retrieve_for_areas(self.index, areas, constraints, self.cfg)
        _say(progress, "select", "Scoring faculty and choosing the team (code, hard rules)")
        cands = build_candidates(self.index, areas, hits, constraints, self.cfg)
        locked = set(constraints.locked)
        unmet = [d for d in sorted(constraints.require_departments)
                 if not any(c.dept_code == d and (c.covered_areas or f in locked)
                            for f, c in cands.items())]
        if unmet:
            # A required department's experts can all rank below other departments' papers.
            # Search it on its own, but only then: always doing so would give it deeper
            # evidence than every candidate it is compared with.
            hits, best = retrieve_for_areas(self.index, areas, constraints, self.cfg,
                                            extra_departments=unmet)
            cands = build_candidates(self.index, areas, hits, constraints, self.cfg)
        awards: dict[str, list[dict]] = {}
        note = ""
        if constraints.require_nsf:
            # Hard rule applied in CODE before selection: new (non-kept) members must hold
            # NSF awards at VT. Only the strongest qualified candidates are looked up
            # (bounded API cost); kept members are looked up too, for display.
            _say(progress, "select", "Checking NSF award records (NSF Award Search API)")
            locked = set(constraints.locked)
            top = sorted((c for f, c in cands.items() if f not in locked and c.covered_areas),
                         key=lambda c: (-c.overall_rel, c.faculty_id))
            top = top[:self.cfg["team"]["nsf_lookup_pool"]]
            names = {c.faculty_id: c.name for c in top} | {
                f: cands[f].name for f in locked if f in cands}
            try:
                awards = self.funding.awards_many(names)
            except FundingUnavailable as exc:
                return TeamResult(status="no_match", opp_id=opp_id, areas=areas,
                                  constraints=constraints, messages=[
                                      f"Couldn't check NSF experience: {exc}. Try again, or "
                                      f"type “start over” to drop the NSF requirement."])
            funded = {f for f, a in awards.items() if a}
            n_top = sum(1 for c in top if c.faculty_id in funded)
            cands = {f: c for f, c in cands.items() if f in locked or f in funded}
            note = (f"NSF requirement: {n_top} of the {len(top)} strongest qualified candidates "
                    f"hold NSF awards at Virginia Tech as PI or co-PI (source: NSF Award "
                    f"Search API, cached). New members were chosen only from them.")
        team = select_team(opp_id=opp_id, areas=areas, cands=cands, constraints=constraints,
                           counts=self.index.coauthors, pubs=self.index.pubs, cfg=self.cfg,
                           best_cosines=best, size_bounds=size_bounds)
        if constraints.require_nsf:
            team.funding = {f: awards[f] for f in team.member_ids if awards.get(f)}
            team.messages.insert(0, note)
            if team.status == "no_match" and not n_top:
                team.messages.append("None of the strongest qualified candidates holds an NSF "
                                     "award at Virginia Tech, so no one can fill the slot.")
        return team

    # ---- LLM: explain + verify (bounded) -------------------------------------------
    def explain(self, team: TeamResult, solicitation_text: str, template: str,
                constraints: TeamConstraints, budget: Budget | None = None,
                progress: Progress | None = None) -> Explanation:
        if not team.members:
            raise ValueError("cannot explain an empty team")
        desc = self.describe_constraints(constraints)
        notes: list[str] = []
        if self.llm is None or not self.llm.available:
            return Explanation(source="template", narrative=template_narrative(team),
                               notes=["The LLM is not configured, so this is the program's "
                                      "own explanation (degraded mode)."])
        errors: list[str] = []
        try:
            _say(progress, "explain", "Writing the explanation (LLM)")
            first = narrate(self.llm, team, template, solicitation_text, desc, budget=budget)
            _say(progress, "verify", "Fact-checking the explanation against the cited papers")
            errors = verify(first, team, self.index.authors, solicitation=solicitation_text)
            if not errors:
                return Explanation(source="llm", narrative=first)
            notes.append(f"The fact checker found {len(errors)} problem(s), so the model was "
                         f"asked for one repair.")
            _say(progress, "repair", f"The fact checker found {len(errors)} problem(s). "
                                     f"Asking the model for one repair")
            fixed = narrate(self.llm, team, template, solicitation_text, desc, budget=budget,
                            repair_errors=errors, previous=first)
            errors2 = verify(fixed, team, self.index.authors, solicitation=solicitation_text)
            if not errors2:
                return Explanation(source="llm-repaired", narrative=fixed,
                                   verification_errors=errors, notes=notes)
            notes.append("The repair also failed the fact checker, so the program's own "
                         "explanation is shown in place of the unverified text.")
            return Explanation(source="template", narrative=template_narrative(team),
                               verification_errors=errors2, notes=notes)
        except (LLMUnavailable, LLMOutputError, BudgetExceeded) as exc:
            notes.append(f"Skipped the LLM step ({type(exc).__name__}: {str(exc)[:160]}), so "
                         f"this is the program's own explanation.")
            return Explanation(source="template", narrative=template_narrative(team),
                               verification_errors=errors, notes=notes)

    # ---- full build -----------------------------------------------------------------
    def build(self, record: dict, constraints: TeamConstraints, template: str, *,
              profile: ProfileRecord | None = None, explain: bool = True,
              progress: Progress | None = None) -> BuildOutput:
        t0 = time.time()
        mark = len(self.llm.tracer.records) if self.llm else 0
        # Explanation budget per build: narrate + one retry for malformed output + one
        # repair. The analysis has its own one-off budget (3 samples, cached forever).
        budget = Budget(max_calls=3, max_tokens=60_000)
        opp, detail = record["opp"], record.get("detail")
        if profile is None:
            _say(progress, "analyze", "Reading the solicitation (3 passes)")
            profile = analyze_mod.get_profile(opp, detail, self.llm,
                                              phrase_df=self.index.phrase_df)
        team = self.select(opp["id"], profile.profile.expertise_areas, constraints,
                           size_bounds=profile_size_bounds(profile), progress=progress)
        explanation = None
        if explain and team.members:
            text = analyze_mod.solicitation_text(opp, detail)
            explanation = self.explain(team, text, template, constraints, budget=budget,
                                       progress=progress)
        usage, calls, models = {}, [], {}
        if self.llm:
            s = self.llm.settings
            calls = self.llm.tracer.since(mark)
            usage = self.llm.tracer.summary(calls, s.usd_per_m_input, s.usd_per_m_output)
            models = {"smart": s.model, "fast": s.fast_model}
        elapsed = round(time.time() - t0, 2)
        log_build(team=team, explanation=explanation, profile=profile, constraints=constraints,
                  template_hash=template_hash(template), models=models, calls=calls,
                  elapsed_s=elapsed, source=self.log_source)
        return BuildOutput(team=team, explanation=explanation, profile=profile, usage=usage,
                           elapsed_s=elapsed)
