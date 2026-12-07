"""Deterministic team selection: beam search over teams, roles, guardrails.

"Score the hard constraints with code, not the model" (Module 4).

Teams are ranked LEXICOGRAPHICALLY (requirement 10, "every area covered"):
  1. n_covered(T): how many of the solicitation's areas the team COVERS (some member has
     >= 2 papers above the cosine threshold for it) — more is always better;
  2. J(T) = c * coverage(T) + s * mean_{f in T} [strength(f) * rel(f)] + h * cohesion(T),
     coverage(T) = (1/|A|) * sum_a max_{f in T} rel(f, a)   (soft relevance).
Taking the MAX over members per area means a second expert on an already-covered area
adds nothing to coverage — redundancy is penalised automatically.

Hard rules (a team violating any is never proposed): a PI-eligible member; one member
from each required department; at most `max_per_department` from any one department;
role overrides only for eligible people; locked members kept, excluded members out.

Size: the SMALLEST size at which the team covers every coverable area (or as many as the
size limit allows), then grow only while J still improves by >= 5% (parsimony).

Search: beam search (width B) grows teams one member at a time from the locked members.
Every comparison sorts by (-n_covered, -round(J, 9), sorted member ids), and teams are
deduped as sorted tuples, so the same inputs ALWAYS produce the same team
(requirements 10 and 16).

Guardrail: only candidates who COVER at least one area (>= 2 papers above tau) may be
proposed. If fewer than `min_viable_candidates` qualify, the result is "no_match" and
the LLM is never called — no plausible-looking team is invented from weak evidence (requirement 19).
"""
from __future__ import annotations

import hashlib
import json

from ..faculty.graph import cohesion, collaborators_in
from .models import Candidate, Evidence, TeamConstraints, TeamMember, TeamResult

ROLE_ORDER = {"PI": 0, "Co-PI": 1, "Senior Personnel": 2}


def display_name(name: str) -> str:
    """'Chen, Ya-Yun' -> 'Ya-Yun Chen' (the CSV stores 'Last, First')."""
    if "," in name:
        last, first = [x.strip() for x in name.split(",", 1)]
        return f"{first} {last}"
    return name


def ordinal(n: int) -> str:
    suffix = "th" if 10 <= n % 100 <= 20 else {1: "st", 2: "nd", 3: "rd"}.get(n % 10, "th")
    return f"{n}{suffix}"


def scoring_hash(cfg: dict, areas: list[str], constraints: TeamConstraints) -> str:
    c = constraints.model_dump()
    if not c.get("require_nsf"):
        c.pop("require_nsf", None)       # keep hashes of teams built before the field existed
    blob = json.dumps({"cfg": cfg, "areas": areas, "c": c}, sort_keys=True, default=str)
    return hashlib.sha256(blob.encode()).hexdigest()[:12]


def objective(team: tuple[str, ...], cands: dict[str, Candidate], areas: list[str],
              counts: dict[str, int], cfg: dict) -> tuple[float, dict[str, float]]:
    w = cfg["objective"]
    members = [cands[f] for f in team]
    cov = sum(max(m.areas[a].rel for m in members) for a in areas) / len(areas) if areas else 0.0
    # Relevance-weighted strength: productivity only counts in proportion to how
    # relevant the member is, so a strong-but-off-topic member never beats a relevant one.
    strength = sum(m.strength * m.overall_rel for m in members) / len(members) if members else 0.0
    coh = cohesion(team, counts)
    parts = {"coverage": round(cov, 6), "strength": round(strength, 6),
             "cohesion": round(coh, 6)}
    j = w["coverage"] * cov + w["strength"] * strength + w["cohesion"] * coh
    return round(j, 9), parts


def build_pool(cands: dict[str, Candidate], areas: list[str], locked: list[str],
               cfg: dict) -> list[str]:
    """Top-N per area (so niche areas keep their experts) + top-M overall, capped."""
    t = cfg["team"]
    qualified = [c for c in cands.values() if c.covered_areas]
    chosen: set[str] = set()
    for a in areas:
        ranked = sorted((c for c in qualified if a in c.covered_areas),
                        key=lambda c: (-c.areas[a].rel, c.faculty_id))
        chosen.update(c.faculty_id for c in ranked[:t["pool_per_area"]])
    overall = sorted(qualified, key=lambda c: (-c.overall_rel, c.faculty_id))
    chosen.update(c.faculty_id for c in overall[:t["pool_overall"]])
    capped = sorted(chosen, key=lambda f: (-cands[f].overall_rel, f))[:t["pool_cap"]]
    return sorted(set(capped) | {f for f in locked if f in cands})


def n_covered(team: tuple[str, ...], cands: dict[str, Candidate], areas: list[str]) -> int:
    covered = set().union(*(cands[f].covered_areas for f in team)) if team else set()
    return len(covered & set(areas))


def _dept_ok(team: tuple[str, ...], cands: dict[str, Candidate], cap: int | None,
             locked: tuple[str, ...] = ()) -> bool:
    """At most `cap` members per department (locked members can raise their own
    department's ceiling: an explicit user choice is never silently dropped)."""
    if not cap:
        return True
    counts: dict[str, int] = {}
    for f in team:
        counts[cands[f].dept_code] = counts.get(cands[f].dept_code, 0) + 1
    for d, n in counts.items():
        allowed = max(cap, sum(1 for f in locked if cands[f].dept_code == d))
        if n > allowed:
            return False
    return True


def _has_pi(team: tuple[str, ...], cands: dict[str, Candidate],
            required_depts: tuple[str, ...] = ()) -> bool:
    """Hard validity: a PI-eligible member, and one member from each required dept."""
    if not any(cands[f].pi_eligible for f in team):
        return False
    present = {cands[f].dept_code for f in team}
    return all(d in present for d in required_depts)


def beam_search(pool: list[str], cands: dict[str, Candidate], areas: list[str],
                counts: dict[str, int], cfg: dict, *, locked: list[str], k_min: int,
                k_max: int, fixed_size: bool, required_depts: tuple[str, ...] = (),
                dept_cap: int | None = None) -> tuple[tuple[str, ...] | None, dict]:
    """Return (best team, info). Grows teams level by level keeping the B best."""
    t = cfg["team"]
    width = t["beam_width"]
    start = tuple(sorted(f for f in locked if f in cands))

    def key(team: tuple[str, ...], j: float) -> tuple:
        return (-n_covered(team, cands, areas), -j, team)

    def n_required(team: tuple[str, ...]) -> int:
        return len({cands[f].dept_code for f in team} & set(required_depts))

    def valid(team: tuple[str, ...]) -> bool:
        return _has_pi(team, cands, required_depts) and _dept_ok(team, cands, dept_cap, start)

    beam = [start]
    best_by_k: dict[int, tuple[tuple[str, ...], float, int] | None] = {}
    if start:
        j, _ = objective(start, cands, areas, counts, cfg)
        best_by_k[len(start)] = (start, j, n_covered(start, cands, areas)) \
            if valid(start) else None
    for k in range(len(start) + 1, k_max + 1):
        scored: dict[tuple[str, ...], float] = {}
        for team in beam:
            for f in pool:
                if f in team:
                    continue
                cand = tuple(sorted(team + (f,)))
                # prune department-cap violations early: they can never become valid
                if cand not in scored and _dept_ok(cand, cands, dept_cap, start):
                    scored[cand] = objective(cand, cands, areas, counts, cfg)[0]
        if not scored:
            break
        ranked = sorted(scored.items(), key=lambda x: key(x[0], x[1]))
        beam = [team for team, _ in ranked[:width]]
        if required_depts:
            # The B best teams can all lack a required department (its experts are often
            # weaker on the areas), and then no valid team is found at ANY size. Also keep
            # the B best that include the most required departments. Without required
            # departments this branch never runs, so ordinary teams are unchanged.
            by_req = sorted(scored.items(), key=lambda x: (-n_required(x[0]),) + key(*x))
            beam = sorted(set(beam) | {team for team, _ in by_req[:width]},
                          key=lambda team: key(team, scored[team]))
        best = next(((team, j) for team, j in ranked if valid(team)), None)
        best_by_k[k] = (best[0], best[1], n_covered(best[0], cands, areas)) if best else None

    sizes = sorted(k for k, v in best_by_k.items() if v is not None and k >= min(k_min, k_max))
    chosen_k = None
    if sizes:
        if fixed_size:
            chosen_k = max(sizes)
        else:
            # 1) smallest size reaching the best achievable coverage (hard rule) ...
            max_cov = max(best_by_k[k][2] for k in sizes)
            chosen_k = next(k for k in sizes if best_by_k[k][2] == max_cov)
            # 2) ... then grow only while J still improves by >= marginal_gain_stop
            for k in sizes:
                if k <= chosen_k:
                    continue
                prev = best_by_k[chosen_k][1]
                if best_by_k[k][2] < max_cov or best_by_k[k][1] - prev < \
                        t["marginal_gain_stop"] * prev:
                    break
                chosen_k = k
    info = {"best_by_size": {k: (round(v[1], 4) if v else None) for k, v in best_by_k.items()},
            "covered_by_size": {k: (v[2] if v else None) for k, v in best_by_k.items()},
            "chosen_size": chosen_k}
    if chosen_k is None:
        return None, info
    return best_by_k[chosen_k][0], info


def exhaustive_best(pool: list[str], cands, areas, counts, cfg, k: int):
    """Reference implementation used by tests: brute force over all k-subsets."""
    from itertools import combinations
    best = None
    for team in combinations(sorted(pool), k):
        if not _has_pi(team, cands):
            continue
        j = objective(team, cands, areas, counts, cfg)[0]
        key = (-n_covered(team, cands, areas), -j, team)
        if best is None or key < best[2]:
            best = (team, j, key)
    return best[:2] if best else None


def pi_score(c: Candidate) -> float:
    """Who leads: overall relevance to the solicitation, scaled by strength."""
    return round(c.overall_rel * (0.5 + 0.5 * c.strength), 9)


def role_reasons(team: TeamResult, max_co_pis: int) -> dict[str, str]:
    """Why each member has their role, in words, by the rule assign_roles applies. Built
    from the stored team, so it also explains teams saved before it existed."""
    members = team.members
    overrides = team.constraints.role_overrides
    eligible = sorted((m for m in members if m.candidate.pi_eligible),
                      key=lambda m: (-pi_score(m.candidate), m.faculty_id))
    scores = ", ".join(f"{display_name(m.candidate.name)} {pi_score(m.candidate):.2f}"
                       for m in eligible)
    led = {m.candidate.primary_area for m in members if m.role in ("PI", "Co-PI")}
    out = {}
    for m in members:
        c, name = m.candidate, display_name(m.candidate.name)
        if overrides.get(m.faculty_id) == m.role:
            out[m.faculty_id] = f"{name} is {m.role} because you set that role."
        elif m.role == "PI":
            out[m.faculty_id] = (
                f"{name} is PI because the PI is the PI-eligible member with the highest PI "
                f"score, which is relevance to the solicitation's areas × (0.5 + 0.5 × "
                f"strength). {name}: relevance {c.overall_rel:.2f}, strength "
                f"{c.strength:.2f}. PI scores: {scores}.")
        elif m.role == "Co-PI":
            out[m.faculty_id] = (
                f"{name} is Co-PI: PI-eligible, and their main area (“{c.primary_area}”) is "
                f"not led by the PI or another co-PI. A team has at most {max_co_pis} co-PIs, "
                f"taken in PI-score order.")
        elif not c.pi_eligible:
            out[m.faculty_id] = (f"{name} is Senior Personnel: a {c.rank} appointment is not "
                                 f"PI-eligible.")
        elif not c.covered_areas:
            out[m.faculty_id] = (f"{name} is Senior Personnel: they cover none of the areas "
                                 f"strongly enough to lead one.")
        elif c.primary_area in led:
            out[m.faculty_id] = (f"{name} is Senior Personnel: their main area "
                                 f"(“{c.primary_area}”) is already led by the PI or a co-PI.")
        else:
            out[m.faculty_id] = (f"{name} is Senior Personnel: the {max_co_pis} co-PI places "
                                 f"went to members with higher PI scores.")
    return out


def assign_roles(team: tuple[str, ...], cands: dict[str, Candidate], cfg: dict,
                 overrides: dict[str, str] | None = None) -> dict[str, str]:
    """PI = best PI-eligible member by relevance x strength; up to N co-PIs who each
    lead a DIFFERENT primary area; everyone else is senior personnel. Postdocs and
    instructional ranks are never PI/co-PI (they are not PI-eligible).

    `overrides` (requirement 7, "change roles") are applied FIRST; the remaining roles
    are filled by the same rule. An override to PI/Co-PI for a non-eligible person is
    ignored here (the router already refuses it with an explanation)."""
    overrides = {f: r for f, r in (overrides or {}).items()
                 if f in team and (r == "Senior Personnel" or cands[f].pi_eligible)}
    ordered = sorted(team, key=lambda f: (-pi_score(cands[f]), f))
    roles: dict[str, str] = {f: "Senior Personnel" for f in team}
    roles.update(overrides)
    has_pi = any(r == "PI" for r in overrides.values())
    if sum(r == "PI" for r in overrides.values()) > 1:     # only one PI: keep the first
        for f in sorted(f for f, r in overrides.items() if r == "PI")[1:]:
            roles[f] = "Co-PI"
    free = [f for f in ordered if cands[f].pi_eligible and f not in overrides]
    if not has_pi and free:
        roles[free.pop(0)] = "PI"
    elif not has_pi:
        # Every PI-eligible member has a non-PI role the user set. A team still needs a PI
        # (hard rule), so the best of them leads; select_team says the request was overridden.
        lead = next((f for f in ordered if cands[f].pi_eligible), None)
        if lead is not None:
            roles[lead] = "PI"
    used_areas = {cands[f].primary_area for f in team if roles[f] in ("PI", "Co-PI")}
    co = sum(1 for f in team if roles[f] == "Co-PI")
    for f in free:
        if co >= cfg["team"]["max_co_pis"]:
            break
        c = cands[f]
        if c.covered_areas and c.primary_area not in used_areas:
            roles[f] = "Co-PI"
            used_areas.add(c.primary_area)
            co += 1
    return roles


def _reasons(c: Candidate, team: list[str], cands: dict[str, Candidate],
             counts: dict[str, int], role_override: str | None = None) -> list[str]:
    """Plain-language, code-generated facts. Every number here is computed, never
    written by the model (issue 9: exact computation)."""
    out = [f"Role set to {role_override} at your request"] if role_override else []
    for a in c.covered_areas[:3]:
        fit = c.areas[a]
        out.append(f"Covers “{a}”: {fit.n_support} supporting papers "
                   f"(best match {fit.best_cosine:.2f})")
    if not c.covered_areas:
        out.append("Added by you; no strong publication evidence for the solicitation's areas")
    m = c.metrics
    if m.get("h5_index") is not None:
        pct = round(100 * c.strength_parts["h5_pct_within_band"])
        band = "instructional-track" if c.rank_band == "instructional" else f"{c.rank_band}-career"
        out.append(f"H5 index {m['h5_index']:.0f}, {ordinal(pct)} percentile among "
                   f"{band} peers")
    if m.get("top_journal_quartile_pct") is not None:
        out.append(f"{m['top_journal_quartile_pct']:.0f}% of output in top-quartile journals")
    for other, n in sorted(collaborators_in(team, c.faculty_id, counts).items()):
        out.append(f"Has co-authored {n} paper{'s' if n != 1 else ''} with "
                   f"{display_name(cands[other].name)}")
    out.extend(c.flags)
    return out


def assemble_evidence(team: list[str], roles: dict[str, str], cands: dict[str, Candidate],
                      pubs, per_member: int = 4) -> tuple[list[Evidence], dict[str, list[str]]]:
    """Pick each member's top papers (2 per covered area, max `per_member`) and number
    them E1..En deterministically. Small, focused packets avoid context stuffing."""
    evidence: list[Evidence] = []
    by_member: dict[str, list[str]] = {}
    n = 0
    for f in team:
        c = cands[f]
        seen: list[str] = []
        areas = c.covered_areas or ([c.primary_area] if c.primary_area else [])
        for a in areas:
            for eid in c.areas[a].eids[:2]:
                if eid not in seen and len(seen) < per_member:
                    seen.append(eid)
                    row = pubs.loc[eid]
                    n += 1
                    ev_id = f"E{n}"
                    abstract = row["abstract"] or ""
                    year = row["year"]
                    evidence.append(Evidence(
                        id=ev_id, eid=eid, faculty_id=f, area=a, title=row["title"],
                        year=int(year) if year is not None and str(year) != "<NA>" else None,
                        venue=row["source_title"], doi=row["doi"], link=row["link"],
                        cosine=0.0, weight=0.0, cited_by=int(row["cited_by"]),
                        snippet=(abstract[:400] + "…") if len(abstract) > 400 else abstract))
                    by_member.setdefault(f, []).append(ev_id)
    return evidence, by_member


def select_team(*, opp_id: str, areas: list[str], cands: dict[str, Candidate],
                constraints: TeamConstraints, counts: dict[str, int], pubs, cfg: dict,
                best_cosines: dict[str, float],
                size_bounds: tuple[int | None, int | None] | None = None) -> TeamResult:
    t = cfg["team"]
    lo, hi = size_bounds or (None, None)   # limits stated in the solicitation, if any
    result = TeamResult(status="no_match", opp_id=opp_id, areas=areas,
                        constraints=constraints, scoring_hash=scoring_hash(cfg, areas, constraints),
                        best_cosines=best_cosines)
    locked = [f for f in constraints.locked if f in cands]
    # Enforce hard constraints here too (defence in depth: build_candidates already
    # filters, but the selector must never trust its input to be pre-filtered).
    inc, exc = set(constraints.include_departments), set(constraints.exclude_departments)
    banned = set(constraints.excluded) - set(locked)
    cands = {f: c for f, c in cands.items()
             if f in locked or (f not in banned and not c.id_conflict
                                and (not inc or c.dept_code in inc)
                                and c.dept_code not in exc)}
    pool = build_pool(cands, areas, locked, cfg)
    qualified = [f for f in pool if cands[f].covered_areas]
    result.pool_size = len(pool)

    coverable = sorted({a for f in pool for a in cands[f].covered_areas})
    result.uncovered_areas = [a for a in areas if a not in coverable]

    # ---- guardrail: too little evidence -> say so, do not invent a team ----------
    if len(qualified) < t["min_viable_candidates"] and not locked:
        result.messages.append(
            f"No strong match: only {len(qualified)} College of Science faculty member(s) "
            f"have at least {cfg['relevance']['min_supporting_papers']} publications closely "
            f"matching this solicitation's research areas, so no team is proposed. Consider "
            f"partners outside the College of Science, or edit the expertise areas.")
        return result

    if constraints.team_size:
        k_max = max(len(locked), min(constraints.team_size, len(pool)))
        k_min, fixed = k_max, True
    else:
        target = min(max(len(coverable), t["default_min_size"]), t["default_max_size"])
        if lo:
            target = max(target, lo)
        if hi:
            target = min(target, hi)
        k_max = max(len(locked), min(target, len(pool)))
        k_min = min(max(t["default_min_size"], lo or 0), len(pool))
        if hi:
            k_min = min(k_min, hi)
        fixed = False

    dept_cap = constraints.max_per_department or t.get("max_per_department")
    required = tuple(sorted(constraints.require_departments))
    if required:
        # make sure each required department has its best qualified people in the pool
        for d in required:
            best_d = sorted((c for c in cands.values() if c.dept_code == d and c.covered_areas),
                            key=lambda c: (-c.overall_rel, c.faculty_id))[:t["pool_per_area"]]
            pool = sorted(set(pool) | {c.faculty_id for c in best_d})
        k_max = max(k_max, min(len(pool), len(locked) + len(required)))
    result.pool_ids = sorted(pool)
    team, info = beam_search(pool, cands, areas, counts, cfg, locked=locked, k_min=k_min,
                             k_max=k_max, fixed_size=fixed, required_depts=required,
                             dept_cap=dept_cap)
    if team is None:
        # Name the actual cause when code can tell (a vague "A or B or C" is no help).
        missing = [d for d in required if not any(c.dept_code == d and c.covered_areas
                                                  for c in cands.values())]
        if missing:
            label = {c.dept_code: c.department for c in cands.values()}
            why = ("no " + " or ".join(label.get(d, d.replace("_", " ").title())
                                       for d in missing)
                   + f" faculty member has at least {cfg['relevance']['min_supporting_papers']}"
                   " strongly matching publications for this solicitation's areas")
        elif not any(cands[f].pi_eligible for f in pool):
            why = "none of the qualifying candidates holds a PI-eligible appointment"
        else:
            why = "no combination of the qualifying candidates satisfies every rule at once"
            if dept_cap:
                why += f" (including at most {dept_cap} per department)"
        result.messages.append(f"No valid team under the current constraints: {why}.")
        return result

    roles = assign_roles(team, cands, cfg, constraints.role_overrides)
    for f, want in sorted(constraints.role_overrides.items()):
        if f not in roles or roles[f] == want:
            continue
        if want != "Senior Personnel" and not cands[f].pi_eligible:
            why = "they don't hold a PI-eligible appointment"
        elif roles[f] == "PI":
            why = "a team needs a PI, and no other member can be one"
        else:
            why = "a team has only one PI"
        result.messages.append(f"{display_name(cands[f].name)} is {roles[f]}, not {want} as "
                               f"you asked: {why}.")
    ordered = sorted(team, key=lambda f: (ROLE_ORDER[roles[f]], -cands[f].overall_rel, f))
    evidence, ev_by_member = assemble_evidence(ordered, roles, cands, pubs)
    j, parts = objective(team, cands, areas, counts, cfg)
    for f in ordered:
        c = cands[f]
        alts = sorted((o for o in qualified if o not in team
                       and c.primary_area in cands[o].covered_areas),
                      key=lambda o: (-cands[o].areas[c.primary_area].rel, o))[:3]
        result.members.append(TeamMember(
            faculty_id=f, role=roles[f], candidate=c,
            reasons=_reasons(c, list(team), cands, counts,
                             constraints.role_overrides.get(f) if roles[f] ==
                             constraints.role_overrides.get(f) else None),
            evidence_ids=ev_by_member.get(f, []),
            collaborators=collaborators_in(list(team), f, counts), alternates=alts))
    result.evidence = evidence
    result.objective, result.objective_parts = j, parts
    team_cov = set().union(*(cands[f].covered_areas for f in team))
    result.team_gaps = [a for a in areas if a in coverable and a not in team_cov]
    want = constraints.team_size
    if not fixed:
        size_msg = (f"Team size {len(team)}: covers {len(team_cov & set(areas))} of "
                    f"{len(areas)} areas (areas covered by size: {info['covered_by_size']})")
    elif len(team) == want:
        size_msg = f"Team size fixed at {want} by you"
    elif len(team) > want:
        size_msg = (f"Team size is {len(team)}, not the {want} you asked for: " + (
            f"it keeps all {len(locked)} members you chose to keep" if len(locked) >= len(team)
            else "it needs a member from each required department"))
    else:
        size_msg = (f"Team size is {len(team)}, not the {want} you asked for: not enough "
                    f"qualified College of Science faculty fit the current rules")
    result.messages.append(size_msg)
    if result.uncovered_areas:
        result.messages.append(
            "Gap: no College of Science faculty showed strong publication evidence for "
            + "; ".join(result.uncovered_areas)
            + ". Consider a collaborator from another college or institution.")
    if result.team_gaps:
        result.messages.append(
            "Gap: College of Science faculty could cover "
            + "; ".join(result.team_gaps)
            + f", but not within the current team size of {len(team)}"
            + (f" and the limit of {dept_cap} per department" if dept_cap else "")
            + ". Increase the team size or swap a member to cover it.")
    covered_share = len(team_cov & set(areas)) / len(areas) if areas else 0
    result.status = "ok" if covered_share >= 0.5 else "partial"
    if result.status == "partial":
        result.messages.append("Partial match: the team covers fewer than half of the "
                               "solicitation's expertise areas.")
    return result
