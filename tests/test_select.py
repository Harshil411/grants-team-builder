"""Deterministic selection: reproducibility, beam vs brute force, constraints, guardrail."""
from __future__ import annotations

import random

from grantteams.team.models import TeamConstraints
from grantteams.team.select import (assign_roles, beam_search, build_pool, exhaustive_best,
                                    objective, select_team)

from .conftest import AREAS


def _select(cands, cfg, pubs, constraints=None):
    return select_team(opp_id="1", areas=AREAS, cands=cands,
                       constraints=constraints or TeamConstraints(), counts={}, pubs=pubs,
                       cfg=cfg, best_cosines={})


def test_same_inputs_same_team(cands, cfg, pubs):
    a = _select(cands, cfg, pubs)
    b = _select(cands, cfg, pubs)
    assert a.signature() == b.signature() and a.objective == b.objective


def test_input_order_does_not_matter(cands, cfg, pubs):
    base = _select(cands, cfg, pubs).signature()
    for seed in range(5):
        items = list(cands.items())
        random.Random(seed).shuffle(items)
        assert _select(dict(items), cfg, pubs).signature() == base


def test_beam_matches_exhaustive(cands, cfg):
    pool = sorted(cands)
    for k in (2, 3, 4):
        team, _ = beam_search(pool, cands, AREAS, {}, cfg, locked=[], k_min=k, k_max=k,
                              fixed_size=True)
        best = exhaustive_best(pool, cands, AREAS, {}, cfg, k)
        assert team == best[0], f"beam disagreed with brute force at k={k}"


def test_team_covers_complementary_areas(cands, cfg, pubs):
    res = _select(cands, cfg, pubs, TeamConstraints(team_size=3))
    covered = {a for m in res.members for a in m.candidate.covered_areas}
    assert covered == set(AREAS)
    # redundancy is not rewarded: f1 and f4 both cover only "area a" strongly
    assert not {"f1", "f4"} <= set(res.member_ids)


def test_locked_and_excluded(cands, cfg, pubs):
    res = _select(cands, cfg, pubs, TeamConstraints(locked=["f6"], excluded=["f1"]))
    assert "f6" in res.member_ids and "f1" not in res.member_ids


def test_postdoc_never_pi(cands, cfg):
    roles = assign_roles(("f5", "f3"), cands, cfg)
    assert roles["f5"] == "Senior Personnel" and roles["f3"] == "PI"


def test_requires_pi_eligible_member(cands, cfg, pubs):
    only_postdoc = {"f5": cands["f5"]}
    res = _select(only_postdoc, cfg, pubs)
    assert not res.members


def test_require_department(cands, cfg, pubs):
    res = _select(cands, cfg, pubs, TeamConstraints(require_departments=["physics"],
                                                    team_size=2))
    assert any(m.candidate.dept_code == "physics" for m in res.members)


def test_no_match_guardrail(cfg, pubs):
    from .conftest import make_candidate
    weak = {"w1": make_candidate("w1", {"area a": 0.1}), "w2": make_candidate("w2", {})}
    res = _select(weak, cfg, pubs)
    assert res.status == "no_match" and not res.members and "No strong match" in res.messages[0]


def test_pool_keeps_niche_area_experts(cands, cfg):
    pool = build_pool(cands, AREAS, [], cfg)
    for a in AREAS:
        assert any(a in cands[f].covered_areas for f in pool)


def test_objective_is_bounded(cands, cfg):
    j, parts = objective(("f1", "f2", "f3"), cands, AREAS, {}, cfg)
    assert 0 <= parts["coverage"] <= 1 and j > 0


def test_evidence_ids_unique_and_owned(cands, cfg, pubs):
    res = _select(cands, cfg, pubs, TeamConstraints(team_size=3))
    ids = [e.id for e in res.evidence]
    assert len(ids) == len(set(ids))
    for m in res.members:
        assert all(next(e for e in res.evidence if e.id == i).faculty_id == m.faculty_id
                   for i in m.evidence_ids)


def test_every_coverable_area_is_covered(cands, cfg, pubs):
    """Requirement 10: the auto-sized team covers all areas that some candidate covers."""
    res = _select(cands, cfg, pubs)
    covered = {a for m in res.members for a in m.candidate.covered_areas}
    assert covered == set(AREAS) and res.team_gaps == []


def test_team_gaps_reported_when_size_too_small(cands, cfg, pubs):
    # a single person cannot cover all three areas -> the missing ones are reported
    res = _select(cands, cfg, pubs, TeamConstraints(team_size=1))
    covered = {a for m in res.members for a in m.candidate.covered_areas}
    assert set(res.team_gaps) == set(AREAS) - covered and res.team_gaps


def test_department_cap_is_hard(cands, cfg, pubs):
    res = _select(cands, cfg, pubs, TeamConstraints(team_size=4, max_per_department=1))
    depts = [m.candidate.dept_code for m in res.members]
    assert len(depts) == len(set(depts))


def test_role_override_applied(cands, cfg):
    roles = assign_roles(("f1", "f2", "f3"), cands, cfg, {"f3": "PI"})
    assert roles["f3"] == "PI" and list(roles.values()).count("PI") == 1


def test_role_override_ignored_when_ineligible(cands, cfg):
    roles = assign_roles(("f5", "f3"), cands, cfg, {"f5": "PI"})
    assert roles["f5"] == "Senior Personnel" and roles["f3"] == "PI"


def test_two_required_departments_find_a_valid_team(cfg, pubs):
    # 12 strong candidates fill every beam slot; the only physics and statistics experts are
    # weak. The beam used to prune every team containing both and report "no valid team".
    from itertools import combinations

    from grantteams.team.select import _dept_ok, _has_pi, n_covered

    from .conftest import make_candidate
    depts = ["mathematics", "chemistry", "biological_sciences", "geosciences"]
    cands = {f"s{i:02d}": make_candidate(f"s{i:02d}", {AREAS[i % 3]: 0.95 - i * 0.01},
                                         dept=depts[i % 4], strength=0.8) for i in range(12)}
    cands["p1"] = make_candidate("p1", {"area a": 0.31}, dept="physics", strength=0.1)
    cands["t1"] = make_candidate("t1", {"area b": 0.31}, dept="statistics", strength=0.1)
    need = ("physics", "statistics")
    res = _select(cands, cfg, pubs, TeamConstraints(require_departments=list(need),
                                                    team_size=4))
    assert res.status != "no_match" and {"p1", "t1"} <= set(res.member_ids)
    # ... and it is the best valid team (brute force over the same pool)
    best = min((t for t in combinations(sorted(res.pool_ids), 4)
                if _has_pi(t, cands, need) and _dept_ok(t, cands, 3)),
               key=lambda t: (-n_covered(t, cands, AREAS),
                              -objective(t, cands, AREAS, {}, cfg)[0], t))
    assert tuple(sorted(res.member_ids)) == best


def test_team_keeps_a_pi_when_the_only_eligible_member_is_demoted(cands, cfg, pubs):
    roles = assign_roles(("f1", "f5"), cands, cfg, {"f1": "Senior Personnel"})
    assert roles == {"f1": "PI", "f5": "Senior Personnel"}
    res = _select(cands, cfg, pubs, TeamConstraints(locked=["f1", "f5"], team_size=2,
                                                    role_overrides={"f1": "Senior Personnel"}))
    assert any("not Senior Personnel as you asked" in m for m in res.messages)


def test_fixed_size_larger_than_the_pool_says_so(cands, cfg, pubs):
    res = _select(cands, cfg, pubs, TeamConstraints(team_size=8))
    assert len(res.members) < 8
    assert any("not the 8 you asked for" in m for m in res.messages)


def test_role_reasons_follow_the_role_rule(cands, cfg, pubs):
    from grantteams.team.select import pi_score, role_reasons
    res = _select(cands, cfg, pubs, TeamConstraints(locked=["f1", "f2", "f5"], team_size=3))
    why = role_reasons(res, cfg["team"]["max_co_pis"])
    pi = next(m for m in res.members if m.role == "PI")
    assert all(pi_score(pi.candidate) >= pi_score(m.candidate)
               for m in res.members if m.candidate.pi_eligible)
    assert "highest PI score" in why[pi.faculty_id]
    assert why["f5"].endswith("is not PI-eligible.")          # the postdoc
